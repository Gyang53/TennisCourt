"""Train the VA policy (``model.VAPolicy``) on a ``va_sim`` demonstration dataset.

    python va_sim/train_va.py --data smoke --epochs 40 --out va_sim/runs/smoke/va.pt
    python va_sim/train_va.py --data train --epochs 60 --timebox 1500 \
        --wait-index 1800 --out va_sim/runs/train/va.pt
    python va_sim/train_va.py --data smoke --overfit 100 --steps 400 --no-save

Every sample is a length-``T`` frame window ending at step ``t`` plus that step's
12-d proprio state and the teacher action (normalized ``[-1, 1]``).  Frames are
decoded once into a uint8 cache; training then gathers windows with fancy
indexing.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import dataset as ds  # noqa: E402
from model import ARCH_DEFAULTS, VAPolicy  # noqa: E402

RUNS = HERE / "runs"
DEFAULT_T = 16
DEFAULT_VMAX = (4.0, 5.5, 3.0)  # drive envelope (fwd m/s, left m/s, yaw rad/s)
DEFAULT_GAINS = (0.94, 0.93, 0.95)  # WheelDriveAction.gains: action -> v_max*gain


# ------------------------------------------------------------------ data cache
def _read_frame(path: Path) -> np.ndarray:
    from PIL import Image

    with Image.open(path) as image:
        rgb = np.asarray(image.convert("RGB"))
    return np.ascontiguousarray(rgb.transpose(2, 0, 1))  # HWC -> CHW


def wait_for_index(name: str | Path, timeout: float, interval: float = 60.0) -> None:
    """Block until ``index.json`` exists (the collector writes it last)."""
    index_path = ds.dataset_dir(name) / "index.json"
    started = time.perf_counter()
    while not index_path.is_file():
        waited = time.perf_counter() - started
        if waited >= timeout:
            raise SystemExit(f"waited {timeout:.0f}s for {index_path}; giving up")
        print(f"[wait] {index_path} not written yet ({waited:.0f}s/{timeout:.0f}s)",
              flush=True)
        time.sleep(min(interval, timeout - waited))


def resolve_data(args: argparse.Namespace) -> str:
    """Pick the first ready dataset, polling ``--wait-index`` seconds in total."""
    candidates = [args.data] + ([args.fallback] if args.fallback else [])
    deadline = time.perf_counter() + max(0.0, args.wait_index)
    for name in candidates:
        remaining = deadline - time.perf_counter()
        if remaining > 0:
            try:
                wait_for_index(name, remaining)
            except SystemExit:
                continue
        index_path = ds.dataset_dir(name) / "index.json"
        if index_path.is_file():
            if name != args.data:
                print(f"[data] {args.data} not ready; falling back to {name}",
                      flush=True)
            return name
    raise SystemExit(f"no dataset index found for {candidates}; giving up")


class EpisodeCache:
    """All episodes of a dataset decoded into one contiguous uint8 frame array."""

    def __init__(self, name: str | Path, T: int):
        self.name = str(name)
        self.T = int(T)
        self.index = ds.load_index(name)
        base = ds.dataset_dir(name)
        entries = sorted((e for e in self.index["episodes"] if int(e["steps"]) > 0),
                         key=lambda e: int(e["index"]))
        if not entries:
            raise SystemExit(f"{base}: index has no non-empty episodes")
        self.H = int(self.index["H"])
        self.W = int(self.index["W"])
        self.fmt = self.index["frame_format"]

        started = time.perf_counter()
        total = sum(int(e["steps"]) for e in entries)
        self.frames = np.empty((total, 3, self.H, self.W), dtype=np.uint8)
        self.state = np.empty((total, int(self.index.get("state_dim", 12))),
                              dtype=np.float32)
        self.action = np.empty((total, int(self.index.get("action_dim", 3))),
                               dtype=np.float32)
        self.ep_index: list[int] = []
        self.ep_offset: list[int] = []
        self.ep_steps: list[int] = []
        self.ball_visible: list[tuple[int, int] | None] = []

        workers = max(1, min(32, os.cpu_count() or 4))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            offset = 0
            for n, entry in enumerate(entries):
                ep = int(entry["index"])
                steps = int(entry["steps"])
                with np.load(base / entry["file"]) as data:
                    state = data["state"].astype(np.float32)
                    action = data["action"].astype(np.float32)
                if state.shape[0] != steps or action.shape[0] != steps:
                    raise SystemExit(f"episode {ep}: arrays disagree with index steps")
                paths = [base / "img" / f"ep_{ep:04d}_{k:04d}.{self.fmt}"
                         for k in range(steps)]
                for k, frame in enumerate(pool.map(_read_frame, paths)):
                    if frame.shape != (3, self.H, self.W):
                        raise SystemExit(f"{paths[k]}: got {frame.shape}, "
                                         f"expected {(3, self.H, self.W)}")
                    self.frames[offset + k] = frame
                self.state[offset:offset + steps] = state
                self.action[offset:offset + steps] = action
                self.ep_index.append(ep)
                self.ep_offset.append(offset)
                self.ep_steps.append(steps)
                visible = entry.get("ball_visible")
                if isinstance(visible, dict):
                    visible = [visible.get("first"), visible.get("last")]
                if (isinstance(visible, (list, tuple)) and len(visible) == 2
                        and visible[0] is not None and visible[1] is not None):
                    self.ball_visible.append((int(visible[0]), int(visible[1])))
                else:
                    self.ball_visible.append(None)
                offset += steps
                if (n + 1) % 32 == 0 or n + 1 == len(entries):
                    print(f"[cache] {n + 1}/{len(entries)} episodes "
                          f"({offset} frames)", flush=True)
        self.total = total
        print(f"[cache] {self.name}: {len(entries)} episodes, {total} frames, "
              f"{total * 3 * self.H * self.W / 1e9:.2f} GB uint8, "
              f"{time.perf_counter() - started:.1f}s", flush=True)

    # ------------------------------------------------------------- splits
    def split(self, val_fraction: float, seed: int) -> tuple[list[int], list[int]]:
        """Episode positions for train / val (deterministic episode-level split)."""
        n = len(self.ep_offset)
        rng = np.random.default_rng(seed)
        perm = rng.permutation(n)
        n_val = 0 if n < 2 else max(1, int(round(val_fraction * n)))
        val = sorted(int(i) for i in perm[:n_val])
        train = sorted(int(i) for i in perm[n_val:])
        return train, val

    def samples(self, eps: list[int]) -> list[tuple[int, int]]:
        return [(e, t) for e in eps for t in range(self.ep_steps[e])]

    def sampling_weights(self, samples: list[tuple[int, int]], tail_bias: float,
                         visible_boost: float, no_ball_scale: float) -> np.ndarray:
        """Per-window sampling weight: bias toward the tail, keep no-ball frames.

        The ball is only visible for the last ~25-30 control steps, but a policy
        that never sees a ball-less frame would not learn to hold still.  Every
        window therefore keeps a nonzero probability; ``ball_visible`` (when the
        index has it) boosts the frames where the ball is actually in view.
        """
        weights = np.empty(len(samples), dtype=np.float64)
        for i, (e, t) in enumerate(samples):
            span = max(self.ep_steps[e] - 1, 1)
            weights[i] = 1.0 - tail_bias * (1.0 - t / span)
            visible = self.ball_visible[e]
            if visible is not None:
                weights[i] *= (visible_boost if visible[0] <= t <= visible[1]
                               else no_ball_scale)
        weights /= weights.mean()
        return weights

    # ------------------------------------------------------------- batch
    def batch(self, samples: list[tuple[int, int]]
              ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T = len(samples), self.T
        frame_ids = np.empty((B, T), dtype=np.int64)
        rows = np.empty(B, dtype=np.int64)
        for b, (e, t) in enumerate(samples):
            base, steps = self.ep_offset[e], self.ep_steps[e]
            frame_ids[b] = base + np.clip(np.arange(t - T + 1, t + 1), 0, steps - 1)
            rows[b] = base + t
        # Keep frames uint8 in the batch: the 4x smaller transfer is normalised
        # on the compute device instead of on the host.
        frames = torch.from_numpy(self.frames[frame_ids])
        return (frames, torch.from_numpy(self.state[rows].copy()),
                torch.from_numpy(self.action[rows].copy()))


# ------------------------------------------------------------------ metrics
def _chunks(items: list, size: int):
    for i in range(0, len(items), size):
        yield items[i:i + size]


@torch.no_grad()
def evaluate(model: VAPolicy, cache: EpisodeCache, samples: list[tuple[int, int]],
             device: torch.device, weight: torch.Tensor, batch_size: int = 64,
             env_scale: tuple[float, float, float] = DEFAULT_VMAX) -> dict:
    """Weighted MSE, per-axis MAE (normalized and env units) and correlations."""
    model.eval()
    preds, targets = [], []
    for chunk in _chunks(samples, batch_size):
        frames, state, target = cache.batch(chunk)
        frames = frames.to(device).float().div_(255.0)
        out = model(frames, state.to(device))
        preds.append(out.float().cpu())
        targets.append(target)
    pred = torch.cat(preds)
    target = torch.cat(targets)
    err = pred - target
    mse_axis = err.square().mean(0)
    mae_axis = err.abs().mean(0)
    corr = []
    pred_np, target_np = pred.numpy(), target.numpy()
    for axis in range(pred.shape[1]):
        p, q = pred_np[:, axis], target_np[:, axis]
        if p.std() < 1e-8 or q.std() < 1e-8:
            corr.append(float("nan"))
        else:
            corr.append(float(np.corrcoef(p, q)[0, 1]))
    return {
        "loss": float((mse_axis * weight.cpu()).sum() / weight.sum()),
        "mse": float(mse_axis.mean()),
        "mse_axis": mse_axis.tolist(),
        "mae_axis": mae_axis.tolist(),
        "mae_env": (mae_axis * torch.tensor(env_scale)).tolist(),
        "corr_axis": corr,
        "corr": float(np.corrcoef(pred_np.ravel(), target_np.ravel())[0, 1])
        if pred_np.std() > 1e-8 and target_np.std() > 1e-8 else float("nan"),
        "n": int(pred.shape[0]),
    }


def _action_weight(actions: np.ndarray) -> np.ndarray:
    """Per-axis MSE weight from inverse action std, clipped and mean-normalized."""
    std = actions.std(axis=0)
    w = 1.0 / np.sqrt(np.maximum(std, 1e-3))
    w = w / w.mean()
    return np.clip(w, 0.5, 2.0).astype(np.float32)


def _fmt(values) -> str:
    return "[" + ", ".join(f"{v:.4f}" for v in values) + "]"


# ------------------------------------------------------------------ training
def save_checkpoint(path: Path, model: VAPolicy, meta: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "meta": meta}, path)
    print(f"[save] {path}", flush=True)


def make_meta(cache: EpisodeCache, T: int, state_mean: np.ndarray,
              state_std: np.ndarray, weight: np.ndarray, vmax,
              env_scale=DEFAULT_VMAX, mask_ball: bool = False) -> dict:
    return {
        "T": int(T),
        "H": int(cache.H),
        "W": int(cache.W),
        "state_dim": int(cache.state.shape[1]),
        "action_dim": int(cache.action.shape[1]),
        "state_mean": [float(v) for v in state_mean],
        "state_std": [float(v) for v in state_std],
        "action_weight": [float(v) for v in weight],
        "action_vmax": [float(v) for v in vmax],
        "action_scale": [float(v) for v in env_scale],
        "ball_state_masked": bool(mask_ball),
        "ball_state_dims": [6, int(cache.state.shape[1])],
        "arch": {k: list(v) if isinstance(v, tuple) else v
                 for k, v in ARCH_DEFAULTS.items()},
        "data": cache.name,
    }


def train(args: argparse.Namespace) -> dict:
    args.data = resolve_data(args)
    cache = EpisodeCache(args.data, args.T)
    train_eps, val_eps = cache.split(args.val_fraction, args.seed)
    train_samples = cache.samples(train_eps)
    val_samples = cache.samples(val_eps) if val_eps else []
    sample_weights = cache.sampling_weights(train_samples, args.tail_bias,
                                            args.visible_boost, args.no_ball_scale)
    val_visible = [s for s in val_samples
                   if cache.ball_visible[s[0]] is not None
                   and cache.ball_visible[s[0]][0] <= s[1] <= cache.ball_visible[s[0]][1]]

    # Normalize proprio state with train-split statistics; frames stay in [0, 1].
    train_rows = np.concatenate([np.arange(cache.ep_offset[e], cache.ep_offset[e]
                                           + cache.ep_steps[e]) for e in train_eps])
    state_mean = cache.state[train_rows].mean(0)
    state_std = np.maximum(cache.state[train_rows].std(0), 1e-3)
    weight = _action_weight(cache.action[train_rows])
    envelope = cache.index.get("envelope", {})
    vmax = tuple(envelope.get("vmax", DEFAULT_VMAX))
    gains = tuple(envelope.get("gains", DEFAULT_GAINS))
    env_scale = tuple(v * g for v, g in zip(vmax, gains))
    meta = make_meta(cache, args.T, state_mean, state_std, weight, vmax, env_scale,
                     mask_ball=args.mask_ball_state)

    device = torch.device(args.device if args.device else
                          ("cuda" if torch.cuda.is_available() else "cpu"))
    torch.manual_seed(args.seed)
    model = VAPolicy(meta).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    weight_t = torch.as_tensor(weight, device=device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr,
                                  weight_decay=args.weight_decay)
    steps_per_epoch = max(1, (len(train_samples) + args.batch - 1) // args.batch)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, args.epochs * steps_per_epoch))
    scaler = torch.amp.GradScaler("cuda", enabled=(args.amp == "fp16" and device.type == "cuda"))

    def autocast():
        if args.amp == "off" or device.type != "cuda":
            return torch.autocast("cpu", enabled=False)
        dtype = torch.float16 if args.amp == "fp16" else torch.bfloat16
        return torch.autocast("cuda", dtype=dtype)

    print(f"[train] data={cache.name} episodes train/val={len(train_eps)}/{len(val_eps)} "
          f"windows={len(train_samples)} T={args.T} batch={args.batch} "
          f"params={n_params / 1e6:.3f}M device={device} amp={args.amp}"
          + (" ball_state=masked" if args.mask_ball_state else ""), flush=True)
    print(f"[train] state_std={_fmt(state_std)} action_weight={_fmt(weight)}",
          flush=True)
    if device.type == "cuda":
        props = torch.cuda.get_device_properties(0)
        print(f"[train] gpu={props.name} vram={props.total_memory / 1e9:.1f}GB",
              flush=True)

    rng = np.random.default_rng(args.seed)
    started = time.perf_counter()
    best = {"loss": float("inf"), "epoch": -1, "metrics": None}
    history = []
    stop = False
    for epoch in range(args.epochs):
        model.train()
        if np.allclose(sample_weights, 1.0):
            order = rng.permutation(len(train_samples))
        else:
            order = rng.choice(len(train_samples), size=len(train_samples),
                               replace=True, p=sample_weights / sample_weights.sum())
        running, seen = 0.0, 0
        t_epoch = time.perf_counter()
        for step, start in enumerate(range(0, len(order), args.batch)):
            batch_idx = order[start:start + args.batch]
            frames, state, target = cache.batch([train_samples[i] for i in batch_idx])
            frames = frames.to(device, non_blocking=True).float().div_(255.0)
            state = state.to(device, non_blocking=True)
            target = target.to(device, non_blocking=True)
            with autocast():
                pred = model(frames, state)
                loss = ((pred - target).square() * weight_t).sum(1).mean() / weight_t.sum()
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), args.clip)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            running += loss.detach().item() * len(batch_idx)
            seen += len(batch_idx)
            if (step + 1) % args.log_every == 0:
                print(f"[epoch {epoch:02d} step {step + 1}/{steps_per_epoch}] "
                      f"loss={running / seen:.5f}", flush=True)
            if time.perf_counter() - started > args.timebox:
                stop = True
                break

        train_loss = running / max(seen, 1)
        entry = {"epoch": epoch, "train_loss": train_loss,
                 "lr": optimizer.param_groups[0]["lr"],
                 "seconds": round(time.perf_counter() - t_epoch, 1)}
        if val_samples:
            metrics = evaluate(model, cache, val_samples, device, weight_t, env_scale=env_scale)
            entry.update({k: metrics[k] for k in
                          ("loss", "mse", "mae_axis", "mae_env", "corr_axis", "corr", "n")})
            if val_visible:
                entry["visible"] = evaluate(model, cache, val_visible, device,
                                            weight_t, env_scale=env_scale)
            if metrics["loss"] < best["loss"]:
                best = {"loss": metrics["loss"], "epoch": epoch, "metrics": metrics,
                        "visible": entry.get("visible")}
                if not args.no_save:
                    save_checkpoint(args.out, model, meta)
            print(f"[epoch {epoch:02d}] train_loss={train_loss:.5f} "
                  f"val_loss={metrics['loss']:.5f} mae={_fmt(metrics['mae_axis'])} "
                  f"corr={_fmt(metrics['corr_axis'])}"
                  + (f" vis_mae={_fmt(entry['visible']['mae_axis'])}"
                     if "visible" in entry else "")
                  + f" ({entry['seconds']:.1f}s)", flush=True)
        else:
            print(f"[epoch {epoch:02d}] train_loss={train_loss:.6f} "
                  f"({entry['seconds']:.1f}s)", flush=True)
        history.append(entry)
        if stop:
            print(f"[train] timebox {args.timebox:.0f}s reached in epoch {epoch}",
                  flush=True)
            break

    wall = time.perf_counter() - started
    if val_samples:
        final = evaluate(model, cache, val_samples, device, weight_t, env_scale=env_scale)
        if best["metrics"] is None or final["loss"] < best["loss"]:
            best = {"loss": final["loss"], "epoch": "final", "metrics": final,
                    "visible": evaluate(model, cache, val_visible, device, weight_t,
                                        env_scale=env_scale) if val_visible else None}
            if not args.no_save:
                save_checkpoint(args.out, model, meta)
    else:
        final = None

    vram = (torch.cuda.max_memory_allocated() / 1e9) if device.type == "cuda" else 0.0
    summary = {
        "data": cache.name,
        "n_episodes": {"train": len(train_eps), "val": len(val_eps)},
        "n_train_windows": len(train_samples),
        "n_val_windows": len(val_samples),
        "epochs_run": len(history),
        "wall_seconds": round(wall, 1),
        "params": n_params,
        "device": str(device),
        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "vram_gb": round(vram, 2),
        "ball_state_masked": bool(args.mask_ball_state),
        "action_weight": [float(v) for v in weight],
        "state_std": [float(v) for v in state_std],
        "best_val_epoch": best["epoch"],
        "best_val": best["metrics"],
        "best_val_visible": best.get("visible"),
        "final_val": final,
        "history": history,
    }
    print("[train] " + json.dumps({k: summary[k] for k in
                                 ("data", "epochs_run", "wall_seconds", "params",
                                  "vram_gb", "best_val_epoch")}), flush=True)
    if val_samples:
        print(f"[train] best val (epoch {best['epoch']}): "
              f"loss={best['metrics']['loss']:.5f} "
              f"mae={_fmt(best['metrics']['mae_axis'])} "
              f"mae_env={_fmt(best['metrics']['mae_env'])} "
              f"corr={_fmt(best['metrics']['corr_axis'])}", flush=True)
        if best.get("visible"):
            vis = best["visible"]
            print(f"[train] best val ball-visible (n={vis['n']}): "
                  f"mae={_fmt(vis['mae_axis'])} mae_env={_fmt(vis['mae_env'])} "
                  f"corr={_fmt(vis['corr_axis'])}", flush=True)
    if not args.no_save and val_samples and args.out:
        run_dir = Path(args.out).parent
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "metrics.json").write_text(json.dumps(summary, indent=1))
        print(f"[save] {run_dir / 'metrics.json'}", flush=True)
    return summary


def overfit(args: argparse.Namespace) -> dict:
    """Train on a fixed tiny subset; a working loop drives train MSE to ~0."""
    args.data = resolve_data(args)
    cache = EpisodeCache(args.data, args.T)
    train_eps, _ = cache.split(args.val_fraction, args.seed)
    all_samples = cache.samples(train_eps)
    pick = np.random.default_rng(args.seed).choice(
        len(all_samples), size=min(args.overfit, len(all_samples)), replace=False)
    samples = [all_samples[i] for i in sorted(pick)]
    rows = np.array([cache.ep_offset[e] + t for e, t in samples])
    state_mean = cache.state[rows].mean(0)
    state_std = np.maximum(cache.state[rows].std(0), 1e-3)
    weight = np.ones(3, dtype=np.float32)
    meta = make_meta(cache, args.T, state_mean, state_std, weight, DEFAULT_VMAX,
                     tuple(v * g for v, g in zip(DEFAULT_VMAX, DEFAULT_GAINS)))

    device = torch.device(args.device if args.device else
                          ("cuda" if torch.cuda.is_available() else "cpu"))
    torch.manual_seed(args.seed)
    model = VAPolicy(meta).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr,
                                  weight_decay=args.weight_decay)
    rng = np.random.default_rng(args.seed)
    started = time.perf_counter()
    for step in range(args.steps):
        model.train()
        idx = rng.integers(0, len(samples), size=min(args.batch, len(samples)))
        frames, state, target = cache.batch([samples[i] for i in idx])
        frames = frames.to(device).float().div_(255.0)
        state, target = state.to(device), target.to(device)
        pred = model(frames, state)
        loss = (pred - target).square().mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), args.clip)
        optimizer.step()
        if (step + 1) % 50 == 0 or step + 1 == args.steps:
            print(f"[overfit {step + 1}/{args.steps}] batch_mse={loss.detach().item():.6f}",
                  flush=True)
    metrics = evaluate(model, cache, samples, device, torch.ones(3),
                       batch_size=args.batch)
    wall = time.perf_counter() - started
    passed = metrics["mse"] < args.overfit_tol
    print(f"[overfit] n={metrics['n']} mse={metrics['mse']:.2e} "
          f"mae={_fmt(metrics['mae_axis'])} tol={args.overfit_tol:.0e} "
          f"{'PASS' if passed else 'FAIL'} ({wall:.1f}s)", flush=True)
    return {"n": metrics["n"], "mse": metrics["mse"], "passed": passed,
            "wall_seconds": round(wall, 1)}


# ------------------------------------------------------------------ cli
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="smoke", help="dataset name under va_sim/data")
    ap.add_argument("--out", type=Path, default=None,
                    help="checkpoint path (default: runs/<data>/va.pt)")
    ap.add_argument("--T", type=int, default=DEFAULT_T, help="frame history length")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--val-fraction", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--timebox", type=float, default=1e9,
                    help="training wall-clock limit in seconds")
    ap.add_argument("--wait-index", type=float, default=0.0,
                    help="poll this many seconds for data/<name>/index.json")
    ap.add_argument("--fallback", default=None,
                    help="dataset to use if --data still has no index by then")
    ap.add_argument("--tail-bias", type=float, default=0.6,
                    help="0 = uniform window sampling, 1 = weight the final step 1x "
                         "and the first step 0x")
    ap.add_argument("--visible-boost", type=float, default=1.5,
                    help="sampling multiplier for steps whose ball_visible range matches")
    ap.add_argument("--no-ball-scale", type=float, default=0.7,
                    help="sampling multiplier for steps outside ball_visible")
    ap.add_argument("--mask-ball-state", action="store_true",
                    help="hide state dims 6:12 (ball rel pos/vel) by normalizing "
                         "them to 0 inside the model; recorded in the checkpoint")
    ap.add_argument("--device", default=None, help="cpu / cuda (default: auto)")
    ap.add_argument("--amp", choices=["off", "bf16", "fp16"], default="bf16")
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--no-save", action="store_true")
    ap.add_argument("--overfit", type=int, default=0,
                    help="train on this many fixed windows instead (sanity check)")
    ap.add_argument("--steps", type=int, default=400, help="steps for --overfit")
    ap.add_argument("--overfit-tol", type=float, default=1e-3)
    args = ap.parse_args()

    if args.out is None:
        args.out = RUNS / args.data / "va.pt"
    if args.overfit:
        result = overfit(args)
        if not result["passed"]:
            raise SystemExit(1)
    else:
        train(args)


if __name__ == "__main__":
    main()
