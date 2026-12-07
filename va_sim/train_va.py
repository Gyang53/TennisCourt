"""Train the dual-stream VA policy (``model.VAPolicy``) on a ``va_sim`` dataset.

    python va_sim/train_va.py --data train_r05_far --epochs 60 --timebox 1500 \
        --wait-index 1800 --out va_sim/runs/train_r05_far/va.pt
    python va_sim/train_va.py --data train_r05_far --overfit 100 --steps 400 --no-save

Every sample is a length-``T`` near + far frame window ending at step ``t`` plus
that step's 12-d proprio state and the teacher action (normalized ``[-1, 1]``).
Near frames are decoded once into a uint8 RAM cache; far frames are decoded once
into a uint8 cache of 4x4 max-pooled bands (160x480) so the full 1920x640 window
never has to be materialized again -- the model's stem would only max-pool it.

The same step also carries the teacher's **interception goal** -- the point the
demo drove to -- rebuilt from the obs by ``goals.py``.  A ``goal_head`` predicts
``(x, y, t_remaining, valid)`` and is supervised with L1 + BCE; at deployment
the analytic ``online_teacher`` PD drives to that point (``eval_va.GoalSource``),
so the terminal correction is model-based and not learned.  ``--init`` warm
starts from a plain action checkpoint.

The 12-d state's ball channels (6-11) are always masked (normalized to zero
inside the model), so the checkpoint is a deployable vision policy: images and
proprioception only, no privileged ball pose.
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
import goals as gs  # noqa: E402
from model import ARCH_DEFAULTS, VAPolicy  # noqa: E402

RUNS = HERE / "runs"
DEFAULT_T = 16
FAR_POOL = 4  # default cache/feed scale of the far band (model stem factor)
DEFAULT_VMAX = (4.0, 5.5, 3.0)  # drive envelope (fwd m/s, left m/s, yaw rad/s)
DEFAULT_GAINS = (0.94, 0.93, 0.95)  # WheelDriveAction.gains: action -> v_max*gain


# ------------------------------------------------------------------ data cache
def _read_frame(path: Path) -> np.ndarray:
    from PIL import Image

    with Image.open(path) as image:
        rgb = np.asarray(image.convert("RGB"))
    return np.ascontiguousarray(rgb.transpose(2, 0, 1))  # HWC -> CHW


def _read_far(path: Path, pool: int) -> np.ndarray:
    """Decode a far frame and max-pool it by ``pool`` (the model's stem)."""
    frame = _read_frame(path)
    c, h, w = frame.shape
    return frame.reshape(c, h // pool, pool, w // pool, pool).max(axis=(2, 4))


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
    """Wait for ``data/<name>/index.json`` for up to ``--wait-index`` seconds."""
    if args.wait_index > 0:
        wait_for_index(args.data, args.wait_index)
    index_path = ds.dataset_dir(args.data) / "index.json"
    if not index_path.is_file():
        raise SystemExit(f"no dataset index at {index_path}; giving up")
    return args.data


class EpisodeCache:
    """All episodes decoded into a near uint8 RAM array + a far-pooled uint8 cache."""

    def __init__(self, name: str | Path, T: int, far_pool: int = FAR_POOL,
                 cache_dir: Path | None = None):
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
        far = self.index.get("far")
        if not isinstance(far, dict):
            raise SystemExit(f"{base}: no 'far' block in index.json; this trainer "
                             "needs the dual-stream (VAFarCam) dataset")
        self.Hf = int(far["H"])
        self.Wf = int(far["W"])
        self.far_fmt = far.get("frame_format", self.fmt)
        self.far_dir = far.get("dir", "img_far")
        self.far_pool = int(far_pool)

        started = time.perf_counter()
        total = sum(int(e["steps"]) for e in entries)
        self.frames = np.empty((total, 3, self.H, self.W), dtype=np.uint8)
        self.state = np.empty((total, int(self.index.get("state_dim", 12))),
                              dtype=np.float32)
        self.action = np.empty((total, int(self.index.get("action_dim", 3))),
                               dtype=np.float32)
        # Interception-point labels (goals.py): (x, y, t_abs) + valid, per step.
        self.goal = np.empty((total, 3), dtype=np.float32)
        self.goal_ok = np.empty(total, dtype=bool)
        # Detector labels: the ball state channels of the obs (rel pos /5,
        # vel /20) -- what a perception front-end would output.
        self.ball = np.empty((total, 6), dtype=np.float32)
        self.ep_index: list[int] = []
        self.ep_offset: list[int] = []
        self.ep_steps: list[int] = []
        self.ball_visible: list[tuple[int, int] | None] = []
        self.ball_visible_far: list[tuple[int, int] | None] = []
        self.bounce_step: list[int | None] = []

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
                goal, goal_ok = gs.from_state(state)
                self.goal[offset:offset + steps] = goal
                self.goal_ok[offset:offset + steps] = goal_ok
                self.ball[offset:offset + steps] = state[:, 6:12]
                self.ep_index.append(ep)
                self.ep_offset.append(offset)
                self.ep_steps.append(steps)
                self.ball_visible.append(_span(entry.get("ball_visible")))
                self.ball_visible_far.append(_span(entry.get("ball_visible_far")))
                bounce = entry.get("bounce_step")
                self.bounce_step.append(None if bounce is None else int(bounce))
                offset += steps
                if (n + 1) % 32 == 0 or n + 1 == len(entries):
                    print(f"[cache] {n + 1}/{len(entries)} episodes "
                          f"({offset} frames)", flush=True)
        self.total = total
        print(f"[cache] {self.name}: {len(entries)} episodes, {total} frames near, "
              f"{total * 3 * self.H * self.W / 1e9:.2f} GB uint8, "
              f"{time.perf_counter() - started:.1f}s", flush=True)

        if cache_dir is None:
            cache_dir = RUNS / Path(self.name).name
        cache_dir.mkdir(parents=True, exist_ok=True)
        self.far_path = cache_dir / f"far_pooled_x{self.far_pool}.npy"
        self.far = self._far_cache(entries, base, total)

    def _far_cache(self, entries, base: Path, total: int):
        shape = (total, 3, self.Hf // self.far_pool, self.Wf // self.far_pool)
        if self.far_path.is_file():
            cached = np.load(self.far_path, mmap_mode="r")
            if cached.shape == shape:
                print(f"[cache] far reuse {self.far_path} {shape}", flush=True)
                return cached
            del cached
        started = time.perf_counter()
        tmp_path = self.far_path.with_name(self.far_path.name + ".tmp.npy")
        band = np.lib.format.open_memmap(tmp_path, mode="w+",
                                         dtype=np.uint8, shape=shape)
        workers = max(1, min(32, os.cpu_count() or 4))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            offset = 0
            for n, entry in enumerate(entries):
                ep = int(entry["index"])
                steps = int(entry["steps"])
                paths = [base / self.far_dir / f"ep_{ep:04d}_{k:04d}.{self.far_fmt}"
                         for k in range(steps)]
                for k, frame in enumerate(pool.map(_read_far, paths,
                                                   [self.far_pool] * steps)):
                    if frame.shape != shape[1:]:
                        raise SystemExit(f"{paths[k]}: got {frame.shape}, "
                                         f"expected {shape[1:]}")
                    band[offset + k] = frame
                offset += steps
                if (n + 1) % 16 == 0 or n + 1 == len(entries):
                    print(f"[cache far] {n + 1}/{len(entries)} episodes "
                          f"({offset} frames)", flush=True)
        band.flush()
        del band
        tmp_path.replace(self.far_path)
        print(f"[cache far] {self.far_path} {shape} "
              f"{shape[0] * shape[1] * shape[2] * shape[3] / 1e9:.2f} GB, "
              f"{time.perf_counter() - started:.1f}s", flush=True)
        return np.load(self.far_path, mmap_mode="r")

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

    def in_span(self, spans: list, e: int, t: int) -> bool:
        span = spans[e]
        return span is not None and span[0] <= t <= span[1]

    def prebounce(self, e: int, t: int) -> bool:
        """True for steps at or before the first table bounce (far ball visible)."""
        bounce = self.bounce_step[e]
        if bounce is not None:
            return t <= bounce
        return self.in_span(self.ball_visible_far, e, t)

    def sampling_weights(self, samples: list[tuple[int, int]], tail_bias: float,
                         visible_boost: float, no_ball_scale: float) -> np.ndarray:
        """Per-window sampling weight: bias toward the tail and the far-visible flight.

        The far stream sees the ball from the serve, so ``ball_visible_far`` is
        the broad "there is something to learn" window; the tail term still
        stresses the last second, and every window keeps a nonzero probability
        so the policy also learns to hold still with no ball in view.
        """
        weights = np.empty(len(samples), dtype=np.float64)
        for i, (e, t) in enumerate(samples):
            span = max(self.ep_steps[e] - 1, 1)
            weights[i] = 1.0 - tail_bias * (1.0 - t / span)
            visible = self.ball_visible_far[e]
            if visible is not None:
                weights[i] *= (visible_boost if visible[0] <= t <= visible[1]
                               else no_ball_scale)
        weights /= weights.mean()
        return weights

    # ------------------------------------------------------------- batch
    def batch(self, samples: list[tuple[int, int]]
              ) -> tuple[torch.Tensor, ...]:
        """Near uint8 ``(B,T,3,H,W)``, far-pooled uint8 ``(B,T,3,Hf/4,Wf/4)``,
        state ``(B,12)``, action ``(B,3)``, goal ``(B,3)`` (x, y, t_remaining)
        and goal validity ``(B,)``."""
        B, T = len(samples), self.T
        frame_ids = np.empty((B, T), dtype=np.int64)
        rows = np.empty(B, dtype=np.int64)
        for b, (e, t) in enumerate(samples):
            base, steps = self.ep_offset[e], self.ep_steps[e]
            frame_ids[b] = base + np.clip(np.arange(t - T + 1, t + 1), 0, steps - 1)
            rows[b] = base + t
        # Keep frames uint8 in the batch: the 4x smaller transfer is normalised
        # on the compute device instead of on the host.
        near = torch.from_numpy(self.frames[frame_ids])
        far = torch.from_numpy(np.asarray(self.far[frame_ids]))
        goal = self.goal[rows].copy()
        goal[:, 2] -= np.array([t for _, t in samples], dtype=np.float32) * np.float32(gs.DT)
        return (near, far, torch.from_numpy(self.state[rows].copy()),
                torch.from_numpy(self.action[rows].copy()),
                torch.from_numpy(goal), torch.from_numpy(self.goal_ok[rows].copy()),
                torch.from_numpy(self.ball[rows].copy()))


def _span(value) -> tuple[int, int] | None:
    """``ball_visible`` as ``[first, last]`` (or a ``{"first","last"}`` dict)."""
    if isinstance(value, dict):
        value = [value.get("first"), value.get("last")]
    if (isinstance(value, (list, tuple)) and len(value) == 2
            and value[0] is not None and value[1] is not None):
        return int(value[0]), int(value[1])
    return None


# ------------------------------------------------------------------ metrics
def _chunks(items: list, size: int):
    for i in range(0, len(items), size):
        yield items[i:i + size]


@torch.no_grad()
def evaluate(model: VAPolicy, cache: EpisodeCache, samples: list[tuple[int, int]],
             device: torch.device, weight: torch.Tensor, batch_size: int = 32,
             env_scale: tuple[float, float, float] = DEFAULT_VMAX,
             zero_near: bool = False, zero_far: bool = False) -> dict:
    """Action MSE/MAE (+ goal error in metres for a goal checkpoint)."""
    model.eval()
    with_goal = bool(getattr(model, "goal_dim", 0))
    scale = torch.tensor(getattr(model, "goal_scale", (5.0, 5.0, 4.0)))
    mid = torch.tensor(getattr(model, "goal_mid", (0.0, 0.0, 0.0)))
    preds, targets, goal_pred, goal_true, goal_ok, ball_t = [], [], [], [], [], []
    for chunk in _chunks(samples, batch_size):
        near, far, state, target, goal, ok, ball = cache.batch(chunk)
        if zero_near:
            near = torch.zeros_like(near)
        if zero_far:
            far = torch.zeros_like(far)
        if with_goal:
            out, gpred = model(near.to(device), far.to(device), state.to(device),
                               with_goal=True)
            goal_pred.append(gpred.float().cpu())
            goal_true.append(goal)
            goal_ok.append(ok)
            ball_t.append(ball)
        else:
            out = model(near.to(device), far.to(device), state.to(device))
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
    out = {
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
    if with_goal and getattr(model, "goal_kind", "goal") == "ball":
        gpred = torch.cat(goal_pred)
        ball_true = torch.cat(ball_t)
        rel = ((gpred[:, :6] - ball_true) * torch.tensor([5.0, 5.0, 5.0, 20.0, 20.0, 20.0]))
        out.update({
            "ball_mae_pos": float(rel[:, :3].norm(dim=1).mean()),
            "ball_mae_xy": float(rel[:, :2].norm(dim=1).mean()),
            "ball_mae_vel": float(rel[:, 3:].norm(dim=1).mean()),
            "goal_loss": float((gpred[:, :6] - ball_true).abs().mean()),
        })
    elif with_goal:
        gpred = torch.cat(goal_pred)
        gtrue = torch.cat(goal_true)
        gok = torch.cat(goal_ok)
        # report the point error in world metres / seconds (the numbers a catch
        # rate actually depends on), normalizing only for the loss value
        gpred_m = gpred[:, :3] * scale + mid
        norm_err = ((gpred[:, :3] - (gtrue[:, :3] - mid) / scale).abs()
                    * torch.tensor([1.0, 1.0, 0.5])).mean(1)
        if bool(gok.any()):
            dxy = gpred_m[gok, :2] - gtrue[gok, :2]
            dist = dxy.norm(dim=1)
            out.update({
                "goal_mae_xy": float(dist.mean()),
                "goal_err_p50": float(dist.median()),
                "goal_err_p90": float(np.percentile(dist.numpy(), 90)),
                "goal_mae_x": float(dxy[:, 0].abs().mean()),
                "goal_mae_y": float(dxy[:, 1].abs().mean()),
                "goal_mae_t": float((gpred_m[gok, 2] - gtrue[gok, 2]).abs().mean()),
                "goal_loss": float(norm_err[gok].mean()),
                "goal_valid_acc": float(((gpred[:, 3] > 0) == gok).float().mean()),
                "goal_n": int(gok.sum()),
            })
    return out


def _action_weight(actions: np.ndarray) -> np.ndarray:
    """Per-axis MSE weight from inverse action std, clipped and mean-normalized."""
    std = actions.std(axis=0)
    w = 1.0 / np.sqrt(np.maximum(std, 1e-3))
    w = w / w.mean()
    return np.clip(w, 0.5, 2.0).astype(np.float32)


def _fmt(values) -> str:
    return "[" + ", ".join(f"{v:.4f}" for v in values) + "]"


@torch.no_grad()
def cpu_inference_ms(model: VAPolicy, rows: int = 8) -> dict:
    """Median forward latency on CPU for ``rows`` windows (the offline eval path).

    Three input forms are timed: the far band prepooled to the model's stem size
    as uint8 (the frame ring pools each new frame as it arrives) and as float
    ``[0, 1]``, plus the full 1920x640 uint8 window that ``forward`` also accepts.
    """
    was_training = model.training
    model.eval().to("cpu")
    T, H, W = model.T, model.H, model.W
    near = torch.randint(0, 255, (rows, T, 3, H, W), dtype=torch.uint8)
    state = torch.zeros(rows, model.state_dim)
    prepooled = torch.randint(0, 255, (rows, T, 3, model.far_h, model.far_w),
                              dtype=torch.uint8)
    result = {"rows": rows, "T": T}
    for label, far, iters in (
            ("prepooled_uint8", prepooled, 5),
            ("prepooled_float", prepooled.float().div_(255.0), 5),
            ("full_uint8", torch.randint(0, 255, (rows, T, 3, model.Hf, model.Wf),
                                         dtype=torch.uint8), 2)):
        times = []
        for i in range(iters + 1):
            started = time.perf_counter()
            model(near, far, state)
            if i:
                times.append(time.perf_counter() - started)
        result[label + "_ms"] = round(1000.0 * float(np.median(times)), 1)
    model.train(was_training)
    return result


# ------------------------------------------------------------------ training
def save_checkpoint(path: Path, model: VAPolicy, meta: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "meta": meta}, path)
    print(f"[save] {path}", flush=True)


def make_meta(cache: EpisodeCache, T: int, state_mean: np.ndarray,
              state_std: np.ndarray, weight: np.ndarray, vmax,
              env_scale=DEFAULT_VMAX, mask_ball: bool = True,
              head: str = "goal", far_pool: int = FAR_POOL,
              near_stem: int = 8) -> dict:
    return {
        "T": int(T),
        "H": int(cache.H),
        "W": int(cache.W),
        "Hf": int(cache.Hf),
        "Wf": int(cache.Wf),
        "state_dim": int(cache.state.shape[1]),
        "action_dim": int(cache.action.shape[1]),
        "state_mean": [float(v) for v in state_mean],
        "state_std": [float(v) for v in state_std],
        "action_weight": [float(v) for v in weight],
        "action_vmax": [float(v) for v in vmax],
        "action_scale": [float(v) for v in env_scale],
        "ball_state_masked": bool(mask_ball),
        "ball_state_dims": [6, int(cache.state.shape[1])],
        "goal_dim": 0 if head == "none" else (4 if head == "goal" else 6),
        "goal_kind": head,
        "goal_scale": ([float(v) for v in gs.GOAL_SCALE] if head == "goal"
                       else [1.0] * 6),
        "goal_mid": ([float(v) for v in gs.GOAL_MID] if head == "goal"
                     else [0.0] * 6),
        "arch": {k: list(v) if isinstance(v, tuple) else v
                 for k, v in ARCH_DEFAULTS.items()} | {"far_stem_pool": int(far_pool),
                                                       "stem_pool": int(near_stem)},
        "far_prepool": int(cache.far_pool),
        "data": cache.name,
    }


def train(args: argparse.Namespace) -> dict:
    args.data = resolve_data(args)
    cache = EpisodeCache(args.data, args.T, args.far_pool, Path(args.out).parent)
    train_eps, val_eps = cache.split(args.val_fraction, args.seed)
    train_samples = cache.samples(train_eps)
    val_samples = cache.samples(val_eps) if val_eps else []
    sample_weights = cache.sampling_weights(train_samples, args.tail_bias,
                                            args.visible_boost, args.no_ball_scale)
    val_visible = [s for s in val_samples if cache.in_span(cache.ball_visible, *s)]
    val_prebounce = [s for s in val_samples if cache.prebounce(*s)]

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
    mask_ball = args.ball_mask == "on"
    meta = make_meta(cache, args.T, state_mean, state_std, weight, vmax, env_scale,
                     mask_ball=mask_ball, head=args.head, far_pool=args.far_pool,
                     near_stem=args.near_stem)

    device = torch.device(args.device if args.device else
                          ("cuda" if torch.cuda.is_available() else "cpu"))
    torch.manual_seed(args.seed)
    model = VAPolicy(meta).to(device)
    if args.init:
        warm = torch.load(args.init, map_location="cpu", weights_only=False)
        weights = warm.get("model", warm)
        if not isinstance(weights, dict):
            raise SystemExit(f"--init: {args.init} has no state dict")
        missing, unexpected = model.load_state_dict(weights, strict=False)
        print(f"[init] {args.init}  loaded={len(weights)} missing={list(missing)} "
              f"unexpected={list(unexpected)}", flush=True)
    if args.freeze_trunk:
        # the head is new: Adam's step is ~lr per parameter, so a cold head needs
        # a head-only lr (the shared trunk must stay where the action BC left it)
        for name, param in model.named_parameters():
            param.requires_grad_(name.startswith("goal_head"))
        n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"[train] frozen trunk, head params={n_train}", flush=True)
    n_params = sum(p.numel() for p in model.parameters())
    weight_t = torch.as_tensor(weight, device=device)
    goal_scale_t = torch.as_tensor(model.goal_scale, device=device)
    goal_mid_t = torch.as_tensor(model.goal_mid, device=device)
    goal_axis_w = torch.tensor([1.0, 1.0, 0.5], device=device)

    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                  lr=args.lr, weight_decay=args.weight_decay)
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
          f"params={n_params / 1e6:.3f}M device={device} amp={args.amp} "
          f"ball_state={'masked' if mask_ball else 'visible'}", flush=True)
    print(f"[train] state_std={_fmt(state_std)} action_weight={_fmt(weight)}",
          flush=True)
    if device.type == "cuda":
        props = torch.cuda.get_device_properties(0)
        print(f"[train] gpu={props.name} vram={props.total_memory / 1e9:.1f}GB",
              flush=True)

    rng = np.random.default_rng(args.seed)
    started = time.perf_counter()
    best = {"loss": float("inf"), "epoch": -1, "metrics": None, "visible": None,
            "prebounce": None}
    history = []
    stop = False
    for epoch in range(args.epochs):
        model.train()
        if np.allclose(sample_weights, 1.0):
            order = rng.permutation(len(train_samples))
        else:
            order = rng.choice(len(train_samples), size=len(train_samples),
                               replace=True, p=sample_weights / sample_weights.sum())
        running, running_goal, seen = 0.0, 0.0, 0
        t_epoch = time.perf_counter()
        for step, start in enumerate(range(0, len(order), args.batch)):
            batch_idx = order[start:start + args.batch]
            near, far, state, target, goal, ok, ball = cache.batch(
                [train_samples[i] for i in batch_idx])
            near = near.to(device, non_blocking=True)
            far = far.to(device, non_blocking=True)
            state = state.to(device, non_blocking=True)
            target = target.to(device, non_blocking=True)
            goal = goal.to(device, non_blocking=True)
            ok = ok.to(device, non_blocking=True)
            ball = ball.to(device, non_blocking=True)
            with autocast():
                if args.head == "none":
                    pred = model(near, far, state)
                    act_loss = (((pred - target).square() * weight_t).sum(1).mean()
                                / weight_t.sum())
                    loss = act_loss
                    g_loss = loss.detach() * 0.0
                    b_loss = g_loss
                else:
                    pred, gpred = model(near, far, state, with_goal=True)
                    act_loss = (((pred - target).square() * weight_t).sum(1).mean()
                                / weight_t.sum())
                    gpred = gpred.float()
                if args.head == "ball":
                    # labels are the obs ball channels, already /5 and /20
                    b_loss = (gpred[:, :6] - ball).abs().mean()
                    loss = (args.action_weight * act_loss
                            + args.goal_weight * b_loss)
                elif args.head == "goal":
                    g_true = (goal - goal_mid_t) / goal_scale_t
                    g_err = ((gpred[:, :3] - g_true[:, :3]).abs() * goal_axis_w).mean(1)
                    g_loss = (g_err[ok].mean() if bool(ok.any()) else g_err.sum() * 0.0)
                    v_loss = torch.nn.functional.binary_cross_entropy_with_logits(
                        gpred[:, 3], ok.float())
                    loss = (args.action_weight * act_loss
                            + args.goal_weight * (g_loss + v_loss))
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), args.clip)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            running += loss.detach().item() * len(batch_idx)
            if args.head == "ball":
                running_goal += float(b_loss.detach()) * len(batch_idx)
            else:
                running_goal += float(g_loss.detach()) * len(batch_idx)
            seen += len(batch_idx)
            if (step + 1) % args.log_every == 0:
                print(f"[epoch {epoch:02d} step {step + 1}/{steps_per_epoch}] "
                      f"loss={running / seen:.5f} goal={running_goal / seen:.4f}",
                      flush=True)
            if time.perf_counter() - started > args.timebox:
                stop = True
                break

        train_loss = running / max(seen, 1)
        entry = {"epoch": epoch, "train_loss": train_loss,
                 "train_goal": running_goal / max(seen, 1),
                 "lr": optimizer.param_groups[0]["lr"],
                 "seconds": round(time.perf_counter() - t_epoch, 1)}
        if val_samples:
            metrics = evaluate(model, cache, val_samples, device, weight_t,
                               batch_size=args.eval_batch, env_scale=env_scale)
            entry.update({k: metrics[k] for k in
                          ("loss", "mse", "mae_axis", "mae_env", "corr_axis", "corr", "n")})
            entry["goal"] = {k: metrics[k] for k in metrics if k.startswith("goal_")}
            if val_visible:
                entry["visible"] = evaluate(model, cache, val_visible, device,
                                            weight_t, batch_size=args.eval_batch,
                                            env_scale=env_scale)
            if val_prebounce:
                entry["prebounce"] = evaluate(model, cache, val_prebounce, device,
                                              weight_t, batch_size=args.eval_batch,
                                              env_scale=env_scale)
            score = metrics["loss"] + args.goal_weight * metrics.get("goal_loss", 0.0)
            if score < best["loss"]:
                best = {"loss": score, "epoch": epoch, "metrics": metrics,
                        "visible": entry.get("visible"),
                        "prebounce": entry.get("prebounce")}
                if not args.no_save:
                    save_checkpoint(args.out, model, meta)
            print(f"[epoch {epoch:02d}] train_loss={train_loss:.5f} "
                  f"val_loss={metrics['loss']:.5f} mae={_fmt(metrics['mae_axis'])}"
                  + (f" goal_xy={metrics['goal_mae_xy']:.3f}m"
                     f" p90={metrics['goal_err_p90']:.3f}m"
                     f" t={metrics['goal_mae_t']:.3f}s"
                     f" acc={metrics['goal_valid_acc']:.2f}"
                     if "goal_mae_xy" in metrics else "")
                  + (f" ball_xy={metrics['ball_mae_xy']:.2f}m"
                     f" pos={metrics['ball_mae_pos']:.2f}m"
                     f" vel={metrics['ball_mae_vel']:.2f}m/s"
                     if "ball_mae_xy" in metrics else "")
                  + (f" pre_xy={entry['prebounce'].get('goal_mae_xy', float('nan')):.3f}"
                     if "prebounce" in entry else "")
                  + (f" vis_xy={entry['visible'].get('goal_mae_xy', float('nan')):.3f}"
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
        if args.out.is_file() and not args.no_save:
            state = torch.load(args.out, map_location=device, weights_only=False)
            model.load_state_dict(state["model"])
        final = evaluate(model, cache, val_samples, device, weight_t,
                         batch_size=args.eval_batch, env_scale=env_scale)
        final_visible = (evaluate(model, cache, val_visible, device, weight_t,
                                  batch_size=args.eval_batch, env_scale=env_scale)
                         if val_visible else None)
        final_prebounce = (evaluate(model, cache, val_prebounce, device, weight_t,
                                    batch_size=args.eval_batch, env_scale=env_scale)
                           if val_prebounce else None)
    else:
        final = final_visible = final_prebounce = None

    ablations = {}
    if val_samples:
        for name, subset in (("all", val_samples), ("prebounce", val_prebounce)):
            if not subset:
                continue
            ablations[name] = {}
            for label, flags in (("zero_far", {"zero_far": True}),
                                 ("zero_near", {"zero_near": True})):
                ablations[name][label] = evaluate(
                    model, cache, subset, device, weight_t,
                    batch_size=args.eval_batch, env_scale=env_scale, **flags)
    cpu_ms = cpu_inference_ms(model)

    vram = (torch.cuda.max_memory_allocated() / 1e9) if device.type == "cuda" else 0.0
    summary = {
        "data": cache.name,
        "n_episodes": {"train": len(train_eps), "val": len(val_eps)},
        "n_train_windows": len(train_samples),
        "n_val_windows": len(val_samples),
        "n_val_prebounce": len(val_prebounce),
        "n_val_visible": len(val_visible),
        "epochs_run": len(history),
        "wall_seconds": round(wall, 1),
        "params": n_params,
        "device": str(device),
        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "vram_gb": round(vram, 2),
        "ball_state_masked": bool(mask_ball),
        "action_weight": [float(v) for v in weight],
        "state_std": [float(v) for v in state_std],
        "best_val_epoch": best["epoch"],
        "best_val": best["metrics"],
        "best_val_visible": best.get("visible"),
        "best_val_prebounce": best.get("prebounce"),
        "final_val": final,
        "final_val_visible": final_visible,
        "final_val_prebounce": final_prebounce,
        "vision_ablation": ablations,
        "cpu_inference": cpu_ms,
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
        if best.get("prebounce"):
            pre = best["prebounce"]
            print(f"[train] best val pre-bounce (n={pre['n']}): "
                  f"mae={_fmt(pre['mae_axis'])} mae_env={_fmt(pre['mae_env'])} "
                  f"corr={_fmt(pre['corr_axis'])}", flush=True)
        if best.get("visible"):
            vis = best["visible"]
            print(f"[train] best val ball-visible (n={vis['n']}): "
                  f"mae={_fmt(vis['mae_axis'])} mae_env={_fmt(vis['mae_env'])} "
                  f"corr={_fmt(vis['corr_axis'])}", flush=True)
        for name, rows in ablations.items():
            base_mae = (final_prebounce if name == "prebounce" else final)["mae_axis"]
            print(f"[train] ablation {name}: base mae={_fmt(base_mae)}  "
                  + "  ".join(f"{label} mae={_fmt(row['mae_axis'])}"
                              for label, row in rows.items()), flush=True)
    print(f"[train] cpu inference {json.dumps(cpu_ms)}", flush=True)
    if not args.no_save and args.out:
        run_dir = Path(args.out).parent
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "metrics.json").write_text(json.dumps(summary, indent=1))
        print(f"[save] {run_dir / 'metrics.json'}", flush=True)
    return summary


def overfit(args: argparse.Namespace) -> dict:
    """Train on a fixed tiny subset; a working loop drives train MSE to ~0."""
    args.data = resolve_data(args)
    cache = EpisodeCache(args.data, args.T, FAR_POOL, Path(args.out).parent)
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
                     tuple(v * g for v, g in zip(DEFAULT_VMAX, DEFAULT_GAINS)),
                     head=args.head)

    device = torch.device(args.device if args.device else
                          ("cuda" if torch.cuda.is_available() else "cpu"))
    torch.manual_seed(args.seed)
    model = VAPolicy(meta).to(device)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                  lr=args.lr, weight_decay=args.weight_decay)
    rng = np.random.default_rng(args.seed)
    started = time.perf_counter()
    for step in range(args.steps):
        model.train()
        idx = rng.integers(0, len(samples), size=min(args.batch, len(samples)))
        near, far, state, target, goal, ok, ball = cache.batch([samples[i] for i in idx])
        near, far, state, target = (near.to(device), far.to(device),
                                    state.to(device), target.to(device))
        pred = model(near, far, state)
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
    ap.add_argument("--data", default="train_r05_far",
                    help="dual-stream dataset name under va_sim/data")
    ap.add_argument("--out", type=Path, default=None,
                    help="checkpoint path (default: runs/<data>/va.pt)")
    ap.add_argument("--T", type=int, default=DEFAULT_T, help="frame history length")
    ap.add_argument("--far-pool", type=int, default=FAR_POOL, choices=(2, 4),
                    help="far band cache/input scale; 2 keeps twice the ball pixels "
                         "at 10-20 m at 4x the far-encoder cost")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--eval-batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--init", type=Path, default=None,
                    help="warm-start checkpoint (strict=False; a plain action "
                         "checkpoint only misses the new goal_head weights)")
    ap.add_argument("--freeze-trunk", action="store_true",
                    help="train only the head (fine-tune a new head on a trained trunk)")
    ap.add_argument("--head", choices=("none", "goal", "ball"), default="none",
                    help="none = action BC only (the default, unchanged); "
                         "goal = also predict the interception point (x, y, t, valid); "
                         "ball = also predict the detector output (ball rel pos /5, "
                         "vel /20) and let predict_targets derive the point")
    ap.add_argument("--ball-mask", choices=("on", "off"), default="on",
                    help="on = deployable vision-only policy (ball channels 6-11 "
                         "masked); off = the detector/state ceiling (channels kept, "
                         "e.g. a perfect ball track from a perception front-end)")
    ap.add_argument("--near-stem", type=int, choices=(4, 8), default=8,
                    help="near-stream max-pool stem: 8 = 6 cm bins at 3 m (arch "
                         "default), 4 = 3 cm bins at 4x the stem conv cost")
    ap.add_argument("--goal-weight", type=float, default=1.0,
                    help="weight of the interception-point loss (xy + time + valid)")
    ap.add_argument("--action-weight", type=float, default=0.3,
                    help="weight of the action loss (keeps the fallback head usable)")
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--val-fraction", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--timebox", type=float, default=1e9,
                    help="training wall-clock limit in seconds")
    ap.add_argument("--wait-index", type=float, default=0.0,
                    help="poll this many seconds for data/<name>/index.json")
    ap.add_argument("--tail-bias", type=float, default=0.6,
                    help="0 = uniform window sampling, 1 = weight the final step 1x "
                         "and the first step 0x")
    ap.add_argument("--visible-boost", type=float, default=1.5,
                    help="sampling multiplier for steps whose ball_visible_far range matches")
    ap.add_argument("--no-ball-scale", type=float, default=0.7,
                    help="sampling multiplier for steps outside ball_visible_far")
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
        args.out = RUNS / Path(args.data).name / "va.pt"
    if args.overfit:
        result = overfit(args)
        if not result["passed"]:
            raise SystemExit(1)
    else:
        train(args)


if __name__ == "__main__":
    main()
