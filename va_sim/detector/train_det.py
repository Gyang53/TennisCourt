"""Train the learned stereo-band ball detector on a ``collect_det`` dataset.

Frames are the downsampled bands (``--scale``), labels the projected ball
centre in full-band pixels.  The model consumes RGB + the signed difference to
the previous sampled frame (6 channels) and regresses a Gaussian heatmap with a
CentreNet focal loss; rows where both views are background-only are trained
with a zero heatmap, so walls/clutter are suppressed.  The pixel prediction is
the windowed soft-argmax of the sigmoid map (sub-pixel); confidence is its peak
probability.  Training runs on CUDA when available.

    PYTHONNOUSERSITE=1 /home/yangg/data/miniforge3/envs/ms/bin/python \
      va_sim/detector/train_det.py --data /tmp/det_v2_smoke --epochs 3

Prints the validation pixel error (mean/median, full-band px), mean confidence,
background confidence and the robust per-axis pixel sigma used by the EKF.  Saves
``{"model": state_dict, "meta": {...}}`` (input mode, resolution, normalisation,
camera constants, confidence gate).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO), str(REPO / "eval"), str(REPO / "va_sim")]

from detector import det as learned  # noqa: E402


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True, help="collect_det output dir")
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch", type=int, default=8,
                    help="training batch (default 8: scale-2 960x320 inputs "
                         "fit an 8 GB GPU; use 16 at scale 4)")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--val-frac", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--conf-thresh", type=float, default=0.5,
                    help="peak-confidence gate stored in the checkpoint "
                         "(default 0.5: the v2 negatives keep true ball "
                         "detections ~0.62 and backgrounds ~0.40)")
    ap.add_argument("--strides", default=None,
                    help="comma-separated conv strides, e.g. 1,1,1,1 for a "
                         "full-input-resolution heatmap (default: det.STRIDES)")
    ap.add_argument("--sigma", type=float, default=learned.SIGMA_CELLS,
                    help="Gaussian target sigma [heatmap cells]")
    ap.add_argument("--out", type=Path, default=None,
                    help="checkpoint path (default <data>/detector.pt)")
    ap.add_argument("--max-episodes", type=int, default=0,
                    help="randomly subsample this many episodes when the full "
                         "set does not fit in RAM (0 = all; decompressed scale-2 "
                         "episodes are ~90 MB each)")
    return ap.parse_args()


def load_dataset(data: Path, max_episodes: int = 0, seed: int = 0):
    meta = json.loads((data / "meta.json").read_text())
    paths = sorted(data.glob("ep_*.npz"))
    if max_episodes and len(paths) > max_episodes:
        pick = np.random.default_rng(seed).choice(len(paths), max_episodes,
                                                  replace=False)
        paths = [paths[i] for i in sorted(pick)]
        print(f"  subsampled {max_episodes}/{len(list(data.glob('ep_*.npz')))} episodes "
              f"(seed {seed})")
    episodes = []
    for path in paths:
        with np.load(path) as z:
            episodes.append({k: z[k] for k in ("left", "right", "u", "v", "vis")})
    if not episodes:
        sys.exit(f"--data: no ep_*.npz under {data}")
    return meta, episodes


def split_episodes(n: int, val_frac: float, seed: int):
    idx = np.random.default_rng(seed).permutation(n)
    n_val = max(1, int(round(n * val_frac))) if n >= 2 else 0
    val = set(int(i) for i in idx[:n_val])
    train = [i for i in range(n) if i not in val]
    return train, sorted(val)


def samples(episodes, which):
    """``(image, previous-image, u, v, valid)`` per stored row/view.

    The previous image is the preceding *stored* frame of the same episode and
    view (the same pairing ``collect_det --stride`` produced); the first stored
    frame of an episode gets ``None``, i.e. a zero difference at input time.
    Rows where neither view sees the ball are background-only negatives
    (``valid=False``, zero heatmap target); a row with one visible view keeps
    only that view, so an edge-clipped ball is never trained as background.
    """
    out = []
    for e in which:
        ep = episodes[e]
        n = len(ep["vis"])
        for i in range(n):
            any_vis = bool(ep["vis"][i, 0] or ep["vis"][i, 1])
            for view in (0, 1):
                key = "left" if view == 0 else "right"
                valid = bool(ep["vis"][i, view])
                if not (valid or not any_vis):
                    continue
                out.append((ep[key][i], ep[key][i - 1] if i > 0 else None,
                            float(ep["u"][i, view]), float(ep["v"][i, view]),
                            valid))
    return out


def normalisation(items) -> tuple[list[float], list[float]]:
    """Channel mean/std over the 6 input channels (RGB + signed diff)."""
    total = np.zeros(6, dtype=np.float64)
    total_sq = np.zeros(6, dtype=np.float64)
    count = 0
    for img, prev, _u, _v, _ok in items:
        cur = img.astype(np.float64) / 255.0
        diff = (np.zeros_like(cur) if prev is None
                else learned.frame_diff(img, prev).astype(np.float64))
        x = np.concatenate([cur, diff], axis=2)
        total += x.sum(axis=(0, 1))
        total_sq += (x * x).sum(axis=(0, 1))
        count += x.shape[0] * x.shape[1]
    mean = total / max(count, 1)
    var = np.maximum(total_sq / max(count, 1) - mean * mean, 1e-6)
    return mean.tolist(), np.sqrt(var).tolist()


def to_input(img: np.ndarray, prev: np.ndarray | None, mean, std) -> torch.Tensor:
    t = torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1)
    t = t.to(torch.float32).div_(255.0)
    if prev is None:
        diff = torch.zeros_like(t)
    else:
        p = torch.from_numpy(np.ascontiguousarray(prev)).permute(2, 0, 1)
        diff = t - p.to(torch.float32).div_(255.0)
    return (torch.cat([t, diff], dim=0) - mean) / std


def label_to_input(u: float, v: float, scale: float) -> tuple[float, float]:
    """Full-band pixels -> downsampled input pixels (block-mean centres)."""
    return ((u + 0.5) / scale - 0.5, (v + 0.5) / scale - 0.5)


def predict(model, xb: torch.Tensor, in_hw, scale: float):
    """Return full-band ``(u, v)`` + conf for a batch."""
    heat = model(xb)
    xh, yh, conf = learned.soft_argmax(heat)
    _, _, gh, gw = heat.shape
    in_h, in_w = in_hw
    stride_x = in_w / float(gw)
    stride_y = in_h / float(gh)
    x_in = (xh + 0.5) * stride_x - 0.5
    y_in = (yh + 0.5) * stride_y - 0.5
    u = (x_in + 0.5) * scale - 0.5
    v = (y_in + 0.5) * scale - 0.5
    return u, v, conf


def evaluate(model, items, mean, std, in_hw, scale, batch):
    """Val pixel error (mean, median) / confidence, plus mean peak conf on negatives.

    The median drives the tracker's ``sigma_px``: the mean is poisoned by a few
    far-field frames where the ball is sub-pixel, and an inflated measurement
    noise makes the EKF ignore correct stereo updates.
    """
    model.eval()
    errs, confs, neg_confs = [], [], []
    duv = []
    pos = [it for it in items if it[4]]
    neg = [it for it in items if not it[4]]
    with torch.no_grad():
        for start in range(0, len(pos), batch):
            chunk = pos[start:start + batch]
            xb = torch.stack([to_input(it[0], it[1], mean, std) for it in chunk])
            xb = xb.to(next(model.parameters()).device)
            u, v, conf = predict(model, xb, in_hw, scale)
            pred = torch.stack([u, v], dim=1).cpu().numpy()
            lab = np.asarray([[it[2], it[3]] for it in chunk], dtype=np.float32)
            errs.append(np.linalg.norm(pred - lab, axis=1))
            duv.append(pred - lab)
            confs.append(conf.cpu().numpy())
        for start in range(0, len(neg), batch):
            chunk = neg[start:start + batch]
            xb = torch.stack([to_input(it[0], it[1], mean, std) for it in chunk])
            xb = xb.to(next(model.parameters()).device)
            _u, _v, conf = predict(model, xb, in_hw, scale)
            neg_confs.append(conf.cpu().numpy())
    err = np.concatenate(errs) if errs else np.zeros(1, dtype=np.float32)
    neg_conf = float(np.concatenate(neg_confs).mean()) if neg_confs else float("nan")
    # robust per-axis pixel noise: 1.4826 * MAD, averaged over u/v.  The mean /
    # median error norms are dominated by a few far-field outliers and must not
    # set the EKF measurement covariance.
    if duv:
        d = np.concatenate(duv)
        mad = 0.5 * (np.median(np.abs(d[:, 0] - np.median(d[:, 0])))
                     + np.median(np.abs(d[:, 1] - np.median(d[:, 1]))))
        sigma_px = float(1.4826 * mad)
    else:
        sigma_px = float("nan")
    return {"px_mean": float(err.mean()),
            "px_median": float(np.median(err)),
            "conf": float(np.concatenate(confs).mean()) if confs else float("nan"),
            "neg_conf": neg_conf,
            "sigma_px": sigma_px}


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # reproducible training: the closed-loop catch margin is ~5 cm, so a
    # slightly different conv reduction flips serves; pin the CUDA kernels
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    data = Path(args.data)
    meta, episodes = load_dataset(data, args.max_episodes, args.seed)
    stored_h, stored_w = meta["stored_hw"]
    in_hw = (int(stored_h), int(stored_w))
    scale = float(meta["scale"])

    train_eps, val_eps = split_episodes(len(episodes), args.val_frac, args.seed)
    train_items = samples(episodes, train_eps)
    val_items = samples(episodes, val_eps)
    if not any(it[4] for it in train_items):
        sys.exit("--data: no visible labels in the training split")
    n_tr_pos = sum(1 for it in train_items if it[4])
    n_va_pos = sum(1 for it in val_items if it[4])
    print(f"dataset {data}: {len(episodes)} episodes, "
          f"{n_tr_pos}+{len(train_items) - n_tr_pos} train / "
          f"{n_va_pos}+{len(val_items) - n_va_pos} val (pos+neg) views, "
          f"input {stored_w}x{stored_h} (full band {meta['band_hw'][1]}x"
          f"{meta['band_hw'][0]}, scale {meta['scale']:.0f})")

    mean_np, std_np = normalisation(train_items)
    mean = torch.tensor(mean_np, dtype=torch.float32).view(6, 1, 1)
    std = torch.tensor(std_np, dtype=torch.float32).view(6, 1, 1)
    print(f"  normalisation mean {np.round(mean_np, 3).tolist()} "
          f"std {np.round(std_np, 3).tolist()}")

    torch.manual_seed(args.seed)
    strides = (learned.STRIDES if args.strides is None
               else tuple(int(v) for v in str(args.strides).split(",")))
    if len(strides) != 4:
        sys.exit("--strides needs four comma-separated ints")
    model = learned.BallHeatNet(strides=strides).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    print(f"  model params {n_params / 1e3:.1f}k  device {device}")

    rng = np.random.default_rng(args.seed)
    n = len(train_items)
    for epoch in range(1, args.epochs + 1):
        model.train()
        order = rng.permutation(n)
        losses = []
        t0 = time.perf_counter()
        for start in range(0, n, args.batch):
            idx = order[start:start + args.batch]
            chunk = [train_items[i] for i in idx]
            xb = torch.stack([to_input(it[0], it[1], mean, std) for it in chunk])
            xb = xb.to(device)
            heat = model(xb)
            out_h, out_w = heat.shape[-2:]
            target = torch.zeros(heat.shape, dtype=torch.float32, device=device)
            valid = torch.tensor([it[4] for it in chunk], dtype=torch.bool,
                                 device=device)
            if bool(valid.any()):
                xy = torch.tensor(
                    [label_to_input(it[2], it[3], scale)
                     for it in chunk if it[4]],
                    dtype=torch.float32, device=device)
                target[valid] = learned.heatmap_target_ds(
                    out_h, out_w, in_hw, xy, sigma=args.sigma, device=device)
            loss = learned.heatmap_loss(heat, target)
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(float(loss.detach()))
        val = (evaluate(model, val_items, mean, std, in_hw, scale, args.batch)
               if val_items else {"px_mean": float("nan"), "px_median": float("nan"),
                                  "conf": float("nan"), "neg_conf": float("nan")})
        print(f"  epoch {epoch:3d}  loss {np.mean(losses):.4f}  "
              f"val err {val['px_mean']:6.2f} px (median {val['px_median']:5.2f})  "
              f"val conf {val['conf']:.3f}  neg conf {val['neg_conf']:.3f}  "
              f"sigma {val['sigma_px']:.2f} px  "
              f"({time.perf_counter() - t0:.1f}s)")

    # per-frame inference cost of the component actually used per camera frame
    model.eval()
    sample = torch.stack([to_input(train_items[0][0], train_items[0][1],
                                   mean, std)]).to(device)
    with torch.no_grad():
        for _ in range(3):
            model(sample)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(20):
            model(sample)
        if device.type == "cuda":
            torch.cuda.synchronize()
        ms = 1000.0 * (time.perf_counter() - t0) / 20.0
    print(f"  {device.type} inference {ms:.2f} ms/frame ({stored_w}x{stored_h})")

    cm = meta["camera"]
    ck_meta = {
        "in_hw": [in_hw[0], in_hw[1]],
        "scale": int(meta["scale"]),
        "band_hw": list(meta["band_hw"]),
        "channels": [16, 32, 64, 64],
        "strides": [int(v) for v in strides],
        "input_mode": learned.INPUT_MODE,
        "in_ch": learned.INPUT_CHANNELS,
        "mean": [float(v) for v in mean_np],
        "std": [float(v) for v in std_np],
        "conf_thresh": float(args.conf_thresh),
        "camera": cm,
        "val_px": val["px_mean"],
        "val_px_median": val["px_median"],
        "sigma_px": float(max(val["sigma_px"], 0.7)),
        "val_conf": val["conf"],
        "val_neg_conf": val["neg_conf"],
        "epochs": int(args.epochs),
        "train_samples": len(train_items),
        "val_samples": len(val_items),
    }
    out = Path(args.out) if args.out is not None else data / "detector.pt"
    state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": state, "meta": ck_meta}, out)
    print(f"  wrote {out}")


if __name__ == "__main__":
    main()
