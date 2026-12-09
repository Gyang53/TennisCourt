"""Train the learned stereo-band ball detector on a ``collect_det`` dataset.

Frames are the downsampled bands (``--scale``), labels the projected ball
centre in full-band pixels.  The model regresses a 1/8-resolution Gaussian
heatmap with a CentreNet focal loss; the pixel prediction is the soft-argmax
of the sigmoid map (sub-pixel) and the confidence is its peak probability.

    PYTHONNOUSERSITE=1 /home/yangg/data/miniforge3/envs/ms/bin/python \
      va_sim/detector/train_det.py --data /tmp/det_smoke --epochs 2

Prints the validation pixel error (full-band px) and mean confidence; saves
``{"model": state_dict, "meta": {...}}`` (normalisation, resolution, camera
constants, confidence gate).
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
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--val-frac", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--conf-thresh", type=float, default=0.25)
    ap.add_argument("--out", type=Path, default=None,
                    help="checkpoint path (default <data>/detector.pt)")
    return ap.parse_args()


def load_dataset(data: Path):
    meta = json.loads((data / "meta.json").read_text())
    episodes = []
    for path in sorted(data.glob("ep_*.npz")):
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
    """(image-array, u, v) per visible view, grouped by view axis."""
    out = []
    for e in which:
        ep = episodes[e]
        for view in (0, 1):
            key = "left" if view == 0 else "right"
            vis = ep["vis"][:, view]
            for i in np.flatnonzero(vis):
                out.append((ep[key][i], float(ep["u"][i, view]),
                            float(ep["v"][i, view])))
    return out


def normalisation(items) -> tuple[list[float], list[float]]:
    """Channel mean/std over training pixels (accumulated, no big copies)."""
    total = np.zeros(3, dtype=np.float64)
    total_sq = np.zeros(3, dtype=np.float64)
    count = 0
    for img, _u, _v in items:
        x = img.astype(np.float64) / 255.0
        total += x.sum(axis=(0, 1))
        total_sq += (x * x).sum(axis=(0, 1))
        count += x.shape[0] * x.shape[1]
    mean = total / max(count, 1)
    var = np.maximum(total_sq / max(count, 1) - mean * mean, 1e-6)
    return mean.tolist(), np.sqrt(var).tolist()


def to_input(img: np.ndarray, mean, std) -> torch.Tensor:
    t = torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1)
    t = t.to(torch.float32).div_(255.0)
    return (t - mean) / std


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


def evaluate(model, items, mean, std, in_hw, scale, batch) -> tuple[float, float]:
    model.eval()
    errs, confs = [], []
    with torch.no_grad():
        for start in range(0, len(items), batch):
            chunk = items[start:start + batch]
            xb = torch.stack([to_input(it[0], mean, std) for it in chunk])
            u, v, conf = predict(model, xb, in_hw, scale)
            pred = torch.stack([u, v], dim=1).cpu().numpy()
            lab = np.asarray([[it[1], it[2]] for it in chunk], dtype=np.float32)
            errs.append(np.linalg.norm(pred - lab, axis=1))
            confs.append(conf.cpu().numpy())
    err = np.concatenate(errs)
    return float(err.mean()), float(np.concatenate(confs).mean())


def main() -> None:
    args = parse_args()
    data = Path(args.data)
    meta, episodes = load_dataset(data)
    stored_h, stored_w = meta["stored_hw"]
    in_hw = (int(stored_h), int(stored_w))
    scale = float(meta["scale"])

    train_eps, val_eps = split_episodes(len(episodes), args.val_frac, args.seed)
    train_items = samples(episodes, train_eps)
    val_items = samples(episodes, val_eps)
    if not train_items:
        sys.exit("--data: no visible labels in the training split")
    print(f"dataset {data}: {len(episodes)} episodes, "
          f"{len(train_items)} train / {len(val_items)} val views, "
          f"input {stored_w}x{stored_h} (full band {meta['band_hw'][1]}x"
          f"{meta['band_hw'][0]}, scale {meta['scale']:.0f})")

    mean_np, std_np = normalisation(train_items)
    mean = torch.tensor(mean_np, dtype=torch.float32).view(3, 1, 1)
    std = torch.tensor(std_np, dtype=torch.float32).view(3, 1, 1)
    print(f"  normalisation mean {np.round(mean_np, 3).tolist()} "
          f"std {np.round(std_np, 3).tolist()}")

    torch.manual_seed(args.seed)
    model = learned.BallHeatNet()
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    print(f"  model params {n_params / 1e3:.1f}k")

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
            xb = torch.stack([to_input(it[0], mean, std) for it in chunk])
            heat = model(xb)
            out_h, out_w = heat.shape[-2:]
            xy = torch.tensor(
                [label_to_input(it[1], it[2], scale) for it in chunk],
                dtype=torch.float32)
            target = learned.heatmap_target_ds(out_h, out_w, in_hw, xy)
            loss = learned.heatmap_loss(heat, target)
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(float(loss.detach()))
        val_err, val_conf = evaluate(model, val_items, mean, std, in_hw, scale,
                                     args.batch) if val_items else (float("nan"),
                                                                    float("nan"))
        print(f"  epoch {epoch:3d}  loss {np.mean(losses):.4f}  "
              f"val err {val_err:6.2f} px  val conf {val_conf:.3f}  "
              f"({time.perf_counter() - t0:.1f}s)")

    # CPU inference cost of the component actually used per camera frame
    model.eval()
    sample = torch.stack([to_input(train_items[0][0], mean, std)])
    with torch.no_grad():
        for _ in range(3):
            model(sample)
        t0 = time.perf_counter()
        for _ in range(20):
            model(sample)
        ms = 1000.0 * (time.perf_counter() - t0) / 20.0
    print(f"  CPU inference {ms:.2f} ms/frame ({stored_w}x{stored_h})")

    cm = meta["camera"]
    ck_meta = {
        "in_hw": [in_hw[0], in_hw[1]],
        "scale": int(meta["scale"]),
        "band_hw": list(meta["band_hw"]),
        "channels": [16, 32, 64, 64],
        "strides": [int(v) for v in learned.STRIDES],
        "mean": [float(v) for v in mean_np],
        "std": [float(v) for v in std_np],
        "conf_thresh": float(args.conf_thresh),
        "camera": cm,
        "val_px": val_err,
        "sigma_px": float(max(val_err, 0.7)),
        "val_conf": val_conf,
        "epochs": int(args.epochs),
        "train_samples": len(train_items),
        "val_samples": len(val_items),
    }
    out = Path(args.out) if args.out is not None else data / "detector.pt"
    torch.save({"model": model.state_dict(), "meta": ck_meta}, out)
    print(f"  wrote {out}")


if __name__ == "__main__":
    main()
