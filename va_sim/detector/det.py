"""Learned ball detector on the stereo band (replaces the colour threshold).

The deployment front-end in ``va_sim/detect.py`` finds the ball with a yellow
threshold.  This module trains a tiny heatmap CNN on the same band: it learns
the ball *appearance* (lighting, court/ball colour shifts) instead of a fixed
RGB rule, then reports a sub-pixel centroid + confidence.  Geometry
(``detect.camera_pose``/``ray``/``triangulate``), the EKF (``BallTracker``) and
the teacher PD are untouched -- only the per-view blob is swapped.

Coordinate conventions
----------------------
* ``detect.blob`` returns *(u, v, n)* with ``v`` in **full-frame** pixels.
* A stereo band is rows ``detect.CROP`` of that frame, so band row
  ``v_band = v - CROP[0]`` (columns unchanged).
* :func:`blob_learned` works in **band** pixels on the full-resolution band
  and returns ``(u, v_band, conf)``; the caller adds ``CROP[0]`` before
  triangulating (``eval_va.StereoSource`` does).

Projection of a world point into a band uses the same pinhole/skew model as
``detect.ray``: the camera-frame ray ``d = R_wc.T @ (p - o)``, ``s = -d[2]``,
``u = CX + f*d[0]/s``, ``v = CY - f*d[1]/s``.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[2]
if str(REPO / "va_sim") not in sys.path:
    sys.path.insert(0, str(REPO / "va_sim"))

import detect as geom  # noqa: E402

#: conv strides of the four blocks.  A 1/8 heatmap (20x60 cells) is one cell
#: per 32 full-band pixels -- coarser than the ball itself, and measured val
#: error stalls around 14 px even for a perfect colour score.  Avoiding the
#: early downsampling (only the last block strides by 2) gives a 80x240
#: heatmap whose windowed soft-argmax reaches ~2.4 px, at ~60k params.
STRIDES = (1, 1, 1, 2)
SIGMA_CELLS = 1.5          # Gaussian target sigma [heatmap cells]
CONF_THRESH = 0.25         # default confidence gate (overridable in the ckpt)
#: temporal input: current RGB + signed difference to the previous sampled
#: frame (6 channels).  Static background cancels, the ball does not, which is
#: what carries the detector across scene/appearance changes.
INPUT_MODE = "curdiff"
INPUT_CHANNELS = 6
#: inference device chosen by ``load``: CUDA when present (measured 21.6 ms vs
#: 102 ms per 960x320 6-channel frame through ``blob_learned`` on the RTX 5060).
INFER_DEVICE = None


def default_infer_device() -> torch.device:
    """Single-frame inference device (CUDA if available, else CPU)."""
    global INFER_DEVICE
    if INFER_DEVICE is None:
        INFER_DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return INFER_DEVICE


# ------------------------------------------------------------------ geometry
def project_band(p, robot_xy, yaw: float, lateral: float):
    """World point ``p`` -> ``(u, v_band, depth)`` on one camera, or ``None``."""
    o, R_wc = geom.camera_pose(robot_xy, yaw, lateral)
    d = R_wc.T @ (np.asarray(p, dtype=np.float64) - o)
    s = float(-d[2])
    if s <= 0.0:
        return None
    u = float(geom.CX + geom.F_PX * d[0] / s)
    v = float(geom.CY - geom.F_PX * d[1] / s)
    return u, v - geom.CROP[0], s


def frame_diff(cur: np.ndarray, prev: np.ndarray) -> np.ndarray:
    """Signed ``cur - prev`` of two ``(H, W, 3)`` uint8 bands, scaled to [-1, 1].

    Signed rather than absolute: the leading/trailing edges of a moving ball
    get opposite signs, which also encodes the direction of travel.
    """
    d = cur.astype(np.int16) - prev.astype(np.int16)
    return d.astype(np.float32) / 255.0


def downsample(band: np.ndarray, scale: int) -> np.ndarray:
    """Block-mean ``(H, W, 3)`` uint8 -> ``(H/s, W/s, 3)`` uint8 (scale divides).

    PIL's ``BOX`` filter is the same box average and ~8x faster on the 1920x640
    band (3.8 ms vs 29 ms), which matters in the 50 Hz stereo loop; the numpy
    fallback keeps the module usable without PIL.
    """
    scale = int(scale)
    if scale <= 1:
        return band
    h, w = band.shape[:2]
    if h % scale or w % scale:
        raise ValueError(f"band {h}x{w} is not divisible by scale {scale}")
    try:
        from PIL import Image

        img = Image.fromarray(np.ascontiguousarray(band))
        return np.asarray(img.resize((w // scale, h // scale), Image.BOX))
    except ImportError:
        x = band.reshape(h // scale, scale, w // scale, scale, 3).mean(axis=(1, 3))
        return np.rint(x).astype(np.uint8)


# --------------------------------------------------------------------- model
class BallHeatNet(nn.Module):
    """Small heatmap CNN: band (RGB, or RGB+frame-diff) -> one logit map."""

    def __init__(self, channels=(16, 32, 64, 64), strides=STRIDES,
                 in_ch: int = INPUT_CHANNELS):
        super().__init__()
        blocks = []
        cin = int(in_ch)
        for cout, stride in zip(channels, strides):
            blocks.append(nn.Conv2d(cin, cout, 3, stride=stride, padding=1))
            blocks.append(nn.ReLU(inplace=True))
            cin = cout
        self.body = nn.Sequential(*blocks)
        self.head = nn.Conv2d(cin, 1, 1)
        self.meta: dict = {}

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.body(x))


def soft_argmax(heat: torch.Tensor, radius: int = 4):
    """``(B, 1, Gh, Gw)`` logits -> cell-index ``(x, y)`` + peak probability.

    The centroid is taken in a ``(2*radius+1)^2`` window around the argmax
    cell, not over the whole map: the background (court, sky) carries a tail of
    small probabilities that biases a global centroid by several cells on this
    highly unbalanced target.  The windowed first moment is the sub-pixel
    refinement of the peak and is stable for the mid/far ball.

    Radius 4 (9x9 cells) measured best on the v2 stereo-band val split in a
    controlled comparison: robust sigma 1.65 px / median 2.08 px vs 1.82 / 2.21
    at radius 3.  It is still local (24x24 input px at ``--scale 2``), so the
    background tail stays out.
    """
    b, _, gh, gw = heat.shape
    p = torch.sigmoid(heat)
    flat = p.reshape(b, -1)
    idx = flat.argmax(1)
    ay = idx // gw
    ax = idx % gw
    xs, ys = [], []
    for row in range(b):
        y0, y1 = max(0, int(ay[row]) - radius), min(gh, int(ay[row]) + radius + 1)
        x0, x1 = max(0, int(ax[row]) - radius), min(gw, int(ax[row]) + radius + 1)
        win = p[row, 0, y0:y1, x0:x1]
        yy = torch.arange(y0, y1, dtype=p.dtype, device=p.device).view(-1, 1)
        xx = torch.arange(x0, x1, dtype=p.dtype, device=p.device).view(1, -1)
        s = win.sum().clamp_min(1e-9)
        ys.append((win * yy).sum() / s)
        xs.append((win * xx).sum() / s)
    return (torch.stack(xs), torch.stack(ys),
            flat.max(1).values)


def blob_learned(model: BallHeatNet, band_uint8: np.ndarray, scale: int,
                 prev_band: np.ndarray | None = None,
                 conf_thresh: float | None = None,
                 device: torch.device | str | None = None):
    """Run the detector on a full-resolution ``(H, W, 3)`` band.

    ``prev_band`` is the same view's previous *sampled* frame (``None`` on the
    first frame of an episode, which builds a zero difference).  Checkpoints
    with ``meta["input_mode"] == "curdiff"`` consume RGB + signed diff.
    ``device`` defaults to the model's own device (``load`` places it on GPU
    when available).  Returns ``(u, v_band, conf)`` in full-band pixel
    coordinates, or ``None`` when the peak confidence is below the gate.
    """
    meta = model.meta
    dev = torch.device(device) if device is not None else next(model.parameters()).device
    in_ch = int(meta.get("in_ch", 3))
    x = downsample(band_uint8, scale) if int(scale) > 1 else band_uint8
    in_h, in_w = meta["in_hw"]
    if x.shape[0] != in_h or x.shape[1] != in_w:
        raise ValueError(f"band downsampled to {x.shape[1]}x{x.shape[0]}, "
                         f"checkpoint expects {in_w}x{in_h}")
    mean = torch.as_tensor(meta["mean"], dtype=torch.float32).view(1, -1, 1, 1)
    std = torch.as_tensor(meta["std"], dtype=torch.float32).view(1, -1, 1, 1)
    cur = torch.from_numpy(np.ascontiguousarray(x).copy()).permute(2, 0, 1)
    cur = cur.to(torch.float32).div_(255.0)
    if in_ch == 3:
        t = ((cur.unsqueeze(0) - mean) / std)
    else:
        if in_ch != 6:
            raise ValueError(f"checkpoint in_ch={in_ch} is not 3 or 6")
        if prev_band is None:
            diff = torch.zeros_like(cur)
        else:
            p = downsample(prev_band, scale) if int(scale) > 1 else prev_band
            if p.shape != x.shape:
                raise ValueError(f"previous band {p.shape} != current {x.shape}")
            diff = torch.from_numpy(frame_diff(x, p)).permute(2, 0, 1)
        t = torch.cat([cur, diff], dim=0).unsqueeze(0)
        t = (t - mean) / std
    t = t.to(dev)
    was_training = model.training
    model.eval()
    with torch.no_grad():
        heat = model(t)
    if was_training:
        model.train()
    xh, yh, conf = soft_argmax(heat)
    conf = float(conf[0])
    gate = float(meta.get("conf_thresh", CONF_THRESH)) if conf_thresh is None else conf_thresh
    if conf < gate:
        return None
    _, _, gh, gw = heat.shape
    stride_x = in_w / float(gw)
    stride_y = in_h / float(gh)
    # cell index -> downsampled pixel -> full-band pixel (pixel-centre mapping)
    x_in = (float(xh[0]) + 0.5) * stride_x - 0.5
    y_in = (float(yh[0]) + 0.5) * stride_y - 0.5
    u = (x_in + 0.5) * float(scale) - 0.5
    v = (y_in + 0.5) * float(scale) - 0.5
    return u, v, conf


# ------------------------------------------------------------------ training
def heatmap_target_ds(out_h: int, out_w: int, in_hw, xy_in,
                      sigma: float = SIGMA_CELLS, device=None) -> torch.Tensor:
    """Gaussian target from *input-pixel* coordinates ``xy_in`` (B, 2).

    ``in_hw`` is ``(height, width)`` of the network input.
    """
    in_h, in_w = in_hw
    stride_x = in_w / float(out_w)
    stride_y = in_h / float(out_h)
    cx = (xy_in[:, 0] + 0.5) / stride_x - 0.5
    cy = (xy_in[:, 1] + 0.5) / stride_y - 0.5
    yy = torch.arange(out_h, dtype=torch.float32, device=device).view(1, out_h, 1)
    xx = torch.arange(out_w, dtype=torch.float32, device=device).view(1, 1, out_w)
    gx = (xx - cx.view(-1, 1, 1)) ** 2
    gy = (yy - cy.view(-1, 1, 1)) ** 2
    return torch.exp(-(gx + gy) / (2.0 * sigma * sigma)).unsqueeze(1)


def heatmap_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """CentreNet focal loss on the soft Gaussian target.

    The ball covers a handful of heatmap cells, so an unweighted loss collapses
    to a constant background map (measured).  The positive term is weighted
    (alpha=5) and normalised by the target mass; with the windowed soft-argmax
    this converges to a localised peak (val error falls from a position prior
    to ~1 cell in tens of epochs; alpha 5 is measurably faster here).
    """
    p = torch.sigmoid(logits).clamp(1e-4, 1.0 - 1e-4)
    pos = target
    neg = 1.0 - target
    pos_loss = -5.0 * pos * (1.0 - p) ** 2 * torch.log(p)
    neg_loss = -neg * p ** 2 * torch.log(1.0 - p)
    return (pos_loss.sum() + neg_loss.sum()) / pos.sum().clamp_min(1.0)


# --------------------------------------------------------------- checkpoint
def load(path) -> BallHeatNet:
    """Load a ``train_det`` checkpoint; returns an eval-mode model with ``meta``."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"detector checkpoint not found: {path}")
    ck = torch.load(path, map_location="cpu", weights_only=False)
    meta = ck.get("meta")
    if not isinstance(meta, dict) or "in_hw" not in meta:
        raise ValueError(f"{path}: checkpoint meta missing 'in_hw'")
    model = BallHeatNet(meta.get("channels", (16, 32, 64, 64)),
                        meta.get("strides", STRIDES),
                        in_ch=int(meta.get("in_ch", 3)))
    model.load_state_dict(ck["model"])
    model.meta = meta
    return model.eval().to(default_infer_device())
