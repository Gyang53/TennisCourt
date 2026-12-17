"""Detection front-end: a stereo pair on the base -> 3D ball track -> controller.

Two parallel-axis HL8046 modules 0.6 m apart (base x = +-0.30 m), 2592x1944,
57.1 deg vertical FOV (documented D85/H72/V57.1), 10 deg up pitch.  The ball is
found by a colour threshold in each view (the sim's ball is the only yellow
object), the blob centroid is refined with the intensity-weighted first moment,
and the two rays give a metric 3D point -- monocular range from the ball's
apparent radius is unusable (measured +20..60 % error, 2-4 px blobs at 10-25 m),
the 0.6 m baseline is what makes the depth observable
(d = f * B / disparity).

``BallTracker`` is a constant-velocity Kalman filter with the known gravity as a
control input.  The drag is left to the process noise: over the 0.3-0.5 s
smoothing window it is small, and the long-range prediction is done by
``online_teacher.predict_targets`` (the teacher's fitted drag model) from the
filtered position/velocity.

Ball pixel size (6.7 cm) at full 2592x1944 / ~1786 px focal: ~6.0 px @20 m,
12 @10 m, 24 @5 m.  Depth resolution (1 px centroid noise) is
d^2 / (f * B): 0.37 m @20 m, 0.093 @10 m, 0.023 @5 m.
"""

from __future__ import annotations

import math
import os
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
for _p in (REPO, REPO / "eval", REPO / "va_sim"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import goals as gs  # noqa: E402

# HL8046 PD camera module (drawing HL8046 PD A0, 2026-10-30, page 1):
#   OG05B20 1/2.53", 2592x1944, EFL 3.9 mm, F/2.8, FOV D85/H72/V57.1,
#   TV distortion <0.5%, fixed focus 1.5 m (DOF 0.68 m..INF).
# The simulator uses an ideal distortion-free pinhole; pixel pitch is not in
# the PDF (~2.18 um derived from EFL/FOV/array) and intrinsics are taken from
# the vertical FOV.  Two identical modules are mounted at +-BASE_LATERAL.
W, H = 2592, 1944
FOVY = 57.1
FOVX = 72.0
FOVD = 85.0
EFL_MM = 3.9
FNO = 2.8
F_PX = H / (2.0 * math.tan(math.radians(FOVY) / 2.0))  # ~1786 px
CX, CY = W / 2.0, H / 2.0
# Ball band [row0, row1) at full 2592x1944: teacher rollouts put ball rows at
# 360..1474 under the 10 deg mount pitch; keep margins outside both ends.
CROP = (300, 1650)
BASE_LATERAL = 0.30                   # camera x offset in the base frame
BASELINE = 2.0 * BASE_LATERAL
CAM_PITCH = math.radians(10.0)
CAM_XY = (-0.28, 0.75)                # base (y, z): front edge, above the lip
X_CAM = np.array([-1.0, 0.0, 0.0])
Y_CAM = np.array([0.0, math.sin(CAM_PITCH), math.cos(CAM_PITCH)])
Z_CAM = np.cross(X_CAM, Y_CAM)
R_BC = np.stack([X_CAM, Y_CAM, Z_CAM], axis=1)

BALL_R = 0.0335
SIGMA_PX = 0.7                        # centroid noise [px], intensity weighted


# ------------------------------------------------------------------ detector
def hue_sat(frame: np.ndarray):
    """Hue [deg], saturation and max channel of a ``(..., 3)`` uint8 image."""
    x = frame.astype(np.float32) / 255.0
    r, g, b = x[..., 0], x[..., 1], x[..., 2]
    mx = np.max(x, axis=-1)
    mn = np.min(x, axis=-1)
    c = mx - mn
    hue = np.zeros_like(mx)
    m = c > 1e-6
    rm = m & (mx == r)
    gm = m & (mx == g) & ~rm
    hue[rm] = (60.0 * ((g - b)[rm] / c[rm])) % 360.0
    hue[gm] = 60.0 * ((b - r)[gm] / c[gm]) + 120.0
    bm = m & (mx == b) & ~rm & ~gm
    hue[bm] = 60.0 * ((r - g)[bm] / c[bm]) + 240.0
    sat = np.where(mx > 1e-6, c / np.maximum(mx, 1e-6), 0.0)
    return hue, sat, mx


def threshold_hsv(frame: np.ndarray) -> np.ndarray:
    """Hue/saturation gate: invariant to the brightness/contrast/gamma shifts
    that break the RGB threshold (the yellow hue barely moves)."""
    hue, sat, mx = hue_sat(frame)
    return (hue >= 35.0) & (hue <= 75.0) & (sat >= 0.45) & (mx >= 0.30)


def threshold(frame: np.ndarray) -> np.ndarray:
    """Yellow-ball mask (the court is green/blue, the robot dark)."""
    rgb = frame.astype(np.int16)
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    return (r > 140) & (g > 120) & (b < 110) & (r - b > 60)


def blob(frame: np.ndarray, mode: str = "rgb"):
    """Sub-pixel ball centroid + pixel area, in full-frame coordinates.

    The sim's ball is the only yellow object in view, so the mask's global
    centroid is the ball; the threshold's edge bias is removed by the
    intensity-weighted moment (R+G-2B) taken in a 19x19 window around it.
    """
    mask = threshold_hsv(frame) if mode == "hsv" else threshold(frame)
    n = int(mask.sum())
    if n < 3:
        return None
    vv, uu = np.nonzero(mask)
    # split the mask into blobs with a cheap label-free trick: a 3x3 dilation-free
    # grid clustering is overkill here, the ball is the only yellow object
    u0, v0 = float(uu.mean()), float(vv.mean())
    if n > 4:
        # refine with the intensity-weighted first moment in a 9 px window
        y0, y1 = max(0, int(v0) - 9), min(frame.shape[0], int(v0) + 10)
        x0, x1 = max(0, int(u0) - 9), min(frame.shape[1], int(u0) + 10)
        win = frame[y0:y1, x0:x1].astype(np.float32)
        w = np.clip(win[..., 0] + win[..., 1] - 2.0 * win[..., 2], 0.0, None)
        s = float(w.sum())
        if s > 0:
            yy, xx = np.mgrid[y0:y1, x0:x1]
            u0 = float((w * xx).sum() / s)
            v0 = float((w * yy).sum() / s)
    u = u0
    v = v0 + CROP[0]
    if not (CROP[0] <= v < CROP[1]):
        return None
    return u, v, n


def yellow_weight(rgb: np.ndarray) -> np.ndarray:
    """Soft [0, 1] hue proximity to the ball's yellow (cosine bump over
    30..80 deg), faded by the chroma so near-grey hues carry no weight.  The
    fade kicks in below chroma 0.35: the ball is a saturated yellow (chroma
    ~0.64), while the grey/olive walls this pair sees are near-neutral."""
    hue, sat, mx = hue_sat(rgb)
    x = np.clip((hue - 30.0) / 50.0, 0.0, 1.0)
    return (np.sin(np.pi * x) ** 2
            * np.clip((mx * sat) / 0.35, 0.0, 1.0)).astype(np.float32)


def _flood_component(mask: np.ndarray, v0: int, u0: int, pad: int = 96):
    """4-connected component of ``mask`` holding ``(v0, u0)``, grown by shifted
    ORs inside a local window (no scipy; the ball fits easily in ``pad``)."""
    h, w = mask.shape
    y0, y1 = max(0, v0 - pad), min(h, v0 + pad + 1)
    x0, x1 = max(0, u0 - pad), min(w, u0 + pad + 1)
    sub = mask[y0:y1, x0:x1]
    comp = np.zeros_like(sub)
    comp[v0 - y0, u0 - x0] = True
    while True:                       # monotone, bounded by the component size
        grow = comp.copy()
        grow[1:] |= comp[:-1]
        grow[:-1] |= comp[1:]
        grow[:, 1:] |= comp[:, :-1]
        grow[:, :-1] |= comp[:, 1:]
        grow &= sub
        if np.array_equal(grow, comp):
            break
        comp = grow
    return comp, y0, x0


def motion_blob(prev: np.ndarray, cur: np.ndarray, tau: float = 15.0,
                gate: str = "yellow"):
    """Moving-ball centroid + pixel area from the frame difference, full-frame.

    ``prev``/``cur`` are two consecutive ``(H, W, 3)`` uint8 bands from the same
    view.  The static background cancels in ``|cur - prev|`` only for a rigid
    camera: on the robot-mounted pair the ground texture near the bottom of the
    band shifts with every base motion, so the change mask must be gated by the
    hue-proximity weight of the *current* frame (soft yellow bump, ``w > 0.1``)
    to keep the ball and drop the shifted background.  The ball's motion lobe is
    then the connected component with the highest summed score -- the weight
    times the motion strength, which puts it at the ball's new position, not the
    lobe it just left.  ``gate="none"`` skips the colour (pure motion) and
    ranks by area instead.  A candidate whose score average drops below
    ``SCORE_MIN`` per pixel (a diffuse noise cluster) is rejected and the call
    returns ``None``.  The centroid is the motion-weighted first moment in
    a 9x9 window around the component, as in ``blob``.
    """
    if gate not in ("yellow", "none"):
        raise ValueError(f"motion_blob: gate must be 'yellow' or 'none', got {gate!r}")
    d = np.abs(cur.astype(np.int16) - prev.astype(np.int16)).mean(-1)
    d = d.astype(np.float32)
    h, w = d.shape
    mask = d > float(tau)
    if int(mask.sum()) < 3:
        return None
    vv, uu = np.nonzero(mask)
    dsel = d[vv, uu]
    if gate == "yellow":
        wsel = yellow_weight(cur[vv, uu])     # weights only for the changed pixels
        keep = wsel > 0.1                     # the soft colour gate
        if int(keep.sum()) < 3:
            return None
        vv, uu, dsel = vv[keep], uu[keep], dsel[keep]
        rank = wsel[keep] * dsel
        mask = np.zeros((h, w), dtype=bool)
        mask[vv, uu] = True
    else:
        rank = np.ones_like(dsel)
    # coarse 4x4 block scores seed candidates; then each seed's component is
    # flood-filled and the highest-summed component wins.  A candidate must also
    # look like a ball, not a smear: its score has to average >= SCORE_MIN per
    # pixel (real ball pixels are strongly yellow and strongly moving) and stay
    # compact around its own centroid -- a shifted wall edge or a noise cloud
    # can out-sum a small distant ball, but it never concentrates.  If nothing
    # passes, the call returns None and the caller falls back to the colour blob.
    SCORE_MIN = 40.0
    COMPACTION_MIN = 0.40
    nbx = (w + 3) // 4
    bid = (vv // 4) * nbx + (uu // 4)
    blocks = np.bincount(bid, weights=rank,
                         minlength=(((h + 3) // 4) * nbx))
    score_px = np.zeros((h, w), dtype=np.float32)
    score_px[vv, uu] = rank
    best = None
    best_sum = 0.0
    for bi in np.argsort(blocks)[::-1][:4]:
        if blocks[bi] <= 0.0:
            break
        inside = bid == bi
        k = int(np.argmax(rank[inside]))
        comp, y0, x0 = _flood_component(mask, int(vv[inside][k]),
                                        int(uu[inside][k]))
        n = int(comp.sum())
        if n < 8:                     # smaller than any ball in the band
            continue
        s = float(score_px[y0:y0 + comp.shape[0],
                           x0:x0 + comp.shape[1]][comp].sum())
        if gate == "yellow":
            if s < SCORE_MIN * n:
                continue
            cv, cu = np.nonzero(comp)
            cy, cx = int(cv.mean()) + y0, int(cu.mean()) + x0
            # the ball is a disk: a shifted wall edge or noise cloud spreads its
            # score over a loose bounding box, a ball fills its own
            vh = int(cv.max()) - int(cv.min()) + 1
            uw = int(cu.max()) - int(cu.min()) + 1
            if n < 0.45 * vh * uw or max(vh, uw) > 3.0 * min(vh, uw):
                continue
            rad = max(4, int(math.sqrt(n / math.pi)))
            ya, yb = max(0, cy - rad), min(h, cy + rad + 1)
            xa, xb = max(0, cx - rad), min(w, cx + rad + 1)
            # clip to the component's own window so the slices stay aligned
            ya, yb = max(ya, y0), min(yb, y0 + comp.shape[0])
            xa, xb = max(xa, x0), min(xb, x0 + comp.shape[1])
            if float(score_px[ya:yb, xa:xb][comp[ya - y0:yb - y0,
                                                 xa - x0:xb - x0]].sum()) \
                    < COMPACTION_MIN * s:
                continue
        if s > best_sum:
            best, best_sum = (comp, y0, x0), s
    if best is None:
        return None
    comp, y0, x0 = best
    n = int(comp.sum())
    cv, cu = np.nonzero(comp)
    vc, uc = float(cv.mean()) + y0, float(cu.mean()) + x0
    # sub-pixel refinement: motion-weighted moment in a 9x9 window
    yc, xc = int(vc), int(uc)
    ya, yb = max(0, yc - 4), min(h, yc + 5)
    xa, xb = max(0, xc - 4), min(w, xc + 5)
    win = d[ya:yb, xa:xb]
    sw = float(win.sum())
    if sw > 0:
        yy, xx = np.mgrid[ya:yb, xa:xb]
        uc = float((win * xx).sum() / sw)
        vc = float((win * yy).sum() / sw)
    v = vc + CROP[0]
    if not (CROP[0] <= v < CROP[1]):
        return None
    return uc, v, n


def ray(u: float, v: float) -> np.ndarray:
    """Unit ray in the camera frame for a full-frame pixel."""
    return np.array([(u - CX) / F_PX, -(v - CY) / F_PX, -1.0])


def camera_pose(robot_xy, yaw: float, lateral: float):
    """World position of a camera at base ``(lateral, *CAM_XY)``."""
    base = np.array([robot_xy[0], robot_xy[1], gs.BASE_Z])
    c, s = math.cos(yaw), math.sin(yaw)
    R = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    offset = np.array([lateral, CAM_XY[0], CAM_XY[1]])
    return base + R @ offset, R @ R_BC


def triangulate(det_l, robot_xy, yaw: float):
    """Two band detections -> world point + depth, or ``None``."""
    if det_l is None:
        return None
    (u_l, v_l, _), (u_r, v_r, _) = det_l
    o_l, R_wc = camera_pose(robot_xy, yaw, +BASE_LATERAL)
    o_r, _ = camera_pose(robot_xy, yaw, -BASE_LATERAL)
    d_l = R_wc @ ray(u_l, v_l)
    d_r = R_wc @ ray(u_r, v_r)
    # closest points of two rays
    w0 = o_l - o_r
    a = float(d_l @ d_l)
    b = float(d_l @ d_r)
    c = float(d_r @ d_r)
    d = float(d_l @ w0)
    e = float(d_r @ w0)
    den = a * c - b * b
    if abs(den) < 1e-9:
        return None
    s = (b * e - c * d) / den
    t = (a * e - b * d) / den
    p_l = o_l + s * d_l
    p_r = o_r + t * d_r
    gap = float(np.linalg.norm(p_l - p_r))
    if gap > 1.0 or s <= 0.0 or t <= 0.0:
        return None
    return 0.5 * (p_l + p_r), 0.5 * (s + t), R_wc


# ------------------------------------------------------------------- tracker
class BallTracker:
    """Extended Kalman filter on the ball's quadratic-drag flight model.

    Predict: the repo's fitted drag model (``online_teacher.advance``) over the
    frame interval, with a numerically linearized state transition -- a
    constant-velocity filter biases the velocity by the drag (measured: 5-20 cm
    lateral miss at the crossing).  Update: the stereo position with the
    geometry-derived covariance.  A large innovation is either the table bounce
    or a mismatched blob: the filter re-seeds position and velocity there.
    """

    def __init__(self, flight=None, process_accel: float = 1.0):
        self.x = None                  # (6,): p, v
        self.P = None
        self.q = float(process_accel) ** 2
        self.flight = flight
        self.last_t = None
        self.prev_p = None
        self.prev_t = None
        self.last_d2 = float("nan")    # last innovation distance (diag only)

    def reset(self, p, v, t: float, pos_var=0.05, vel_var=1.0):
        self.x = np.concatenate([np.asarray(p, float), np.asarray(v, float)])
        self.P = np.diag([pos_var] * 3 + [vel_var] * 3)
        self.last_t = float(t)

    def _advance(self, p, v, dt: float):
        """Integrate one interval with the fitted flight model (or free fall)."""
        if self.flight is None:
            return p + v * dt, v + np.array([0.0, 0.0, -9.81]) * dt
        import online_teacher as ot

        nsub = max(1, int(round(dt / self.flight.dt)))
        h = dt / nsub
        p = np.asarray(p, dtype=np.float64).reshape(1, 3).copy()
        v = np.asarray(v, dtype=np.float64).reshape(1, 3).copy()
        for _ in range(nsub):
            p, v = ot.advance(p, v, self.flight, h)
        return p[0], v[0]

    def predict(self, t: float):
        if self.x is None:
            return
        dt = max(0.0, float(t) - self.last_t)
        if dt <= 0.0:
            return
        x0 = self.x.copy()
        f0 = np.concatenate(self._advance(x0[:3], x0[3:], dt))
        F = np.eye(6)
        eps = 1e-5
        for i in range(6):
            dx = np.zeros(6)
            dx[i] = eps
            fi = np.concatenate(self._advance(x0[:3] + dx[:3], x0[3:] + dx[3:], dt))
            F[:, i] = (fi - f0) / eps
        self.x = f0
        Q = np.zeros((6, 6))
        qa = self.q * dt * dt
        Q[:3, :3] = np.eye(3) * (0.25 * qa * dt * dt)
        Q[:3, 3:] = np.eye(3) * (0.5 * qa * dt)
        Q[3:, :3] = Q[:3, 3:]
        Q[3:, 3:] = np.eye(3) * qa
        self.P = F @ self.P @ F.T + Q
        self.last_t = float(t)

    def update(self, p, R, gate: float = 9.0) -> bool:
        if self.x is None:
            return False
        y = np.asarray(p, float) - self.x[:3]
        S = self.P[:3, :3] + R
        try:
            Sinv = np.linalg.inv(S)
        except np.linalg.LinAlgError:
            return False
        self.last_d2 = float(y @ Sinv @ y)
        if self.last_d2 > gate:
            # the table bounce (velocity jump) or a mismatched blob: re-seed the
            # position and let the velocity re-converge from the next frames
            v = self.x[3:]
            if self.prev_p is not None and self.last_t is not None and self.prev_t is not None:
                d = self.last_t - self.prev_t
                if d > 1e-3:
                    v = 0.5 * (v + (np.asarray(p) - self.prev_p) / d)
            self.reset(p, v, self.last_t, pos_var=float(np.trace(R)) / 3.0,
                       vel_var=25.0)
            return False
        K = self.P[:, :3] @ Sinv
        self.x = self.x + K @ y
        self.P = (np.eye(6) - K @ np.eye(6)[:3]) @ self.P
        self.prev_p = np.asarray(p, dtype=np.float64).copy()
        self.prev_t = self.last_t
        return True

    @property
    def pos(self):
        return None if self.x is None else self.x[:3]

    @property
    def vel(self):
        return None if self.x is None else self.x[3:]


def measurement_cov(depth: float, R_wc: np.ndarray,
                    sigma_px: float = SIGMA_PX) -> np.ndarray:
    """Stereo position covariance in the world frame (depth vs lateral)."""
    lat = max(depth, 0.3) * sigma_px / F_PX
    dep = max(depth, 0.3) ** 2 * sigma_px / (F_PX * BASELINE)
    D = np.diag([lat * lat, lat * lat, dep * dep])
    return R_wc @ D @ R_wc.T
