"""Detection front-end: a stereo pair on the base -> 3D ball track -> controller.

Two parallel-axis cameras 0.6 m apart (base x = +-0.30 m) at 1080p, 26 deg fovy,
the same viewpoint height/pitch as ``VACam``.  The ball is found by a colour
threshold in each view (the sim's ball is the only yellow object), the blob
centroid is refined with the intensity-weighted first moment, and the two rays
give a metric 3D point -- monocular range from the ball's apparent radius is
unusable (measured +20..60 % error, 2-4 px blobs at 10-25 m), the 0.6 m baseline
is what makes the depth observable at all (d = f * B / disparity).

``BallTracker`` is a constant-velocity Kalman filter with the known gravity as a
control input.  The drag is left to the process noise: over the 0.3-0.5 s
smoothing window it is small, and the long-range prediction is done by
``online_teacher.predict_targets`` (the teacher's fitted drag model) from the
filtered position/velocity.

Measured pixel size of the ball (6.7 cm) at 1080p / 2339 px focal: 7.8 px @20 m,
15.7 @10 m, 31.3 @5 m.  Depth resolution (1 px centroid noise) is
d^2 / (f * B): 0.29 m @20 m, 0.07 @10 m, 0.018 @5 m.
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

# camera geometry (same lens as VACam/VAFarCam, mounted on the base front edge)
W, H = 1920, 1080
FOVY = 26.0
F_PX = H / (2.0 * math.tan(math.radians(FOVY) / 2.0))
CX, CY = W / 2.0, H / 2.0
CROP = (440, 1080)                    # the band that holds the ball from 25 m in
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
def threshold_hsv(frame: np.ndarray) -> np.ndarray:
    """Hue/saturation gate: invariant to the brightness/contrast/gamma shifts
    that break the RGB threshold (the yellow hue barely moves)."""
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
        if float(y @ Sinv @ y) > gate:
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
