"""Online (deployable) teacher: predict the catch window from the ball state.

``eval/teacher_baseline.py`` cheats: pass 1 records the future catch point with
the robot parked away, pass 2 replays the same serve and drives to the recorded
(x, y, t).  This script replaces the recorded future with an *online* predictor
that every control step reads the ball's world position and velocity
(``manager_terms._ball``), integrates the calibrated flight model forward, and
serves the first reachable cage-band crossing to the same P + velocity-feedback
controller.

Two physics facts are measured, not assumed:

1. The engine's drag is **per component**, not isotropic.  The MJCF sets
   ``density=0.9`` so mjwarp applies MuJoCo's inertia-box fluid model
   ``F_i = -0.5 * rho * b_j * b_k * |v_i| v_i`` in the body frame, i.e. a
   component-wise quadratic drag, whereas ``ball_physics.DRAG_K * |v| v`` is
   isotropic.  A single fitted per-component coefficient reproduces the engine
   transition exactly (one-step error < 1 mm; 1 s flight drift 5 mm).
2. The bounce is **anisotropic**: the engine's contact keeps the x (dominant
   tangential) velocity (~0.99) but loses a fixed fraction of y
   (``tangent_y = 0.86``; measured ratio 0.857 +- 0.010 over 64 first bounces).
   The normal restitution is fitted too (~0.74, nearly constant over the
   6-8 m/s impact range).  ``ball_physics``'s single ``TANGENT_LOSS`` on both
   axes is therefore replaced by separate x/y losses.

Calibration is two-stage: the drag coefficient is fit on bounce-free flight
intervals, then restitution and the two tangential losses are fit with the drag
fixed.  A joint fit lets the wrong bounce model bias the drag, which then drifts
over the whole flight.

The predictor finds the first reachable crossing of the cage band and aims at
its **middle third** (``--pred-band mid``, the default).  The engine's per-serve
restitution scatter (+-0.03) flips the literal first band sample by 1-2 control
steps; the middle keeps ~0.18 m of vertical margin and measured +2.4 points of
catch rate.  ``--pred-band full`` reproduces the literal first-entry rule.

Reported prediction errors use the **recorded** catch window as ground truth:
the same first-sample-in-the-cage-band + reachable-from-home rule the teacher
uses, evaluated on the engine trajectory.  "Before" is the analytic model
(``ball_physics.fly_step`` + ``bounce_cor`` + ``TANGENT_LOSS``), "after" is the
fitted model.

Measured (2026-12-01, fresh env per batch, pool seeds 1234-1237; GPU contact
ordering is non-deterministic, reruns vary by +-2 serves).  Two drive envelopes
are compared; the ``--controller`` preset owns the choice:

* ``legacy`` (stock envelope vmax 4.0/4.5, accel 5): mjwarp 4 x 64 **89.5%**
  (229/256, per-batch 59/58/52/60; the shipped run measured 89.8%) and mujoco
  2 x 64 **92.2%** (118/128, per-batch 59/59).  Lateral extremes (|y| >= 3 m)
  are the gap: 76%/84% online vs 99%/97% oracle.
* ``new`` (default; lateral-only envelope vmax 4.0/5.5, accel 5/8): mujoco
  4 x 64 **96.5%** (247/256) with |y| < 1.5 m **100%** (28/28), 1.5-3 m
  **98.0%** (145/148), |y| >= 3 m **96.1%** (73/76); mjwarp 2 x 64 **96.1%**
  (123/128) with |y| >= 3 m **100%** (32/32).  The fitted constants are the
  same physics in both backends: drag 0.02123 1/m (0.953 x DRAG_K,
  component-wise), cor 0.744, tangent x/y 1.000/0.859.

Why the lateral axis is the binding limit: the deployed mid-band target lies
~0.5 m beyond the recorded first-entry point (later along the descent), so at
|y| >= 3 m it sits at the edge of the stock lateral reach.  The robot arrived
0.18-0.2 m short/off laterally, and the ball then clipped the cage side wall
(inner face 0.184 m - 0.0335 m ball radius, i.e. an effective lateral tolerance
of ~0.15 m) instead of entering the mouth.  Raising only the lateral axis makes
the point reachable and cuts the body-frame lateral error at the catch time
(|rel_x| at |y| >= 3 m) from 0.125 m to 0.03 m; the oracle gains too
(76/76 at |y| >= 3 m), so it is a drive-capability gain, not a controller trick.

Hypotheses measured one at a time (mujoco 2 x 64, same pools) and not adopted:
the full-band first-entry target (16/32 at |y| >= 3 m: the top-edge target is
restitution-scatter sensitive), ``--pred-select maxmargin`` (26/32: the later
window is farther and still unreachable), a 0.6 s post-bounce target latch
(neutral: 27/32 with the stock envelope, +1 serve with the lateral one; kept as
an opt-in ``--latch-time`` knob), and the full raised envelope vmax 5.0/5.5,
accel 8 (112/128 total: the raised forward axis over-travels and loses both
precision and the small-|y| catches).

The fitted predictor's catch point lies on the recorded trajectory within
1.4 cm perpendicular / 0.9 cm along-track; the isotropic fit leaves 14 cm
perpendicular (lateral drag error) and the analytic model 14 cm.

Cold protocol (identical to ``teacher_baseline``): fresh env per batch, exactly
one scored episode per row (``count == envs``), fixed ``cfg.seed``, episode
counters zeroed after ``init_state``, serve-pool seeds varied per batch.  Each
batch records the pool (robot parked), then scores an online-prediction replay
and an oracle (recorded-target) replay against the same serves, in fresh envs.
The calibration fits batch 0's recorded trajectories and is used unchanged for
all four batches.

    PYTHONNOUSERSITE=1 /home/yangg/data/miniforge3/envs/ms/bin/python eval/online_teacher.py
    PYTHONNOUSERSITE=1 /home/yangg/data/miniforge3/envs/ms/bin/python eval/online_teacher.py \
        --backend mujoco --cold-batches 4          # new default, lateral-only drive
    PYTHONNOUSERSITE=1 /home/yangg/data/miniforge3/envs/ms/bin/python eval/online_teacher.py \
        --backend mujoco --cold-batches 2 --controller legacy   # shipped numbers
    PYTHONNOUSERSITE=1 /home/yangg/data/miniforge3/envs/ms/bin/python eval/online_teacher.py \
        --backend mujoco --cold-batches 2 --controller new --pred-band full \
        --latch-time 0.6 --pred-select maxmargin --envelope raised  # experiment knobs
    PYTHONNOUSERSITE=1 /home/yangg/data/miniforge3/envs/ms/bin/python eval/online_teacher.py \
        --view            # one mujoco env, live mujoco.viewer at 50 Hz, fitted predictor
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "eval"))

import ball_physics as bp
import teacher_baseline as tb

# teacher_baseline constants (same task geometry / reach envelope / protocol)
HOME = np.array(tb.HOME, dtype=np.float64)
BASE_Z = tb.BASE_Z
CAGE_LOW, CAGE_HIGH = tb.CAGE_LOW, tb.CAGE_HIGH
CAGE_HALF = 0.21                     # manager_terms.is_caught body-frame |x|, |y|
ROBOT_HALF = tb.ROBOT_HALF
DT = tb.DT
REACTION = tb.REACTION
ARRIVE_LEAD = tb.ARRIVE_LEAD
GAIN, DAMP, YAW_GAIN = tb.GAIN, tb.DAMP, tb.YAW_GAIN
LATERAL_V, STOCK_ACCEL = tb.LATERAL_V, tb.STOCK_ACCEL
LATERAL_V_HI, ACCEL_HI = tb.LATERAL_V_HI, tb.ACCEL_HI

BALL_R = bp.BALL_R
GRAV = bp.GRAV.astype(np.float64)
MAX_STEPS = 400
MAX_RECORD_STEPS = 400
PRED_DT = 0.002                       # prediction integrator step [s]
PRED_HORIZON = 4.0                    # [s] forward search

# Deployable controller presets.  ``legacy`` is the shipped controller (target
# refreshed every step, reach test from home, mid band, stock drive).  ``new``
# is the cold-run winner: the same target policy with the lateral-only drive
# envelope (forward axis unchanged), which removes the large-|y| reach shortfall
# (the target sits ~0.5 m beyond the recorded first entry).  The latch/selection
# knobs are measured neighbours, not part of the winner.
CONTROLLERS = {
    "legacy": {"latch_time": None, "latch_bounce": True,
               "pred_select": "first", "reach_origin": "home",
               "envelope": "stock"},
    "new": {"latch_time": None, "latch_bounce": True,
            "pred_select": "first", "reach_origin": "home",
            "envelope": "lateral"},
}
DRIVE_ENVELOPES = {
    "stock": None,
    # raise only the lateral axis: forward speed/accel stay at the stock limits
    "lateral": {"vmax": [4.0, 5.5, 3.0], "accel": [5.0, 8.0],
                "decel": [5.0, 8.0], "yaw_accel": 3.0},
    "raised": {"vmax": [5.0, 5.5, 3.6], "accel": [8.0, 8.0],
               "decel": [6.0, 6.0], "yaw_accel": 4.5},
}


# --------------------------------------------------------------- ball model
@dataclass(frozen=True)
class BallModel:
    """Flight model used by the predictor.

    ``kind``:
      ``analytic``   ``ball_physics`` constants, isotropic ``DRAG_K |v| v``
                     (the vectorised ``fly_step`` update) - the "before" model.
      ``isotropic``  isotropic quadratic drag with a fitted coefficient.
      ``component``  per-component quadratic drag (the engine law) with a fitted
                     coefficient - the shipped predictor.
    """

    kind: str
    drag_k: float
    cor_a: float
    cor_b: float
    tangent_x: float
    tangent_y: float
    cor_min: float = bp.COR_MIN
    cor_max: float = bp.COR_MAX
    dt: float = PRED_DT


ANALYTIC_MODEL = BallModel(
    kind="analytic",
    drag_k=bp.DRAG_K,
    cor_a=bp.COR_A,
    cor_b=bp.COR_B,
    tangent_x=bp.TANGENT_LOSS,
    tangent_y=bp.TANGENT_LOSS,
)


def _accel(v: np.ndarray, model: BallModel) -> np.ndarray:
    if model.kind == "component":
        return GRAV - model.drag_k * np.abs(v) * v
    speed = np.linalg.norm(v, axis=1, keepdims=True)
    return GRAV - model.drag_k * speed * v


def advance(p: np.ndarray, v: np.ndarray, model: BallModel, dt: float):
    """One flight step (rows of positions/velocities) plus the floor reflection."""
    if model.kind == "analytic":
        # ball_physics.fly_step, vectorised over rows
        speed = np.linalg.norm(v, axis=1, keepdims=True)
        p = p + v * dt
        v = v + (GRAV - model.drag_k * speed * v) * dt
    else:
        # velocity Verlet: matches the engine's semi-implicit integration to
        # second order at this step size (one-step error < 1 mm)
        v_half = v + 0.5 * dt * _accel(v, model)
        p = p + dt * v_half
        v = v_half + 0.5 * dt * _accel(v_half, model)
    hit = p[:, 2] <= BALL_R
    if hit.any():
        vn = -v[hit, 2]
        cor = np.clip(model.cor_a - model.cor_b * np.abs(vn), model.cor_min, model.cor_max)
        v[hit, 2] = vn * cor
        v[hit, 0] *= model.tangent_x
        v[hit, 1] *= model.tangent_y
        p[hit, 2] = BALL_R
    return p, v


def _reachable(t_remaining: np.ndarray, vmax: float, accel: float, cap: float = 6.0):
    """Vectorised ``teacher_baseline.reachable_distance`` (triangular profile)."""
    t = np.clip(np.asarray(t_remaining, dtype=np.float64), 0.0, None)
    t_accel = vmax / accel
    dist = np.where(t >= t_accel, vmax * (t - 0.5 * t_accel), 0.5 * accel * t * t)
    return np.minimum(np.maximum(dist, 0.0), cap)


def _time_needed(dist: np.ndarray, vmax: float, accel: float, cap: float = 6.0):
    """Inverse of ``_reachable``: time to cover ``dist`` from rest (triangular)."""
    d = np.clip(np.asarray(dist, dtype=np.float64), 0.0, cap)
    return np.where(d <= 0.5 * vmax * vmax / accel,
                    np.sqrt(2.0 * d / accel), d / vmax + 0.5 * vmax / accel)


def predict_targets(ball_pos, ball_vel, age, model: BallModel, *, max_t: float = PRED_HORIZON,
                    band: tuple[float, float] = (CAGE_LOW, CAGE_HIGH),
                    origin: np.ndarray | None = None, select: str = "first"):
    """First reachable cage-band crossing ahead of the observed ball state.

    ``ball_pos``/``ball_vel`` are (n, 3), ``age`` is (n,) seconds since the serve.
    Returns ``(targets (n, 3), ok (n,))`` where the target is ``(x, y, t_abs)``
    and ``t_abs`` is on the control grid (multiples of ``DT`` after ``age``).
    The stock envelope is preferred; the first relaxed-envelope crossing is the
    fallback, mirroring the record pass.  Rows with no crossing get ``ok=False``.

    ``band`` is the body-frame height window.  The record pass uses the full
    cage band; the deployed predictor aims at the middle of it because the
    engine's per-serve restitution scatter (+-0.03) shifts the *first* entry by
    1-2 control samples, while the middle leaves ~0.18 m of vertical margin.

    ``origin`` (n, 2) is where the reach test starts from; ``None`` is ``HOME``
    (the record rule).  The deployed controller passes the robot's live position
    so a crossing stays "reachable" in the last seconds, when the distance from
    home alone would reject it.  ``select``:
      ``first``      the first stock-reachable crossing (legacy);
      ``maxmargin``  the stock-reachable crossing with the most slack
                     ``(t_abs - REACTION) - time_needed(dist)``, i.e. a later,
                     slower window when the first one is tight.
    """
    band_low, band_high = band
    p = np.array(ball_pos, dtype=np.float64, copy=True)
    v = np.array(ball_vel, dtype=np.float64, copy=True)
    age = np.asarray(age, dtype=np.float64).reshape(-1)
    n = p.shape[0]
    home_xy = (HOME.reshape(1, 2) if origin is None
               else np.asarray(origin, dtype=np.float64).reshape(-1, 2))
    xy = np.full((n, 2), np.nan)
    tt = np.full(n, np.nan)
    relaxed_xy = np.full((n, 2), np.nan)
    relaxed_t = np.full(n, np.nan)
    found = np.zeros(n, dtype=bool)
    relaxed = np.zeros(n, dtype=bool)
    margin = np.full(n, -np.inf)
    max_margin = select == "maxmargin"

    def probe(p_now, t_abs):
        z = p_now[:, 2]
        band = (
            (z - BASE_Z > band_low)
            & (z - BASE_Z < band_high)
            & (np.abs(p_now[:, 0]) <= ROBOT_HALF[0])
            & (np.abs(p_now[:, 1]) <= ROBOT_HALF[1])
        )
        if not band.any():
            return
        dist = np.hypot(p_now[:, 0] - home_xy[:, 0], p_now[:, 1] - home_xy[:, 1])
        remaining = t_abs - REACTION
        stock = band & (dist <= _reachable(remaining, LATERAL_V, STOCK_ACCEL))
        if max_margin:
            slack = remaining - _time_needed(dist, LATERAL_V, STOCK_ACCEL)
            new = stock & (slack > margin)
        else:
            new = stock & ~found
        if new.any():
            idx = np.flatnonzero(new)
            xy[idx] = p_now[idx, :2]
            tt[idx] = t_abs[idx]
            found[idx] = True
            if max_margin:
                margin[idx] = slack[idx]
        cand = band & ~found & ~relaxed & (
            dist <= _reachable(remaining, LATERAL_V_HI, ACCEL_HI))
        if cand.any():
            idx = np.flatnonzero(cand)
            relaxed_xy[idx] = p_now[idx, :2]
            relaxed_t[idx] = t_abs[idx]
            relaxed[idx] = True

    # the observed sample itself (the record pass checks every control step)
    probe(p, age)
    nsub = max(1, int(round(DT / model.dt)))
    nsteps = int(round(max_t / model.dt))
    for k in range(1, nsteps + 1):
        p, v = advance(p, v, model, model.dt)
        if k % nsub:
            continue
        probe(p, age + k * model.dt)
        if not max_margin and found.all():
            break
    out_xy = np.where(found[:, None], xy, relaxed_xy)
    out_t = np.where(found, tt, relaxed_t)
    targets = np.concatenate((out_xy, out_t[:, None]), axis=1)
    return targets, found | relaxed


def _step_control(p: np.ndarray, v: np.ndarray, model: BallModel):
    """Advance one control step (``DT``) with the model's internal substeps."""
    nsub = max(1, int(round(DT / model.dt)))
    for _ in range(nsub):
        p, v = advance(p, v, model, model.dt)
    return p, v


# ---------------------------------------------------------------- record pass
@dataclass
class Recorded:
    count: int
    targets: np.ndarray        # (count, 2) recorded catch point (nan if unreachable)
    times: np.ndarray          # (count,) absolute catch age [s]
    status: np.ndarray         # (count,) 1 stock, 2 relaxed, -1 unreachable
    target_index: np.ndarray   # (count,) sample index the target was taken at
    pos: np.ndarray            # (count, max_len, 3) engine ball positions
    vel: np.ndarray            # (count, max_len, 3) engine ball velocities
    lengths: np.ndarray        # (count,) valid samples per serve (sample age = k*DT)
    spawn: np.ndarray | None = None   # (count, 3) serve spawn (pool check)


def record_pass(env, count: int, max_steps: int) -> Recorded:
    """Pass 1: parked robot, record every serve trajectory + the catch window.

    Identical target rule to ``teacher_baseline.record_targets``: first sample
    whose body-frame height enters the cage band, inside the green box, and
    reachable from home within the stock (else relaxed) envelope after the
    reaction delay.
    """
    import catch_tasks.manager_terms as met

    n, device = env.num_envs, env.device
    assert count == n, "cold protocol: one scored episode per row (count == envs)"
    targets = np.full((count, 2), np.nan, dtype=np.float64)
    times = np.full(count, np.nan, dtype=np.float64)
    status = np.zeros(count, dtype=np.int8)
    target_index = np.full(count, -1, dtype=np.int64)
    relaxed = np.full((count, 3), np.nan, dtype=np.float64)
    max_len = max_steps + 1
    pos_hist = np.full((count, max_len, 3), np.nan, dtype=np.float32)
    vel_hist = np.full((count, max_len, 3), np.nan, dtype=np.float32)
    lengths = np.zeros(count, dtype=np.int64)

    serve_of_env = env._fixed_serve_of_env
    assert np.array_equal(serve_of_env[:count], np.arange(count)), \
        "record pass expects pool entry == row on the initial reset"

    ball0, vel0 = met._ball(env)
    ball0 = ball0.detach().cpu().numpy().astype(np.float64)
    vel0 = vel0.detach().cpu().numpy().astype(np.float64)
    for row in range(n):
        serve = int(serve_of_env[row])
        pos_hist[serve, 0] = ball0[row]
        vel_hist[serve, 0] = vel0[row]
        lengths[serve] = 1

    age = np.zeros(n, dtype=np.float64)
    unresolved = count
    zero = torch.zeros((n, 3), dtype=torch.float32, device=device)
    steps = 0
    while unresolved and steps < max_steps:
        before = serve_of_env.copy()
        state = env.step(zero)
        ended = (state.terminated | state.truncated).detach().cpu().numpy().astype(bool)
        age += DT
        ball_t, ball_v_t = met._ball(env)
        ball = ball_t.detach().cpu().numpy()
        ball_v = ball_v_t.detach().cpu().numpy()
        for row in np.flatnonzero(ended):
            serve = int(before[row])
            if 0 <= serve < count and status[serve] == 0:
                if np.isfinite(relaxed[serve, 0]):
                    targets[serve] = relaxed[serve, :2]
                    times[serve] = relaxed[serve, 2]
                    status[serve] = 2
                else:
                    status[serve] = -1
                unresolved -= 1
        age[ended] = 0.0
        for row in np.flatnonzero(~ended):
            serve = int(serve_of_env[row])
            if not (0 <= serve < count):
                continue
            k = int(lengths[serve])
            if k >= max_len:
                continue
            pos_hist[serve, k] = ball[row]
            vel_hist[serve, k] = ball_v[row]
            lengths[serve] = k + 1
            if status[serve] != 0:
                continue
            x, y, z = ball[row]
            if not (CAGE_LOW < z - BASE_Z < CAGE_HIGH):
                continue
            if abs(x) > ROBOT_HALF[0] or abs(y) > ROBOT_HALF[1]:
                continue
            dist = math.hypot(x - HOME[0], y - HOME[1])
            remaining = float(age[row] - REACTION)
            if dist <= tb.reachable_distance(remaining, LATERAL_V, STOCK_ACCEL):
                targets[serve] = (x, y)
                times[serve] = float(age[row])
                status[serve] = 1
                target_index[serve] = k
                unresolved -= 1
            elif not np.isfinite(relaxed[serve, 0]) and dist <= tb.reachable_distance(
                    remaining, LATERAL_V_HI, ACCEL_HI):
                relaxed[serve] = (x, y, float(age[row]))
                target_index[serve] = k
        steps += 1
    status[status == 0] = -1
    return Recorded(
        count=count,
        targets=targets,
        times=times,
        status=status,
        target_index=target_index,
        pos=pos_hist,
        vel=vel_hist,
        lengths=lengths,
        spawn=None,
    )


# ---------------------------------------------------------------- calibration
def collect_fit_pairs(rec: Recorded, stride: int = 2, min_future: int = 24):
    """Start states for the least-squares fit (every ``stride`` samples)."""
    starts_p, starts_v, sids, kids = [], [], [], []
    for serve in range(rec.count):
        length = int(rec.lengths[serve])
        if length <= min_future:
            continue
        for k in range(0, length - min_future, stride):
            if rec.pos[serve, k, 2] < BALL_R + 0.03:
                continue
            starts_p.append(rec.pos[serve, k])
            starts_v.append(rec.vel[serve, k])
            sids.append(serve)
            kids.append(k)
    return (np.asarray(starts_p, dtype=np.float64), np.asarray(starts_v, dtype=np.float64),
            np.asarray(sids, dtype=np.int64), np.asarray(kids, dtype=np.int64))


def _bounce_cumulative(rec: Recorded) -> np.ndarray:
    """Cumulative number of engine bounces up to each recorded sample."""
    vz = rec.vel[:, :, 2]
    hit = np.zeros_like(vz, dtype=np.int64)
    hit[:, 1:] = (vz[:, :-1] < 0.0) & (vz[:, 1:] > 0.0)
    return np.cumsum(hit, axis=1)


def model_rollout_residual(model: BallModel, data, rec: Recorded, horizon: int,
                           stride: int, bounce_cum: np.ndarray, bounce_free: bool):
    """Position residuals of ``model`` rolled out from recorded states.

    ``bounce_free`` keeps only comparisons whose recorded interval contains no
    bounce: that isolates the drag law (stage 1).  The bounce parameters are fit
    with every comparison (stage 2), the drag held fixed.
    """
    starts_p, starts_v, sids, kids = data
    p = starts_p.copy()
    v = starts_v.copy()
    chunks = []
    for m in range(1, horizon + 1):
        p, v = _step_control(p, v, model)
        if m % stride:
            continue
        future = kids + m
        valid = future < rec.lengths[sids]
        if bounce_free:
            valid &= bounce_cum[sids, np.minimum(future, rec.pos.shape[1] - 1)] == \
                bounce_cum[sids, kids]
        if not valid.any():
            continue
        pred = p[valid]
        truth = rec.pos[sids[valid], future[valid]]
        chunks.append((pred - truth).ravel())
    return np.concatenate(chunks) if chunks else np.zeros(0)


def fit_models(rec: Recorded, *, fit_stride: int = 3, horizon: int = 60,
               res_stride: int = 2):
    """Fit drag and bounce separately for the isotropic and engine drag laws.

    Stage 1 fits the drag coefficient on bounce-free flight intervals (the
    engine law is component-wise; see the module docstring).  Stage 2 fits
    restitution and the two tangential losses with the drag fixed.  A joint fit
    lets a wrong bounce model bias the drag coefficient, which then drifts over
    the whole 2 s flight.
    """
    from scipy.optimize import least_squares

    data = collect_fit_pairs(rec, stride=fit_stride)
    bounce_cum = _bounce_cumulative(rec)
    print(f"  calibration data: {data[0].shape[0]} start states, "
          f"horizon {horizon * DT:.1f} s, residual stride {res_stride}")

    def flight_residual(x, kind: str):
        model = BallModel(kind=kind, drag_k=float(x[0]), cor_a=0.74, cor_b=0.0,
                          tangent_x=1.0, tangent_y=0.856)
        return model_rollout_residual(model, data, rec, horizon, res_stride,
                                      bounce_cum, bounce_free=True)

    def bounce_residual(x, kind: str, drag_k: float):
        model = BallModel(kind=kind, drag_k=drag_k, cor_a=float(x[0]), cor_b=float(x[1]),
                          tangent_x=float(x[2]), tangent_y=float(x[3]))
        return model_rollout_residual(model, data, rec, horizon, res_stride,
                                      bounce_cum, bounce_free=False)

    fits = {}
    for kind, k0 in (("isotropic", 0.018), ("component", 0.0213)):
        drag = least_squares(flight_residual, np.asarray([k0]),
                             args=(kind,), bounds=([0.004], [0.060]),
                             x_scale=[0.005], diff_step=1e-3, max_nfev=60)
        bounce = least_squares(
            bounce_residual, np.asarray([0.74, 0.0, 1.0, 0.856]),
            args=(kind, float(drag.x[0])),
            bounds=([0.30, 0.0, 0.80, 0.60], [1.00, 0.05, 1.10, 1.10]),
            x_scale=[0.05, 0.005, 0.02, 0.02], diff_step=2e-3, max_nfev=80)
        model = BallModel(kind=kind, drag_k=float(drag.x[0]), cor_a=float(bounce.x[0]),
                          cor_b=float(bounce.x[1]), tangent_x=float(bounce.x[2]),
                          tangent_y=float(bounce.x[3]))
        fits[kind] = (model, float(np.sqrt(np.mean(bounce.fun ** 2))), drag, bounce)

    analytic_res = model_rollout_residual(ANALYTIC_MODEL, data, rec, horizon, res_stride,
                                          bounce_cum, bounce_free=False)
    return {
        "analytic": ANALYTIC_MODEL,
        "analytic_rmse": float(np.sqrt(np.mean(analytic_res ** 2))),
        "iso": fits["isotropic"][0],
        "iso_rmse": fits["isotropic"][1],
        "comp": fits["component"][0],
        "comp_rmse": fits["component"][1],
        "n_pairs": int(data[0].shape[0]),
    }


# ------------------------------------------------- prediction error (offline)
def prediction_errors(records, model: BallModel, *, stride: int = 4):
    """Prediction error of ``model`` against the recorded catch window.

    Starts from every ``stride``-th recorded state of every served trajectory
    (excluding states at ground contact), predicts forward, and compares the
    predicted (x, y, t) with the recorded target of the same serve.  Serve ids
    are flattened across batches in the same order as the reporting strata.
    """
    pos_list, vel_list, age_list, sid_list = [], [], [], []
    serve_tgt = np.concatenate([r.targets[:r.count] for r in records])
    serve_t = np.concatenate([r.times[:r.count] for r in records])
    offset = 0
    for rec in records:
        for serve in range(rec.count):
            if rec.status[serve] <= 0:
                continue
            gid = offset + serve
            length = int(rec.lengths[serve])
            for k in range(0, length, stride):
                if rec.pos[serve, k, 2] < BALL_R + 0.03:
                    continue
                pos_list.append(rec.pos[serve, k])
                vel_list.append(rec.vel[serve, k])
                age_list.append(k * DT)
                sid_list.append(gid)
        offset += rec.count
    if not pos_list:
        return {"n": 0, "ok": 0}
    targets, ok = predict_targets(np.asarray(pos_list, dtype=np.float64),
                                  np.asarray(vel_list, dtype=np.float64),
                                  np.asarray(age_list, dtype=np.float64), model)
    sids = np.asarray(sid_list, dtype=np.int64)
    ages = np.asarray(age_list, dtype=np.float64)
    e_xy = np.hypot(targets[ok, 0] - serve_tgt[sids[ok], 0],
                    targets[ok, 1] - serve_tgt[sids[ok], 1])
    e_t = np.abs(targets[ok, 2] - serve_t[sids[ok]])

    # Error against the *continuous* recorded path at the predicted time.  The
    # catch window comparison above includes the along-track shift from the
    # 20 ms sampling (a first-entry sample 1-2 steps earlier/later moves the
    # point 0.2-0.4 m along the flight); the perpendicular component is the
    # part that decides whether the ball is inside the cage.
    pos_flat = np.stack([rec.pos[serve] for rec in records for serve in range(rec.count)])
    vel_flat = np.stack([rec.vel[serve] for rec in records for serve in range(rec.count)])
    len_flat = np.concatenate([rec.lengths[:rec.count] for rec in records]).astype(np.int64)
    gid_ok = sids[ok]
    k = targets[ok, 2] / DT
    path_valid = np.isfinite(k) & (k >= 0.0) & (k <= len_flat[gid_ok] - 2)
    perp = np.full(int(ok.sum()), np.nan)
    along = np.full(int(ok.sum()), np.nan)
    if path_valid.any():
        g = gid_ok[path_valid]
        kv = np.clip(k[path_valid], 0.0, len_flat[g] - 2)
        i = np.floor(kv).astype(np.int64)
        u = kv - i
        true_pos = pos_flat[g, i] * (1.0 - u)[:, None] + pos_flat[g, i + 1] * u[:, None]
        true_vel = vel_flat[g, i] * (1.0 - u)[:, None] + vel_flat[g, i + 1] * u[:, None]
        dxy = targets[ok, :2][path_valid] - true_pos[:, :2]
        speed = np.linalg.norm(true_vel[:, :2], axis=1, keepdims=True)
        vhat = true_vel[:, :2] / np.maximum(speed, 1e-6)
        along[path_valid] = np.abs(np.sum(dxy * vhat, axis=1))
        perp[path_valid] = np.abs(dxy[:, 0] * (-vhat[:, 1]) + dxy[:, 1] * vhat[:, 0])
    return {
        "n": int(sids.size),
        "ok": int(ok.sum()),
        "missing": int((~ok).sum()),
        "e_xy": e_xy,
        "e_t": e_t,
        "perp": perp,
        "along": along,
        "sids": sids[ok],
        "ages": ages[ok],
    }


# ---------------------------------------------------------------- replay loops
def _teacher_action(pos, quat, lin, ball_vel, tgt, tgt_t, row_valid, age, act_cfg):
    """Action-term input for one control step (``teacher_baseline.replay`` math).

    ``tgt_t`` is the target time with ``ARRIVE_LEAD`` already subtracted.  Kept
    in one place so the cold replay and the live viewer drive identically.
    """
    import catch_tasks.manager_terms as met

    device = pos.device
    vmax = torch.tensor(act_cfg.vmax, dtype=torch.float32, device=device)
    gains = torch.tensor(act_cfg.gains, dtype=torch.float32, device=device)
    vmax_xy = vmax[:2]
    brake = 0.8 * min(float(act_cfg.accel[0]), float(act_cfg.decel[0]))

    yaw = met._yaw(quat)
    c, s = torch.cos(yaw), torch.sin(yaw)
    forward = torch.stack((s, -c), dim=-1)      # base -Y in world
    left = torch.stack((c, s), dim=-1)          # base +X in world

    t_now = torch.tensor(age, dtype=torch.float32, device=device)
    urgency = torch.clamp(1.5 * (tgt_t - t_now) / torch.clamp(tgt_t, min=0.2), 0.6, 1.5)
    err = tgt - pos[:, :2]
    v_des = GAIN * urgency[:, None] * err - DAMP * lin[:, :2]
    dist = err.norm(dim=-1, keepdim=True)
    cap = torch.sqrt(2.0 * brake * dist)
    speed_des = v_des.norm(dim=-1, keepdim=True)
    v_des = v_des * torch.where(
        speed_des > cap, cap / speed_des.clamp(min=1e-6), torch.ones_like(cap))
    v_des = torch.clamp(v_des, -vmax_xy, vmax_xy)
    fwd = torch.clamp((v_des * forward).sum(-1), -vmax_xy[0], vmax_xy[0])
    lft = torch.clamp((v_des * left).sum(-1), -vmax_xy[1], vmax_xy[1])

    speed = ball_vel[:, :2].norm(dim=-1, keepdim=True)
    facing = torch.where(speed > 0.5, -ball_vel[:, :2] / speed.clamp(min=1e-6), forward)
    yaw_des = torch.atan2(facing[:, 0], -facing[:, 1])
    dyaw = torch.atan2(torch.sin(yaw_des - yaw), torch.cos(yaw_des - yaw))
    wz_des = torch.clamp(YAW_GAIN * dyaw, -vmax[2], vmax[2])

    zero = torch.zeros_like(ball_vel)
    action = torch.stack(
        (fwd / (vmax[0] * gains[0]), lft / (vmax[1] * gains[1]),
         wz_des / (vmax[2] * gains[2])), dim=-1)
    return torch.clamp(torch.where(row_valid[:, None], action, zero), -1.0, 1.0)


def replay_online(env, rec: Recorded, model: BallModel, outcome: np.ndarray,
                  count: int, max_steps: int, act_cfg,
                  band: tuple[float, float] = (CAGE_LOW, CAGE_HIGH), *,
                  latch_time: float | None = None, latch_bounce: bool = True,
                  pred_select: str = "first", reach_origin: str = "home"):
    """Drive to the online-predicted target every step and score ``caught``.

    The action mapping, yaw facing, urgency, stopping cap and metrics are the
    ``teacher_baseline.replay`` ones; only the target source differs.  The last
    valid prediction is kept when a step yields no new crossing (the controller
    coasts only before the first prediction).

    ``latch_time`` (seconds, ``None`` = legacy) freezes the target the first time
    a prediction's remaining time is that close (and, with ``latch_bounce``, the
    ball has visibly bounced), so the last-metre target cannot jump between the
    control-grid samples.  ``reach_origin="robot"`` runs the predictor's reach
    test from the live robot position instead of home.  The defaults reproduce
    the legacy controller exactly.
    """
    import catch_tasks.manager_terms as met
    from unilab.utils.math import quat_apply_inverse

    n, device = env.num_envs, env.device
    serve_of_env = env._fixed_serve_of_env

    safe = np.array([ROBOT_HALF[0] - 0.35, ROBOT_HALF[1] - 0.75])
    total = int(outcome.size)
    goal = np.zeros((total, 2), dtype=np.float64)
    goal_t = np.full(total, np.inf, dtype=np.float64)
    goal_valid = np.zeros(total, dtype=bool)
    last_xy = np.full((total, 2), np.nan, dtype=np.float64)
    switches = np.zeros(total, dtype=np.int64)
    latched = np.zeros(total, dtype=bool)
    latch_age = np.full(total, np.nan, dtype=np.float64)

    age = np.zeros(n, dtype=np.float64)
    best_err = np.full(n, np.inf)
    best_gap = np.full(n, np.inf)
    best_gap_t = np.zeros(n)
    # closest the ball came to being inside the cage box (0 = inside)
    cage_min = np.full(n, np.inf)
    cage_rel = np.zeros((n, 3))
    # per-serve outcome telemetry (serve ids are unique within a batch)
    arrival_s = np.full(total, np.nan)
    timing_s = np.full(total, np.nan)
    gap_s = np.full(total, np.nan)
    cage_s = np.full(total, np.nan)
    crit_goal = np.full((total, 2), np.nan)
    crit_rel = np.full((total, 3), np.nan)
    crit_seen = np.zeros(total, dtype=bool)
    hist: dict[int, list[list[float]]] = {}
    prev_vz = np.full(n, np.nan)
    bounced = np.zeros(n, dtype=bool)
    wz_abs_sum, wz_steps = 0.0, 0
    tilt_sum, tilt_count, tilt_max = 0.0, 0, 0.0
    arrival, timing, gaps = [], [], []
    cage_best = []
    misses = []
    pred_xy_all, pred_t_all = [], []
    first_xy, first_t, commit_age = [], [], []
    first_seen = np.zeros(total, dtype=bool)
    missing = 0
    scored_steps = 0
    steps = 0
    while steps < max_steps and not (outcome[:count] >= 0).all():
        ids_np = serve_of_env.copy()
        clipped = np.clip(ids_np, 0, None)

        # ---- online prediction from the observed ball state at this age
        ball_pos, ball_vel = met._ball(env)
        pos, quat, lin = met._robot(env)
        ball_np = ball_pos.detach().cpu().numpy().astype(np.float64)
        vel_np = ball_vel.detach().cpu().numpy().astype(np.float64)
        bounced |= np.isfinite(prev_vz) & (prev_vz < 0.0) & (vel_np[:, 2] > 0.0)
        prev_vz = vel_np[:, 2].copy()
        origin = (pos[:, :2].detach().cpu().numpy().astype(np.float64)
                  if reach_origin == "robot" else None)
        pred, pred_ok = predict_targets(ball_np, vel_np, age, model, band=band,
                                        origin=origin, select=pred_select)
        for row in range(n):
            serve = int(ids_np[row])
            active = 0 <= serve < total
            if active and pred_ok[row] and not latched[serve]:
                t_rem = float(pred[row, 2] - age[row])
                if (latch_time is not None and t_rem <= latch_time
                        and (not latch_bounce or bounced[row])):
                    latched[serve] = True
                    latch_age[serve] = float(age[row])
            if active and pred_ok[row] and not latched[serve]:
                goal[serve] = np.clip(pred[row, :2], -safe, safe)
                goal_t[serve] = pred[row, 2]
                goal_valid[serve] = True
            if not (0 <= serve < count) or rec.status[serve] <= 0:
                continue
            scored_steps += 1
            if pred_ok[row]:
                e_xy = float(math.hypot(pred[row, 0] - rec.targets[serve, 0],
                                        pred[row, 1] - rec.targets[serve, 1]))
                e_t = float(abs(pred[row, 2] - rec.times[serve]))
                pred_xy_all.append(e_xy)
                pred_t_all.append(e_t)
                if not first_seen[serve]:
                    first_seen[serve] = True
                    first_xy.append(e_xy)
                    first_t.append(e_t)
                    commit_age.append(float(age[row]))
                elif math.hypot(pred[row, 0] - last_xy[serve, 0],
                                pred[row, 1] - last_xy[serve, 1]) > 0.3:
                    switches[serve] += 1
                last_xy[serve] = pred[row, :2]
            else:
                missing += 1

        # ---- controller (teacher_baseline.replay, fed the predicted target)
        ids = torch.as_tensor(clipped, dtype=torch.long, device=device)
        row_valid = torch.as_tensor(
            (ids_np >= 0) & goal_valid[clipped], dtype=torch.bool, device=device)
        tgt = torch.as_tensor(np.nan_to_num(goal[clipped]), dtype=torch.float32, device=device)
        tgt_t = torch.as_tensor(np.nan_to_num(goal_t[clipped], nan=1e6, posinf=1e6),
                                dtype=torch.float32, device=device) - ARRIVE_LEAD

        action = _teacher_action(pos, quat, lin, ball_vel, tgt, tgt_t, row_valid, age, act_cfg)

        state = env.step(action)
        ended = (state.terminated | state.truncated).detach().cpu().numpy().astype(bool)
        caught = env.termination_manager.get_term("caught").detach().cpu().numpy().astype(bool)
        age += DT
        wz = met._robot_ang_vel(env)[:, 2].abs().detach().cpu().numpy()
        ball_t, ball_v_t = met._ball(env)
        ball = ball_t.detach().cpu().numpy()
        ball_v = ball_v_t.detach().cpu().numpy()
        robot_t, quat, _ = met._robot(env)
        robot = robot_t.detach().cpu().numpy()
        rel = quat_apply_inverse(quat, ball_t - robot_t).detach().cpu().numpy()
        quat_np = quat.detach().cpu().numpy()
        up_z = np.clip(1.0 - 2.0 * (quat_np[:, 1] ** 2 + quat_np[:, 2] ** 2), -1.0, 1.0)
        tilt = np.degrees(np.arccos(up_z))
        yaw_np = np.arctan2(2.0 * (quat_np[:, 0] * quat_np[:, 3]
                                   + quat_np[:, 1] * quat_np[:, 2]),
                            1.0 - 2.0 * (quat_np[:, 2] ** 2 + quat_np[:, 3] ** 2))
        face_np = np.arctan2(-ball_v[:, 0], ball_v[:, 1])

        for row in range(n):
            serve = int(serve_of_env[row])
            if not (0 <= serve < count):
                if ended[row]:
                    best_err[row] = np.inf
                    best_gap[row] = np.inf
                continue
            scored = rec.status[serve] > 0
            if scored:
                tilt_sum += float(tilt[row])
                tilt_count += 1
                tilt_max = max(tilt_max, float(tilt[row]))
                if not ended[row]:
                    wz_abs_sum += float(wz[row])
                    wz_steps += 1
                outside = max(
                    abs(float(rel[row, 0])) - CAGE_HALF,
                    abs(float(rel[row, 1])) - CAGE_HALF,
                    float(rel[row, 2]) - CAGE_HIGH,
                    CAGE_LOW - float(rel[row, 2]),
                    0.0,
                )
                if outside < cage_min[row]:
                    cage_min[row] = outside
                    cage_rel[row] = rel[row]
                gap = math.hypot(robot[row, 0] - ball[row, 0],
                                 robot[row, 1] - ball[row, 1])
                if gap < best_gap[row]:
                    best_gap[row] = gap
                    best_gap_t[row] = age[row]
                if goal_valid[serve]:
                    best_err[row] = min(
                        best_err[row],
                        math.hypot(robot[row, 0] - goal[serve, 0],
                                   robot[row, 1] - goal[serve, 1]))
                # state at the first control sample at/after the recorded catch
                # time, and a short trace around it (debug only)
                t_ref = float(rec.times[serve])
                if not crit_seen[serve] and age[row] >= t_ref:
                    crit_seen[serve] = True
                    if goal_valid[serve]:
                        crit_goal[serve] = goal[serve]
                    crit_rel[serve] = rel[row]
                if -1.0 <= age[row] - t_ref <= 0.1:
                    hist.setdefault(serve, []).append([
                        float(age[row]), float(goal[serve, 0]), float(goal[serve, 1]),
                        float(goal_t[serve]), float(robot[row, 0]), float(robot[row, 1]),
                        float(ball[row, 0]), float(ball[row, 1]), float(ball[row, 2]),
                        float(rel[row, 0]), float(rel[row, 1]), float(rel[row, 2]),
                        float(np.degrees(yaw_np[row])), float(np.degrees(face_np[row])),
                        float(ended[row]),
                    ])
            if ended[row]:
                if outcome[serve] < 0:
                    outcome[serve] = int(caught[row])
                    if scored and np.isfinite(best_gap[row]):
                        if goal_valid[serve] and np.isfinite(best_err[row]):
                            arrival.append(float(best_err[row]))
                            arrival_s[serve] = float(best_err[row])
                        timing.append(abs(float(best_gap_t[row]) - float(rec.times[serve])))
                        timing_s[serve] = abs(float(best_gap_t[row]) - float(rec.times[serve]))
                        gaps.append(float(best_gap[row]))
                        gap_s[serve] = float(best_gap[row])
                        if np.isfinite(cage_min[row]):
                            cage_best.append(float(cage_min[row]))
                            cage_s[serve] = float(cage_min[row])
                        if not caught[row]:
                            misses.append({
                                "serve": serve,
                                "goal": [round(float(goal[serve, 0]), 2),
                                         round(float(goal[serve, 1]), 2)],
                                "target": [round(float(rec.targets[serve, 0]), 2),
                                           round(float(rec.targets[serve, 1]), 2)],
                                "t": round(float(rec.times[serve]), 2),
                                "gap": round(float(best_gap[row]), 3),
                                "cage": round(float(cage_min[row]), 3),
                                "rel": [round(float(v), 2) for v in cage_rel[row]],
                                "tilt": round(float(tilt[row]), 1),
                                "robot": [round(float(robot[row, 0]), 2),
                                          round(float(robot[row, 1]), 2)],
                                "crit_goal": [round(float(v), 2) for v in crit_goal[serve]]
                                if np.isfinite(crit_goal[serve]).all() else None,
                                "crit_rel": [round(float(v), 2) for v in crit_rel[serve]],
                                "latch_age": (round(float(latch_age[serve]), 2)
                                              if np.isfinite(latch_age[serve]) else None),
                            })
                best_err[row] = np.inf
                best_gap[row] = np.inf

        done_ids = np.flatnonzero(ended)
        age[ended] = 0.0
        bounced[ended] = False
        prev_vz[ended] = np.nan
        if done_ids.size:
            env.reset(torch.as_tensor(done_ids, dtype=torch.int64, device=device))
        steps += 1

    def mean(values, fn=np.mean):
        return float(fn(values)) if values else float("nan")

    return {
        "steps": steps,
        "yaw_mean": wz_abs_sum / max(wz_steps, 1),
        "tilt_mean": tilt_sum / max(tilt_count, 1),
        "tilt_max": tilt_max,
        "arrival_mean": mean(arrival),
        "arrival_p90": mean(arrival, lambda v: np.percentile(v, 90)),
        "timing_mean": mean(timing),
        "ball_gap_mean": mean(gaps),
        "wz_abs_sum": wz_abs_sum,
        "wz_steps": wz_steps,
        "tilt_sum": tilt_sum,
        "tilt_count": tilt_count,
        "arrival": arrival,
        "timing": timing,
        "gaps": gaps,
        "cage_best": cage_best,
        "misses": misses,
        "pred_xy": pred_xy_all,
        "pred_t": pred_t_all,
        "first_xy": first_xy,
        "first_t": first_t,
        "commit_age": commit_age,
        "switches": switches,
        "missing_steps": missing,
        "scored_steps": scored_steps,
        "arrival_s": arrival_s,
        "timing_s": timing_s,
        "gap_s": gap_s,
        "cage_s": cage_s,
        "crit_goal": crit_goal,
        "crit_rel": crit_rel,
        "latched": latched,
        "latch_age": latch_age,
        "hist": hist,
    }


# ---------------------------------------------------------------- cold driver
def record_batch(cfg, override, params, count: int, envs: int, pool_seed: int):
    spawn, _, attach, restore = tb.install_fixed_serves(
        params, count, envs, pool_seed, park=True)
    env = None
    try:
        env = tb.make_env(cfg, override, envs)
        attach(env)
        rec = record_pass(env, count, MAX_RECORD_STEPS)
    finally:
        if env is not None:
            env.close()
        restore()
    rec.spawn = spawn.numpy().astype(np.float64)
    return rec


def online_batch(cfg, override, params, rec: Recorded, model: BallModel,
                 count: int, envs: int, pool_seed: int, act_cfg,
                 band: tuple[float, float] = (CAGE_LOW, CAGE_HIGH), *,
                 latch_time: float | None = None, latch_bounce: bool = True,
                 pred_select: str = "first", reach_origin: str = "home"):
    spawn, outcome, attach, restore = tb.install_fixed_serves(
        params, count, envs, pool_seed, park=False)
    same_pool = bool(np.array_equal(rec.spawn.astype(np.float32), spawn.numpy()))
    env = None
    try:
        env = tb.make_env(cfg, override, envs)
        env.set_autoreset(False)
        attach(env)
        metrics = replay_online(env, rec, model, outcome, count, MAX_STEPS, act_cfg,
                                band=band, latch_time=latch_time,
                                latch_bounce=latch_bounce, pred_select=pred_select,
                                reach_origin=reach_origin)
    finally:
        if env is not None:
            env.close()
        restore()
    return outcome, metrics, same_pool


def oracle_batch(cfg, override, params, rec: Recorded, count: int, envs: int,
                 pool_seed: int, act_cfg):
    spawn, outcome, attach, restore = tb.install_fixed_serves(
        params, count, envs, pool_seed, park=False)
    same_pool = bool(np.array_equal(rec.spawn.astype(np.float32), spawn.numpy()))
    env = None
    try:
        env = tb.make_env(cfg, override, envs)
        env.set_autoreset(False)
        attach(env)
        metrics = tb.replay(env, rec.targets, rec.times, rec.status, act_cfg,
                            outcome, count, MAX_STEPS)
    finally:
        if env is not None:
            env.close()
        restore()
    return outcome, metrics, same_pool


# ------------------------------------------------------------------ reporting
def _bounce_counts(rec: Recorded):
    """Bounces before the recorded catch window (vz sign changes, 20 ms grid)."""
    counts = np.full(rec.count, -1, dtype=np.int64)
    for serve in range(rec.count):
        idx = int(rec.target_index[serve])
        if idx <= 0:
            continue
        vz = rec.vel[serve, : idx + 1, 2]
        n = int(np.sum((vz[:-1] < 0.0) & (vz[1:] > 0.0)))
        counts[serve] = n
    return counts


def _stats(values, label: str) -> str:
    if len(values) == 0:
        return f"{label} n=0"
    a = np.asarray(values, dtype=np.float64)
    return (f"{label} mean {np.mean(a):.3f}  p50 {np.percentile(a, 50):.3f}  "
            f"p90 {np.percentile(a, 90):.3f}  max {np.max(a):.3f}")



# ---------------------------------------------------------------- live viewer
def watch_online(env, model: BallModel, act_cfg, band, serve_count: int):
    """Live ``mujoco.viewer`` of the online teacher on one mujoco env.

    Each episode takes the next serve from the fixed, seeded pool.  One line
    per episode reports the termination term, the closest robot-ball 2D gap,
    and the predicted-vs-actual gap: the first (age-0) full-band prediction of
    the catch point, evaluated against the ball's position interpolated back to
    that predicted time.  That is the literal "predict the catch point from
    what you see now" error, not a target that was refreshed after the bounce.
    """
    import mujoco
    import mujoco.viewer
    from unilab.visualization.playback_state import (
        PhysicsStateApplier,
        assert_physics_state_playback_supported,
    )

    import catch_tasks.manager_terms as met

    assert_physics_state_playback_supported(env, entrypoint="online_teacher --view")
    mj_model = env.get_playback_model(0)
    viz_data = mujoco.MjData(mj_model)
    state_applier = PhysicsStateApplier(env, mj_model, env_index=0)
    ctrl_dt = float(env.cfg.ctrl_dt)
    safe = np.array([ROBOT_HALF[0] - 0.35, ROBOT_HALF[1] - 0.75])
    env.set_autoreset(False)
    device = env.device

    age = np.zeros(1, dtype=np.float64)
    goal = np.zeros(2)
    goal_t = np.inf
    valid = False
    best_gap = np.inf
    pred_gap = np.inf
    episode = 0

    # Episode-start diagnostic: the literal first-entry prediction at age 0.
    ball0_t, vel0_t = met._ball(env)
    ball0 = ball0_t.detach().cpu().numpy().astype(np.float64)
    vel0 = vel0_t.detach().cpu().numpy().astype(np.float64)
    diag, diag_ok = predict_targets(ball0, vel0, age, model, band=(CAGE_LOW, CAGE_HIGH))
    diag_xy = diag[0, :2].copy() if diag_ok[0] else None
    diag_t = float(diag[0, 2]) if diag_ok[0] else np.inf

    print(f"[view] online teacher on the fitted predictor; {serve_count} fixed serves "
          f"cycling; close the window to quit", flush=True)
    with mujoco.viewer.launch_passive(mj_model, viz_data) as viewer:
        if hasattr(viewer, "cam"):
            viewer.cam.lookat[:] = (-8.0, 0.0, 0.6)
            viewer.cam.distance = 9.0
            viewer.cam.azimuth = 90.0
            viewer.cam.elevation = -20.0

        while viewer.is_running():
            t0 = time.perf_counter()
            serve = int(env._fixed_serve_of_env[0])

            ball_t, vel_t = met._ball(env)
            ball_np = ball_t.detach().cpu().numpy().astype(np.float64)
            vel_np = vel_t.detach().cpu().numpy().astype(np.float64)
            pred, ok = predict_targets(ball_np, vel_np, age, model, band=band)
            if ok[0]:
                goal = np.clip(pred[0, :2], -safe, safe)
                goal_t = float(pred[0, 2])
                valid = True

            pos, quat, lin = met._robot(env)
            tgt = torch.as_tensor(goal[None], dtype=torch.float32, device=device)
            tgt_t = torch.as_tensor(
                np.array([goal_t - ARRIVE_LEAD if np.isfinite(goal_t) else 1e6],
                         dtype=np.float32), device=device)
            row_valid = torch.as_tensor([valid], dtype=torch.bool, device=device)
            action = _teacher_action(pos, quat, lin, vel_t, tgt, tgt_t, row_valid, age, act_cfg)

            state = env.step(action)
            ended = bool((state.terminated | state.truncated)[0])
            caught = bool(env.termination_manager.get_term("caught")[0])
            age += DT

            ball_now_t, vel_now_t = met._ball(env)
            ball_now = ball_now_t.detach().cpu().numpy().astype(np.float64)
            vel_now = vel_now_t.detach().cpu().numpy().astype(np.float64)
            robot_now = met._robot(env)[0].detach().cpu().numpy()
            best_gap = min(best_gap, math.hypot(robot_now[0, 0] - ball_now[0, 0],
                                                robot_now[0, 1] - ball_now[0, 1]))

            # Evaluate the age-0 first-entry prediction when its time is crossed.
            if diag_xy is not None and 0.0 <= age[0] - diag_t <= DT:
                back = age[0] - diag_t
                ball_at = ball_now[0, :2] - vel_now[0, :2] * back
                pred_gap = float(np.hypot(*(diag_xy - ball_at)))

            state_applier.apply(env.get_physics_state_snapshot()[0], viz_data)
            viewer.sync()

            if ended:
                term = next(
                    (name for name, value in env.termination_manager.get_active_iterable_terms(0)
                     if value[0]), "ended")
                gap_s = "n/a" if not np.isfinite(pred_gap) else f"{pred_gap:.3f}"
                print(f"[view] ep {episode:3d}  serve {serve:2d}  {term:9s}  "
                      f"caught={int(caught)}  ball-gap {best_gap:.3f} m  "
                      f"pred-vs-actual {gap_s} m  t {age[0]:.2f} s", flush=True)
                episode += 1
                env.reset(torch.as_tensor([0], dtype=torch.int64, device=device))
                age[:] = 0.0
                goal_t = np.inf
                valid = False
                best_gap = np.inf
                pred_gap = np.inf
                ball0_t, vel0_t = met._ball(env)
                ball0 = ball0_t.detach().cpu().numpy().astype(np.float64)
                vel0 = vel0_t.detach().cpu().numpy().astype(np.float64)
                diag, diag_ok = predict_targets(ball0, vel0, age, model,
                                                band=(CAGE_LOW, CAGE_HIGH))
                diag_xy = diag[0, :2].copy() if diag_ok[0] else None
                diag_t = float(diag[0, 2]) if diag_ok[0] else np.inf

            elapsed = time.perf_counter() - t0
            if ctrl_dt - elapsed > 0.0:
                time.sleep(ctrl_dt - elapsed)


def run_viewer(cfg, override, params, act_cfg, args):
    """Calibrate on the active backend, then open the live single-env viewer."""
    cal_count = min(64, max(8, args.envs))
    print(f"viewer calibration: {cal_count} recorded serves on "
          f"{cfg.training.sim_backend}", flush=True)
    rec = record_batch(cfg, override, params, cal_count, cal_count, args.seed)
    fit = fit_models(rec, fit_stride=args.fit_stride, horizon=args.fit_horizon)
    model = fit["comp"]
    print(f"  viewer predictor: drag={model.drag_k:.5f} 1/m  cor={model.cor_a:.3f}  "
          f"tangent x/y={model.tangent_x:.3f}/{model.tangent_y:.3f}", flush=True)

    band = ((CAGE_LOW, CAGE_HIGH) if args.pred_band == "full"
            else (CAGE_LOW + 0.12, CAGE_HIGH - 0.12))
    spawn, _, attach, restore = tb.install_fixed_serves(
        params, int(args.view_serves), 1, args.seed, park=False)
    env = None
    try:
        env = tb.make_env(cfg, override, 1)
        attach(env)
        watch_online(env, model, act_cfg, band, int(args.view_serves))
    finally:
        if env is not None:
            env.close()
        restore()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--envs", type=int, default=64)
    ap.add_argument("--cold-batches", type=int, default=4)
    ap.add_argument("--cfg-seed", type=int, default=0, help="fixed env cfg seed")
    ap.add_argument("--seed", type=int, default=1234, help="base serve-pool seed")
    ap.add_argument("--task", default="tc_catch_wheel_narrow/mjwarp")
    ap.add_argument("--fit-stride", type=int, default=3)
    ap.add_argument("--fit-horizon", type=int, default=80, help="control steps (20 ms)")
    ap.add_argument("--pred-band", choices=("full", "mid"), default="mid",
                    help="prediction height window: the full cage band (literal first "
                         "entry) or its middle third (robust to restitution scatter)")
    ap.add_argument("--controller", choices=tuple(CONTROLLERS), default="new",
                    help="new (default) is the cold-run winner: legacy target policy on the "
                         "lateral-only drive envelope; legacy reproduces the shipped "
                         "stock-envelope numbers")
    ap.add_argument("--pred-select", choices=("first", "maxmargin"), default=None,
                    help="crossing selection: the first reachable one or the one with the "
                         "most reach slack (later, slower window)")
    ap.add_argument("--reach-origin", choices=("home", "robot"), default=None,
                    help="start point of the predictor's reach test")
    ap.add_argument("--latch-time", type=float, default=None,
                    help="freeze the target when its remaining time is this close [s]; "
                         "None keeps the controller preset")
    ap.add_argument("--latch-bounce", action=argparse.BooleanOptionalAction, default=None,
                    help="only latch after the ball has visibly bounced (preset default)")
    ap.add_argument("--envelope", choices=tuple(DRIVE_ENVELOPES), default=None,
                    help="drive envelope: stock, lateral-only raised, or full raised")
    ap.add_argument("--backend", choices=("mjwarp", "mujoco"), default="mjwarp",
                    help="simulation backend for the cold evaluation")
    ap.add_argument("--view", action="store_true",
                    help="open a live mujoco.viewer of the online teacher (forces mujoco; "
                         "--envs is the calibration pool size)")
    ap.add_argument("--view-serves", type=int, default=8,
                    help="fixed serve pool size for --view")
    ap.add_argument("--debug", action="store_true")
    args = ap.parse_args()
    assert 1 <= args.envs <= 64, "keep the shared GPU load bounded (1-64 envs)"
    mid = 0.12
    pred_band = ((CAGE_LOW, CAGE_HIGH) if args.pred_band == "full"
                 else (CAGE_LOW + mid, CAGE_HIGH - mid))

    # explicit flags override the preset; preset == legacy reproduces the shipped
    # controller exactly
    policy = dict(CONTROLLERS[args.controller])
    for key, value in (("pred_select", args.pred_select),
                       ("reach_origin", args.reach_origin),
                       ("latch_time", args.latch_time),
                       ("latch_bounce", args.latch_bounce)):
        if value is not None:
            policy[key] = value
    envelope_name = args.envelope or policy["envelope"]
    envelope = DRIVE_ENVELOPES[envelope_name]

    from unilab.visualization.interactive_playback import build_offpolicy_env_cfg_override

    cfg = tb.compose_cfg(args.task)
    OmegaConf.set_struct(cfg, False)
    params = cfg.env.events.reset_catch.params
    act_cfg = cfg.env.actions.wheel_drive
    act_cfg.vmax = list(act_cfg.get("vmax", [4.0, 4.5, 3.0]))
    act_cfg.gains = list(act_cfg.get("gains", [0.94, 0.93, 0.95]))
    act_cfg.accel = list(act_cfg.get("accel", [3.5, 2.5]))
    act_cfg.decel = list(act_cfg.get("decel", [5.0, 5.0]))
    act_cfg.yaw_accel = float(act_cfg.get("yaw_accel", 3.0))
    if envelope is not None:
        act_cfg.vmax = list(envelope["vmax"])
        act_cfg.accel = list(envelope["accel"])
        act_cfg.decel = list(envelope["decel"])
        act_cfg.yaw_accel = float(envelope["yaw_accel"])
    cfg.algo.seed = args.cfg_seed
    cfg.training.sim_backend = "mujoco" if args.view else args.backend
    override = build_offpolicy_env_cfg_override("sac", cfg, root_dir=REPO)
    if override is not None:
        override["seed"] = args.cfg_seed

    started = time.perf_counter()
    count, envs = args.envs, args.envs

    print("=" * 100)
    print(f"online teacher  mode={'view' if args.view else 'cold'}  task={args.task}  "
          f"backend={cfg.training.sim_backend}  envs={envs}  "
          f"cold_batches={args.cold_batches}  "
          f"cfg_seed={args.cfg_seed}  pool_seed={args.seed}..{args.seed + args.cold_batches - 1}")
    print(f"serve {OmegaConf.to_container(params)}  action vmax={list(act_cfg.vmax)} "
          f"accel={list(act_cfg.accel)} decel={list(act_cfg.decel)}  "
          f"pred band {pred_band[0]:.2f}-{pred_band[1]:.2f} (body frame)")
    print(f"controller {args.controller}: pred_select={policy['pred_select']} "
          f"reach_origin={policy['reach_origin']} latch={policy['latch_time']} "
          f"latch_bounce={policy['latch_bounce']}  envelope={envelope_name}")

    if args.view:
        run_viewer(cfg, override, params, act_cfg, args)
        return

    # ---- pass 1: record every batch's serves (robot parked)
    records = []
    for b in range(args.cold_batches):
        rec = record_batch(cfg, override, params, count, envs, args.seed + b)
        records.append(rec)
        reach = int((rec.status > 0).sum())
        print(f"  record batch {b} (pool_seed {args.seed + b}): reachable {reach}/{count}  "
              f"stock {int((rec.status == 1).sum())} relaxed {int((rec.status == 2).sum())} "
              f"unreachable {int((rec.status < 0).sum())}")

    # ---- calibration on the first batch's recorded trajectories
    print("-" * 100)
    print("calibration (batch 0 recorded trajectories)")
    fit = fit_models(records[0], fit_stride=args.fit_stride, horizon=args.fit_horizon)
    for name, model, rmse in (("analytic", fit["analytic"], fit["analytic_rmse"]),
                              ("iso-fit ", fit["iso"], fit["iso_rmse"]),
                              ("comp-fit", fit["comp"], fit["comp_rmse"])):
        ratio = model.drag_k / bp.DRAG_K
        print(f"  {name}  drag={model.drag_k:.5f} 1/m ({ratio:.3f} x DRAG_K, "
              f"{model.kind})  cor={model.cor_a:.3f}-{model.cor_b:.4f}*vn "
              f"[{model.cor_min:.2f},{model.cor_max:.2f}]  "
              f"tangent x/y={model.tangent_x:.3f}/{model.tangent_y:.3f}  "
              f"trajectory rmse {rmse:.4f} m")
    print(f"  fitted drag ratio (comp/DRAG_K) = {fit['comp'].drag_k / bp.DRAG_K:.4f}; "
          f"residual pairs {fit['n_pairs']}")

    # ---- prediction error vs the recorded catch window, before/after fitting
    print("-" * 100)
    print("prediction error vs recorded catch window (all batches, every 4th state)")
    pred_reports = {}
    for name, model in (("analytic", fit["analytic"]), ("iso-fit ", fit["iso"]),
                        ("comp-fit", fit["comp"])):
        rep = prediction_errors(records, model, stride=4)
        pred_reports[name.strip()] = rep
        path = np.isfinite(rep["perp"])
        print(f"  {name}  states {rep['n']}  predicted {rep['ok']} "
              f"({100.0 * rep['ok'] / max(rep['n'], 1):.1f}%)  "
              f"window pos err mean {np.mean(rep['e_xy']):.3f} p90 "
              f"{np.percentile(rep['e_xy'], 90):.3f} max {np.max(rep['e_xy']):.3f} m  "
              f"time err mean {np.mean(rep['e_t']):.3f} p90 "
              f"{np.percentile(rep['e_t'], 90):.3f} s")
        print(f"           vs true path at predicted time ({100.0 * path.mean():.1f}% "
              f"of states): perpendicular mean {np.nanmean(rep['perp']):.3f} p90 "
              f"{np.nanpercentile(rep['perp'], 90):.3f} m  along-track mean "
              f"{np.nanmean(rep['along']):.3f} m")

    # ---- pass 2: online replay and oracle control, fresh env per batch
    print("-" * 100)
    online_parts, oracle_parts = [], []
    for b in range(args.cold_batches):
        rec = records[b]
        pool_seed = args.seed + b
        out_o, met_o, same_o = online_batch(
            cfg, override, params, rec, fit["comp"], count, envs, pool_seed, act_cfg,
            band=pred_band, latch_time=policy["latch_time"],
            latch_bounce=policy["latch_bounce"], pred_select=policy["pred_select"],
            reach_origin=policy["reach_origin"])
        out_r, met_r, same_r = oracle_batch(
            cfg, override, params, rec, count, envs, pool_seed, act_cfg)
        caught_o = int((out_o[:count] == 1).sum())
        caught_r = int((out_r[:count] == 1).sum())
        print(f"  batch {b}: online {caught_o}/{count}  oracle {caught_r}/{count}  "
              f"same_pool online={same_o} oracle={same_r}")
        online_parts.append((out_o, met_o))
        oracle_parts.append((out_r, met_r))

    # ---- summary
    def rate(caught, decided):
        return 100.0 * caught / max(decided, 1)

    def combine(parts):
        out = np.concatenate([p[0][:count] for p in parts])
        met = [p[1] for p in parts]

        def per_serve(key, width=None, fill=np.nan):
            chunks = []
            for m, p in zip(met, parts):
                total = len(p[0])
                arr = m.get(key)
                if arr is None:
                    arr = (np.full((total, width), fill) if width
                           else np.full(total, fill))
                chunks.append(np.asarray(arr)[:count])
            return np.concatenate(chunks)

        arrival = [x for m in met for x in m["arrival"]]
        timing = [x for m in met for x in m["timing"]]
        gaps = [x for m in met for x in m["gaps"]]
        return {
            "outcome": out,
            "caught": int((out == 1).sum()),
            "decided": int((out >= 0).sum()),
            "batches": [int((p[0][:count] == 1).sum()) for p in parts],
            "arrival": arrival,
            "timing": timing,
            "gaps": gaps,
            "cage_best": [x for m in met for x in m.get("cage_best", [])],
            "misses": [dict(m, batch=b) for b, p in enumerate(parts) for m in p[1]["misses"]],
            "pred_xy": [x for m in met for x in m.get("pred_xy", [])],
            "pred_t": [x for m in met for x in m.get("pred_t", [])],
            "first_xy": [x for m in met for x in m.get("first_xy", [])],
            "first_t": [x for m in met for x in m.get("first_t", [])],
            "commit_age": [x for m in met for x in m.get("commit_age", [])],
            "switches": (np.concatenate([np.asarray(m["switches"][:count])
                                         for m in met if "switches" in m])
                         if any("switches" in m for m in met) else np.zeros(0)),
            "missing_steps": sum(m.get("missing_steps", 0) for m in met),
            "scored_steps": sum(m.get("scored_steps", 0) for m in met),
            "tilt_mean": np.mean([m["tilt_mean"] for m in met]),
            "tilt_max": max(m["tilt_max"] for m in met),
            "yaw_mean": np.mean([m["yaw_mean"] for m in met]),
            "arrival_s": per_serve("arrival_s"),
            "timing_s": per_serve("timing_s"),
            "gap_s": per_serve("gap_s"),
            "cage_s": per_serve("cage_s"),
            "crit_goal": per_serve("crit_goal", width=2),
            "crit_rel": per_serve("crit_rel", width=3),
            "latched": per_serve("latched", fill=False),
            "latch_age": per_serve("latch_age"),
            "hist": {(b, serve): rows for b, m in enumerate(met)
                     for serve, rows in m.get("hist", {}).items()},
        }

    online = combine(online_parts)
    oracle = combine(oracle_parts)

    print("=" * 100)
    print(f"COLD  one scored episode per row, fresh env per batch, "
          f"{args.cold_batches} x {count} = {online['decided']} serves")
    for label, res in (("online", online), ("oracle", oracle)):
        reach = max(len(res["outcome"]) - int((np.concatenate(
            [rec.status[:count] for rec in records]) < 0).sum()), 1)
        print(f"  {label:6s} catch {res['caught']}/{res['decided']} = "
              f"{rate(res['caught'], res['decided']):.1f}%  "
              f"(reachable-only {100.0 * res['caught'] / reach:.1f}% of {reach})  "
              f"per-batch {res['batches']}")
        print(f"         arrival err mean {np.mean(res['arrival']) if res['arrival'] else float('nan'):.3f} "
              f"m p90 {np.percentile(res['arrival'], 90) if res['arrival'] else float('nan'):.3f} m  "
              f"timing |dt| mean {np.mean(res['timing']) if res['timing'] else float('nan'):.3f} s  "
              f"closest ball-gap {np.mean(res['gaps']) if res['gaps'] else float('nan'):.3f} m  "
              f"tilt mean {res['tilt_mean']:.1f} max {res['tilt_max']:.1f} deg")

    print("-" * 100)
    print(f"online prediction error while replaying (deployed band "
          f"{pred_band[0]:.2f}-{pred_band[1]:.2f} vs the recorded first-entry window)")
    print("  " + _stats(online["pred_xy"], "all-step pos err [m]"))
    print("  " + _stats(online["pred_t"], "all-step time err [s]"))
    print("  " + _stats(online["first_xy"], "first-prediction pos err [m]"))
    print("  " + _stats(online["first_t"], "first-prediction time err [s]"))
    print("  " + _stats(online["commit_age"], "commit age [s]"))
    missing_frac = 100.0 * online["missing_steps"] / max(online["scored_steps"], 1)
    switches = online["switches"]
    print(f"  steps without a prediction (kept last target): {missing_frac:.1f}% of "
          f"{online['scored_steps']} scored row-steps; "
          f"mean target jumps >0.3 m per serve {np.mean(switches) if len(switches) else float('nan'):.2f}")
    cage = np.asarray(online["cage_best"], dtype=np.float64)
    if cage.size:
        print(f"  closest cage margin (outside-box distance, 0=inside) mean {cage.mean():.3f} "
              f"p50 {np.percentile(cage, 50):.3f} p90 {np.percentile(cage, 90):.3f} m; "
              f"inside the box {100.0 * np.mean(cage <= 0.0):.1f}% of serves")

    # ---- where prediction / catching breaks
    bounce = np.concatenate([_bounce_counts(rec) for rec in records])
    tgt_y = np.abs(np.concatenate([rec.targets[:count, 1] for rec in records]))
    scored = np.concatenate([rec.status[:count] for rec in records]) > 0
    out_o = online["outcome"]
    out_r = oracle["outcome"]
    comp = pred_reports["comp-fit"]
    sid_global = comp["sids"].astype(np.int64)
    e_xy = comp["e_xy"]
    e_t = comp["e_t"]
    print("-" * 100)
    print("where it breaks (comp-fit offline prediction error; catch by stratum)")
    strata = [
        ("bounces=1", bounce == 1),
        ("bounces=2", bounce == 2),
        ("bounces=3+", bounce >= 3),
        ("|y|<1.5", tgt_y < 1.5),
        ("|y| 1.5-3", (tgt_y >= 1.5) & (tgt_y < 3.0)),
        ("|y|>=3", tgt_y >= 3.0),
    ]
    def nmean(values) -> float:
        v = np.asarray(values, dtype=np.float64)
        return float(np.nanmean(v)) if np.isfinite(v).any() else float("nan")

    for label, mask in strata:
        n_s = int(mask.sum())
        if n_s == 0:
            continue
        sel = mask[sid_global]
        err = f"pred pos {np.mean(e_xy[sel]):.3f} m / t {np.mean(e_t[sel]):.3f} s" \
            if sel.any() else "pred n/a"
        print(f"  {label:10s} n={n_s:3d}  online {int(out_o[mask].sum()):3d} "
              f"({rate(int(out_o[mask].sum()), n_s):.1f}%)  "
              f"oracle {int(out_r[mask].sum()):3d} "
              f"({rate(int(out_r[mask].sum()), n_s):.1f}%)   {err}")
        crit = online["crit_rel"][mask]
        print(f"             arrival {nmean(online['arrival_s'][mask]):.3f} m  "
              f"timing {nmean(online['timing_s'][mask]):.3f} s  "
              f"ball-gap {nmean(online['gap_s'][mask]):.3f} m  "
              f"cage {nmean(online['cage_s'][mask]):.3f} m  "
              f"crit |rel_x| {nmean(np.abs(crit[:, 0])):.3f} "
              f"|rel_y| {nmean(np.abs(crit[:, 1])):.3f}  "
              f"latched {100.0 * nmean(online['latched'][mask].astype(np.float64)):.0f}%")

    if args.debug:
        print("-" * 100)
        print("online misses (cage = closest outside-box distance, rel = body-frame ball pos)")
        for miss in online["misses"]:
            print(f"  batch={miss['batch']} serve={miss['serve']} goal={miss['goal']} "
                  f"target={miss['target']} t={miss['t']} gap={miss['gap']} "
                  f"cage={miss['cage']} rel={miss['rel']} robot={miss['robot']} "
                  f"crit_goal={miss['crit_goal']} crit_rel={miss['crit_rel']} "
                  f"latch_age={miss['latch_age']}")
            for r in online["hist"].get((miss["batch"], miss["serve"]), []):
                print(f"      t={r[0]:.2f} goal=({r[1]:.2f},{r[2]:.2f}) gt={r[3]:.2f} "
                      f"robot=({r[4]:.2f},{r[5]:.2f}) ball=({r[6]:.2f},{r[7]:.2f},{r[8]:.2f}) "
                      f"rel=({r[9]:.2f},{r[10]:.2f},{r[11]:.2f}) "
                      f"yaw={r[12]:.0f} face={r[13]:.0f} end={int(r[14])}")
    print(f"elapsed {time.perf_counter() - started:.1f}s")
    print("=" * 100)


if __name__ == "__main__":
    main()
