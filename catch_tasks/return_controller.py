"""Model-based return-home controller for the catch->return two-stage deployment.

Replaces the learned return actor:
1. ``start`` is called the moment the env switches to the return phase
   (the robot does NOT need to be stopped).  It plans a time-optimal
   trapezoidal velocity profile from the current pose/velocity:
   distance ``d``, peak velocity, accel/decel times and total time.
2. ``step`` commands the base velocity along the straight line to HOME
   (plus a small lateral P/D so residual catch drift stays on the line) and a
   yaw command that turns the body toward the net in parallel with the travel.
3. At the profile end the controller switches to a P finish (position +
   velocity damping), then an align phase that settles the heading to
   HOME_YAW, then holds exactly still (zero commands) until the env's
   ``return_complete`` hold counter fires.

Action convention of ``WheelDriveAction`` (manager_terms):
``act = [fwd, left, wz]`` normalized, with base-frame forward = -y and
left = +x; the env ramps the commanded velocity at ``accel``/``decel`` and
the yaw rate at ``yaw_accel``.
"""

from __future__ import annotations

import math

import numpy as np

HOME = np.array([-11.885, 0.0], dtype=np.float64)
HOME_YAW = math.pi / 2.0  # base -y forward pointing at +x, i.e. toward the net

# WheelDriveAction limits (vmax * gains, from the task config):
FWD_FULL = 4.0 * 0.94   # 3.76 m/s, base -y
LEFT_FULL = 4.5 * 0.93  # 4.185 m/s, base +x
WZ_FULL = 3.0 * 0.95    # 2.85 rad/s

# Profile limits, realizable in every direction (min axis limits above):
V_MAX = 3.5    # m/s
A_ACC = 4.0    # m/s^2 (env command ramp is 5.0)
A_DEC = 5.0    # m/s^2 (env decel is 5.0)
WZ_MAX = 1.6   # rad/s (env can sustain 2.85, ramps at 3 rad/s^2)

FINISH_KP = 3.0     # 1/s position gain
FINISH_KV = 1.5     # velocity damping
FINISH_V_CAP = 1.2  # m/s
LAT_KP = 1.8        # lateral position gain during travel
LAT_KV = 1.2        # lateral velocity damping
LAT_V_CAP = 1.2     # m/s
ARRIVE_DIST = 0.015  # m, enter finish/align (env requires 2 cm at HOME)
ARRIVE_SPEED = 0.15  # m/s
ALIGN_YAW = 0.03   # rad, enter hold


def wrap_angle(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def yaw_from_quat(q) -> float:
    """q is (w, x, y, z)."""
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def plan_profile(d: float, v0: float, v_max: float = V_MAX,
                 a_acc: float = A_ACC, a_dec: float = A_DEC) -> dict:
    """Time-optimal trapezoid from speed ``v0`` (toward HOME) to 0 over ``d``.

    ``v0`` may be negative (moving away from HOME): a braking segment is
    prepended.  If ``v0`` is too large to stop at HOME (``v0^2 > 2*a_dec*d``)
    a pure-decel profile is returned; the P finish then closes the overshoot.
    """
    if d < 1e-6:
        return dict(case="trapezoid", v0=v0, v1=max(v0, 0.0), tb=0.0, vp=0.0,
                    ta=0.0, tc=0.0, td=0.0, T=0.0)
    if v0 < 0.0:
        tb = -v0 / a_dec
        db = v0 * v0 / (2.0 * a_dec)  # distance travelled while braking
        sub = plan_profile(d + db, 0.0, v_max, a_acc, a_dec)
        sub["tb"] += tb
        sub["T"] += tb
        sub["v0"] = v0      # keep the original (negative) v0 for the brake segment
        sub["v1"] = 0.0     # speed after the brake segment
        return sub
    # v0 >= 0
    vp = math.sqrt(max((2.0 * a_acc * d + v0 * v0) * a_dec / (a_acc + a_dec), 0.0))
    if vp < v0:  # cannot stop at HOME even with full decel
        td = v0 / a_dec
        return dict(case="decel", v0=v0, v1=v0, tb=0.0, vp=vp, ta=0.0, tc=0.0,
                    td=td, T=td)
    if vp > v_max:
        vp = v_max
        tc = (d - (vp * vp - v0 * v0) / (2.0 * a_acc) - vp * vp / (2.0 * a_dec)) / vp
        tc = max(tc, 0.0)
    else:
        tc = 0.0
    ta = (vp - v0) / a_acc
    td = vp / a_dec
    return dict(case="trapezoid", v0=v0, v1=v0, tb=0.0, vp=vp, ta=ta, tc=tc,
                td=td, T=ta + tc + td)


def profile_velocity(t: float, pl: dict, a_acc: float = A_ACC,
                     a_dec: float = A_DEC) -> float:
    if pl["case"] == "decel":
        return max(pl["v1"] - a_dec * t, 0.0)
    if t < pl["tb"]:  # braking toward 0 (velocity negative)
        return pl["v0"] + a_dec * t
    tt = t - pl["tb"]
    if tt < pl["ta"]:
        return min(pl["v1"] + a_acc * tt, pl["vp"])
    if tt < pl["ta"] + pl["tc"]:
        return pl["vp"]
    return max(pl["vp"] - a_dec * (tt - pl["ta"] - pl["tc"]), 0.0)


class ReturnController:
    """Straight-line trapezoid to HOME + net-facing align + exact hold."""

    def __init__(self) -> None:
        self.phase = "idle"
        self.t = 0.0
        self.plan = None
        self.p0 = None
        self.settle_left = 0.0

    # ------------------------------------------------------------------ plan
    def start(self, p, v, yaw: float) -> dict:
        p = np.asarray(p, dtype=np.float64)[:2]
        v = np.asarray(v, dtype=np.float64)[:2]
        self._settled = False
        if float(np.linalg.norm(v)) > 1.0:
            # The catch wheels are still spinning fast; command zero for a short
            # settle so wheel traction recovers, then plan from the fresh state.
            self.phase = "settle"
            self.settle_left = 0.4
            d = float(np.linalg.norm(HOME - p))
            return dict(distance=d, v0=float(v @ self._to_home_dir(p)), peak=0.0,
                        brake=0.0, t_accel=0.0, t_cruise=0.0, t_decel=0.0,
                        total=float("nan"), case="settle", phase="settle")
        return self._go(p, v, yaw)

    def _to_home_dir(self, p) -> np.ndarray:
        err = HOME - np.asarray(p, dtype=np.float64)[:2]
        d = float(np.linalg.norm(err))
        return err / d if d > 1e-6 else np.array([1.0, 0.0])

    def _go(self, p, v, yaw: float) -> dict:
        err = HOME - p
        d = float(np.linalg.norm(err))
        u = err / d if d > 1e-6 else np.array([1.0, 0.0])
        n = np.array([-u[1], u[0]])
        v0u = float(v @ u)
        # If the robot is still moving AWAY from HOME at the switch, do not
        # brake-and-reverse: with the catch wheels already spinning fast that
        # transient destabilises the wheel traction.  Command toward HOME from
        # the start and let the P finish absorb the short coast.
        self.plan = plan_profile(d, max(v0u, 0.0))
        self.u, self.n, self.d, self.p0 = u, n, d, p
        self.t = 0.0
        if d < ARRIVE_DIST and abs(wrap_angle(HOME_YAW - yaw)) < ALIGN_YAW:
            self.phase = "hold"
        else:
            self.phase = "travel"
        return dict(distance=d, v0=v0u, peak=self.plan["vp"], brake=self.plan["tb"],
                    t_accel=self.plan["ta"], t_cruise=self.plan["tc"],
                    t_decel=self.plan["td"], total=self.plan["T"],
                    case=self.plan["case"], phase=self.phase)

    # ------------------------------------------------------------------ step
    def step(self, p, v, yaw: float, dt: float, wz_meas: float = 0.0) -> tuple[float, float, float]:
        """Return the world command (vx, vy, wz).  ``wz_meas`` is the measured
        yaw rate used to damp the heading loop (the wheel IK's yaw gear
        over-drives the wheels, so an undamped P oscillates)."""
        p = np.asarray(p, dtype=np.float64)[:2]
        v = np.asarray(v, dtype=np.float64)[:2]
        if self.phase == "settle":
            self.settle_left -= dt
            if self.settle_left <= 0.0:
                self._go(p, v, yaw)
            else:
                return 0.0, 0.0, 0.0
        u, n = self.u, self.n
        err = HOME - p
        e = float(np.linalg.norm(err))
        e_n = float((p - self.p0) @ n)  # lateral offset from the straight line
        v_n = float(v @ n)
        err_yaw = wrap_angle(HOME_YAW - yaw)

        if self.phase == "travel":
            self.t += dt
            if self.t <= self.plan["T"]:
                v_long = profile_velocity(self.t, self.plan)
                v_lat = float(np.clip(-LAT_KP * e_n - LAT_KV * v_n,
                                       -LAT_V_CAP, LAT_V_CAP))
                vw = u * v_long + n * v_lat
            else:
                self.phase = "finish"
                vw = np.zeros(2)
            if self.phase == "travel" and e < ARRIVE_DIST and float(np.linalg.norm(v)) < ARRIVE_SPEED:
                self.phase = "finish"
                vw = np.zeros(2)
            wz = float(np.clip(0.8 * err_yaw - 0.6 * wz_meas, -WZ_MAX, WZ_MAX))
        elif self.phase == "finish":
            vw = np.clip(FINISH_KP * err - FINISH_KV * v, -FINISH_V_CAP, FINISH_V_CAP)
            wz = float(np.clip(0.8 * err_yaw - 0.6 * wz_meas, -WZ_MAX, WZ_MAX))
            if e < ARRIVE_DIST and float(np.linalg.norm(v)) < ARRIVE_SPEED:
                self.phase = "align"
        elif self.phase == "align":
            vw = np.clip(FINISH_KP * err - FINISH_KV * v, -0.4, 0.4)
            if e < 0.015 and float(np.linalg.norm(v)) < 0.08:
                vw = np.zeros(2)
            wz = float(np.clip(0.8 * err_yaw - 0.6 * wz_meas, -0.6, 0.6))
            if abs(err_yaw) < ALIGN_YAW and e < ARRIVE_DIST:
                self.phase = "hold"
        else:  # hold: dead stop, zero commands (no jitter)
            vw = np.zeros(2)
            wz = 0.0

        return float(vw[0]), float(vw[1]), float(wz)

    # --------------------------------------------------------------- action
    def to_action(self, vx_w: float, vy_w: float, wz: float, yaw: float) -> np.ndarray:
        """World command -> normalized [fwd, left, wz] WheelDriveAction."""
        c, s = math.cos(yaw), math.sin(yaw)
        vx_b = c * vx_w + s * vy_w        # base +x (left)
        vy_b = -s * vx_w + c * vy_w       # base +y
        fwd = -vy_b
        left = vx_b
        return np.array([fwd / FWD_FULL, left / LEFT_FULL, wz / WZ_FULL],
                        dtype=np.float32).clip(-1.0, 1.0)
