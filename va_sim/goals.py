"""Teacher interception goals rebuilt from the recorded 12-d observation.

``collect.py`` drives with ``online_teacher._teacher_action`` towards the first
reachable cage-band crossing that ``predict_targets`` finds in the live ball
state, and the demo action is a PD on that point.  The 12-d obs
(``catch_tasks.manager_terms.base_state``) carries enough of that state to
rebuild the goal of every recorded step exactly::

    robot_xy = HOME + 5 * obs[0:2]
    ball     = (robot_xy, BASE_Z) + 5 * obs[6:9]     # world-frame relative, not body
    ball_vel = 20 * obs[9:12]

so a goal head can be trained on the stored episodes without recollecting a
single frame.  ``base_state`` stores the *world* ball-minus-robot position and
only the robot's xy, so the ball z needs the base height the whole dataset
sits at (``BASE_Z``); with it the rebuilt teacher action is bit-identical to
the stored one (verified on the collected episodes, |delta| = 0.0000).

Goal rows: ``(x, y, t_abs)`` with ``x, y`` clipped to ``SAFE`` like the demo,
``t_abs`` the absolute crossing time on the control grid, and ``ok`` the
``predict_targets`` status.  The dataset sets ``ok`` for every recorded step
(the first crossing is predicted from the serve), so it doubles as the
validity label of the goal head.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
for _p in (REPO, REPO / "eval"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import online_teacher as ot  # noqa: E402

DT = float(ot.DT)
BASE_Z = float(ot.BASE_Z)
HOME = np.asarray(ot.HOME, dtype=np.float64)

#: the published teacher model (API_NOTES section 2), same as collect/eval
BALL_MODEL = dict(kind="component", drag_k=0.02123, cor_a=0.744, cor_b=0.0,
                  tangent_x=1.0, tangent_y=0.859)
#: the deployment band (middle of the cage, 0.18 m of vertical slack) and the
#: court-edge clamp, both exactly as ``collect.py`` computes them
MID_BAND = (ot.CAGE_LOW + 0.12, ot.CAGE_HIGH - 0.12)
SAFE = np.array([ot.ROBOT_HALF[0] - 0.35, ot.ROBOT_HALF[1] - 0.75])

#: goal head targets are stored as ``(goal - GOAL_MID) / GOAL_SCALE``
GOAL_MID = (float(HOME[0]), 0.0, 0.0)
GOAL_SCALE = (5.0, 5.0, 4.0)


def ball_model() -> "ot.BallModel":
    return ot.BallModel(**BALL_MODEL)


def from_state(state: np.ndarray, model: "ot.BallModel | None" = None,
               robot_z: float = BASE_Z) -> tuple[np.ndarray, np.ndarray]:
    """``(n, 12)`` recorded obs -> goals ``(n, 3)`` and ``ok`` ``(n,)``.

    Row ``k`` is the goal the teacher aimed at in recorded step ``k`` (age
    ``k * DT``), i.e. the setpoint of the stored action of that step.
    """
    state = np.asarray(state, dtype=np.float32)
    if state.ndim != 2 or state.shape[1] < 12:
        raise ValueError(f"state must be (n, >=12), got {state.shape}")
    if model is None:
        model = ball_model()
    n = state.shape[0]
    robot = np.concatenate([HOME + 5.0 * state[:, 0:2],
                            np.full((n, 1), robot_z, dtype=np.float64)], axis=1)
    ball = robot + 5.0 * state[:, 6:9]
    ball_vel = 20.0 * state[:, 9:12]
    age = np.arange(n, dtype=np.float64) * DT
    pred, ok = ot.predict_targets(ball, ball_vel, age, model, band=MID_BAND)
    goals = np.concatenate([np.clip(pred[:, :2], -SAFE, SAFE), pred[:, 2:3]], axis=1)
    return goals.astype(np.float32), ok
