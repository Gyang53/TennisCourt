"""Task-owned Manager terms for the mecanum tennis-catch task.

The task is the raised-cage catch the MotrixLab line trained (serve 12-16 m/s,
first-bounce radius 0.5 m) ported onto UniLab's Manager runtime and the planar
base abstraction: three orthogonal velocity servos reproduce the measured drive
response, so mjwarp and every other backend see the same actuator.

Observation, reward, catch predicate and serve sampler follow the reference
implementation in ``MotrixLab/.../tennis_catch/tennis_catch.py`` and
``serve.py``; the 61-dim observation is 12 state channels, a 16-point ball path
and the episode age.
"""

from __future__ import annotations

import math
import pathlib
import weakref
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from unilab.envs.mdp.observations import root_body_view
from unilab.managers.action_manager import ActionTerm, ActionTermCfg
from unilab.managers.manager_base import ManagerTermBase
from unilab.managers.rng import ManagerRng
from unilab.managers.scene_entity_config import SceneEntityCfg
from unilab.utils.math import quat_apply_inverse

if TYPE_CHECKING:
    from unilab.managers.types import ManagerBasedRlEnv

# ---------------------------------------------------------------- constants
HOME = (-11.885, 0.0)
CAGE_HALF = 0.21
CAGE_LOW, CAGE_HIGH = 0.344, 0.704
CATCH_Z = 0.55
# the base is aimed at the ball's crossing at this height: higher than CATCH_Z so
# the ball clears the 0.16 m opening lip (target shifted ~0.2 m toward the net)
GOAL_Z = 0.66
VMAX = (4.0, 4.5, 3.0)
PLANAR_GAINS = (0.94, 0.93, 0.95)
ACCEL = (3.5, 2.5)
DECEL = (5.0, 5.0)
TRAJ_LEN = 240
TRAJ_POINTS = 16
# ball flight model (same constants as tennis_robot/ball_physics.py)
BALL_R = 0.0335
DRAG_K = 0.5 * 1.2 * 0.6 * math.pi * BALL_R**2 / 0.057
TANGENT_LOSS = 0.90
COR_A, COR_B, COR_MIN, COR_MAX = 0.83, 0.010, 0.45, 0.78
OBS_DIM = 12 + TRAJ_POINTS * 3 + 1
# collision ground box (the green court) and the limits the robot may not leave
GREEN_HALF = (14.885, 8.485)
BASELINE_MARGIN = 0.05
GREEN_MARGIN = 0.35
MAX_TILT_DEG = 55.0

ROBOT = SceneEntityCfg("robot")
BALL = SceneEntityCfg("ball")


# ------------------------------------------------------------------- state
class _CatchState:
    """Per-environment serve/path bookkeeping shared by the task's terms."""

    def __init__(self, env: ManagerBasedRlEnv):
        n, dev = env.num_envs, env.device
        self.traj = torch.zeros((n, TRAJ_LEN, 3), dtype=torch.float32, device=dev)
        self.age = torch.zeros((n,), dtype=torch.long, device=dev)
        self.prev_bz = torch.zeros((n,), dtype=torch.float32, device=dev)
        self.potential = torch.zeros((n,), dtype=torch.float32, device=dev)
        self.caught = torch.zeros((n,), dtype=torch.bool, device=dev)
        self.goal = torch.zeros((n, 2), dtype=torch.float32, device=dev)
        self.prev_goal_err = torch.zeros((n,), dtype=torch.float32, device=dev)
        self.goal_dist = torch.zeros((n,), dtype=torch.float32, device=dev)
        self.catch_t = torch.zeros((n,), dtype=torch.float32, device=dev)
        self.phase = torch.zeros((n,), dtype=torch.long, device=dev)   # 0 catch, 1 return
        self.hold = torch.zeros((n,), dtype=torch.long, device=dev)
        self.home_dist = torch.zeros((n,), dtype=torch.float32, device=dev)

    def reset_rows(
        self, env_ids: torch.Tensor, spawn: torch.Tensor, vel: torch.Tensor, *, smooth: bool = False
    ) -> None:
        self.traj[env_ids] = 0.0
        self.traj[env_ids, 0] = spawn
        self.age[env_ids] = 0
        self.prev_bz[env_ids] = spawn[:, 2]
        home = torch.tensor(HOME, dtype=torch.float32, device=spawn.device)
        goal, catch_t = analytic_catch(spawn, vel, z_enter=GOAL_Z)
        self.goal[env_ids] = goal
        self.catch_t[env_ids] = catch_t
        self.goal_dist[env_ids] = torch.linalg.norm(goal - home, dim=-1)
        self.prev_goal_err[env_ids] = torch.linalg.norm(goal - home, dim=-1)
        self.potential[env_ids] = -torch.clamp(
            torch.linalg.norm(spawn[:, :2] - home, dim=-1), max=12.0
        ) / 12.0
        self.caught[env_ids] = False
        self.phase[env_ids] = 0
        self.hold[env_ids] = 0


_STATES: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()


def catch_state(env: ManagerBasedRlEnv) -> _CatchState:
    state = _STATES.get(env)
    if state is None:
        state = _CatchState(env)
        _STATES[env] = state
    return state


def analytic_catch(
    spawn: torch.Tensor,
    vel: torch.Tensor,
    z_enter: float = CATCH_Z,
    dt: float = 0.002,
    v_eff: float = 3.6,
    t_react: float = 0.2,
    max_t: float = 4.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """First reachable entry into the cage window (drag + bounce, batched)."""
    device = spawn.device
    n = spawn.shape[0]
    pos = spawn.clone()
    v = vel.clone()
    goal = spawn[:, :2].clone()
    catch_t = torch.full((n,), 3.0, device=device)
    found = torch.zeros((n,), dtype=torch.bool, device=device)
    t = torch.zeros((n,), device=device)
    home = torch.tensor(HOME, dtype=torch.float32, device=device)
    steps = int(max_t / dt)
    for _ in range(steps):
        speed = torch.linalg.norm(v, dim=-1, keepdim=True)
        pos = pos + v * dt
        v = v + (torch.tensor([0.0, 0.0, -9.81], device=device) - DRAG_K * speed * v) * dt
        t = t + dt
        # ground bounce
        hit = pos[:, 2] <= BALL_R
        if hit.any():
            vn = -v[hit, 2]
            cor = torch.clamp(COR_A - COR_B * vn.abs(), COR_MIN, COR_MAX)
            v[hit, 2] = vn * cor
            v[hit, :2] = v[hit, :2] * TANGENT_LOSS
            pos[hit, 2] = BALL_R
        cross = (~found) & (pos[:, 2] <= z_enter)
        if cross.any():
            dist = torch.linalg.norm(pos[:, :2] - home, dim=-1)
            reach = torch.clamp(v_eff * torch.clamp(t - t_react, min=0.0), max=6.0)
            ok = cross & (dist <= reach)
            goal[ok] = pos[ok, :2]
            catch_t[ok] = t[ok]
            found |= ok
            if bool(found.all()):
                break
    return goal, catch_t


# ----------------------------------------------------------------- readers
def _probe_pose(env: ManagerBasedRlEnv) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Zero pose/velocity for the cold-path term-shape probe (no read plan yet)."""
    device = env.device
    n = env.num_envs
    pos = torch.zeros((n, 3), dtype=torch.float32, device=device)
    quat = torch.zeros((n, 4), dtype=torch.float32, device=device)
    quat[:, 0] = 1.0
    return pos, quat, torch.zeros((n, 3), dtype=torch.float32, device=device)


def _robot(env: ManagerBasedRlEnv):
    if env.scene.read_plan is None:
        return _probe_pose(env)
    _, view = root_body_view(env, ROBOT, "tennis_catch")
    return view.pos_w[:, 0, :], view.quat_w[:, 0, :], view.lin_vel_w[:, 0, :]


def _robot_ang_vel(env: ManagerBasedRlEnv) -> torch.Tensor:
    if env.scene.read_plan is None:
        return torch.zeros((env.num_envs, 3), dtype=torch.float32, device=env.device)
    _, view = root_body_view(env, ROBOT, "tennis_catch")
    return view.ang_vel_w[:, 0, :]


def _ball(env: ManagerBasedRlEnv):
    if env.scene.read_plan is None:
        pos, _, vel = _probe_pose(env)
        return pos, vel
    _, view = root_body_view(env, BALL, "tennis_catch")
    return view.pos_w[:, 0, :], view.lin_vel_w[:, 0, :]


def _yaw(quat: torch.Tensor) -> torch.Tensor:
    w, x, y, z = quat.unbind(-1)
    return torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def _wrong(env: ManagerBasedRlEnv) -> bool:
    """True when the observation write is a cold-path shape probe."""
    return env.scene.read_plan is None


# ------------------------------------------------------------------- serve
def sample_serves(
    rng: ManagerRng,
    n: int,
    device: torch.device,
    speed_range: tuple[float, float] = (12.0, 16.0),
    clearance_range: tuple[float, float] = (0.6, 1.0),
    aim: tuple[float, float] = (-4.9, 0.0),
    radius: float = 0.5,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Legal serves whose first bounce lands within ``radius`` of ``aim``.

    ``radius`` may be a scalar (fixed spread) or a ``(lo, hi)`` pair sampled
    per serve, so a training run sees the full range of landing spreads
    instead of one fixed tier.
    """
    spawn = torch.zeros((n, 3), dtype=torch.float32, device=device)
    vel = torch.zeros((n, 3), dtype=torch.float32, device=device)
    todo = torch.arange(n, device=device)
    gravity, ball_r, net_top = 9.81, 0.0335, 1.07
    radius_range = (
        None if isinstance(radius, (int, float)) else (float(radius[0]), float(radius[1]))
    )
    for _ in range(60):
        if todo.numel() == 0:
            break
        m = int(todo.numel())
        if radius_range is None:
            dx_frac = rng.uniform(-1.0, 1.0, (m,))
            dy_frac = rng.uniform(-1.0, 1.0, (m,))
            spread = float(radius)
        else:
            spread = rng.uniform(radius_range[0], radius_range[1], (m,))
            dx_frac = rng.uniform(-1.0, 1.0, (m,))
            dy_frac = rng.uniform(-1.0, 1.0, (m,))
        bx = torch.clamp(
            aim[0] + dx_frac * spread, -6.2, -1.2
        )
        by = torch.clamp(aim[1] + dy_frac * spread, -3.6, 3.6)
        side = torch.where(by >= 0.0, -1.0, 1.0)
        spawn_c = torch.stack(
            [
                11.885 + rng.uniform(0.2, 1.4, (m,)),
                side * rng.uniform(0.3, 3.8, (m,)),
                rng.uniform(2.0, 2.6, (m,)),
            ],
            dim=-1,
        )
        speed = rng.uniform(speed_range[0], speed_range[1], (m,))
        dx, dy = bx - spawn_c[:, 0], by - spawn_c[:, 1]
        length = torch.hypot(dx, dy)
        dz = ball_r - spawn_c[:, 2]
        disc = speed**4 - gravity * (gravity * length * length + 2.0 * dz * speed * speed)
        ok = disc >= 0.0
        ok &= spawn_c[:, 0] * dx < 0.0
        tan_t = torch.where(
            ok, (speed**2 - torch.sqrt(torch.clamp(disc, min=0.0))) / (gravity * length), 0.0
        )
        elev = torch.atan(tan_t)
        v0 = torch.stack(
            [
                speed * torch.cos(elev) * dx / length,
                speed * torch.cos(elev) * dy / length,
                speed * torch.sin(elev),
            ],
            dim=-1,
        )
        t_net = (0.0 - spawn_c[:, 0]) / v0[:, 0]
        z_net = spawn_c[:, 2] + v0[:, 2] * t_net - 0.5 * gravity * t_net**2
        clearance = z_net - net_top - ball_r
        ok &= clearance >= rng.uniform(clearance_range[0], clearance_range[1], (m,))
        keep = todo[ok]
        spawn[keep] = spawn_c[ok]
        vel[keep] = v0[ok]
        todo = todo[~ok]
    return spawn, vel


def ball_will_leave(spawn: torch.Tensor, vel: torch.Tensor, *,
                    horizon: float = 8.0, dt: float = 0.02) -> torch.Tensor:
    """Predict whether a serve's flight leaves the green court box.

    Replays the serve with the same quadratic drag and bounces; a ball that
    leaves the green ground can never be caught in-court, so the robot must
    not chase it.
    """
    pos = spawn.clone()
    v = vel.clone()
    n = pos.shape[0]
    left = torch.zeros(n, dtype=torch.bool, device=pos.device)
    done = torch.zeros(n, dtype=torch.bool, device=pos.device)
    for _ in range(int(horizon / dt)):
        v[:, 2] -= 9.81 * dt
        speed = torch.linalg.norm(v, dim=-1, keepdim=True)
        v = v - DRAG_K * speed * v * dt
        pos = pos + v * dt
        hit = pos[:, 2] < BALL_R
        if bool(hit.any()):
            pos[hit, 2] = BALL_R
            v[hit, 2] = v[hit, 2].abs() * 0.6
            v[hit, :2] *= TANGENT_LOSS
        left |= (pos[:, 0].abs() > GREEN_HALF[0]) | (pos[:, 1].abs() > GREEN_HALF[1])
        done |= left | (torch.linalg.norm(v, dim=-1) < 1.0)
        if bool(done.all()):
            break
    return left


# ---------------------------------------------------------------- reset
def reset_catch(env: ManagerBasedRlEnv, env_ids: torch.Tensor) -> None:
    """Place the robot at home and start a fresh serve for the selected rows."""
    if env_ids.numel() == 0:
        return
    device = env.device
    n = int(env_ids.numel())
    robot = env.scene["robot"]
    ball = env.scene["ball"]

    mask = env.event_term_mask_buffer.scatter(env_ids)
    joints = robot.joint_names
    n_all = env.num_envs
    zeros = torch.zeros((n_all, len(joints)), dtype=torch.float32, device=device)
    robot.write_joint_state_to_sim_mask(zeros, torch.zeros_like(zeros), mask)

    spawn, vel = sample_serves(env.rng, n, device)
    root = torch.zeros((n_all, 13), dtype=torch.float32, device=device)
    root[:, 3] = 1.0
    root[env_ids, :3] = spawn
    root[env_ids, 3] = 1.0
    root[env_ids, 7:10] = vel
    ball.write_root_state_tensor_to_sim(root, mask)

    catch_state(env).reset_rows(env_ids, spawn, vel, smooth=smooth)


# ------------------------------------------------------------ observations
def base_state(env: ManagerBasedRlEnv) -> torch.Tensor:
    """12 state channels: base offset/velocity, heading, ball relative state.

    During the return phase the ball is irrelevant, so its channels are zeroed.
    """
    robot_pos, robot_quat, robot_vel = _robot(env)
    ball_pos, ball_vel = _ball(env)
    yaw = _yaw(robot_quat)
    home = torch.tensor(HOME, dtype=torch.float32, device=env.device)
    state = catch_state(env)
    returning = (state.phase == 1).to(torch.float32).unsqueeze(-1)
    rel = (ball_pos - robot_pos) * (1.0 - returning)
    bvel = ball_vel * (1.0 - returning)
    return torch.cat(
        [
            (robot_pos[:, :2] - home) / 5.0,
            robot_vel[:, :2] / 5.0,
            torch.stack([torch.sin(yaw), torch.cos(yaw)], dim=-1),
            rel / 5.0,
            bvel / 20.0,
        ],
        dim=-1,
    )


class BallPathObservation(ManagerTermBase):
    """16 evenly spaced samples of the ball's path plus the episode age."""

    supports_reset_selection = True
    tensor_body_names = ("ball",)
    entity_name = "ball"

    def __init__(self, cfg, env: ManagerBasedRlEnv):
        super().__init__(env)
        self._frac = torch.linspace(0.0, 1.0, TRAJ_POINTS, device=env.device).view(1, -1)
        self._home = torch.tensor(HOME, dtype=torch.float32, device=env.device)

    def __call__(self, env: ManagerBasedRlEnv) -> torch.Tensor:
        state = catch_state(env)
        ball_pos, _ = _ball(env)
        if state.traj.shape[1] != TRAJ_LEN:
            raise RuntimeError("ball path buffer shape changed")
        rows = torch.arange(env.num_envs, device=env.device)
        age = torch.clamp(state.age + 1, max=TRAJ_LEN - 1)
        returning = (state.phase == 1).to(torch.float32)
        state.traj[rows, age] = ball_pos * (1.0 - returning).unsqueeze(-1)
        state.age = age
        index = torch.clamp((self._frac * age.unsqueeze(1)).long(), max=TRAJ_LEN - 1)
        path = state.traj[rows.unsqueeze(1), index]
        n = env.num_envs
        return torch.cat(
            [
                (path[..., :2] - self._home).reshape(n, TRAJ_POINTS * 2) / 5.0,
                path[..., 2].reshape(n, TRAJ_POINTS) / 3.0,
                (age.to(torch.float32) * env.cfg.ctrl_dt).unsqueeze(1) / 4.0,
            ],
            dim=-1,
        )

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        # The reset event owns the buffer; this keeps a direct manager reset safe.
        state = catch_state(self._env)
        if env_ids is None:
            rows = torch.arange(self._env.num_envs, device=self._env.device)
        elif isinstance(env_ids, slice):
            rows = torch.arange(self._env.num_envs, device=self._env.device)[env_ids]
        else:
            rows = env_ids.to(device=self._env.device, dtype=torch.long)
        state.age[rows] = 0


base_state.tensor_body_names = ("base",)
base_state.entity_name = "robot"


# ---------------------------------------------------------------- reward
class CatchReward(ManagerTermBase):
    """MotrixLab's catch reward: potential shaping, rim bonus, facing term."""

    def __init__(self, cfg, env: ManagerBasedRlEnv):
        super().__init__(env)
        self._cfg = cfg

    def __call__(
        self,
        env: ManagerBasedRlEnv,
        potential_scale: float = 0.25,
        crossing_bonus: float = 0.8,
        falling_penalty: float = 0.01,
        catch_reward: float = 1.0,
        out_penalty: float = 0.5,
        yaw_limit: float = math.radians(35.0),
        yaw_penalty: float = 0.002,
        yaw_home: float = 0.0,
        facing_scale: float = 0.001,
        action_rate_scale: float = 0.0,
        yaw_rate_scale: float = 0.0,
        catch_phase_seconds: float = 4.0,
        return_scale: float = 0.0,
        return_hold_scale: float = 0.0,
        return_tol: float = 0.12,
        return_heading_deg: float = 12.0,
        return_done_bonus: float = 0.0,
        return_hold_steps: int = 10,
        boundary_penalty: float = 0.0,
        boundary_baseline: bool = False,
        hold_penalty: float = 0.0,
        hold_dist: float = 0.5,
        goal_pull: float = 0.0,
        miss_penalty: float = 0.0,
    ) -> torch.Tensor:
        state = catch_state(env)
        robot_pos, robot_quat, robot_vel = _robot(env)
        ball_pos, ball_vel = _ball(env)
        robot_ang_vel = _robot_ang_vel(env)
        rel = quat_apply_inverse(robot_quat, ball_pos - robot_pos)
        dist = torch.linalg.norm(ball_pos[:, :2] - robot_pos[:, :2], dim=-1)
        n = env.num_envs
        dt = env.cfg.ctrl_dt
        p0 = state.phase == 0
        reward = torch.zeros((n,), dtype=torch.float32, device=env.device)

        # ---------------- catch phase ----------------
        potential = -torch.clamp(dist, max=12.0) / 12.0
        reward = reward + p0.float() * potential_scale * (potential - state.potential)
        state.potential = torch.where(p0, potential, state.potential)

        crossing = (state.prev_bz > CATCH_Z) & (ball_pos[:, 2] <= CATCH_Z) & (ball_vel[:, 2] < 0.0)
        reward = reward + p0.float() * crossing.float() * crossing_bonus * torch.clamp(
            1.0 - dist / 0.6, min=0.0
        )
        falling = (ball_pos[:, 2] < 1.0) & (ball_vel[:, 2] < 0.0)
        reward = reward - p0.float() * falling.float() * falling_penalty * torch.clamp(dist, max=3.0)

        inside = (
            (rel[:, 0].abs() < CAGE_HALF)
            & (rel[:, 1].abs() < CAGE_HALF)
            & (rel[:, 2] > CAGE_LOW)
            & (rel[:, 2] < CAGE_HIGH)
        )
        caught_now = inside & ~state.caught & p0
        state.caught = state.caught | inside
        reward = reward + p0.float() * caught_now.float() * catch_reward

        out = (ball_pos[:, 1].abs() > 9.0) | (ball_pos[:, 0] < -15.0) | (ball_pos[:, 0] > 15.0)
        out_now = out & ~caught_now & p0
        reward = reward - p0.float() * out_now.float() * out_penalty

        yaw = _yaw(robot_quat)
        offset = torch.remainder(yaw - yaw_home + math.pi, 2.0 * math.pi) - math.pi
        reward = reward - p0.float() * yaw_penalty * torch.clamp(offset.abs() - yaw_limit, min=0.0)

        bearing = torch.atan2(rel[:, 1], rel[:, 0])
        misalign = torch.remainder(bearing + math.pi / 2.0 + math.pi, 2.0 * math.pi) - math.pi
        reward = reward + p0.float() * facing_scale * torch.cos(misalign)

        # ---------------- pull to the forward catch point ----------------
        if goal_pull > 0.0:
            # the goal is the ball's crossing at GOAL_Z (in front of the lip):
            # shaping toward it moves the base forward instead of under the ball
            goal_err = torch.linalg.norm(robot_pos[:, :2] - state.goal, dim=-1)
            reward = reward + p0.float() * goal_pull * (state.prev_goal_err - goal_err)
            state.prev_goal_err = torch.where(p0, goal_err, state.prev_goal_err)

        # ---------------- phase switch: ball episode over -> go home ----------------
        time_switch = p0 & (state.age.to(torch.float32) * dt >= catch_phase_seconds)
        switch = caught_now | out_now | time_switch
        reward = reward - p0.float() * miss_penalty * (p0 & switch & ~state.caught).float()
        state.phase = torch.where(p0 & switch, torch.ones_like(state.phase), state.phase)

        # ---------------- return phase ----------------
        home = torch.tensor(HOME, dtype=torch.float32, device=env.device)
        home_dist = torch.linalg.norm(robot_pos[:, :2] - home, dim=-1)
        heading_err = offset.abs()
        ret = state.phase == 1
        if return_scale > 0.0:
            reward = reward + ret.float() * return_scale * (state.home_dist - home_dist)
        near = ret & (home_dist < return_tol) & (heading_err < math.radians(return_heading_deg))
        state.hold = torch.where(near, state.hold + 1, torch.zeros_like(state.hold))
        if return_done_bonus > 0.0:
            done_now = ret & (state.hold == return_hold_steps)
            reward = reward + done_now.float() * return_done_bonus
        if return_hold_scale > 0.0:
            reward = reward - ret.float() * near.float() * return_hold_scale * torch.linalg.norm(
                robot_vel[:, :2], dim=-1
            )
        state.home_dist = home_dist

        # ---------------- court boundary (catch phase only) ----------------
        if boundary_penalty > 0.0:
            # the baseline only counts when the task forbids crossing it; otherwise
            # catching behind the baseline (the only reachable fast-serve point)
            # would be penalised every step
            past = torch.clamp(HOME[0] - robot_pos[:, 0], min=0.0)
            if not boundary_baseline:
                past = torch.zeros_like(past)
            gx = torch.clamp(robot_pos[:, 0].abs() - (GREEN_HALF[0] - 0.5), min=0.0)
            gy = torch.clamp(robot_pos[:, 1].abs() - (GREEN_HALF[1] - 0.5), min=0.0)
            reward = reward - p0.float() * boundary_penalty * (past + gx + gy)

        # ---------------- settle at the catch point (catch phase only) ----------------
        if hold_penalty > 0.0:
            # once the ball is right above the cage the base must stop adjusting:
            # penalise base speed instead of chasing the ball's exact (x, y)
            over_cage = (
                (dist < hold_dist)
                & (ball_pos[:, 2] > CAGE_LOW + 0.15)
                & (ball_pos[:, 2] < CAGE_HIGH + 0.30)
            )
            reward = reward - p0.float() * over_cage.float() * hold_penalty * torch.linalg.norm(
                robot_vel[:, :2], dim=-1
            )

        # ---------------- command smoothness ----------------
        if action_rate_scale > 0.0:
            delta = env.action_manager.action - env.action_manager.prev_action
            reward = reward - action_rate_scale * (delta * delta).mean(dim=-1)
        if yaw_rate_scale > 0.0:
            reward = reward - yaw_rate_scale * robot_ang_vel[:, 2].abs()

        state.prev_bz = ball_pos[:, 2].clone()
        return reward


def return_complete(env: ManagerBasedRlEnv, hold_steps: int = 20) -> torch.Tensor:
    state = catch_state(env)
    return (state.phase == 1) & (state.hold >= hold_steps)


def robot_out_of_bounds(
    env: ManagerBasedRlEnv,
    baseline_margin: float = BASELINE_MARGIN,
    green_margin: float = GREEN_MARGIN,
    max_tilt_deg: float = MAX_TILT_DEG,
    enforce_baseline: bool = False,
) -> torch.Tensor:
    """Fail the episode when the base leaves the green ground box or tips over;
    with ``enforce_baseline`` it also fails once the base crosses the baseline
    during the catch phase (the fast tier must intercept in front of it)."""
    pos, quat, _ = _robot(env)
    state = catch_state(env)
    behind = torch.zeros_like(state.phase, dtype=torch.bool)
    if enforce_baseline:
        behind = (state.phase == 0) & (pos[:, 0] < HOME[0] - baseline_margin)
    edge = (
        (pos[:, 0].abs() > GREEN_HALF[0] - green_margin)
        | (pos[:, 1].abs() > GREEN_HALF[1] - green_margin)
    )
    up_z = 1.0 - 2.0 * (quat[:, 1] ** 2 + quat[:, 2] ** 2)
    tipped = up_z < math.cos(math.radians(max_tilt_deg))
    return behind | edge | tipped


def ball_left_court(env: ManagerBasedRlEnv, margin: float = 0.0) -> torch.Tensor:
    pos, _ = _ball(env)
    return (
        (pos[:, 0].abs() > GREEN_HALF[0] - margin)
        | (pos[:, 1].abs() > GREEN_HALF[1] - margin)
    )


# ------------------------------------------------------------ terminations
def is_caught(env: ManagerBasedRlEnv) -> torch.Tensor:
    robot_pos, robot_quat, _ = _robot(env)
    ball_pos, _ = _ball(env)
    rel = quat_apply_inverse(robot_quat, ball_pos - robot_pos)
    return (
        (rel[:, 0].abs() < CAGE_HALF)
        & (rel[:, 1].abs() < CAGE_HALF)
        & (rel[:, 2] > CAGE_LOW)
        & (rel[:, 2] < CAGE_HIGH)
    )


def is_out(env: ManagerBasedRlEnv) -> torch.Tensor:
    ball_pos, _ = _ball(env)
    return (ball_pos[:, 1].abs() > 9.0) | (ball_pos[:, 0] < -15.0) | (ball_pos[:, 0] > 15.0)


# ------------------------------------------------------- wheel variant
WHEEL_JOINTS = ("FL_wheel_joint", "FR_wheel_joint", "RL_wheel_joint", "RR_wheel_joint")
DRIVE_ACTUATORS = ("FL_drive", "FR_drive", "RL_drive", "RR_drive")


_POSTCATCH = None


def _postcatch_states():
    global _POSTCATCH
    if _POSTCATCH is None:
        import numpy as _np

        path = pathlib.Path("/tmp/postcatch_states.npz")
        _POSTCATCH = torch.tensor(_np.load(path)["states"]) if path.exists() else False
    return _POSTCATCH


def reset_return_only(env: ManagerBasedRlEnv, env_ids: torch.Tensor, radius: float = 4.5) -> None:
    """Return-policy training: start away from home, ball parked, phase already 'return'."""
    if env_ids.numel() == 0:
        return
    device = env.device
    n_all = env.num_envs
    mask = env.event_term_mask_buffer.scatter(env_ids)
    n = int(env_ids.numel())
    robot = env.scene["robot"]
    ball = env.scene["ball"]
    rng = env.rng
    data = _postcatch_states()
    if data is not False and len(data) > 0:
        pick = torch.randint(0, len(data), (n,), device=device)
        st13 = data.to(device)[pick]
        root = torch.zeros((n_all, 13), dtype=torch.float32, device=device)
        root[:, 3] = 1.0
        root[env_ids] = st13
        home_dist = torch.linalg.norm(
            st13[:, :2] - torch.tensor(HOME, dtype=torch.float32, device=device), dim=-1
        )
    else:
        rng = env.rng
        ang = rng.uniform(0.0, 2.0 * math.pi, (n,))
        rad = rng.uniform(0.4, radius, (n,))
        off = torch.stack([torch.cos(ang) * rad, torch.sin(ang) * rad], dim=-1)
        yaw0 = math.pi / 2.0 + rng.uniform(-1.0, 1.0, (n,))
        root = torch.zeros((n_all, 13), dtype=torch.float32, device=device)
        root[:, 3] = 1.0
        pos = torch.tensor(HOME + (0.1555,), dtype=torch.float32, device=device).unsqueeze(0) + torch.cat(
            [off, torch.zeros((n, 1), dtype=torch.float32, device=device)], dim=-1
        )
        root[env_ids, :3] = pos
        root[env_ids, 3] = torch.cos(yaw0 / 2.0)
        root[env_ids, 6] = torch.sin(yaw0 / 2.0)
        vel_xy = rng.uniform(-1.5, 1.5, (n, 2))
        root[env_ids, 7] = vel_xy[:, 0]
        root[env_ids, 8] = vel_xy[:, 1]
        root[env_ids, 12] = rng.uniform(-0.5, 0.5, (n,))
        home_dist = torch.linalg.norm(off, dim=-1)
    robot.write_root_state_tensor_to_sim(root, mask)
    zeros = torch.zeros((n_all, len(robot.joint_names)), dtype=torch.float32, device=device)
    robot.write_joint_state_to_sim_mask(zeros, zeros, mask)
    # park the ball far away so the observation's ball channels are irrelevant
    ball_root = torch.zeros((n_all, 13), dtype=torch.float32, device=device)
    ball_root[:, 3] = 1.0
    ball_root[env_ids, :3] = torch.tensor([0.0, 20.0, 5.0], device=device)
    ball.write_root_state_tensor_to_sim(ball_root, mask)
    st = catch_state(env)
    st.reset_rows(env_ids, torch.zeros((n, 3), device=device), torch.zeros((n, 3), device=device),
                  smooth=False)
    st.phase[env_ids] = 1
    st.home_dist[env_ids] = home_dist


def reset_ball_serve(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor,
    speed_range: tuple[float, float] = (12.0, 16.0),
    radius: float = 0.5,
    aim: tuple[float, float] = (-6.2, 0.0),
) -> None:
    """Serve a new ball; the robot is NOT teleported (it returns home by command)."""
    if env_ids.numel() == 0:
        return
    device = env.device
    n_all = env.num_envs
    mask = env.event_term_mask_buffer.scatter(env_ids)
    ball = env.scene["ball"]
    spawn, vel = sample_serves(
        env.rng, int(env_ids.numel()), device, speed_range=speed_range, radius=radius, aim=aim
    )
    root = torch.zeros((n_all, 13), dtype=torch.float32, device=device)
    root[:, 3] = 1.0
    root[env_ids, :3] = spawn
    root[env_ids, 7:10] = vel
    ball.write_root_state_tensor_to_sim(root, mask)
    # safety fallback: only rows whose return-home failed are placed back at home;
    # a successful episode leaves the robot where it drove itself (at home)
    failed = ~return_complete(env)[env_ids]
    if bool(failed.any()):
        robot = env.scene["robot"]
        # keep the current pose for rows that returned, place only failures at home
        if env.scene.read_plan is not None and not env.scene.read_plan.ready:
            env.scene.read_plan.refresh()
        pos, quat, lin = _robot(env)
        ang = _robot_ang_vel(env)
        root_all = torch.zeros((n_all, 13), dtype=torch.float32, device=device)
        root_all[:, :3] = pos
        root_all[:, 3:7] = quat
        root_all[:, 7:10] = lin
        root_all[:, 10:13] = ang
        bad = env_ids[failed]
        root_all[bad, :3] = torch.tensor(HOME + (0.1555,), dtype=torch.float32, device=device)
        root_all[bad, 3:7] = torch.tensor(
            [math.cos(math.pi / 4.0), 0.0, 0.0, math.sin(math.pi / 4.0)],
            dtype=torch.float32, device=device,
        )
        root_all[bad, 7:] = 0.0
        robot.write_root_state_tensor_to_sim(root_all, mask)
        zeros = torch.zeros((n_all, len(robot.joint_names)), dtype=torch.float32, device=device)
        robot.write_joint_state_to_sim_mask(zeros, zeros, mask)
    catch_state(env).reset_rows(env_ids, spawn, vel, smooth=False)


def reset_catch_wheel(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor,
    speed_range: tuple[float, float] = (12.0, 16.0),
    radius: float = 0.5,
    aim: tuple[float, float] = (-4.9, 0.0),
    smooth: bool = False,
) -> None:
    """Wheel-model reset: park the mecanum base at home and serve the ball."""
    if env_ids.numel() == 0:
        return
    device = env.device
    n_all = env.num_envs
    mask = env.event_term_mask_buffer.scatter(env_ids)
    robot = env.scene["robot"]
    ball = env.scene["ball"]

    # home heading faces the incoming serve: the cage opening (body -y) points
    # at the court, so the policy only needs small aiming corrections
    root = torch.zeros((n_all, 13), dtype=torch.float32, device=device)
    root[:, 3] = math.cos(math.pi / 4.0)
    root[:, 6] = math.sin(math.pi / 4.0)
    root[env_ids, :3] = torch.tensor(HOME + (0.1555,), dtype=torch.float32, device=device)
    robot.write_root_state_tensor_to_sim(root, mask)

    zeros = torch.zeros((n_all, len(robot.joint_names)), dtype=torch.float32, device=device)
    robot.write_joint_state_to_sim_mask(zeros, torch.zeros_like(zeros), mask)

    spawn, vel = sample_serves(env.rng, int(env_ids.numel()), device,
                               speed_range=speed_range, radius=radius, aim=aim)
    ball_root = torch.zeros((n_all, 13), dtype=torch.float32, device=device)
    ball_root[:, 3] = 1.0
    ball_root[env_ids, :3] = spawn
    ball_root[env_ids, 7:10] = vel
    ball.write_root_state_tensor_to_sim(ball_root, mask)

    catch_state(env).reset_rows(env_ids, spawn, vel, smooth=smooth)


@dataclass(kw_only=True)
class WheelDriveActionCfg(ActionTermCfg):
    """Vehicle-frame command mapped through the mecanum inverse kinematics."""

    joint_names: tuple[str, ...]
    vmax: tuple[float, float, float] = VMAX
    gains: tuple[float, float, float] = PLANAR_GAINS
    accel: tuple[float, float] = ACCEL
    decel: tuple[float, float] = DECEL
    wheel_slew: float = 10.0
    wheel_max: float = 60.0
    yaw_accel: float = 3.0

    def build(self, env: ManagerBasedRlEnv) -> "WheelDriveAction":
        return WheelDriveAction(self, env)


class WheelDriveAction(ActionTerm):
    """Ramp, inverse kinematics and the measured wheel-speed slew."""

    tensor_body_names = ("base",)

    def __init__(self, cfg: WheelDriveActionCfg, env: ManagerBasedRlEnv):
        super().__init__(cfg, env)
        joint_ids, _ = self._entity.find_joints(cfg.joint_names)
        self._joint_ids = tuple(joint_ids)
        self._raw = torch.zeros((env.num_envs, 3), dtype=torch.float32, device=env.device)
        self._v_cmd = torch.zeros((env.num_envs, 2), dtype=torch.float32, device=env.device)
        self._wheel_ref = torch.zeros((env.num_envs, 4), dtype=torch.float32, device=env.device)
        self._wz = torch.zeros((env.num_envs,), dtype=torch.float32, device=env.device)
        self._yaw_accel = float(cfg.yaw_accel)
        self._vmax = torch.tensor(cfg.vmax, dtype=torch.float32, device=env.device)
        self._gains = torch.tensor(cfg.gains, dtype=torch.float32, device=env.device)
        self._accel = torch.tensor(cfg.accel, dtype=torch.float32, device=env.device)
        self._decel = torch.tensor(cfg.decel, dtype=torch.float32, device=env.device)
        self._slew = float(cfg.wheel_slew)
        self._wheel_max = float(cfg.wheel_max)
        self._gear = torch.tensor(
            [0.09958, 0.09712, 0.18613], dtype=torch.float32, device=env.device
        )

    @property
    def action_dim(self) -> int:
        return 3

    @property
    def raw_action(self) -> torch.Tensor:
        return self._raw

    def process_actions(self, actions: torch.Tensor) -> None:
        if actions.shape != self._raw.shape:
            raise ValueError(f"expected action shape {tuple(self._raw.shape)}, got {tuple(actions.shape)}")
        if actions.dtype != torch.float32 or actions.device != self._raw.device:
            raise TypeError("wheel drive actions must be float32 on the env device")
        self._raw.copy_(actions)
        self._action_finite_valid.copy_(torch.isfinite(actions).all())

    def validate_actions(self) -> None:
        if not getattr(self._env, "_defer_finite_validation", False):
            self.publish_validation_verdict()

    def apply_actions(self) -> None:
        act = torch.clamp(self._raw, -1.0, 1.0)
        target = act[:, :2] * self._vmax[:2]
        rate = torch.where(target.abs() > self._v_cmd.abs(), self._accel, self._decel) * self._env.cfg.ctrl_dt
        self._v_cmd += torch.clamp(target - self._v_cmd, min=-rate, max=rate)

        fwd = self._v_cmd[:, 0] * self._gains[0]
        left = self._v_cmd[:, 1] * self._gains[1]
        # vehicle (forward, left) -> base frame at the task heading: (left, -forward)
        vx_b, vy_b = left, -fwd
        c = -vx_b / self._gear[0]
        l = vy_b / self._gear[1]
        y = act[:, 2] * self._vmax[2] * self._gains[2] / self._gear[2]
        wz_target = act[:, 2] * self._vmax[2] * self._gains[2]
        rate_yaw = self._yaw_accel * self._env.cfg.ctrl_dt
        self._wz += torch.clamp(wz_target - self._wz, min=-rate_yaw, max=rate_yaw)
        y = self._wz / self._gear[2]
        wheels = torch.stack([c + l + y, c - l - y, c - l + y, c + l - y], dim=-1)
        self._wheel_ref += torch.clamp(wheels - self._wheel_ref, min=-self._slew, max=self._slew)
        ctrl = torch.clamp(self._wheel_ref, -self._wheel_max, self._wheel_max)
        self._entity.set_joint_velocity_target(ctrl, joint_ids=self._joint_ids)

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        if env_ids is None:
            self._raw.zero_()
            self._v_cmd.zero_()
            self._wheel_ref.zero_()
            self._wz.zero_()
            return
        self._raw[env_ids] = 0.0
        self._v_cmd[env_ids] = 0.0
        self._wheel_ref[env_ids] = 0.0
        self._wz[env_ids] = 0.0


# ------------------------------------------------------- four-wheel variant
@dataclass(kw_only=True)
class FourWheelActionCfg(ActionTermCfg):
    """Raw policy output: one normalized velocity target per wheel."""

    joint_names: tuple[str, ...]
    wheel_max: float = 60.0
    wheel_slew: float = 10.0

    def build(self, env: ManagerBasedRlEnv) -> "FourWheelAction":
        return FourWheelAction(self, env)


class FourWheelAction(ActionTerm):
    """Drive the four wheel velocity servos directly (no inverse kinematics)."""

    def __init__(self, cfg: FourWheelActionCfg, env: ManagerBasedRlEnv):
        super().__init__(cfg, env)
        joint_ids, _ = self._entity.find_joints(cfg.joint_names)
        self._joint_ids = tuple(joint_ids)
        self._raw = torch.zeros((env.num_envs, 4), dtype=torch.float32, device=env.device)
        self._ref = torch.zeros((env.num_envs, 4), dtype=torch.float32, device=env.device)
        self._wheel_max = float(cfg.wheel_max)
        self._slew = float(cfg.wheel_slew)

    @property
    def action_dim(self) -> int:
        return 4

    @property
    def raw_action(self) -> torch.Tensor:
        return self._raw

    def process_actions(self, actions: torch.Tensor) -> None:
        if actions.shape != self._raw.shape:
            raise ValueError(f"expected action shape {tuple(self._raw.shape)}, got {tuple(actions.shape)}")
        if actions.dtype != torch.float32 or actions.device != self._raw.device:
            raise TypeError("four-wheel actions must be float32 on the env device")
        self._raw.copy_(actions)
        self._action_finite_valid.copy_(torch.isfinite(actions).all())

    def validate_actions(self) -> None:
        if not getattr(self._env, "_defer_finite_validation", False):
            self.publish_validation_verdict()

    def apply_actions(self) -> None:
        target = torch.clamp(self._raw, -1.0, 1.0) * self._wheel_max
        slew = self._slew
        if slew > 0.0:
            target = self._ref + torch.clamp(target - self._ref, min=-slew, max=slew)
        self._ref.copy_(target)
        self._entity.set_joint_velocity_target(target, joint_ids=self._joint_ids)

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        if env_ids is None:
            self._raw.zero_()
            self._ref.zero_()
            return
        self._raw[env_ids] = 0.0
        self._ref[env_ids] = 0.0


# ---------------------------------------------------------------- action
@dataclass(kw_only=True)
class PlanarDriveActionCfg(ActionTermCfg):
    """Vehicle-frame (forward, left, yaw) command for the planar base."""

    joint_names: tuple[str, ...]
    vmax: tuple[float, float, float] = VMAX
    gains: tuple[float, float, float] = PLANAR_GAINS
    accel: tuple[float, float] = ACCEL
    decel: tuple[float, float] = DECEL

    def build(self, env: ManagerBasedRlEnv) -> "PlanarDriveAction":
        return PlanarDriveAction(self, env)


class PlanarDriveAction(ActionTerm):
    """Ramp the command, rotate it into the base heading, drive the three servos."""

    uses_tensor_state_packet = True
    tensor_body_names = ("base",)

    def __init__(self, cfg: PlanarDriveActionCfg, env: ManagerBasedRlEnv):
        super().__init__(cfg, env)
        joint_ids, _ = self._entity.find_joints(cfg.joint_names)
        self._joint_ids = tuple(joint_ids)
        self._raw = torch.zeros((env.num_envs, 3), dtype=torch.float32, device=env.device)
        self._v_cmd = torch.zeros((env.num_envs, 2), dtype=torch.float32, device=env.device)
        self._vmax = torch.tensor(cfg.vmax, dtype=torch.float32, device=env.device)
        self._gains = torch.tensor(cfg.gains, dtype=torch.float32, device=env.device)
        self._accel = torch.tensor(cfg.accel, dtype=torch.float32, device=env.device)
        self._decel = torch.tensor(cfg.decel, dtype=torch.float32, device=env.device)

    @property
    def action_dim(self) -> int:
        return 3

    @property
    def raw_action(self) -> torch.Tensor:
        return self._raw

    def process_actions(self, actions: torch.Tensor) -> None:
        if actions.shape != self._raw.shape:
            raise ValueError(f"expected action shape {tuple(self._raw.shape)}, got {tuple(actions.shape)}")
        if actions.dtype != torch.float32 or actions.device != self._raw.device:
            raise TypeError("planar drive actions must be float32 on the env device")
        self._raw.copy_(actions)
        self._action_finite_valid.copy_(torch.isfinite(actions).all())

    def validate_actions(self) -> None:
        if not getattr(self._env, "_defer_finite_validation", False):
            self.publish_validation_verdict()

    def apply_actions(self) -> None:
        device = self._raw.device
        target = torch.clamp(self._raw[:, :2], -1.0, 1.0) * self._vmax[:2]
        rate = torch.where(target.abs() > self._v_cmd.abs(), self._accel, self._decel) * self._env.cfg.ctrl_dt
        self._v_cmd += torch.clamp(target - self._v_cmd, min=-rate, max=rate)

        _, quat, _ = _robot(self._env)
        yaw = _yaw(quat)
        fwd = self._v_cmd[:, 0] * self._gains[0]
        left = self._v_cmd[:, 1] * self._gains[1]
        vx = fwd * torch.sin(yaw) + left * torch.cos(yaw)
        vy = -fwd * torch.cos(yaw) + left * torch.sin(yaw)
        wz = torch.clamp(self._raw[:, 2], -1.0, 1.0) * self._vmax[2] * self._gains[2]
        ctrl = torch.stack([vx, vy, wz], dim=-1).to(dtype=torch.float32, device=device)
        self._entity.set_joint_velocity_target(ctrl, joint_ids=self._joint_ids)

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        if env_ids is None:
            self._raw.zero_()
            self._v_cmd.zero_()
            return
        self._raw[env_ids] = 0.0
        self._v_cmd[env_ids] = 0.0
