"""Model-based teacher baseline for the UniLab narrow fast catch tier.

Method: record -> replay ("the same serve twice").

Pass 1 (record).  The env serves a fixed pool with the base parked far from the
ball's flight path; zero actions keep it there, so the recorded ball trajectory
is untouched.  Park is written inside the reset transaction (Manager entity
writes are only legal there).  For each serve we keep the first sample whose
height enters the raised cage band (body-frame rel_z in [CAGE_LOW, CAGE_HIGH])
and whose planar spot is reachable from home within the stock velocity envelope
(triangular speed/accel profile with a 0.2 s reaction delay).

Pass 2 (replay).  A fresh env gets the same fixed pool in the same order.  A
velocity-feedback teacher drives each base to its recorded (x, y, t) and turns
the cage mouth (body -Y) toward the ball's incoming velocity.  Catches are read
from the ``caught`` termination flag, one outcome per fixed serve.

``sample_serves``/``reset_catch_wheel`` are patched before env construction
(copy of ``install_fixed_serves`` from eval/eval_unilab_sac.py) so resets hand
out a seeded, repeatable serve instead of a fresh sample.

The headline number is the **cold** rate.  The env is not cold-start clean:
``reset_catch_wheel`` zeroes only the four declared wheel joints, so the 36
roller joints keep spinning after the first episode and multi-round evaluation
inflates the catch rate.  Cold mode therefore uses a fresh env per batch with
exactly one scored episode per row (``count == envs``), a fixed ``cfg.seed``,
and zeroed episode counters right after ``init_state`` so round 1 is not
truncated.  Independent batches (different serve-pool seeds) are aggregated.
The multi-round number is printed separately for reference only.

    PYTHONNOUSERSITE=1 /home/yangg/data/miniforge3/envs/ms/bin/python eval/teacher_baseline.py

Two drive envelopes are evaluated on the same serves: the stock one and the
raised one (vmax 5.0/5.5/3.6, accel 8, decel 6, yaw_accel 4.5).
"""

from __future__ import annotations

import argparse
import os
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf

REPO = Path(__file__).resolve().parents[1]
def _unilab_conf() -> Path:
    """UniLab's SAC config dir: ``$UNILAB_CONF``, the installed package, or the dev tree."""
    env = os.environ.get("UNILAB_CONF")
    if env:
        return Path(env)
    try:
        import unilab

        p = Path(unilab.__file__).resolve().parent / "conf" / "sac"
        if p.is_dir():
            return p
    except Exception:
        pass
    return Path("/home/yangg/data/dev/UniLab/src/unilab/conf/sac")


UNILAB_CONF = _unilab_conf()

# The task config points its terms at the repo-vendored ``catch_tasks`` module.
sys.path.insert(0, str(REPO))

HOME = (-11.885, 0.0)
BASE_Z = 0.1555
CAGE_LOW, CAGE_HIGH = 0.344, 0.704          # body frame, relative to the base origin
ROBOT_HALF = (14.535, 8.135)                # green court minus the 0.35 m safety margin
PARK = (-2.0, -7.0, BASE_Z)                 # far from every serve path
DT = 0.02
REACTION = 0.2                              # [s] before the base may start moving
ARRIVE_LEAD = 0.10                          # [s] parked before the crossing
GAIN = 8.0
DAMP = 0.5
YAW_GAIN = 2.5
LATERAL_V, STOCK_ACCEL = 4.0, 3.5           # stock reach envelope (v, a)
LATERAL_V_HI, ACCEL_HI = 4.5, 2.5           # fallback envelope if no stock target


def compose_cfg(task: str):
    from hydra import compose, initialize_config_dir

    with initialize_config_dir(config_dir=str(UNILAB_CONF), version_base="1.3"):
        return compose(
            config_name="config",
            overrides=[f"task={task}", f"hydra.searchpath=[file://{REPO}/unilab_conf/sac]"],
        )


def reachable_distance(t_remaining: float, vmax: float, accel: float, cap: float = 6.0) -> float:
    """Distance a base can cover from rest in ``t_remaining`` seconds (triangular profile)."""
    if t_remaining <= 0.0:
        return 0.0
    t_accel = vmax / accel
    if t_remaining >= t_accel:
        return min(vmax * (t_remaining - 0.5 * t_accel), cap)
    return min(0.5 * accel * t_remaining * t_remaining, cap)


def install_fixed_serves(params, count: int, envs: int, seed: int, *, park: bool):
    """Copy of ``eval_unilab_sac.install_fixed_serves`` plus reset-time parking.

    Returns ``(spawn, outcome, attach, restore)``.  ``attach(env)`` installs the
    live serve map on the env; the map is also updated by every reset.  The
    record pass (autoreset on) snapshots it before ``env.step`` because a reset
    inside the step rewrites it.
    """
    import catch_tasks.manager_terms as met
    from unilab.managers.rng import ManagerRng

    total = count + 2 * envs                     # trailing serves absorb extra resets
    rng = ManagerRng.seeded(seed, device="cpu")
    spawn, vel = met.sample_serves(
        rng, total, "cpu",
        speed_range=tuple(params.speed_range),
        radius=float(params.radius),
        aim=tuple(params.aim),
    )
    outcome = np.full(total, -1, dtype=np.int8)
    serve_of_env = np.full(envs, -1, dtype=np.int64)
    cursor = {"next": 0, "slice": (0, 0)}
    original_sample = met.sample_serves
    original_reset = met.reset_catch_wheel
    quat_w = math.cos(math.pi / 4.0)
    quat_z = math.sin(math.pi / 4.0)

    def reset_wheel(env, env_ids, **kwargs):
        n = int(env_ids.numel())
        if n == 0:
            return
        start = cursor["next"]
        cursor["next"] += n
        if start + n > total:                    # pool exhausted: wrap like the eval script
            start = 0
            cursor["next"] = n
        serve_of_env[env_ids.detach().cpu().numpy()] = np.arange(start, start + n)
        cursor["slice"] = (start, start + n)
        original_reset(env, env_ids, **kwargs)
        env._fixed_serve_of_env = serve_of_env
        if not park:
            return
        # Manager writes are transaction-scoped: this runs inside the reset term,
        # where the event mask matches the active reset transaction.
        n_all, device = env.num_envs, env.device
        mask = env.event_term_mask_buffer.scatter(env_ids)
        root = torch.zeros((n_all, 13), dtype=torch.float32, device=device)
        root[:, 3] = quat_w
        root[:, 6] = quat_z
        root[:, 0] = PARK[0]
        root[:, 1] = PARK[1]
        root[:, 2] = PARK[2]
        env.scene["robot"].write_root_state_tensor_to_sim(root, mask)

    def take(_rng, n: int, device, **_kwargs):
        start, stop = cursor["slice"]
        assert stop - start == n, f"serve slice {stop - start} != resets {n}"
        return spawn[start:stop].to(device), vel[start:stop].to(device)

    met.sample_serves = take
    met.reset_catch_wheel = reset_wheel

    def restore():
        met.sample_serves = original_sample
        met.reset_catch_wheel = original_reset

    def attach(env):
        env._fixed_serve_of_env = serve_of_env
        return serve_of_env

    return spawn, outcome, attach, restore


def make_env(cfg, override, envs: int):
    from unilab.base.env_factory import registry_env_factory

    env = registry_env_factory(cfg.training.task_name, cfg.training.sim_backend)(envs, override)
    expected_seed = None if override is None else override.get("seed")
    if expected_seed is not None and int(env.cfg.seed) != int(expected_seed):
        raise RuntimeError(f"env seed {env.cfg.seed} != requested {expected_seed}")
    env.init_state()
    # init_state randomizes the initial episode counters (training desync); give
    # every fixed serve a full episode instead.  This also makes round 1 untruncated.
    env.set_episode_length_buf(torch.zeros(envs, dtype=torch.int64, device=env.device))
    return env


def record_targets(env, count: int, max_steps: int):
    """Pass 1: return per-serve target (x, y, t) and status codes.

    Status: 0 pending, 1 stock-envelope target, 2 relaxed-envelope target,
    -1 no reachable sample (unreachable from home with the stock envelope).
    """
    import catch_tasks.manager_terms as met

    n, device = env.num_envs, env.device
    targets = np.full((count, 2), np.nan, dtype=np.float64)
    times = np.full(count, np.nan, dtype=np.float64)
    status = np.zeros(count, dtype=np.int8)
    relaxed = np.full((count, 3), np.nan, dtype=np.float64)
    serve_of_env = env._fixed_serve_of_env
    age = np.zeros(n, dtype=np.float64)
    unresolved = count
    zero = torch.zeros((n, 3), dtype=torch.float32, device=device)
    steps = 0
    while unresolved and steps < max_steps:
        before = serve_of_env.copy()
        state = env.step(zero)
        ended = (state.terminated | state.truncated).detach().cpu().numpy().astype(bool)
        age += DT
        ball = met._ball(env)[0].detach().cpu().numpy()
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
            if not (0 <= serve < count) or status[serve] != 0:
                continue
            x, y, z = ball[row]
            if not (CAGE_LOW < z - BASE_Z < CAGE_HIGH):
                continue
            if abs(x) > ROBOT_HALF[0] or abs(y) > ROBOT_HALF[1]:
                continue
            dist = math.hypot(x - HOME[0], y - HOME[1])
            remaining = float(age[row] - REACTION)
            if dist <= reachable_distance(remaining, LATERAL_V, STOCK_ACCEL):
                targets[serve] = (x, y)
                times[serve] = float(age[row])
                status[serve] = 1
                unresolved -= 1
            elif not np.isfinite(relaxed[serve, 0]) and dist <= reachable_distance(
                    remaining, LATERAL_V_HI, ACCEL_HI):
                relaxed[serve] = (x, y, float(age[row]))
        steps += 1
    status[status == 0] = -1                        # never observed: unreachable
    return targets, times, status


def replay(env, targets, times, status, act_cfg, outcome, count: int, max_steps: int):
    """Pass 2: drive to the recorded targets and score ``caught`` per serve.

    Autoreset is disabled so the terminal entity state (the catch or the miss)
    can be read before the row is reset manually.
    """
    import catch_tasks.manager_terms as met

    n, device = env.num_envs, env.device
    vmax = torch.tensor(act_cfg.vmax, dtype=torch.float32, device=device)
    gains = torch.tensor(act_cfg.gains, dtype=torch.float32, device=device)
    vmax_xy = vmax[:2]
    brake = 0.8 * min(float(act_cfg.accel[0]), float(act_cfg.decel[0]))
    serve_of_env = env._fixed_serve_of_env

    # keep the base clear of the court edge while still inside the cage window
    safe = np.array([ROBOT_HALF[0] - 0.35, ROBOT_HALF[1] - 0.75])
    goal = np.clip(targets.copy(), -safe, safe)
    total = int(outcome.size)                   # includes unscored trailing serves
    goal_padded = torch.zeros((total, 2), dtype=torch.float32, device=device)
    goal_padded[:count] = torch.tensor(np.nan_to_num(goal), dtype=torch.float32, device=device)
    time_padded = torch.full((total,), 1e6, dtype=torch.float32, device=device)
    time_padded[:count] = torch.tensor(np.nan_to_num(times, nan=1e6),
                                       dtype=torch.float32, device=device)
    valid_padded = torch.zeros((total,), dtype=torch.bool, device=device)
    valid_padded[:count] = torch.tensor(status > 0, device=device)
    serve_ids = torch.tensor(serve_of_env, dtype=torch.long, device=device)
    ids_cache = serve_of_env.copy()

    age = np.zeros(n, dtype=np.float64)
    best_err = np.full(n, np.inf)       # min robot -> goal
    best_gap = np.full(n, np.inf)       # min robot -> ball (xy)
    best_gap_t = np.zeros(n)
    wz_abs_sum, wz_steps = 0.0, 0
    tilt_sum, tilt_count, tilt_max = 0.0, 0, 0.0
    arrival, timing, gaps = [], [], []
    misses = []
    zero = torch.zeros((n, 3), dtype=torch.float32, device=device)
    steps = 0
    while steps < max_steps and not (outcome[:count] >= 0).all():
        if not np.array_equal(serve_of_env, ids_cache):
            serve_ids = torch.tensor(serve_of_env, dtype=torch.long, device=device)
            ids_cache = serve_of_env.copy()
        ids = serve_ids
        row_valid = valid_padded[ids]
        tgt = goal_padded[ids]
        tgt_t = time_padded[ids] - ARRIVE_LEAD
        t_now = torch.tensor(age, dtype=torch.float32, device=device)

        pos, quat, lin = met._robot(env)
        yaw = met._yaw(quat)
        ball_pos, ball_vel = met._ball(env)
        c, s = torch.cos(yaw), torch.sin(yaw)
        forward = torch.stack((s, -c), dim=-1)      # base -Y in world
        left = torch.stack((c, s), dim=-1)          # base +X in world

        urgency = torch.clamp(1.5 * (tgt_t - t_now) / torch.clamp(tgt_t, min=0.2), 0.6, 1.5)
        err = tgt - pos[:, :2]
        v_des = GAIN * urgency[:, None] * err - DAMP * lin[:, :2]
        # stopping-distance cap: never command more speed than the base can shed
        # before the target (the velocity servo's own decel is the limiting rate)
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

        action = torch.stack(
            (fwd / (vmax[0] * gains[0]), lft / (vmax[1] * gains[1]),
             wz_des / (vmax[2] * gains[2])), dim=-1)
        action = torch.clamp(torch.where(row_valid[:, None], action, zero), -1.0, 1.0)

        state = env.step(action)
        ended = (state.terminated | state.truncated).detach().cpu().numpy().astype(bool)
        caught = env.termination_manager.get_term("caught").detach().cpu().numpy().astype(bool)
        age += DT
        wz = met._robot_ang_vel(env)[:, 2].abs().detach().cpu().numpy()
        ball = met._ball(env)[0].detach().cpu().numpy()
        robot, quat, _ = met._robot(env)
        robot = robot.detach().cpu().numpy()
        quat_np = quat.detach().cpu().numpy()
        up_z = np.clip(1.0 - 2.0 * (quat_np[:, 1] ** 2 + quat_np[:, 2] ** 2), -1.0, 1.0)
        tilt = np.degrees(np.arccos(up_z))

        for row in range(n):
            serve = int(serve_of_env[row])
            if not (0 <= serve < count):
                if ended[row]:                   # trailing, unscored serve
                    best_err[row] = np.inf
                    best_gap[row] = np.inf
                continue
            scored = status[serve] > 0
            if scored:
                tilt_sum += float(tilt[row])
                tilt_count += 1
                tilt_max = max(tilt_max, float(tilt[row]))
                if not ended[row]:
                    wz_abs_sum += float(wz[row])
                    wz_steps += 1
                gap = math.hypot(robot[row, 0] - ball[row, 0],
                                 robot[row, 1] - ball[row, 1])
                if gap < best_gap[row]:
                    best_gap[row] = gap
                    best_gap_t[row] = age[row]
                best_err[row] = min(
                    best_err[row], math.hypot(robot[row, 0] - goal[serve, 0],
                                              robot[row, 1] - goal[serve, 1]))
            if ended[row]:
                if outcome[serve] < 0:
                    outcome[serve] = int(caught[row])
                    if scored and np.isfinite(best_gap[row]):
                        arrival.append(float(best_err[row]))
                        timing.append(abs(float(best_gap_t[row]) - float(times[serve])))
                        gaps.append(float(best_gap[row]))
                        if not caught[row]:
                            misses.append({
                                "serve": serve,
                                "goal": [round(float(goal[serve, 0]), 2),
                                         round(float(goal[serve, 1]), 2)],
                                "target": [round(float(targets[serve, 0]), 2),
                                           round(float(targets[serve, 1]), 2)],
                                "t": round(float(times[serve]), 2),
                                "arrival": round(float(best_err[row]), 3),
                                "gap": round(float(best_gap[row]), 3),
                                "robot": [round(float(robot[row, 0]), 2),
                                          round(float(robot[row, 1]), 2)],
                            })
                best_err[row] = np.inf
                best_gap[row] = np.inf

        done_ids = np.flatnonzero(ended)
        age[ended] = 0.0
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
        "misses": misses,
    }


def run_single(cfg, override, params, act_cfg, count: int, envs: int, pool_seed: int,
               record_steps: int, replay_steps: int):
    """One record + replay batch.

    ``count == envs`` is the cold protocol: the initial reset gives every row
    exactly one serve, so every scored outcome is a first (cold) episode.
    """
    spawn, _, attach, restore = install_fixed_serves(
        params, count, envs, pool_seed, park=True)
    env = None
    try:
        env = make_env(cfg, override, envs)
        attach(env)
        targets, times, status = record_targets(env, count, record_steps)
    finally:
        if env is not None:
            env.close()
        restore()

    spawn2, outcome, attach, restore = install_fixed_serves(
        params, count, envs, pool_seed, park=False)
    same_pool = bool(np.array_equal(spawn.numpy(), spawn2.numpy()))
    env = None
    try:
        env = make_env(cfg, override, envs)
        env.set_autoreset(False)
        attach(env)
        metrics = replay(env, targets, times, status, act_cfg, outcome, count, replay_steps)
    finally:
        if env is not None:
            env.close()
        restore()
    return {"outcome": outcome, "status": status, "same_pool": same_pool, **metrics}


def combine(parts, count_per_part: int):
    """Aggregate independent cold batches (each one episode per env row)."""
    caught = sum(int((p["outcome"][:count_per_part] == 1).sum()) for p in parts)
    decided = sum(int((p["outcome"][:count_per_part] >= 0).sum()) for p in parts)
    arrival = [x for p in parts for x in p["arrival"]]
    timing = [x for p in parts for x in p["timing"]]
    gaps = [x for p in parts for x in p["gaps"]]
    misses = [dict(m, batch=b) for b, p in enumerate(parts) for m in p["misses"]]

    def mean(values, fn=np.mean):
        return float(fn(values)) if values else float("nan")

    return {
        "n": len(parts) * count_per_part,
        "caught": caught,
        "decided": decided,
        "primary": sum(int((p["status"] == 1).sum()) for p in parts),
        "relaxed": sum(int((p["status"] == 2).sum()) for p in parts),
        "unreachable": sum(int((p["status"] < 0).sum()) for p in parts),
        "same_pool": all(p["same_pool"] for p in parts),
        "batches": [int((p["outcome"][:count_per_part] == 1).sum()) for p in parts],
        "yaw_mean": sum(p["wz_abs_sum"] for p in parts) / max(
            sum(p["wz_steps"] for p in parts), 1),
        "tilt_mean": sum(p["tilt_sum"] for p in parts) / max(
            sum(p["tilt_count"] for p in parts), 1),
        "tilt_max": max((p["tilt_max"] for p in parts), default=0.0),
        "arrival_mean": mean(arrival),
        "arrival_p90": mean(arrival, lambda v: np.percentile(v, 90)),
        "timing_mean": mean(timing),
        "ball_gap_mean": mean(gaps),
        "misses": misses,
    }


def summarize(part, count: int):
    out = part["outcome"][:count]
    return {
        **part,
        "n": count,
        "caught": int((out == 1).sum()),
        "decided": int((out >= 0).sum()),
        "primary": int((part["status"] == 1).sum()),
        "relaxed": int((part["status"] == 2).sum()),
        "unreachable": int((part["status"] < 0).sum()),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--serves", type=int, default=256,
                    help="multi-round serve count (0 disables the informational run)")
    ap.add_argument("--envs", type=int, default=64)
    ap.add_argument("--cold-batches", type=int, default=4,
                    help="independent fresh-env batches of one episode per row each")
    ap.add_argument("--cfg-seed", type=int, default=0, help="fixed env cfg seed")
    ap.add_argument("--seed", type=int, default=1234, help="base serve-pool seed")
    ap.add_argument("--task", default="tc_catch_wheel_narrow/mjwarp")
    ap.add_argument("--max-record-steps", type=int, default=0)
    ap.add_argument("--max-replay-steps", type=int, default=0)
    ap.add_argument("--backend", default=None)
    ap.add_argument("--debug", action="store_true", help="print per-serve miss diagnostics")
    args = ap.parse_args()
    assert 1 <= args.envs <= 64, "keep the shared GPU load bounded (1-64 envs)"

    from unilab.visualization.interactive_playback import build_offpolicy_env_cfg_override

    envelopes = [
        ("stock", {}),
        ("raised", {"vmax": [5.0, 5.5, 3.6], "accel": [8.0, 8.0],
                    "decel": [6.0, 6.0], "yaw_accel": 4.5}),
    ]
    started = time.perf_counter()
    results = []
    for name, overrides in envelopes:
        cfg = compose_cfg(args.task)
        OmegaConf.set_struct(cfg, False)
        params = cfg.env.events.reset_catch.params
        act_cfg = cfg.env.actions.wheel_drive
        for key, value in overrides.items():
            act_cfg[key] = value
        # the task yaml only overrides some fields; fill the action-term defaults
        act_cfg.vmax = list(act_cfg.get("vmax", [4.0, 4.5, 3.0]))
        act_cfg.gains = list(act_cfg.get("gains", [0.94, 0.93, 0.95]))
        act_cfg.accel = list(act_cfg.get("accel", [3.5, 2.5]))
        act_cfg.decel = list(act_cfg.get("decel", [5.0, 5.0]))
        act_cfg.yaw_accel = float(act_cfg.get("yaw_accel", 3.0))
        if args.backend is not None:
            cfg.training.sim_backend = args.backend
        cfg.algo.seed = args.cfg_seed
        # register the UniLab env names before catch_tasks is imported (order matters)
        override = build_offpolicy_env_cfg_override("sac", cfg, root_dir=REPO)
        if override is not None:
            override["seed"] = args.cfg_seed

        cold = None
        if args.cold_batches > 0:
            parts = [
                run_single(cfg, override, params, act_cfg, args.envs, args.envs,
                           args.seed + b, 400, 400)
                for b in range(args.cold_batches)
            ]
            cold = combine(parts, args.envs)

        multi = None
        if args.serves > 0:
            multi = summarize(
                run_single(cfg, override, params, act_cfg, args.serves, args.envs, args.seed,
                           args.max_record_steps or 200 * (args.serves // args.envs + 3),
                           args.max_replay_steps or 10 * args.serves + 400),
                args.serves)

        results.append({
            "name": name,
            "vmax": list(act_cfg.vmax),
            "accel": list(act_cfg.accel),
            "decel": list(act_cfg.decel),
            "yaw_accel": float(act_cfg.yaw_accel),
            "cold": cold,
            "multi": multi,
        })

    elapsed = time.perf_counter() - started

    def rate(caught: int, decided: int) -> float:
        return 100.0 * caught / max(decided, 1)

    def line(label: str, part: dict) -> None:
        n = part["n"]
        reach = max(n - part["unreachable"], 1)
        print(f"  {label} catch {part['caught']}/{part['decided']} = "
              f"{rate(part['caught'], part['decided']):.1f}%  "
              f"(reachable-only {100.0 * part['caught'] / reach:.1f}% of {reach})  "
              f"reachable {n - part['unreachable']}/{n}  "
              f"primary={part['primary']} relaxed={part['relaxed']} "
              f"unreachable={part['unreachable']}  same_pool={part['same_pool']}")
        print(f"    yaw |wz| mean {part['yaw_mean']:.2f} rad/s   "
              f"arrival err mean {part['arrival_mean']:.2f} m p90 {part['arrival_p90']:.2f} m   "
              f"timing |dt| mean {part['timing_mean']:.2f} s   "
              f"closest ball-gap {part['ball_gap_mean']:.2f} m   "
              f"tilt mean {part['tilt_mean']:.1f} max {part['tilt_max']:.1f} deg")
        if "batches" in part:
            print(f"    per-batch caught {part['batches']} of {args.envs}")
        if args.debug:
            for miss in part["misses"]:
                tag = f"batch={miss['batch']} " if "batch" in miss else ""
                print(f"    miss {tag}serve={miss['serve']} goal={miss['goal']} "
                      f"target={miss['target']} t={miss['t']} "
                      f"arrival={miss['arrival']} gap={miss['gap']} robot={miss['robot']}")

    print("=" * 84)
    print(f"teacher baseline  task={args.task}  envs={args.envs}  cfg_seed={args.cfg_seed}  "
          f"pool_seed={args.seed}  cold_batches={args.cold_batches}  "
          f"multi_serves={args.serves}  ({elapsed:.1f}s)")
    for res in results:
        print(f"{res['name']:6s}  vmax={tuple(res['vmax'])} accel={tuple(res['accel'])} "
              f"decel={tuple(res['decel'])} yaw_accel={res['yaw_accel']}")
        if res["cold"] is not None:
            print(f"  COLD  one episode/row, {args.cold_batches}x{args.envs}="
                  f"{res['cold']['n']} serves")
            line("cold ", res["cold"])
        if res["multi"] is not None:
            print(f"  MULTI-ROUND  (warm rollers; informational)  serves={res['multi']['n']}")
            line("multi", res["multi"])
    print("=" * 84)


if __name__ == "__main__":
    main()
