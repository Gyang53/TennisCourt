"""Distil the deployable online teacher (``eval/online_teacher.py``) into a 61->3 MLP.

Why a new script: ``train/bc_train.py`` targets the legacy ``catch_env.py``
pipeline and its own 12/61-channel actor, not the UniLab Manager env or the
SAC actor layout the evaluator loads.

The teacher is imported, never copied: the calibrated flight model
(``BallModel``, ``predict_targets``), the controller (``_teacher_action``), the
env builder (``teacher_baseline.make_env``), the fixed-serve pool and the cold
protocol all come from ``eval/online_teacher.py`` / ``eval/teacher_baseline.py``.

Modes
-----
``collect``  Roll the teacher on fresh 64-row envs, one episode per row, and
             record ``state.obs["obs"]`` (61) + the teacher's own action (3).
``train``    Fit ``SACActor`` (the exact class ``eval/eval_unilab_sac.py`` loads)
             with MSE and save ``{"actor", "obs_dim", "hidden"}``.
``dagger``   Roll the current policy, label every visited state with the
             model-based teacher, aggregate and retrain.
``all``      collect -> train (one cold number per stage is reported by the
             caller's eval runs).
``--view``   Load a saved policy and drive one mujoco env in a passive viewer at
             the env control rate over a fixed seeded serve pool.

Every rollout uses a fresh env per batch, ``count == envs`` (exactly one scored
episode per row), a fixed ``cfg.seed`` and a varied serve-pool seed per batch.

    PYTHONNOUSERSITE=1 /home/yangg/data/miniforge3/envs/ms/bin/python \
        train/bc_teacher.py --mode all --episodes 1600
    ... --mode dagger --policy-in policies/bc_teacher.pt --dagger-episodes 320
    ... --view --policy-in policies/bc_teacher.pt --view-episodes 8

``--twostage`` (task ``tc_catch_wheel_return_narrow``) switches the teacher to
phase 0 = the online catch controller and phase 1 = ``ReturnController``,
selected by ``catch_state(env).phase``.  ``--mode eval`` then reports per-cycle
catch / return / time-home / final-home / teleport numbers and ``--view`` runs
full catch -> drive-home cycles in the MuJoCo window.
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
for _p in (REPO, REPO / "eval"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import online_teacher as ot  # noqa: E402
import teacher_baseline as tb  # noqa: E402
from eval_unilab_sac import SACActor  # noqa: E402

# The v2 envelope in eval/online_teacher.py (lateral-only raise).  Actions in
# the demos are normalised by exactly these limits, so the evaluator has to be
# given the same CLI overrides.
ENVELOPE = {"vmax": [4.0, 5.5, 3.0], "accel": [5.0, 8.0],
            "decel": [5.0, 8.0], "yaw_accel": 3.0}
MID_BAND = (ot.CAGE_LOW + 0.12, ot.CAGE_HIGH - 0.12)
SAFE = np.array([ot.ROBOT_HALF[0] - 0.35, ot.ROBOT_HALF[1] - 0.75])
PUBLISHED = dict(kind="component", drag_k=0.02123, cor_a=0.744, cor_b=0.0,
                 tangent_x=1.0, tangent_y=0.859)


# ------------------------------------------------------------------- setup
def setup(args):
    from omegaconf import OmegaConf
    from unilab.visualization.interactive_playback import (
        build_offpolicy_env_cfg_override,
    )

    cfg = tb.compose_cfg(args.task)
    OmegaConf.set_struct(cfg, False)
    params = cfg.env.events.reset_catch.params
    params.speed_range = list(args.speed)
    params.radius = float(args.radius)
    params.aim = list(args.aim)
    act_cfg = cfg.env.actions.wheel_drive
    act_cfg.vmax = list(ENVELOPE["vmax"])
    act_cfg.gains = list(act_cfg.get("gains", [0.94, 0.93, 0.95]))
    act_cfg.accel = list(ENVELOPE["accel"])
    act_cfg.decel = list(ENVELOPE["decel"])
    act_cfg.yaw_accel = float(ENVELOPE["yaw_accel"])
    cfg.algo.seed = args.cfg_seed
    if args.view:
        cfg.training.sim_backend = "mujoco"      # the passive viewer path
    elif args.backend is not None:
        cfg.training.sim_backend = args.backend
    override = build_offpolicy_env_cfg_override("sac", cfg, root_dir=REPO)
    if override is not None:
        override["seed"] = args.cfg_seed
    return cfg, override, params, act_cfg


def build_env(cfg, override, envs: int):
    """``teacher_baseline.make_env`` plus the initial state (needed for obs)."""
    from unilab.base.env_factory import registry_env_factory

    env = registry_env_factory(cfg.training.task_name, cfg.training.sim_backend)(envs, override)
    expected = None if override is None else override.get("seed")
    if expected is not None and int(env.cfg.seed) != int(expected):
        raise RuntimeError(f"env seed {env.cfg.seed} != requested {expected}")
    state = env.init_state()
    env.set_episode_length_buf(torch.zeros(envs, dtype=torch.int64, device=env.device))
    return env, state


def calibrate(cfg, override, params, args):
    """Fit the flight model on the active backend (the teacher's own calibration)."""
    if getattr(args, "twostage", False):
        # The two-stage task serves the same ball; its reset event makes the
        # catch-task calibration pass (which wraps reset_catch_wheel) invalid.
        # The published constants are the same fitted model the catch task uses.
        model = ot.BallModel(**PUBLISHED)
        print(f"flight model (published, two-stage): drag={model.drag_k:.5f} "
              f"cor={model.cor_a:.3f} tangent x/y={model.tangent_x:.3f}/"
              f"{model.tangent_y:.3f}", flush=True)
        return model
    if not args.calibrate:
        model = ot.BallModel(**PUBLISHED)
        print(f"flight model (published): drag={model.drag_k:.5f} cor={model.cor_a:.3f} "
              f"tangent x/y={model.tangent_x:.3f}/{model.tangent_y:.3f}", flush=True)
        return model
    t0 = time.perf_counter()
    rec = ot.record_batch(cfg, override, params, args.calib_envs, args.calib_envs,
                          args.seed)
    fit = ot.fit_models(rec, fit_stride=3, horizon=80)
    model = fit["comp"]
    print(f"flight model (fitted, {time.perf_counter() - t0:.1f}s): "
          f"drag={model.drag_k:.5f} cor={model.cor_a:.3f} cor_b={model.cor_b:.4f} "
          f"tangent x/y={model.tangent_x:.3f}/{model.tangent_y:.3f} "
          f"trajectory rmse {fit['comp_rmse']:.4f} m", flush=True)
    return model


# --------------------------------------------------- two-stage serve pool
def install_two_stage_serves(params, count: int, envs: int, seed: int = 1234):
    """``tb.install_fixed_serves`` for the ``reset_ball_serve`` task.

    The two-stage task's reset event is ``reset_ball_serve`` (a successful
    return leaves the robot where it drove itself), so the serve pool has to
    wrap that event instead of ``reset_catch_wheel``.  Like the catch pool it
    hands the env one seeded serve per reset; unlike it, the robot pose is never
    parked (that is the event's own failure fallback).
    """
    import catch_tasks.manager_terms as met
    from unilab.managers.rng import ManagerRng

    total = count + 2 * envs
    rng = ManagerRng.seeded(seed, device="cpu")
    spawn, vel = met.sample_serves(
        rng, total, "cpu",
        speed_range=tuple(params.speed_range),
        radius=float(params.radius),
        aim=tuple(params.aim),
    )
    serve_of_env = np.full(envs, -1, dtype=np.int64)
    cursor = {"next": 0, "slice": (0, 0)}
    original_sample = met.sample_serves
    original_reset = met.reset_ball_serve

    def reset_serve(env, env_ids, **kwargs):
        n = int(env_ids.numel())
        if n == 0:
            return
        start = cursor["next"]
        cursor["next"] += n
        if start + n > total:                    # pool exhausted: wrap
            start = 0
            cursor["next"] = n
        serve_of_env[env_ids.detach().cpu().numpy()] = np.arange(start, start + n)
        cursor["slice"] = (start, start + n)
        original_reset(env, env_ids, **kwargs)
        env._fixed_serve_of_env = serve_of_env

    def take(_rng, n, device, **_kwargs):
        start, stop = cursor["slice"]
        assert stop - start == n, f"serve slice {stop - start} != resets {n}"
        return spawn[start:stop].to(device), vel[start:stop].to(device)

    met.sample_serves = take
    met.reset_ball_serve = reset_serve

    def restore():
        met.sample_serves = original_sample
        met.reset_ball_serve = original_reset

    def attach(env):
        env._fixed_serve_of_env = serve_of_env
        return serve_of_env

    return spawn, serve_of_env, attach, restore


# --------------------------------------------------------------- rollouts
@torch.no_grad()
def rollout_batch(cfg, override, params, model, act_cfg, count, envs, pool_seed,
                  args, actor=None, collect=True):
    """One fresh-env batch. Teacher actions label the visited states.

    ``actor is None``: behaviour = teacher (BC demos).
    ``actor`` given: behaviour = policy, labels = teacher (DAgger).
    Returns ``(obs, act, policy_act, info)``; ``act`` is the teacher *label*,
    ``policy_act`` the behaviour action (empty for the teacher case).  ``info``
    carries the per-serve outcomes and policy saturation.
    """
    import catch_tasks.manager_terms as met

    two = bool(getattr(args, "twostage", False))
    if two:
        from catch_tasks.return_controller import (
            ReturnController,
            wrap_angle,
            yaw_from_quat,
        )
        _, _, attach, restore = install_two_stage_serves(params, count, envs, pool_seed)
    else:
        _, _, attach, restore = tb.install_fixed_serves(
            params, count, envs, pool_seed, park=False)
    env = None
    obs_chunks, act_chunks, pol_chunks = [], [], []
    caught_total, ended_total, transitions = 0, 0, 0
    sat_steps, policy_steps = 0, 0
    outcome = np.full(count, -1, dtype=np.int8)
    ep_caught = np.full(count, -1, dtype=np.int8)
    ep_returned = np.full(count, -1, dtype=np.int8)
    ep_time = np.full(count, np.nan)
    ep_dist = np.full(count, np.nan)
    ep_heading = np.full(count, np.nan)
    ep_teleport = np.zeros(count, dtype=np.int8)
    try:
        env, state = build_env(cfg, override, envs)
        env.set_autoreset(False)
        serve_env = attach(env)
        device = env.device
        n = env.num_envs
        assert count == n, "cold protocol: one episode per row"
        active = np.ones(n, dtype=bool)
        age = np.zeros(n, dtype=np.float64)
        goal = np.zeros((n, 2), dtype=np.float64)
        goal_t = np.full(n, np.inf, dtype=np.float64)
        goal_valid = np.zeros(n, dtype=bool)
        # A two-stage cycle runs to the 14 s time_out, far past ot.MAX_STEPS.
        limit = (int(round(float(env.cfg.max_episode_seconds)
                           / float(env.cfg.ctrl_dt))) + 50) if two else ot.MAX_STEPS
        ret_ctl = [ReturnController() for _ in range(n)] if two else None
        ret_started = np.zeros(n, dtype=bool)
        ret_step = np.full(n, -1, dtype=np.int64)
        home_np = np.asarray(met.HOME, dtype=np.float64)
        home_yaw = math.pi / 2.0
        dt_ctrl = float(env.cfg.ctrl_dt)
        steps = 0
        while active.any() and steps < limit:
            obs = state.obs["obs"]
            serves = serve_env.copy()
            ball_t, vel_t = met._ball(env)
            pos, quat, lin = met._robot(env)
            phase = (met.catch_state(env).phase.detach().cpu().numpy()
                     if two else None)
            if two:
                # 0 -> 1 is the catch control's hand-off point: plan the return
                # from the pose the base actually has at that control step.
                new_ret = active & (phase == 1) & ~ret_started
                if new_ret.any():
                    p_np = pos.detach().cpu().numpy().astype(np.float64)
                    v_np = lin.detach().cpu().numpy().astype(np.float64)
                    q_np = quat.detach().cpu().numpy().astype(np.float64)
                    for r in np.flatnonzero(new_ret):
                        ret_ctl[r].start(p_np[r, :2], v_np[r, :2],
                                         yaw_from_quat(q_np[r]))
                        ret_started[r] = True
                        ret_step[r] = steps
            ball_np = ball_t.detach().cpu().numpy().astype(np.float64)
            vel_np = vel_t.detach().cpu().numpy().astype(np.float64)
            pred, ok = ot.predict_targets(ball_np, vel_np, age, model, band=MID_BAND)
            upd = ok & active
            goal[upd] = np.clip(pred[upd, :2], -SAFE, SAFE)
            goal_t[upd] = pred[upd, 2]
            goal_valid[upd] = True

            tgt = torch.as_tensor(np.nan_to_num(goal), dtype=torch.float32, device=device)
            tgt_t = torch.as_tensor(
                np.nan_to_num(goal_t - ot.ARRIVE_LEAD, nan=1e6, posinf=1e6),
                dtype=torch.float32, device=device)
            valid_np = goal_valid & active
            if two:
                valid_np = valid_np & (phase == 0)
            row_valid = torch.as_tensor(valid_np, dtype=torch.bool, device=device)
            teacher_a = ot._teacher_action(pos, quat, lin, vel_t, tgt, tgt_t, row_valid,
                                           age, act_cfg)
            if two:
                ret_rows = np.flatnonzero(active & (phase == 1))
                if ret_rows.size:
                    p_np = pos.detach().cpu().numpy().astype(np.float64)
                    v_np = lin.detach().cpu().numpy().astype(np.float64)
                    yaw_np = met._yaw(quat).detach().cpu().numpy().astype(np.float64)
                    wz_np = met._robot_ang_vel(env)[:, 2].detach().cpu().numpy()
                    acts = np.zeros((n, 3), dtype=np.float32)
                    for r in ret_rows:
                        vx_w, vy_w, wz = ret_ctl[r].step(
                            p_np[r, :2], v_np[r, :2], float(yaw_np[r]),
                            dt_ctrl, float(wz_np[r]))
                        acts[r] = ret_ctl[r].to_action(
                            vx_w, vy_w, wz, float(yaw_np[r]))
                    ret_t = torch.as_tensor(acts, dtype=torch.float32, device=device)
                    mask = torch.as_tensor(phase == 1, dtype=torch.bool, device=device)
                    teacher_a = torch.where(mask[:, None], ret_t, teacher_a)

            if actor is None:
                behaviour, label = teacher_a, teacher_a
            else:
                behaviour = actor(obs.detach().float().cpu()).to(device=device,
                                                                 dtype=torch.float32)
                label = teacher_a
                bnp = behaviour.detach().cpu().numpy()
                policy_steps += int(active.sum())
                sat_steps += int((np.abs(bnp[active]) > 0.99).sum())

            if collect and active.any():
                obs_np = obs.detach().cpu().numpy().astype(np.float32)
                act_np = label.detach().cpu().numpy().astype(np.float32)
                obs_chunks.append(obs_np[active].copy())
                act_chunks.append(act_np[active].copy())
                if actor is not None:
                    pol_chunks.append(behaviour.detach().cpu().numpy()[active].copy())
                transitions += int(active.sum())

            state = env.step(behaviour)
            ended = (state.terminated | state.truncated).detach().cpu().numpy().astype(bool)
            if two:
                caught = met.catch_state(env).caught.detach().cpu().numpy().astype(bool)
                returned = env.termination_manager.get_term(
                    "returned").detach().cpu().numpy().astype(bool)
            else:
                caught = env.termination_manager.get_term(
                    "caught").detach().cpu().numpy().astype(bool)
                returned = None
            ended_total += int((ended & active).sum())
            caught_total += int((caught & ended & active).sum())
            if two:
                p_post = met._robot(env)[0].detach().cpu().numpy().astype(np.float64)
                q_post = met._robot(env)[1].detach().cpu().numpy().astype(np.float64)
                for row in np.flatnonzero(ended):
                    serve = int(serves[row])
                    if not (0 <= serve < count):
                        continue
                    ok_return = bool(returned[row])
                    ep_caught[serve] = int(bool(caught[row]))
                    ep_returned[serve] = int(ok_return)
                    ep_time[serve] = (
                        (steps - ret_step[row] + 1) * dt_ctrl
                        if ok_return and ret_step[row] >= 0 else np.nan)
                    ep_dist[serve] = float(np.linalg.norm(p_post[row, :2] - home_np))
                    ep_heading[serve] = float(abs(wrap_angle(
                        home_yaw - yaw_from_quat(q_post[row]))))
                    # reset_ball_serve parks the base exactly when the episode
                    # did not finish at home: that is the only teleport.
                    ep_teleport[serve] = int(not ok_return)
                    outcome[serve] = int(bool(caught[row]))
            else:
                for row in np.flatnonzero(ended):
                    serve = int(serves[row])
                    if 0 <= serve < count and outcome[serve] < 0:
                        outcome[serve] = int(bool(caught[row]))
            active &= ~ended
            age = age + ot.DT
            age[ended] = 0.0
            # autoreset is off (the teacher protocol credits terminations itself);
            # rows that ended must be reset before the next step().
            done_ids = np.flatnonzero(ended)
            if done_ids.size:
                env.reset(torch.as_tensor(done_ids, dtype=torch.int64, device=device))
                if two:
                    ret_started[done_ids] = False
                    ret_step[done_ids] = -1
            steps += 1
    finally:
        if env is not None:
            env.close()
        restore()

    info = {
        "batch": int(pool_seed),
        "steps": steps,
        "episodes": int(ended_total),
        "caught": int(caught_total),
        "transitions": int(transitions),
        "unfinished": int(active.sum()),
        "outcome": outcome,
        "saturation": float(sat_steps / max(policy_steps, 1)),
    }
    if two:
        info.update({
            "ep_caught": ep_caught,
            "ep_returned": ep_returned,
            "ep_time": ep_time,
            "ep_dist": ep_dist,
            "ep_heading": ep_heading,
            "ep_teleport": ep_teleport,
            "cycles": int((ep_returned >= 0).sum()),
            "returned": int((ep_returned == 1).sum()),
        })
    if not collect:
        return None, None, None, info
    obs = np.concatenate(obs_chunks) if obs_chunks else np.zeros((0, 61), np.float32)
    act = np.concatenate(act_chunks) if act_chunks else np.zeros((0, 3), np.float32)
    pol = np.concatenate(pol_chunks) if pol_chunks else np.zeros_like(act)
    return obs, act, pol, info


def rollout_many(cfg, override, params, model, act_cfg, args, actor=None, collect=True,
                 seed0=None, episodes=None):
    episodes = args.episodes if episodes is None else episodes
    seed0 = args.seed if seed0 is None else seed0
    assert episodes % args.envs == 0, "episodes must be a multiple of envs"
    batches = episodes // args.envs
    O, A, P, infos = [], [], [], []
    for b in range(batches):
        pool_seed = seed0 + b
        t0 = time.perf_counter()
        obs, act, pol, info = rollout_batch(
            cfg, override, params, model, act_cfg, args.envs, args.envs, pool_seed,
            args, actor=actor, collect=collect)
        info["seconds"] = time.perf_counter() - t0
        infos.append(info)
        print(f"  pool {pool_seed}: {info['episodes']} eps  caught {info['caught']}  "
              f"transitions {info['transitions']}  {info['steps']} steps  "
              f"unfinished {info['unfinished']}  {info['seconds']:.1f}s", flush=True)
        if collect:
            O.append(obs)
            A.append(act)
            P.append(pol)
    if not collect:
        return None, None, None, infos
    return np.concatenate(O), np.concatenate(A), np.concatenate(P), infos


# ---------------------------------------------------------------- training
def _sample_weight(act, args):
    """Per-sample MSE weight: large actions optionally up, tiny actions more.

    The return teacher's last centimetres are small commands (|a| ~ 0.01-0.05).
    Plain MSE is dominated by the travel phase and a net can regress those to
    zero, which the wheel drive's static friction then never resolves (measured:
    a base stalled 3 cm from HOME with a 7x-too-small command).
    """
    if args.wmag <= 0.0 and args.wsmall <= 0.0:
        return None
    mag = act.abs().mean(dim=-1, keepdim=True)
    w = torch.ones_like(mag)
    if args.wmag > 0.0:
        w = w + args.wmag * mag
    if args.wsmall > 0.0:
        # Exact-zero hold commands must keep weight 1: the correction samples
        # are the small *nonzero* finish/align commands near HOME.
        gate = (mag > args.wmin).to(mag.dtype)
        w = w + args.wsmall * torch.exp(-mag / args.wscale) * gate
    return w


def _mse(pred, target, args):
    err = (pred - target) ** 2
    w = _sample_weight(target, args)
    return err.mean() if w is None else (err * w).mean()


def train_actor(obs, act, groups, args, log_prefix="", init_path=None):
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    net = SACActor(obs_dim=obs.shape[1], hidden=args.hidden, action_dim=act.shape[1])
    if init_path:
        ck = torch.load(init_path, map_location="cpu", weights_only=False)
        net.load_state_dict(ck["actor"], strict=True)
        print(f"{log_prefix}warm-started from {init_path}", flush=True)
    net.to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    uniq = np.unique(groups)
    val_groups = uniq[-min(args.val_batches, uniq.size - 1):] if uniq.size > 1 else uniq[:0]
    val_mask = np.isin(groups, val_groups)
    # a one-batch dataset has no held-out pool; fall back to the train loss
    use_val = bool(val_mask.any())
    tr_mask = ~val_mask
    O = torch.as_tensor(obs, device=device)
    A = torch.as_tensor(act, device=device)
    Otr, Atr = O[tr_mask], A[tr_mask]
    Ova, Ava = O[val_mask], A[val_mask]
    n = Otr.shape[0]
    print(f"{log_prefix}train {n} / val {int(val_mask.sum())} transitions  device {device}  "
          f"val pools {val_groups.tolist()}", flush=True)
    best = float("inf")
    best_state = None
    if init_path and use_val:
        # keep the warm-start weights if no epoch beats them
        net.eval()
        with torch.no_grad():
            best = float(_mse(net(Ova), Ava, args))
        best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        print(f"{log_prefix}warm-start val mse {best:.6f}", flush=True)
    for epoch in range(args.epochs):
        net.train()
        perm = torch.randperm(n, device=device)
        total = 0.0
        for start in range(0, n, args.batch):
            idx = perm[start:start + args.batch]
            pred = net(Otr[idx])
            loss = _mse(pred, Atr[idx], args)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total += float(loss.detach()) * len(idx)
        sched.step()
        net.eval()
        if use_val:
            with torch.no_grad():
                val = float(_mse(net(Ova), Ava, args))
        else:
            val = total / n
        if val < best:
            best = val
            best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        if epoch % 10 == 0 or epoch == args.epochs - 1:
            print(f"{log_prefix}epoch {epoch:3d}  train mse {total / n:.6f}  "
                  f"val mse {val:.6f}", flush=True)
    net.load_state_dict(best_state)
    net.eval()
    return net, best


def save_policy(net, path, hidden, obs_dim=61):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ck = {
        "actor": {k: v.detach().cpu() for k, v in net.state_dict().items()},
        "obs_dim": int(obs_dim),
        "hidden": int(hidden),
    }
    torch.save(ck, path)
    print(f"saved {path}  obs_dim={ck['obs_dim']} hidden={ck['hidden']}", flush=True)


def load_actor(path, hidden, device="cpu"):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    net = SACActor(obs_dim=61, hidden=hidden,
                   action_dim=ck["actor"]["fc_mu.weight"].shape[0])
    net.load_state_dict(ck["actor"], strict=True)
    net.to(device).eval()
    return net


# ------------------------------------------------------------------ viewer
def run_policy_viewer(cfg, override, params, act_cfg, actor, args):
    """One mujoco env in ``mujoco.viewer`` at 50 Hz over a fixed serve pool.

    Same playback scaffold as ``online_teacher.watch_online``: autorreset off,
    a manual reset per episode, the Unilab ``PhysicsStateApplier`` feeding the
    passive viewer, and the env's own ``ctrl_dt`` pacing.  The policy is the
    distilled actor; the v2 drive envelope is already in ``act_cfg``.
    """
    import catch_tasks.manager_terms as met
    import mujoco
    import mujoco.viewer
    from unilab.visualization.playback_state import (
        PhysicsStateApplier,
        assert_physics_state_playback_supported,
    )

    _, _, attach, restore = tb.install_fixed_serves(
        params, args.view_serves, 1, args.seed, park=False)
    env = None
    try:
        env, state = build_env(cfg, override, 1)
        env.set_autoreset(False)
        serve_env = attach(env)
        assert_physics_state_playback_supported(env, entrypoint="bc_teacher --view")
        mj_model = env.get_playback_model(0)
        viz_data = mujoco.MjData(mj_model)
        state_applier = PhysicsStateApplier(env, mj_model, env_index=0)
        ctrl_dt = float(env.cfg.ctrl_dt)
        device = env.device

        obs = state.obs["obs"]
        print(f"[view] policy {args.policy_in or args.out}  mujoco  "
              f"{args.view_serves} fixed serves (seed {args.seed})  "
              f"ctrl {ctrl_dt:.3f}s  vmax={list(act_cfg.vmax)} "
              f"accel={list(act_cfg.accel)} decel={list(act_cfg.decel)}", flush=True)
        episode, caught_total, best_gap = 0, 0, np.inf
        with mujoco.viewer.launch_passive(mj_model, viz_data) as viewer:
            if hasattr(viewer, "cam"):
                viewer.cam.lookat[:] = (-8.0, 0.0, 0.6)
                viewer.cam.distance = 9.0
                viewer.cam.azimuth = 90.0
                viewer.cam.elevation = -20.0

            while viewer.is_running():
                t0 = time.perf_counter()
                serve = int(serve_env[0])
                with torch.no_grad():
                    action = actor(obs.detach().float().cpu()).to(
                        device=device, dtype=torch.float32)
                state = env.step(action)
                ended = bool((state.terminated | state.truncated)[0])
                caught = bool(env.termination_manager.get_term("caught")[0])

                ball_t, _ = met._ball(env)
                robot_t = met._robot(env)[0]
                ball = ball_t[0].detach().cpu().numpy()
                robot = robot_t[0].detach().cpu().numpy()
                best_gap = min(best_gap, float(np.hypot(robot[0] - ball[0],
                                                        robot[1] - ball[1])))

                state_applier.apply(env.get_physics_state_snapshot()[0], viz_data)
                viewer.sync()

                if ended:
                    term = next(
                        (name for name, value in
                         env.termination_manager.get_active_iterable_terms(0) if value[0]),
                        "ended")
                    caught_total += int(caught)
                    print(f"[view] ep {episode:3d}  serve {serve:2d}  {term:9s}  "
                          f"caught={int(caught)}  total {caught_total}/{episode + 1}  "
                          f"ball-gap {best_gap:.3f} m", flush=True)
                    episode += 1
                    if args.view_episodes and episode >= args.view_episodes:
                        break
                    env.reset(torch.as_tensor([0], dtype=torch.int64, device=device))
                    obs = env.get_observations()["obs"]
                    best_gap = np.inf
                else:
                    obs = state.obs["obs"]

                elapsed = time.perf_counter() - t0
                if ctrl_dt - elapsed > 0.0:
                    time.sleep(ctrl_dt - elapsed)
    finally:
        if env is not None:
            env.close()
        restore()


def run_twostage_viewer(cfg, override, params, act_cfg, actor, args):
    """One mujoco env in ``mujoco.viewer`` running full catch -> return cycles.

    The env's own two-stage protocol drives the loop: phase 0 catches, the
    reward switches to phase 1 on a catch (or after the catch window), the
    policy drives home, and the env terminates on ``returned`` / ``robot_out``
    / ``time_out``.  ``reset_ball_serve`` then serves the next ball without
    touching a robot that finished at home.  Per cycle we print caught,
    returned, time from phase 1 to home, final home distance and heading.
    """
    import catch_tasks.manager_terms as met
    import mujoco
    import mujoco.viewer
    from catch_tasks.return_controller import wrap_angle
    from unilab.visualization.playback_state import (
        PhysicsStateApplier,
        assert_physics_state_playback_supported,
    )

    _, _, attach, restore = install_two_stage_serves(
        params, args.view_serves, 1, args.seed)
    env = None
    try:
        env, state = build_env(cfg, override, 1)
        env.set_autoreset(False)
        serve_env = attach(env)
        assert_physics_state_playback_supported(env, entrypoint="bc_teacher --view --twostage")
        mj_model = env.get_playback_model(0)
        viz_data = mujoco.MjData(mj_model)
        state_applier = PhysicsStateApplier(env, mj_model, env_index=0)
        ctrl_dt = float(env.cfg.ctrl_dt)
        device = env.device
        home = np.asarray(met.HOME, dtype=np.float64)
        home_yaw = math.pi / 2.0

        obs = state.obs["obs"]
        print(f"[view] two-stage policy {args.policy_in or args.out}  mujoco  "
              f"{args.view_serves} fixed serves (seed {args.seed})  "
              f"ctrl {ctrl_dt:.3f}s  vmax={list(act_cfg.vmax)} "
              f"accel={list(act_cfg.accel)} decel={list(act_cfg.decel)}", flush=True)
        episode, caught_total, returned_total = 0, 0, 0
        phase_prev = 0
        ret_step = -1
        caught_this = False
        with mujoco.viewer.launch_passive(mj_model, viz_data) as viewer:
            if hasattr(viewer, "cam"):
                viewer.cam.lookat[:] = (-8.0, 0.0, 0.6)
                viewer.cam.distance = 9.0
                viewer.cam.azimuth = 90.0
                viewer.cam.elevation = -20.0

            while viewer.is_running() and (
                    not args.view_episodes or episode < args.view_episodes):
                t0 = time.perf_counter()
                with torch.no_grad():
                    action = actor(obs.detach().float().cpu()).to(
                        device=device, dtype=torch.float32)
                phase = int(met.catch_state(env).phase[0])
                if phase == 1 and phase_prev == 0:
                    ret_step = 0
                phase_prev = phase
                state = env.step(action)
                obs = state.obs["obs"]
                if ret_step >= 0:
                    ret_step += 1
                caught_this |= bool(met.catch_state(env).caught[0])

                state_applier.apply(env.get_physics_state_snapshot()[0], viz_data)
                viewer.sync()

                ended = bool((state.terminated | state.truncated)[0])
                if ended:
                    term = next(
                        (name for name, value in
                         env.termination_manager.get_active_iterable_terms(0) if value[0]),
                        "ended")
                    pos, quat, _ = met._robot(env)
                    p_np = pos[0].detach().cpu().numpy().astype(np.float64)
                    yaw = float(met._yaw(quat)[0].cpu())
                    dist = float(np.linalg.norm(p_np[:2] - home))
                    herr = float(abs(np.degrees(wrap_angle(home_yaw - yaw))))
                    t_home = (ret_step * ctrl_dt) if ret_step >= 0 else float("nan")
                    ok = term == "returned"
                    caught_total += int(caught_this)
                    returned_total += int(ok)
                    print(f"[view] ep {episode:3d}  serve {int(serve_env[0]):2d}  "
                          f"{term:9s}  caught={int(caught_this)}  returned={int(ok)}  "
                          f"time-home {t_home:5.2f}s  dist {dist:.3f} m  "
                          f"heading {herr:4.1f} deg  |  "
                          f"caught {caught_total}/{episode + 1}  "
                          f"returned {returned_total}/{episode + 1}", flush=True)
                    episode += 1
                    if args.view_episodes and episode >= args.view_episodes:
                        break
                    env.reset(torch.as_tensor([0], dtype=torch.int64, device=device))
                    obs = env.get_observations()["obs"]
                    phase_prev = 0
                    ret_step = -1
                    caught_this = False

                elapsed = time.perf_counter() - t0
                if ctrl_dt - elapsed > 0.0:
                    time.sleep(ctrl_dt - elapsed)
    finally:
        if env is not None:
            env.close()
        restore()


# -------------------------------------------------------------------- main
def two_stage_report(cfg, override, params, model, act_cfg, args):
    """Cold two-stage cycle report on fresh envs, one cycle per row."""
    net = load_actor(args.policy_in or args.out, args.hidden)
    assert args.eval_episodes % args.envs == 0
    _, _, _, infos = rollout_many(
        cfg, override, params, model, act_cfg, args,
        actor=lambda o: net(o), collect=False,
        seed0=args.eval_seed, episodes=args.eval_episodes)

    def cat(key):
        return np.concatenate([i[key] for i in infos])

    caught, returned = cat("ep_caught"), cat("ep_returned")
    time, dist, head, tel = (cat("ep_time"), cat("ep_dist"),
                             cat("ep_heading"), cat("ep_teleport"))
    done = returned >= 0
    n = int(done.sum())
    caught_n = int((caught[done] == 1).sum())
    returned_n = int((returned[done] == 1).sum())
    ok = done & (returned == 1)
    okn = int(ok.sum())
    print(f"COLD two-stage cycles {n}  "
          f"caught {caught_n}/{n} = {100.0 * caught_n / max(n, 1):.1f}%  "
          f"returned {returned_n}/{n} = {100.0 * returned_n / max(n, 1):.1f}%",
          flush=True)
    if okn:
        print(f"RETURN time-home median {np.median(time[ok]):.2f}s  "
              f"p90 {np.percentile(time[ok], 90):.2f}s  "
              f"final dist median {np.median(dist[ok]):.4f} m  "
              f"max {np.max(dist[ok]):.4f} m  "
              f"heading median {np.median(head[ok]):.2f} deg  "
              f"max {np.max(head[ok]):.2f} deg", flush=True)
    print(f"TELEPORT failed-return parks {int(tel[done].sum())}/{n}  "
          f"successful returns {int(tel[ok].sum())}/{okn}", flush=True)
    failed = done & (returned == 0)
    if failed.any():
        print(f"FAILURES {int(failed.sum())}: caught {int((caught[failed] == 1).sum())} "
              f"(return control) / missed {int((caught[failed] == 0).sum())} "
              f"(catch phase)", flush=True)


def strata_report(cfg, override, params, model, act_cfg, args):
    """Cold policy rollout on fixed pools + the teacher's |y| strata.

    A parked record pass (teacher code) supplies each serve's recorded catch
    point/status; the policy then plays a fresh env on the same pool, one scored
    episode per row.  The headline policy number still comes from
    ``eval/eval_unilab_sac.py``; this only localises failures.
    """
    net = load_actor(args.policy_in or args.out, args.hidden)
    nb = args.strata_episodes // args.envs
    outs, targets, status, sats = [], [], [], []
    for b in range(nb):
        seed = args.strata_seed + b
        rec = ot.record_batch(cfg, override, params, args.envs, args.envs, seed)
        _, _, _, info = rollout_batch(cfg, override, params, model, act_cfg,
                                      args.envs, args.envs, seed, args,
                                      actor=lambda o: net(o), collect=False)
        outs.append(info["outcome"])
        targets.append(rec.targets[:args.envs])
        status.append(rec.status[:args.envs])
        sats.append(info["saturation"])
        print(f"  pool {seed}: caught {info['caught']}/{args.envs}  "
              f"unfinished {info['unfinished']}  policy saturation "
              f"{100.0 * info['saturation']:.2f}%", flush=True)
    out = np.concatenate(outs)
    targets = np.concatenate(targets)
    status = np.concatenate(status)
    decided = out >= 0
    scored = status > 0
    n_dec = int(decided.sum())
    print(f"policy cold (teacher record pass for targets, fresh env per pool): "
          f"{int((out == 1).sum())}/{n_dec} = "
          f"{100.0 * (out == 1).sum() / max(n_dec, 1):.1f}%  "
          f"reachable-only {int((out[scored] == 1).sum())}/{int(scored.sum())} = "
          f"{100.0 * (out[scored] == 1).sum() / max(int(scored.sum()), 1):.1f}%  "
          f"policy saturation {100.0 * np.mean(sats):.2f}%", flush=True)
    ay = np.abs(targets[:, 1])
    for label, mask in (("|y|<1.5", ay < 1.5),
                        ("|y| 1.5-3", (ay >= 1.5) & (ay < 3.0)),
                        ("|y|>=3", ay >= 3.0)):
        sel = mask & scored
        n_s = int(sel.sum())
        c = int((out[sel] == 1).sum())
        print(f"  {label:10s} n={n_s:3d}  caught {c:3d}  "
              f"({100.0 * c / max(n_s, 1):.1f}%)", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode",
                    choices=("collect", "train", "dagger", "strata", "eval", "all"),
                    default="all")
    ap.add_argument("--twostage", action="store_true",
                    help="catch -> drive-home teacher on tc_catch_wheel_return_narrow")
    ap.add_argument("--episodes", type=int, default=1600, help="BC demo episodes")
    ap.add_argument("--dagger-episodes", type=int, default=320)
    ap.add_argument("--envs", type=int, default=64, help="rows per fresh env (<=64)")
    ap.add_argument("--seed", type=int, default=1234, help="base serve-pool seed")
    ap.add_argument("--dagger-seed", type=int, default=2000)
    ap.add_argument("--strata-episodes", type=int, default=256,
                    help="policy episodes for the |y| stratum diagnostic")
    ap.add_argument("--strata-seed", type=int, default=3000)
    ap.add_argument("--eval-episodes", type=int, default=128,
                    help="cycles scored by --mode eval (multiple of envs)")
    ap.add_argument("--eval-seed", type=int, default=5000,
                    help="first cold serve-pool seed for --mode eval")
    ap.add_argument("--cfg-seed", type=int, default=0)
    ap.add_argument("--task", default="tc_catch_wheel_narrow/mjwarp")
    ap.add_argument("--backend", default=None)
    ap.add_argument("--speed", type=float, nargs=2, default=(16.0, 20.0))
    ap.add_argument("--radius", type=float, default=1.5)
    ap.add_argument("--aim", type=float, nargs=2, default=(-5.6, 0.0))
    ap.add_argument("--calibrate", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--calib-envs", type=int, default=64)
    ap.add_argument("--data", default="/tmp/bc_teacher/demos.npz")
    ap.add_argument("--view", action="store_true",
                    help="drive one mujoco env with the saved policy in mujoco.viewer")
    ap.add_argument("--view-serves", type=int, default=8,
                    help="fixed serve pool size for --view")
    ap.add_argument("--view-episodes", type=int, default=0,
                    help="stop the viewer after N episodes (0 = until the window closes)")
    ap.add_argument("--policy-in", default=None)
    ap.add_argument("--init-policy", default=None,
                    help="warm-start the actor from this checkpoint (e.g. the catch policy)")
    ap.add_argument("--out", default="policies/bc_teacher.pt")
    ap.add_argument("--hidden", type=int, default=512)
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--batch", type=int, default=4096)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=0.0)
    ap.add_argument("--wmag", type=float, default=0.0,
                    help="sample weight 1 + wmag*mean|a| (0 = off)")
    ap.add_argument("--wsmall", type=float, default=0.0,
                    help="extra weight wsmall*exp(-mean|a|/wscale) for tiny actions")
    ap.add_argument("--wscale", type=float, default=0.06,
                    help="action-magnitude scale of the small-action weight")
    ap.add_argument("--wmin", type=float, default=0.004,
                    help="small-action weight applies above this mean |a|")
    ap.add_argument("--val-batches", type=int, default=2,
                    help="hold out the last N pool seeds")
    ap.add_argument("--dagger-rounds", type=int, default=1)
    ap.add_argument("--cpu", action="store_true")
    args = ap.parse_args()
    assert 1 <= args.envs <= 64, "keep the shared GPU load bounded (1-64 envs)"
    assert args.episodes % args.envs == 0 and args.dagger_episodes % args.envs == 0

    t_start = time.perf_counter()
    cfg, override, params, act_cfg = setup(args)
    print(f"task {args.task}  backend {cfg.training.sim_backend}  "
          f"{'two-stage' if args.twostage else 'catch'}  "
          f"serve {args.speed} r{args.radius} aim {args.aim}  "
          f"envs {1 if args.view else args.envs}  cfg_seed {args.cfg_seed}", flush=True)
    if args.view:
        actor = load_actor(args.policy_in or args.out, args.hidden)
        if args.twostage:
            run_twostage_viewer(cfg, override, params, act_cfg, actor, args)
        else:
            run_policy_viewer(cfg, override, params, act_cfg, actor, args)
        print(f"done in {time.perf_counter() - t_start:.1f}s", flush=True)
        return

    model = calibrate(cfg, override, params, args)

    if args.mode == "strata":
        strata_report(cfg, override, params, model, act_cfg, args)
        print(f"done in {time.perf_counter() - t_start:.1f}s", flush=True)
        return

    if args.mode == "eval":
        if args.twostage:
            two_stage_report(cfg, override, params, model, act_cfg, args)
        else:
            strata_report(cfg, override, params, model, act_cfg, args)
        print(f"done in {time.perf_counter() - t_start:.1f}s", flush=True)
        return

    data_path = Path(args.data)
    if args.mode in ("collect", "all"):
        print(f"collecting {args.episodes} teacher episodes "
              f"({args.episodes // args.envs} fresh envs, one episode per row)", flush=True)
        obs, act, _, infos = rollout_many(cfg, override, params, model, act_cfg, args)
        groups = np.repeat(np.arange(len(infos)), [i["transitions"] for i in infos])
        assert groups.size == obs.shape[0]
        caught = sum(i["caught"] for i in infos)
        eps = sum(i["episodes"] for i in infos)
        extra = ""
        if args.twostage:
            ret = sum(i["returned"] for i in infos)
            extra = (f", teacher returned {ret}/{eps} = "
                     f"{100.0 * ret / max(eps, 1):.1f}%")
            tel = sum(int(i["ep_teleport"].sum()) for i in infos)
            extra += f", failed-return parks {tel}"
        print(f"demo data: {obs.shape[0]} transitions from {eps} episodes, "
              f"teacher caught {caught}/{eps} = {100.0 * caught / max(eps, 1):.1f}%"
              f"{extra}", flush=True)
        data_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(data_path, obs=obs, act=act, group=groups,
                            speed=np.asarray(args.speed, dtype=np.float64),
                            radius=float(args.radius),
                            aim=np.asarray(args.aim, dtype=np.float64))
        print(f"saved {data_path} ({data_path.stat().st_size / 1e6:.1f} MB)", flush=True)

    if args.mode in ("train", "all"):
        data = np.load(data_path, allow_pickle=True)
        obs, act, groups = data["obs"], data["act"], data["group"]
        net, best = train_actor(obs, act, groups, args,
                                init_path=args.init_policy)
        save_policy(net, args.out, args.hidden)

    if args.mode in ("dagger", "all"):
        policy_path = args.policy_in or args.out
        net = load_actor(policy_path, args.hidden)
        d_obs, d_act, d_grp = [], [], []
        for rnd in range(1, args.dagger_rounds + 1):
            print(f"DAgger round {rnd}: {args.dagger_episodes} policy episodes, "
                  f"label with the teacher", flush=True)
            obs_d, act_d, pol_d, infos = rollout_many(
                cfg, override, params, model, act_cfg, args,
                actor=lambda o: net(o), collect=True,
                seed0=args.dagger_seed + 100 * (rnd - 1),
                episodes=args.dagger_episodes)
            groups_d = np.repeat(np.arange(len(infos)),
                                 [i["transitions"] for i in infos]) + 100000 * rnd
            err = np.linalg.norm(pol_d - act_d, axis=1) if act_d.size else np.zeros(0)
            sat = float(np.mean(np.abs(pol_d) > 0.99)) if pol_d.size else 0.0
            eps = sum(i["episodes"] for i in infos)
            caught = sum(i["caught"] for i in infos)
            ret_txt = ""
            if args.twostage:
                ret = sum(i["returned"] for i in infos)
                ret_txt = (f"returned {ret}/{eps} = "
                           f"{100.0 * ret / max(eps, 1):.1f}%, ")
            print(f"  visited data {obs_d.shape[0]} transitions; policy takeover episodes "
                  f"{eps}, caught {caught}/{eps} = {100.0 * caught / max(eps, 1):.1f}%, "
                  f"{ret_txt}"
                  f"|a_pi - a_teacher| mean {err.mean() if err.size else float('nan'):.4f} "
                  f"p90 {np.percentile(err, 90) if err.size else float('nan'):.4f}; "
                  f"policy saturation |a|>0.99 {100.0 * sat:.1f}%", flush=True)
            d_obs.append(obs_d)
            d_act.append(act_d)
            d_grp.append(groups_d)

            base = np.load(data_path, allow_pickle=True)
            Obs = np.concatenate([base["obs"]] + d_obs)
            Acts = np.concatenate([base["act"]] + d_act)
            Grp = np.concatenate([base["group"]] + d_grp)
            print(f"  retraining on {Obs.shape[0]} transitions", flush=True)
            net, best = train_actor(Obs, Acts, Grp, args,
                                    init_path=args.init_policy)
            out_round = args.out if args.dagger_rounds == 1 else str(
                Path(args.out).with_name(Path(args.out).stem + f"_d{rnd}.pt"))
            save_policy(net, out_round, args.hidden)
            if out_round != args.out:
                save_policy(net, args.out, args.hidden)

    print(f"done in {time.perf_counter() - t_start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
