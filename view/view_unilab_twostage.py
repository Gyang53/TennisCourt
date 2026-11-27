"""Live two-stage catch -> return-home viewer in the MuJoCo window.

Phase 0 (catch): the RL catch policy drives the mecanum base to the predicted
interception point.  On a catch the viewer switches to phase 1 (return): the
model-based ``ReturnController`` plans a time-optimal trapezoid to HOME, drives
it, aligns the heading and holds until the env's ``return_complete`` fires.

Physics is the UniLab mjwarp backend (the training backend), so this is the
same rollout as ``record_scripted_return.py --controller`` but paced to real
time and rendered live instead of recorded.

    cd ~/data/dev/UniLab
    PYTHONPATH=. ~/data/miniforge3/envs/ms/bin/python \
        ~/data/tennis_robot/view/view_unilab_twostage.py \
        --catch-ckpt logs/sac/MecanumCatchWheel/2026-11-23_21-22-24_mjwarp/model_56000.pt \
        --return-ckpt logs/sac/MecanumReturnOnly/2026-11-24_19-44-44_mjwarp/model_85000.pt

    # fast tier: 16-20 m/s, aim -5.6
    ... --task mecanum_catch_return_fast/mjwarp --env-name MecanumCatchReturnFast \
        --catch-ckpt logs/sac/MecanumCatchWheelFast/2026-11-23_22-05-40_mjwarp/model_50000.pt
"""

from __future__ import annotations

import argparse
import math
import pathlib
import sys
import time

import numpy as np
import torch
from hydra import compose, initialize_config_dir

import mujoco
import mujoco.viewer

_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from unilab.base import registry as _registry
from unilab.base.env_factory import make_registry_env
from unilab.rl.algos.sac.learner import SACActor
from unilab.scripts.play_interactive import _load_viewer_model
from unilab.scripts.train_offpolicy import build_offpolicy_env_cfg_override
from unilab.visualization.playback_state import PhysicsStateApplier

# UniLab's own task registrations must run before the vendored package, which
# registers the same env names idempotently (skips what already exists).
_registry.ensure_registries()
import catch_tasks  # noqa: E402  (repo-local task code: reward/obs/terminations)
from catch_tasks import manager_terms as mt  # noqa: E402
from catch_tasks.return_controller import ReturnController, yaw_from_quat  # noqa: E402

CONF = "/home/yangg/data/dev/UniLab/src/unilab/conf/sac"
LOCAL_CONF = (_ROOT / "unilab_conf" / "sac").as_uri()
LOCAL_SCENE = _ROOT / "assets" / "tennis_catch_wheel" / "scene_wheel.xml"
HOME = np.array([-11.885, 0.0])


def build_env(task: str, env_name: str, seed: int):
    with initialize_config_dir(config_dir=CONF, version_base=None):
        cfg = compose(
            config_name="config",
            overrides=[
                f"hydra.searchpath=[{LOCAL_CONF}]",
                f"task={task}",
                "algo.num_envs=1",
                f"env.scene.model_file={LOCAL_SCENE}",
            ],
        )
    override = dict(build_offpolicy_env_cfg_override("sac", cfg) or {})
    override["seed"] = seed
    override["auto_reset"] = False
    # continuous show: never truncate the episode (the viewer re-serves manually)
    override["max_episode_seconds"] = 1.0e6
    env = make_registry_env(env_name, "mjwarp", 1, override)
    env.init_state()
    return env


def load_actor(ckpt: pathlib.Path, hidden: int, device) -> SACActor:
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    actor = SACActor(obs_dim=61, action_dim=3, hidden_dim=hidden)
    actor.load_state_dict(ck["actor"], strict=True)
    actor.to(device).eval()
    return actor


GREEN_X, GREEN_Y = 14.885, 8.485
BALL_R = 0.0335
DRAG_K = 0.5 * 1.2 * 0.6 * math.pi * BALL_R**2 / 0.057


def ball_unreachable(bpos: np.ndarray, bvel: np.ndarray, rpos: np.ndarray, *,
                     vmax: float = 4.6, horizon: float = 5.0, dt: float = 0.02) -> bool:
    """True when no cage-window crossing is reachable in time.

    Replays the ball's remaining flight (drag + bounces) and, at every
    descending crossing of the cage window, compares the distance from the base
    with ``vmax * time_left``. If no crossing is reachable the robot must give
    up instead of chasing (this is the "100% cannot catch" abort)."""
    pos = np.array(bpos, dtype=np.float64)
    v = np.array(bvel, dtype=np.float64)
    rpos = np.asarray(rpos, dtype=np.float64)[:2]
    for k in range(int(horizon / dt)):
        v[2] -= 9.81 * dt
        v = v - DRAG_K * float(np.linalg.norm(v)) * v * dt
        pos = pos + v * dt
        if pos[2] < BALL_R:
            pos[2] = BALL_R
            v[2] = abs(v[2]) * 0.6
            v[:2] *= 0.90
        if abs(pos[0]) > GREEN_X or abs(pos[1]) > GREEN_Y:
            return True
        if v[2] < 0.0 and 0.50 <= pos[2] <= 0.86:
            t = (k + 1) * dt
            need = float(np.linalg.norm(pos[:2] - rpos)) / max(t, 0.1)
            if need <= vmax and abs(pos[0]) < GREEN_X - 0.9 and abs(pos[1]) < GREEN_Y - 0.9:
                return False
    return True



def ball_catchable(spawn: np.ndarray, vel: np.ndarray, *, horizon: float = 6.0,
                   dt: float = 0.02, front: float = 7.0, back: float = 0.35) -> bool:
    """True if the serve descends through the cage window inside the green court
    and within the base's reachable band. A ball that never does is uncatchable
    without leaving the court, so the robot must not chase it."""
    pos = np.array(spawn, dtype=np.float64)
    v = np.array(vel, dtype=np.float64)
    for _ in range(int(horizon / dt)):
        v[2] -= 9.81 * dt
        v = v - DRAG_K * float(np.linalg.norm(v)) * v * dt
        pos = pos + v * dt
        if pos[2] < BALL_R:
            pos[2] = BALL_R
            v[2] = abs(v[2]) * 0.6
            v[:2] *= 0.90
        if abs(pos[0]) > GREEN_X or abs(pos[1]) > GREEN_Y:
            return False
        if (-GREEN_X + back <= pos[0] <= HOME[0] + front and abs(pos[1]) <= GREEN_Y - back
                and 0.45 <= pos[2] <= 1.3 and v[2] < 0.0):
            return True
    return False


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--catch-ckpt", required=True, type=pathlib.Path)
    ap.add_argument("--return-ckpt", type=pathlib.Path, default=None,
                    help="return actor checkpoint (unused: the controller drives the return)")
    ap.add_argument("--task", default="tc_show/mjwarp")
    ap.add_argument("--env-name", default="MecanumCatchReturn")
    ap.add_argument("--speed", type=float, nargs=2, default=(12.0, 16.0))
    ap.add_argument("--radius", type=float, default=0.5)
    ap.add_argument("--aim", type=float, nargs=2, default=(-6.2, 0.0))
    ap.add_argument("--episodes", type=int, default=0, help="0 = run until the window closes")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--hidden", type=int, default=512)
    ap.add_argument("--fps", type=int, default=50)
    ap.add_argument("--catch-seconds", type=float, default=4.0,
                    help="give up on the serve after this long without a catch")
    ap.add_argument("--hold-frames", type=int, default=25,
                    help="frames to hold at home before serving the next ball")
    ap.add_argument("--cam-distance", type=float, default=7.0)
    ap.add_argument("--debug", action="store_true", help="print return-phase state and command")
    args = ap.parse_args()

    env = build_env(args.task, args.env_name, args.seed)
    catch_actor = load_actor(args.catch_ckpt, args.hidden, env.device)
    if args.return_ckpt is not None:
        print(f"[twostage] return actor ignored (controller mode): {args.return_ckpt}")

    rows = torch.zeros(1, dtype=torch.long, device=env.device)
    env.reset(rows)
    obs = env.state.obs["obs"]

    mj_model = _load_viewer_model(env, use_env_visual_model=True)
    viz_data = mujoco.MjData(mj_model)
    applier = PhysicsStateApplier(env, mj_model, env_index=0)

    ctl = ReturnController()
    phase = 0
    steps = 0
    played = caught = returned = 0
    serve = 0
    skip = False
    hold_left = 0
    caught_this = False
    max_tilt = 0.0
    left_green = False

    def state_row():
        p, q, v = mt._robot(env)
        return (p[0].cpu().numpy(), q[0].cpu().numpy(), v[0].cpu().numpy())

    def ball_row():
        p, v = mt._ball(env)
        return (p[0].cpu().numpy(), v[0].cpu().numpy())

    layout = env.get_physics_state_layout()
    ball_joint = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_JOINT, "ball_free")
    ball_qa = int(mj_model.jnt_qposadr[ball_joint])
    ball_va = int(mj_model.jnt_dofadr[ball_joint])
    ident_q = torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float32, device=env.device)
    zero3 = torch.zeros(3, dtype=torch.float32, device=env.device)

    def serve_ball() -> None:
        """Put a new ball on the court without touching the robot or the env."""
        spawn, vel = mt.sample_serves(
            env.rng, 1, env.device,
            speed_range=(float(args.speed[0]), float(args.speed[1])),
            radius=args.radius, aim=(float(args.aim[0]), float(args.aim[1])),
        )
        parts = layout.split_state(
            np.asarray(env.get_physics_state_snapshot()[0], dtype=np.float64)
        )
        qpos = torch.as_tensor(parts.qpos, dtype=torch.float32, device=env.device).clone()
        qvel = torch.as_tensor(parts.qvel, dtype=torch.float32, device=env.device).clone()
        qpos[ball_qa:ball_qa + 7] = torch.cat([spawn[0], ident_q])
        qvel[ball_va:ball_va + 6] = torch.cat([vel[0], zero3])
        env._backend.set_state_tensor(rows, qpos.unsqueeze(0), qvel.unsqueeze(0))
        mt.catch_state(env).reset_rows(rows, spawn, vel)
        env.action_manager.reset(rows)

    def start_serve(hard: bool = False) -> None:
        nonlocal phase, steps, obs, skip, hold_left, serve, max_tilt, left_green, caught_this
        terminated = env.state is not None and bool(
            (env.state.terminated | env.state.truncated)[0]
        )
        if hard or terminated:
            # only when the env terminated (left the green / tipped)
            env.reset(rows)
        serve_ball()
        st = env.step(torch.zeros((1, 3), dtype=torch.float32, device=env.device))
        obs = st.obs["obs"]
        max_tilt = 0.0
        left_green = False
        caught_this = False
        bp, bv = ball_row()
        skip = not ball_catchable(bp, bv)
        phase = 0
        steps = 0
        hold_left = 0
        if skip:
            print("[twostage] serve predicted to leave the court -> not chasing", flush=True)

    with mujoco.viewer.launch_passive(mj_model, viz_data) as viewer:
        viewer.cam.distance = args.cam_distance
        viewer.cam.elevation = -18.0
        viewer.cam.azimuth = -140.0
        p, _, _ = state_row()
        viewer.cam.lookat[:] = (p[0], p[1], 0.75)
        start_serve()
        while viewer.is_running() and (args.episodes == 0 or played < args.episodes):
            t0 = time.perf_counter()
            if phase == 2:
                # hold at HOME, then put the next ball on the court (no env reset)
                hold_left -= 1
                if hold_left <= 0:
                    start_serve()
                applier.apply(env.get_physics_state_snapshot()[0], viz_data)
                pos, _, _ = state_row()
                viewer.cam.lookat[:] = (pos[0], pos[1], 0.75)
                viewer.sync()
                time.sleep(max(0.0, 1.0 / args.fps - (time.perf_counter() - t0)))
                continue
            if phase == 0 and not skip:
                pos0, quat0, vel0 = state_row()
                bp0, bv0 = ball_row()
                near_edge = (abs(pos0[0]) > GREEN_X - 0.9
                             or abs(pos0[1]) > GREEN_Y - 0.9)
                up0 = 1.0 - 2.0 * (quat0[1] ** 2 + quat0[2] ** 2)
                give_up = ""
                if near_edge:
                    give_up = "edge"
                elif up0 < math.cos(math.radians(45.0)):
                    give_up = "tilt"
                elif steps % 5 == 0 and ball_unreachable(bp0, bv0, pos0):
                    give_up = "unreachable"
                if give_up:
                    phase = 1
                    serve += 1
                    caught_this = False
                    ctl.start(pos0, vel0, yaw_from_quat(quat0))
                    print(f"[twostage] {give_up} guard -> giving up the serve and returning",
                          flush=True)
                elif (float(np.linalg.norm(bp0[:2] - pos0[:2])) < 0.4
                      and bv0[2] < 0.0 and bp0[2] < 1.2):
                    # settle assist: the base is under the descending ball, so
                    # stop adjusting and let it drop into the cage
                    action = torch.zeros((1, 3), dtype=torch.float32, device=env.device)
                else:
                    with torch.no_grad():
                        action, _, _ = catch_actor(obs)
            elif phase == 1:
                pos, quat, vel = state_row()
                wz_meas = float(mt._robot_ang_vel(env)[0, 2].cpu())
                yaw = yaw_from_quat(quat)
                vx, vy, wz = ctl.step(pos, vel, yaw, 0.02, wz_meas)
                action = torch.from_numpy(ctl.to_action(vx, vy, wz, yaw)).unsqueeze(0).to(env.device)
                if args.debug and steps % 20 == 0:
                    print(f"    ret {steps:3d} p=({pos[0]:7.3f},{pos[1]:7.3f}) "
                          f"v=({vel[0]:6.2f},{vel[1]:6.2f}) yaw={math.degrees(yaw):6.1f} "
                          f"phase={ctl.phase} vw=({vx:5.2f},{vy:5.2f},{wz:5.2f})", flush=True)
            else:
                action = torch.zeros((1, 3), dtype=torch.float32, device=env.device)

            st = env.step(action)
            obs = st.obs["obs"]
            steps += 1
            pos, quat, vel = state_row()
            yaw = yaw_from_quat(quat)
            done = bool((st.terminated | st.truncated)[0])
            bp, bv = ball_row()
            up_z = 1.0 - 2.0 * (quat[1] ** 2 + quat[2] ** 2)
            max_tilt = max(max_tilt, math.degrees(math.acos(max(-1.0, min(1.0, up_z)))))
            if abs(pos[0]) > GREEN_X - 0.35 or abs(pos[1]) > GREEN_Y - 0.35:
                left_green = True

            if phase == 0:
                if skip:
                    ball_out = abs(bp[0]) > GREEN_X or abs(bp[1]) > GREEN_Y
                    if ball_out or steps * 0.02 >= args.catch_seconds or done:
                        played += 1
                        print(f"[twostage] serve {serve + 1}: ball out of court, not chased "
                              f"| caught {caught}/{played}", flush=True)
                        start_serve()
                elif bool(mt.is_caught(env)[0]):
                    phase = 1
                    serve += 1
                    caught += 1
                    caught_this = True
                    ctl.start(pos, vel, yaw)
                    print(f"[twostage] serve {serve}: CAUGHT at "
                          f"({pos[0]:.2f}, {pos[1]:.2f}) yaw {math.degrees(yaw):.0f} deg "
                          f"-> returning (d={float(np.linalg.norm(HOME - pos[:2])):.2f} m)", flush=True)
                elif done or bool(mt.is_out(env)[0]) or steps * 0.02 >= args.catch_seconds:
                    if done:
                        played += 1
                        print(f"[twostage] serve {serve + 1}: missed "
                              f"(left court / tipped) | caught {caught}/{played}", flush=True)
                        start_serve(hard=True)
                    else:
                        # missed but still inside the court: drive home by command
                        # so the next serve does not teleport the base
                        phase = 1
                        serve += 1
                        caught_this = False
                        ctl.start(pos, vel, yaw)
                        print(f"[twostage] serve {serve}: missed -> returning home", flush=True)
            elif phase == 1:
                if bool(mt.return_complete(env, hold_steps=10)[0]) or done:
                    ok = bool(mt.return_complete(env, hold_steps=10)[0])
                    returned += int(ok)
                    played += 1
                    err = float(np.linalg.norm(HOME - pos[:2]))
                    print(f"[twostage] serve {serve}: {'caught' if caught_this else 'missed'}, "
                          f"{'HOME' if ok else 'return FAILED'} "
                          f"err {err:.2f} m, yaw {math.degrees(yaw):.0f} deg, "
                          f"max tilt {max_tilt:.1f} deg, in green {not left_green}  |  "
                          f"caught {caught}/{played}, returned {returned}/{played}", flush=True)
                    phase = 2
                    hold_left = args.hold_frames

            applier.apply(env.get_physics_state_snapshot()[0], viz_data)
            viewer.cam.lookat[:] = (pos[0], pos[1], 0.75)
            viewer.sync()
            time.sleep(max(0.0, 1.0 / args.fps - (time.perf_counter() - t0)))

    print(f"[twostage] done: caught {caught}/{played}, returned {returned}/{played}")
    env.close()


if __name__ == "__main__":
    main()
