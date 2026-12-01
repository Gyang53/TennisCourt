"""Watch a UniLab four-wheel catch checkpoint in the MotrixSim GUI.

The policy was trained on mjwarp with raw wheel-velocity actions; this drives the
same MJCF (MotrixLab's raised-cage scene, copied into the UniLab assets) through
MotrixSim and opens the interactive window.

    python view_unilab_catch.py --ckpt <run>/model_6000.pt
    python view_unilab_catch.py --ckpt ... --speed 16 20 --radius 4.9
"""

from __future__ import annotations

import argparse
import math
import pathlib
import time

import motrixsim
import motrixsim.render as mr
import numpy as np
import torch
from torch import nn

SCENE = "/home/yangg/data/dev/UniLab/src/unilab/assets/scenes/tennis_catch_wheel/scene_wheel.xml"
CTRL_HZ = 50.0
EPISODE_STEPS = 200
CAGE_HALF = 0.21
CAGE_LOW, CAGE_HIGH = 0.344, 0.704
WHEEL_MAX = 60.0
WHEEL_SLEW = 1.0   # rad/s per control step (~4.9 m/s^2 base accel)
# MotrixSim ignores <option density/viscosity>; apply the same quadratic drag the
# training backend gets from MuJoCo's fluid model.
DRAG_K = 0.5 * 1.2 * 0.6 * math.pi * 0.0335**2 / 0.057


class SACActor(nn.Module):
    def __init__(self, obs_dim: int = 61, hidden: int = 512, action_dim: int = 4):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.LayerNorm(hidden), nn.SiLU(),
            nn.Linear(hidden, hidden // 2), nn.LayerNorm(hidden // 2), nn.SiLU(),
            nn.Linear(hidden // 2, hidden // 4), nn.LayerNorm(hidden // 4), nn.SiLU(),
        )
        self.fc_mu = nn.Linear(hidden // 4, action_dim)
        self.fc_logstd = nn.Linear(hidden // 4, action_dim)
        self.register_buffer("action_scale", torch.ones(action_dim))
        self.register_buffer("action_bias", torch.zeros(action_dim))

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        x = self.net(obs)
        return torch.tanh(self.fc_mu(x)) * self.action_scale + self.action_bias


def sample_serve(rng, speed=(12.0, 16.0), radius=0.5, clearance=(0.6, 1.0), aim=(-4.9, 0.0)):
    for _ in range(200):
        bx = float(np.clip(aim[0] + rng.uniform(-radius, radius), -6.2, -1.2))
        by = float(np.clip(aim[1] + rng.uniform(-radius, radius), -3.6, 3.6))
        side = -1.0 if by >= 0 else 1.0
        spawn = np.array([11.885 + rng.uniform(0.2, 1.4), side * rng.uniform(0.3, 3.8),
                          rng.uniform(2.0, 2.6)])
        speed_v = rng.uniform(*speed)
        dx, dy = bx - spawn[0], by - spawn[1]
        length = math.hypot(dx, dy)
        dz = 0.0335 - spawn[2]
        disc = speed_v**4 - 9.81 * (9.81 * length * length + 2.0 * dz * speed_v * speed_v)
        if disc < 0 or spawn[0] * dx >= 0:
            continue
        tan_t = (speed_v**2 - math.sqrt(disc)) / (9.81 * length)
        elev = math.atan(tan_t)
        v0 = np.array([speed_v * math.cos(elev) * dx / length,
                       speed_v * math.cos(elev) * dy / length,
                       speed_v * math.sin(elev)])
        t_net = -spawn[0] / v0[0]
        z_net = spawn[2] + v0[2] * t_net - 0.5 * 9.81 * t_net**2
        if z_net - 1.07 - 0.0335 >= rng.uniform(*clearance):
            return spawn, v0
    return np.array([12.0, 0.0, 2.2]), np.array([-13.0, 0.0, 4.0])


def quat_rotate_inverse(q, v):
    """q is xyzw; rotate v by the inverse of q."""
    x, y, z, w = q
    # inverse rotation matrix
    r = np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y)],
        [2 * (x * y - w * z), 1 - 2 * (x * x + z * z), 2 * (y * z + w * x)],
        [2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)],
    ])
    return r.T @ v


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, type=pathlib.Path)
    ap.add_argument("--scene", default=SCENE)
    ap.add_argument("--speed", type=float, nargs=2, default=(12.0, 16.0))
    ap.add_argument("--radius", type=float, default=0.5)
    ap.add_argument("--aim", type=float, nargs=2, default=(-4.9, 0.0),
                    help="first-bounce aim point of the serve (task config value)")
    ap.add_argument("--episodes", type=int, default=0, help="0 = run until the window closes")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fps", type=int, default=50)
    ap.add_argument("--hidden", type=int, default=512)
    ap.add_argument("--no-slew", action="store_true", help="write the target speed directly")
    ap.add_argument("--slew", type=float, default=WHEEL_SLEW, help="wheel speed slew per control step (rad/s)")
    ap.add_argument("--no-drag", action="store_true", help="do not emulate the ball air drag")
    ap.add_argument("--wide", action="store_true", help="fixed wide camera instead of following")
    ap.add_argument("--smooth", action="store_true", help="low-pass the policy commands and ramp the yaw")
    ap.add_argument("--debug", action="store_true", help="print per-step state and action diagnostics")
    ap.add_argument("--actions", choices=("four_wheel", "velocity"), default="four_wheel",
                    help="four_wheel: 4 wheel targets; velocity: forward/left/yaw + wheel IK")
    ap.add_argument("--vmax", type=float, nargs=3, default=(4.0, 4.5, 3.0),
                    help="velocity-mode limits: forward, left, yaw rate")
    ap.add_argument("--accel", type=float, nargs=2, default=(3.5, 2.5))
    ap.add_argument("--decel", type=float, nargs=2, default=(5.0, 5.0))
    ap.add_argument("--yaw-accel", type=float, default=3.0)
    ap.add_argument("--wheel-slew", type=float, default=10.0,
                    help="velocity mode: wheel target change per control step (rad/s), matches training")
    args = ap.parse_args()

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    action_dim = 4 if args.actions == "four_wheel" else 3
    actor = SACActor(hidden=args.hidden, action_dim=action_dim)
    actor.load_state_dict(ck["actor"], strict=True)
    actor.eval()

    model = motrixsim.load_model(args.scene)
    data = motrixsim.SceneData(model, batch=[1])
    link_names = list(model.link_names)
    base_i = link_names.index("base")
    ball_i = link_names.index("ball")
    ball_fb = next(f for f in model.floating_bases if f.name == "ball_free")
    ball_p = np.asarray(ball_fb.dof_pos_indices)
    ball_v = np.asarray(ball_fb.dof_vel_indices)
    wheel_joints = [model.get_joint_index(f"{p}_wheel_joint") for p in ("FL", "FR", "RL", "RR")]
    wheel_v = np.array([model.joint_dof_vel_indices[i] for i in wheel_joints])

    rng = np.random.default_rng(args.seed)
    traj = np.zeros((240, 3))
    age = 0

    def reset():
        nonlocal age
        pos = data.dof_pos.copy()
        vel = data.dof_vel.copy()
        pos[0, :7] = (-11.885, 0.0, 0.1555, 0.0, 0.0, math.sin(math.pi / 4), math.cos(math.pi / 4))
        vel[0, :6] = 0.0
        vel[0, wheel_v] = 0.0
        spawn, v0 = sample_serve(rng, args.speed, args.radius, aim=args.aim)
        pos[0, ball_p[:3]] = spawn
        pos[0, ball_p[3:]] = (1.0, 0.0, 0.0, 0.0)
        vel[0, ball_v] = np.concatenate([v0, (0.0, 0.0, 0.0)])
        data.set_dof_pos(pos, model)
        data.set_dof_vel(vel)
        data.actuator_ctrls = np.zeros((1, 4), np.float32)
        model.forward_kinematic(data)
        traj[:] = 0.0
        traj[0] = spawn
        age = 0

    def observation():
        nonlocal age
        poses = model.get_link_poses(data)
        base = poses[0, base_i]
        ball = poses[0, ball_i]
        vel = data.dof_vel[0]
        vels = model.get_link_velocities(data)[0, ball_i, :3].copy()
        q = base[3:7]
        x, y, z, w = q
        yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        age = min(age + 1, 239)
        traj[age] = ball[:3]
        idx = np.clip((np.linspace(0, 1, 16) * age).astype(int), 0, 239)
        path = traj[idx]
        return np.concatenate([
            (base[:2] - np.array([-11.885, 0.0])) / 5.0,
            vel[:2] / 5.0,
            [math.sin(yaw), math.cos(yaw)],
            (ball[:3] - base[:3]) / 5.0,
            vels / 20.0,
            ((path[:, :2] - np.array([-11.885, 0.0])).reshape(-1)) / 5.0,
            path[:, 2] / 3.0,
            [age * 0.02 / 4.0],
        ]).astype(np.float32)

    wheel_ref = np.zeros(4)
    v_cmd = np.zeros(2)
    a_filt = np.zeros(3 if args.actions == "velocity" else 4)
    wz_cmd = 0.0
    G_FORE, G_LAT, G_YAW = 0.09958, 0.09712, 0.18613
    caught = played = 0
    reset()
    obs = torch.from_numpy(observation()).unsqueeze(0)
    with mr.RenderApp(headless=False) as app:
        app.launch(model, batch=1)
        cam = app.system_camera
        app.sync(data)
        steps = 0
        result = 0
        max_tilt = 0.0
        yaw_sum = yaw_max = 0.0
        yaw_steps = 0
        while args.episodes == 0 or played < args.episodes:
            t0 = time.perf_counter()
            with torch.no_grad():
                action = actor(obs)[0].numpy()
            if args.smooth:
                a_filt = 0.35 * action + 0.65 * a_filt
                action = a_filt
            if args.actions == "four_wheel":
                target = np.clip(action, -1.0, 1.0) * WHEEL_MAX
                if args.no_slew:
                    wheel_ref = target
                else:
                    wheel_ref = wheel_ref + np.clip(target - wheel_ref, -args.slew, args.slew)
            else:
                # original interface: forward/left (m/s) + yaw rate, ramped from standstill
                v_target = np.clip(action[:2], -1.0, 1.0) * np.array(args.vmax[:2])
                rate = np.where(np.abs(v_target) > np.abs(v_cmd), args.accel, args.decel) * 0.02
                v_cmd = v_cmd + np.clip(v_target - v_cmd, -rate, rate)
                fwd, left = v_cmd[0] * 0.94, v_cmd[1] * 0.93
                wz = np.clip(action[2], -1.0, 1.0) * args.vmax[2] * 0.95
                vx_b, vy_b = left, -fwd
                c = -vx_b / G_FORE
                l = vy_b / G_LAT
                rate_yaw = args.yaw_accel * 0.02
                wz_cmd = wz_cmd + np.clip(wz - wz_cmd, -rate_yaw, rate_yaw)
                y = wz_cmd / G_YAW
                target = np.array([c + l + y, c - l - y, c - l + y, c + l - y])
                wheel_ref = wheel_ref + np.clip(target - wheel_ref, -args.wheel_slew, args.wheel_slew)
            data.actuator_ctrls = wheel_ref.astype(np.float32)[None, :]
            for _ in range(40):
                motrixsim.step(model, data)
                if not args.no_drag:
                    vel = data.dof_vel.copy()
                    bv = vel[0, ball_v[:3]]
                    speed = float(np.linalg.norm(bv))
                    vel[0, ball_v[:3]] = bv - DRAG_K * speed * bv * model.options.timestep
                    data.set_dof_vel(vel)
            steps += 1
            obs = torch.from_numpy(observation()).unsqueeze(0)
            poses = model.get_link_poses(data)
            base = poses[0, base_i]
            ball = poses[0, ball_i]
            qx, qy, qz, qw = base[3:7]
            up_z = 1.0 - 2.0 * (qx * qx + qy * qy)
            wz_meas = abs(float(model.get_link_velocities(data)[0, base_i, 5]))
            yaw_sum += wz_meas
            yaw_max = max(yaw_max, wz_meas)
            yaw_steps += 1
            max_tilt = max(max_tilt, math.degrees(math.acos(max(-1.0, min(1.0, up_z)))))
            rel = quat_rotate_inverse(base[3:7], ball[:3] - base[:3])
            if args.debug and steps % 5 == 0:
                lv = model.get_link_velocities(data)[0, base_i, :2]
                print(f"  {steps:3d} base {base[0]:7.3f} {base[1]:6.3f} "
                      f"dofv {data.dof_vel[0][0]:6.2f} {data.dof_vel[0][1]:6.2f} "
                      f"linkv {lv[0]:6.2f} {lv[1]:6.2f} "
                      f"ball {ball[0]:7.3f} {ball[1]:6.3f} {ball[2]:5.2f} "
                      f"rel {rel[0]:6.2f} {rel[1]:6.2f} {rel[2]:5.2f} "
                      f"act {action[0]:5.2f} {action[1]:5.2f} {action[2]:5.2f} "
                      f"wr {wheel_ref[0]:6.1f} {wheel_ref[1]:6.1f} "
                      f"{wheel_ref[2]:6.1f} {wheel_ref[3]:6.1f}", flush=True)
            inside = (abs(rel[0]) < CAGE_HALF and abs(rel[1]) < CAGE_HALF
                      and CAGE_LOW < rel[2] < CAGE_HIGH)
            out = abs(ball[1]) > 9.0 or ball[0] < -15.0 or ball[0] > 15.0
            if inside:
                result = 1
            if inside or out or steps >= EPISODE_STEPS:
                played += 1
                caught += result
                print(f"serve {played}: {'CAUGHT' if result else 'missed'} "
                      f"{caught}/{played} = {100 * caught / played:.0f}%  ({steps} steps, "
                      f"max tilt {max_tilt:.1f} deg, yaw |wz| mean "
                      f"{yaw_sum / max(yaw_steps, 1):.2f} max {yaw_max:.2f} rad/s)", flush=True)
                yaw_sum = yaw_max = 0.0
                yaw_steps = 0
                reset()
                obs = torch.from_numpy(observation()).unsqueeze(0)
                steps = 0
                result = 0
                max_tilt = 0.0
                wheel_ref = np.zeros(4)
                cam.set_view(lookat=(-11.5, 0.0, 0.8), distance=9.0, elevation=-18, azimuth=-140)
            else:
                p = base[:3]
                cam.set_view(lookat=(float(p[0]), float(p[1]), 0.75), distance=6.0,
                             elevation=-18, azimuth=-140)
            app.sync(data)
            time.sleep(max(0.0, 1.0 / args.fps - (time.perf_counter() - t0)))


if __name__ == "__main__":
    main()
