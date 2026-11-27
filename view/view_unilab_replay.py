"""Replay a recorded UniLab catch rollout in the MotrixSim GUI.

The policy runs in the training backend (mjwarp/mujoco); this plays the recorded
base/ball/wheel states through MotrixSim so the trained behaviour can be
inspected in the MotrixSim window without a physics-transfer gap.

    python view_unilab_replay.py --rollout /tmp/tennis_rollout4c.npz
"""

from __future__ import annotations

import argparse
import pathlib
import time

import motrixsim
import motrixsim.render as mr
import numpy as np

SCENE = "/home/yangg/data/dev/UniLab/src/unilab/assets/scenes/tennis_catch_wheel/scene_wheel.xml"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rollout", type=pathlib.Path, required=True)
    ap.add_argument("--scene", default=SCENE)
    ap.add_argument("--fps", type=int, default=50)
    ap.add_argument("--loops", type=int, default=0, help="0 = loop forever")
    args = ap.parse_args()

    data_npz = np.load(args.rollout)
    serves = data_npz["serves"]
    model = motrixsim.load_model(args.scene)
    data = motrixsim.SceneData(model, batch=[1])

    base_fb = next(f for f in model.floating_bases if f.name == "base_free")
    ball_fb = next(f for f in model.floating_bases if f.name == "ball_free")
    base_p = np.asarray(base_fb.dof_pos_indices)
    ball_p = np.asarray(ball_fb.dof_pos_indices)
    wheel_p = np.array([model.joint_dof_pos_indices[model.get_joint_index(f"{w}_wheel_joint")]
                        for w in ("FL", "FR", "RL", "RR")])
    base_link = list(model.link_names).index("base")

    frames = len(data_npz["base_pos"])
    caught = 0
    with mr.RenderApp(headless=False) as app:
        app.launch(model, batch=1)
        cam = app.system_camera
        for loop in range(args.loops or 10**9):
            for frame in range(frames):
                pos = data.dof_pos.copy()
                pos[0, base_p[:3]] = data_npz["base_pos"][frame]
                q = data_npz["base_quat"][frame]  # wxyz -> xyzw
                pos[0, base_p[3:]] = (q[1], q[2], q[3], q[0])
                pos[0, ball_p[:3]] = data_npz["ball_pos"][frame]
                qb = data_npz["ball_quat"][frame]
                pos[0, ball_p[3:]] = (qb[1], qb[2], qb[3], qb[0])
                pos[0, wheel_p] = data_npz["wheels"][frame]
                data.set_dof_pos(pos, model)
                data.set_dof_vel(np.zeros_like(data.dof_vel))
                model.forward_kinematic(data)
                p = data_npz["base_pos"][frame]
                cam.set_view(lookat=(float(p[0]), float(p[1]), 0.75), distance=6.0,
                             elevation=-18, azimuth=-140)
                app.sync(data)
                for num, hit, steps, start, end in serves:
                    if frame == int(end):
                        caught += int(hit)
                        print(f"serve {int(num)}: {'CAUGHT' if hit else 'missed'}", flush=True)
                time.sleep(1.0 / args.fps)
            print(f"loop {loop + 1}: last recorded rate "
                  f"{100 * caught / max(len(serves) * (loop + 1), 1):.0f}%", flush=True)


if __name__ == "__main__":
    main()
