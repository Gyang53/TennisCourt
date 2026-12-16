"""Render a trained VRL policy playing serves into an MP4 (headless, third person).

    PY=/home/yangg/data/miniforge3/envs/ms/bin/python
    MUJOCO_GL=egl $PY va_sim/record_demo.py \
        --vrl va_sim/runs/vrl_far960/ppo.pt --episodes 6 --serve-speed 12 16 \
        --out va_sim/runs/demo_vrl.mp4

The window is a free camera that follows the robot; one control step = one
frame, so at 25 fps the clip plays ~2x slower than real time.  Every episode
records `ep_XX_catch/miss`, printed at the end.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np

os.environ.setdefault("MUJOCO_GL", "egl")

REPO = Path(__file__).resolve().parents[1]
for _p in (REPO, REPO / "eval", REPO / "va_sim"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--vrl", type=Path, required=True)
    ap.add_argument("--stereo", action="store_true", help="record the detector pipeline instead")
    ap.add_argument("--episodes", type=int, default=6)
    ap.add_argument("--radius", type=float, default=0.5)
    ap.add_argument("--serve-speed", type=float, nargs=2, default=None)
    ap.add_argument("--pool-seed", type=int, default=3000)
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--fps", type=int, default=25)
    ap.add_argument("--scene-eval", type=int, default=None, metavar="SEED")
    ap.add_argument("--scene-textured", action="store_true")
    ap.add_argument("--scene-ood", choices=("warm_wall", "checker_wall", "stripe_bright"), default=None)
    ap.add_argument("--out", type=Path, default=REPO / "va_sim/runs/demo_vrl.mp4")
    args = ap.parse_args()

    import imageio.v3 as iio
    import mujoco
    import torch
    from unilab.scripts.play_interactive import _load_viewer_model
    from unilab.visualization.playback_state import PhysicsStateApplier

    import eval_va as ev
    import teacher_baseline as tb

    scene_file = None
    if args.scene_ood is not None:
        from dr_scene import ood_variant

        scene_file = ood_variant(args.scene_ood)["path"]
    elif args.scene_eval is not None:
        from dr_scene import SceneRand

        scene_file = SceneRand(int(args.scene_eval), textured=args.scene_textured).variant(0)["path"]

    cfg, override, params, act_cfg = ev.build_cfg(0, args.radius, args.serve_speed, scene_file=scene_file)
    spawn, outcome, attach, restore = tb.install_fixed_serves(
        params, args.episodes, 1, args.pool_seed, park=False)
    env = None
    try:
        env, state = ev.make_env(cfg, override, 1)
        if args.stereo:
            source = ev.StereoSource(act_cfg)
            near_cam = far_cam = ring = far_ring = None
        else:
            sys.path.insert(0, str(REPO / "va_sim"))
            from train_vrl import build_vrl_policy

            ck = torch.load(args.vrl, map_location="cpu", weights_only=False)
            meta = ck["meta"]
            policy = build_vrl_policy(meta)
            policy.load_state_dict(ck["model"])
            policy.eval().to("cuda" if torch.cuda.is_available() else "cpu")
            source = ev.VRLSource(policy, int(meta["T"]), int(meta["H"]), int(meta["W"]),
                                  int(meta.get("stem", 4)))
            H, W = int(meta["H"]), int(meta["W"])
            near_cam = ev.VACam(env, H, W) if source.visual else None
            ring = ev.FrameRing(1, source.T, H, W) if source.visual else None
        source.attach(env)

        mj_model = _load_viewer_model(env, use_env_visual_model=True)
        mj_model.vis.global_.offwidth = int(args.width)
        mj_model.vis.global_.offheight = int(args.height)
        viz = mujoco.MjData(mj_model)
        applier = PhysicsStateApplier(env, mj_model, env_index=0)
        renderer = mujoco.Renderer(mj_model, args.height, args.width)
        cam = mujoco.MjvCamera()
        mujoco.mjv_defaultCamera(cam)
        cam.distance = 7.0
        cam.elevation = -20.0
        cam.azimuth = -140.0

        frames, episodes = [], []
        caught = 0
        while len(episodes) < args.episodes:
            snap = np.asarray(env.get_physics_state_snapshot())
            frames_in = None
            if ring is not None:
                ring.push(near_cam.render(snap))
                frames_in = ring.window()
            action = source.act(env, state, np.ones(1, dtype=bool), frames_in, None)
            state = env.step(action)
            post = np.asarray(env.get_physics_state_snapshot())
            applier.apply(post[0], viz)
            import catch_tasks.manager_terms as met

            pos, _, _ = met._robot(env)
            p = pos.detach().cpu().numpy()[0]
            cam.lookat[:] = (p[0], p[1], 0.7)
            renderer.update_scene(viz, camera=cam)
            frames.append(renderer.render().copy())
            ended = (state.terminated | state.truncated).detach().cpu().numpy().astype(bool)
            source.after_step(ended)
            if bool(ended.any()):
                got = int(env.termination_manager.get_term("caught").detach().cpu().numpy()[0])
                caught += got
                episodes.append(got)
                print(f"serve {len(episodes)}/{args.episodes}: "
                      f"{'CATCH' if got else 'miss'}", flush=True)
                ids = np.arange(1, dtype=np.int64)
                env.reset(torch.as_tensor(ids, dtype=torch.int64, device=env.device))
                if ring is not None:
                    ring.reset(ids)
            if len(frames) > 12000:
                print("frame cap reached", flush=True)
                break
        renderer.close()
        args.out.parent.mkdir(parents=True, exist_ok=True)
        iio.imwrite(args.out, np.stack(frames), fps=args.fps, codec="libx264",
                    quality=8, pixelformat="yuv420p")
        print(f"wrote {args.out}  {len(frames)} frames  "
              f"caught {caught}/{len(episodes)}", flush=True)
    finally:
        if "source" in locals() and hasattr(source, "close"):
            source.close()
        if "near_cam" in locals() and near_cam is not None:
            near_cam.close()
        if env is not None:
            env.close()
        restore()


if __name__ == "__main__":
    main()
