"""Live MuJoCo window for a VA policy or the stereo detector, r0.5 tier.

    # the perception front-end (stereo detector + ballistic EKF + teacher PD)
    DISPLAY=:0 MUJOCO_GL=glfw /home/yangg/data/miniforge3/envs/ms/bin/python \
        va_sim/view_va.py --stereo --episodes 8

    # a learned policy checkpoint
    DISPLAY=:0 MUJOCO_GL=glfw .../python va_sim/view_va.py \
        --ckpt va_sim/runs/train_r05_far2/va.pt --episodes 8

    # the visual-RL policy (PPO + camera encoder)
    DISPLAY=:0 MUJOCO_GL=glfw .../python va_sim/view_va.py \
        --vrl va_sim/runs/vrl_far960/ppo.pt --episodes 8

The window follows the robot every step; the source is the same one
``eval_va.py`` scores (``--stereo`` = two 1080p views + triangulation + EKF).
W/S/A/D or the mouse move the free camera; Esc closes.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
for _p in (REPO, REPO / "eval", REPO / "va_sim"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import eval_va as ev  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--stereo",
        action="store_true",
        help="drive with the stereo detector + teacher PD (no checkpoint)",
    )
    ap.add_argument(
        "--vrl", type=Path, default=None, help="train_vrl PPO checkpoint (visual RL)"
    )
    ap.add_argument("--ckpt", default="va_sim/runs/train_r05_far2/va.pt")
    ap.add_argument("--radius", type=float, default=0.5, help="serve aim radius [m]")
    ap.add_argument("--episodes", type=int, default=8, help="serves to play")
    ap.add_argument(
        "--speed", type=float, default=1.0, help="playback speed (0.5 = slow)"
    )
    ap.add_argument("--cam-distance", type=float, default=6.0)
    ap.add_argument("--pool-seed", type=int, default=3000)
    ap.add_argument(
        "--serve-speed",
        type=float,
        nargs=2,
        default=None,
        metavar=("LO", "HI"),
        help="serve speed band (default 16-20)",
    )
    ap.add_argument("--scene-eval", type=int, default=None, metavar="SEED")
    ap.add_argument("--scene-textured", action="store_true")
    ap.add_argument(
        "--scene-ood",
        choices=("warm_wall", "checker_wall", "stripe_bright"),
        default=None,
    )
    ap.add_argument(
        "--scene-file",
        type=Path,
        default=None,
        help="evaluate on an explicit scene XML (overrides --scene-eval/--scene-ood)",
    )
    args = ap.parse_args()

    import mujoco
    import mujoco.viewer
    import teacher_baseline as tb
    from unilab.scripts.play_interactive import _load_viewer_model
    from unilab.visualization.playback_state import PhysicsStateApplier

    meta = None
    if args.vrl is not None:
        from train_vrl import build_vrl_policy  # noqa: F401
    if not args.stereo and args.vrl is None:
        policy, meta = ev.load_policy(Path(args.ckpt))
        T, H, W = int(meta["T"]), int(meta["H"]), int(meta["W"])
        Hf, Wf = int(meta.get("Hf", 640)), int(meta.get("Wf", 1920))
        pool = int(meta.get("far_prepool", 4))

    scene_file = None
    if args.scene_file is not None:
        scene_file = args.scene_file
    elif args.scene_ood is not None:
        from dr_scene import ood_variant

        scene_file = ood_variant(args.scene_ood)["path"]
    elif args.scene_eval is not None:
        from dr_scene import SceneRand

        scene_file = SceneRand(int(args.scene_eval), textured=args.scene_textured).variant(0)["path"]

    cfg, override, params, act_cfg = ev.build_cfg(
        cfg_seed=0, radius=args.radius, speed=args.serve_speed, scene_file=scene_file
    )
    spawn, outcome, attach, restore = tb.install_fixed_serves(
        params, args.episodes, 1, args.pool_seed, park=False
    )
    env = None
    stereo_cam = None
    try:
        env, state = ev.make_env(cfg, override, 1)
        attach(env)
        import catch_tasks.manager_terms as met

        if args.stereo:
            control = "stereo"
            source = ev.StereoSource(act_cfg)
            stereo_cam = ev.StereoCam(env)
            near_cam = far_cam = ring = far_ring = None
        elif args.vrl is not None:
            import train_vrl as tv

            ck = torch.load(args.vrl, map_location="cpu", weights_only=False)
            meta = ck["meta"]
            policy = tv.build_vrl_policy(meta)
            policy.load_state_dict(ck["model"])
            policy.eval().to("cuda" if torch.cuda.is_available() else "cpu")
            control = "vrl"
            source = ev.VRLSource(
                policy,
                int(meta["T"]),
                int(meta["H"]),
                int(meta["W"]),
                int(meta.get("stem", 4)),
            )
            stereo_cam = None
            if source.visual:
                H, W = int(meta["H"]), int(meta["W"])
                near_cam = ev.VACam(env, H, W, fovy=getattr(source, "fovy", None))
                far_cam = None
                ring = ev.FrameRing(1, source.T, H, W)
                far_ring = None
            else:
                near_cam = far_cam = ring = far_ring = None
        else:
            control = "goal" if int(meta.get("goal_dim", 0)) else "action"
            if control == "goal":
                source = ev.GoalSource(policy, act_cfg, T, H, W, Hf=Hf, Wf=Wf)
            else:
                source = ev.VASource(policy, T, H, W, Hf=Hf, Wf=Wf)
            stereo_cam = None
            near_cam = ev.VACam(env, H, W)
            far_cam = ev.FarCam(env, pool=pool)
            ring = ev.FrameRing(1, T, H, W)
            far_ring = ev.FrameRing(1, T, Hf // pool, Wf // pool)
        source.attach(env)
        print(f"control={control}", flush=True)

        mj_model = _load_viewer_model(env, use_env_visual_model=True)
        viz = mujoco.MjData(mj_model)
        applier = PhysicsStateApplier(env, mj_model, env_index=0)

        played = caught = 0
        with mujoco.viewer.launch_passive(mj_model, viz) as viewer:
            viewer.cam.distance = args.cam_distance
            viewer.cam.elevation = -18.0
            viewer.cam.azimuth = -140.0
            played = 0
            while viewer.is_running() and played < args.episodes:
                t0 = time.perf_counter()
                snap = np.asarray(env.get_physics_state_snapshot())
                if stereo_cam is not None:
                    stereo = stereo_cam.render(snap)
                    action = source.act(
                        env, state, np.ones(1, dtype=bool), None, None, stereo
                    )
                else:
                    ring.push(near_cam.render(snap))
                    far = None
                    if far_ring is not None:
                        far_ring.push(far_cam.render(snap))
                        far = far_ring.window()
                    action = source.act(
                        env, state, np.ones(1, dtype=bool), ring.window(), far
                    )
                state = env.step(action)
                ended = (
                    (state.terminated | state.truncated)
                    .detach()
                    .cpu()
                    .numpy()
                    .astype(bool)
                )
                source.after_step(ended)
                if bool(ended.any()):
                    got = int(
                        env.termination_manager.get_term("caught")
                        .detach()
                        .cpu()
                        .numpy()[0]
                    )
                    played += 1
                    caught += got
                    print(
                        f"serve {played}/{args.episodes}: {'CATCH' if got else 'miss'}",
                        flush=True,
                    )
                    ids = torch.as_tensor(
                        np.flatnonzero(ended), dtype=torch.int64, device=env.device
                    )
                    reset_result = env.reset(ids)
                    obs_reset = reset_result[0] if isinstance(reset_result, tuple) else reset_result
                    if isinstance(obs_reset, dict):
                        fresh = obs_reset["obs"]
                    elif hasattr(obs_reset, "obs"):
                        ob = obs_reset.obs
                        fresh = ob["obs"] if isinstance(ob, dict) else ob
                    else:
                        fresh = obs_reset
                    fresh = torch.as_tensor(fresh, device=env.device)
                    state = SimpleNamespace(obs={"obs": fresh})
                    if ring is not None:
                        ring.reset(np.flatnonzero(ended))
                    if far_ring is not None:
                        far_ring.reset(np.flatnonzero(ended))
                # show the post-step state and follow the robot
                post = np.asarray(env.get_physics_state_snapshot())
                applier.apply(post[0], viz)
                pos, _, _ = met._robot(env)
                p = pos.detach().cpu().numpy()[0]
                viewer.cam.lookat[:] = (p[0], p[1], 0.75)
                viewer.sync()
                delay = env.cfg.ctrl_dt / max(args.speed, 1e-3)
                time.sleep(max(0.0, delay - (time.perf_counter() - t0)))
        if args.stereo:
            print(f"detector {source.summary()}", flush=True)
        print(f"done: {caught}/{played} caught", flush=True)
    finally:
        if "source" in locals() and hasattr(source, "close"):
            source.close()
        if "near_cam" in locals() and near_cam is not None:
            near_cam.close()
        if stereo_cam is not None:
            stereo_cam.close()
        if env is not None:
            env.close()
        restore()


if __name__ == "__main__":
    main()
