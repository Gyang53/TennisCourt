"""Live MuJoCo window for the VA policy (near VACam + far VAFarCam), r0.5 tier.

    DISPLAY=:0 MUJOCO_GL=glfw /home/yangg/data/miniforge3/envs/ms/bin/python \
        va_sim/view_va.py --ckpt va_sim/runs/train_r05_far/va.pt --episodes 8 --speed 1

The window follows the robot; the policy sees the two rendered streams exactly as
in ``eval_va.py`` (T frames of 256x192 near + 4x-pooled 1920x640 far band).
"

W/S/A/D or the mouse move the free camera; Esc closes.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
for _p in (REPO, REPO / "eval", REPO / "va_sim"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import eval_va as ev  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", default="va_sim/runs/train_r05_far/va.pt")
    ap.add_argument("--radius", type=float, default=0.5, help="serve aim radius [m]")
    ap.add_argument("--episodes", type=int, default=8, help="serves to play")
    ap.add_argument("--speed", type=float, default=1.0, help="playback speed (0.5 = slow)")
    ap.add_argument("--cam-distance", type=float, default=6.0)
    ap.add_argument("--pool-seed", type=int, default=3000)
    args = ap.parse_args()

    import mujoco
    import mujoco.viewer
    from unilab.scripts.play_interactive import _load_viewer_model
    from unilab.visualization.playback_state import PhysicsStateApplier

    import catch_tasks.manager_terms as met
    import teacher_baseline as tb

    policy, meta = ev.load_policy(Path(args.ckpt))
    T, H, W = int(meta["T"]), int(meta["H"]), int(meta["W"])
    Hf, Wf = int(meta.get("Hf", 640)), int(meta.get("Wf", 1920))
    pool = int(meta.get("far_prepool", 4))

    cfg, override, params, act_cfg = ev.build_cfg(cfg_seed=0, radius=args.radius)
    spawn, outcome, attach, restore = tb.install_fixed_serves(
        params, args.episodes, 1, args.pool_seed, park=False)
    env = None
    try:
        env, state = ev.make_env(cfg, override, 1)
        near_cam = ev.VACam(env, H, W)
        far_cam = ev.FarCam(env, pool=pool)
        ring = ev.FrameRing(1, T, H, W)
        far_ring = ev.FrameRing(1, T, Hf // pool, Wf // pool)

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
                ring.push(near_cam.render(snap))
                far_ring.push(far_cam.render(snap))
                obs = state.obs["obs"][:, :12].to(dtype=torch.float32)
                dev = next(policy.parameters()).device
                with torch.no_grad():
                    action = policy(ring.window().to(dev), far_ring.window().to(dev),
                                    obs.to(dev))
                action = action.detach().to(device=env.device, dtype=torch.float32)
                state = env.step(action)
                ended = (state.terminated | state.truncated).detach().cpu().numpy().astype(bool)
                if bool(ended.any()):
                    got = int(env.termination_manager.get_term("caught").detach().cpu().numpy()[0])
                    played += 1
                    caught += got
                    print(f"serve {played}/{args.episodes}: {'CATCH' if got else 'miss'}",
                          flush=True)
                    ids = torch.as_tensor(np.flatnonzero(ended), dtype=torch.int64,
                                          device=env.device)
                    env.reset(ids)
                    ring.reset(np.flatnonzero(ended))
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
        print(f"done: {caught}/{played} caught", flush=True)
    finally:
        if env is not None:
            env.close()
        restore()


if __name__ == "__main__":
    main()
