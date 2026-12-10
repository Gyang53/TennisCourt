"""Collect a stereo-band ball dataset with *projected* labels for the learned detector.

Each row gets one fixed serve from the env's own ``reset_catch`` pool.  By
default the privileged teacher drives (``--drive teacher``), so the camera sees
the same motion/background distribution as deployment; ``--drive zero`` keeps
the base at home (the v1 behaviour, where frames only cover the home view).
Every ``--stride`` control steps the true ball centre is projected into both
stereo bands with the same pinhole model as ``detect.ray``; the two band images
are downsampled and stored with the label in **full-band pixel** coordinates.
Frames where the ball is behind the camera or leaves the band by a margin are
dropped.  Sampled frames where *neither* view sees the ball are stored as
background-only negatives (``vis`` false, zero label) every ``--neg-stride``
sampled steps, which teach the detector to stay quiet on walls/clutter.
Visual ``DomainRand`` is attached to the stereo camera (lighting,
court/ball colour, photometry, camera pose) so the detector sees appearance
variation; ``--dr-seed 0`` enables it (default: clean frames, like the
eval harness's DR-off default).  ``--scene-dr SEED`` additionally swaps the
scene XML through ``dr_scene.SceneRand`` every ``--scene-every`` episodes
(cycle = episode_index // scene-every), so backgrounds/clutter are part of the
training distribution; default off keeps the committed scene.

    PYTHONNOUSERSITE=1 MUJOCO_GL=egl \
      /home/yangg/data/miniforge3/envs/ms/bin/python va_sim/detector/collect_det.py \
      --episodes 16 --scene-dr 5 --scene-every 8 --out /tmp/det_v2_smoke

Output (``--out``):

* ``meta.json`` -- camera constants, band/stored resolution, DR seed, counts;
* ``ep_XXXX.npz`` -- ``left/right`` ``(n, H, W, 3)`` uint8 bands,
  ``u/v`` ``(n, 2)`` full-band pixels (columns ``[left, right]``),
  ``vis`` ``(n, 2)`` bool, ``step (n,)``.

The projected label is compared against ``detect.blob`` on clean-ish frames;
the mean/median pixel error is printed and stored in ``meta.json``.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO), str(REPO / "eval"), str(REPO / "va_sim")]

import detect as geom  # noqa: E402
import eval_va as ev  # noqa: E402
import goals as gs  # noqa: E402
import teacher_baseline as tb  # noqa: E402
from detector import det as learned  # noqa: E402
from dr import DomainRand  # noqa: E402

BAND_W = int(geom.W)
BAND_H = int(geom.CROP[1] - geom.CROP[0])
MARGIN = 8.0                       # keep labels away from the band edge [px]
MAX_STEPS = 200                    # env timeout; a serve is resolved by then


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--episodes", type=int, default=8, help="serves to collect")
    ap.add_argument("--stride", type=int, default=2,
                    help="store every k-th control step (default 2)")
    ap.add_argument("--out", type=Path, default=REPO / "va_sim" / "data" / "det",
                    help="output directory")
    ap.add_argument("--envs", type=int, default=8, help="rows per env batch (<=8)")
    ap.add_argument("--cfg-seed", type=int, default=0)
    ap.add_argument("--radius", type=float, default=0.5)
    ap.add_argument("--serve-speed", type=float, nargs=2, default=[12.0, 16.0],
                    metavar=("LO", "HI"))
    ap.add_argument("--pool-seed", type=int, default=7000,
                    help="serve-pool seed of batch 0 (batch b gets pool-seed + b)")
    ap.add_argument("--scale", type=int, default=2,
                    help="band downsample factor; stored = 1920x640 / scale "
                         "(default 2 = 960x320, the v2 detector resolution; "
                         "4 is the fast/CPU option)")
    ap.add_argument("--max-steps", type=int, default=MAX_STEPS)
    ap.add_argument("--dr-seed", type=int, default=-1,
                    help="enable visual DomainRand with this seed "
                         "(default -1 = clean frames; same convention as eval)")
    ap.add_argument("--dr-strength", type=float, default=1.0)
    ap.add_argument("--scene-dr", type=int, default=-1,
                    help="scene-variant seed (dr_scene.SceneRand); default -1 "
                         "keeps the committed scene")
    ap.add_argument("--scene-every", type=int, default=8,
                    help="episodes per scene variant cycle (default 8); "
                         "cycle = episode_index // scene-every")
    ap.add_argument("--neg-stride", type=int, default=4,
                    help="store a background-only (no-ball) frame every k-th "
                         "sampled step while neither view sees the ball "
                         "(default 4; <=0 disables negatives)")
    ap.add_argument("--drive", choices=("zero", "teacher"), default="teacher",
                    help="closed-loop collection policy: 'teacher' (default) "
                         "drives the privileged teacher, so frames/negatives "
                         "cover the camera motion seen at deployment (required "
                         "for the temporal diff); 'zero' keeps the base at "
                         "home (the v1 behaviour)")
    return ap.parse_args()


def finish_episode(path: Path, buf: list) -> int:
    """Write one episode's sampled frames; returns the sample count."""
    if not buf:
        return 0
    left = np.stack([s[0] for s in buf])
    right = np.stack([s[1] for s in buf])
    u = np.asarray([s[2] for s in buf], dtype=np.float32)
    v = np.asarray([s[3] for s in buf], dtype=np.float32)
    vis = np.asarray([s[4] for s in buf], dtype=bool)
    step = np.asarray([s[5] for s in buf], dtype=np.int32)
    np.savez_compressed(path, left=left, right=right, u=u, v=v, vis=vis, step=step)
    return len(buf)


def main() -> None:
    args = parse_args()
    if args.scale < 1 or BAND_W % args.scale or BAND_H % args.scale:
        sys.exit(f"--scale {args.scale} must divide the band {BAND_W}x{BAND_H}")
    if not 1 <= args.envs:
        sys.exit("--envs must be >= 1")
    if args.scene_every < 1:
        sys.exit("--scene-every must be >= 1")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    stored_w, stored_h = BAND_W // args.scale, BAND_H // args.scale
    cfg, override, params, _act_cfg = ev.build_cfg(
        args.cfg_seed, args.radius, list(args.serve_speed))
    scene_rng = None
    if args.scene_dr >= 0:
        from dr_scene import SceneRand

        scene_rng = SceneRand(int(args.scene_dr))
    scene_log = {}
    # imported after build_cfg: unilab registers the env names first, so the
    # vendored catch_tasks registrations stay idempotent
    import catch_tasks.manager_terms as met
    # camera-pose jitter would desynchronise the render from the nominal
    # pose used in the label projection -> appearance DR only.
    bg_geoms = ("court", "ground", "far_wall_low", "far_wall_high",
                "side_wall_py", "side_wall_ny")
    dr = (DomainRand(args.dr_seed, strength=args.dr_strength, camera=False,
                     geoms=bg_geoms)
          if args.dr_seed >= 0 else None)

    for stale in out.glob('ep_*.npz'):
        stale.unlink()
    ep_idx = 0
    batch = 0
    total_samples = 0
    total_negatives = 0
    per_view = [0, 0]
    errors = []                                  # projected vs blob, band px
    wall_face_meta = np.inf
    t_start = time.perf_counter()
    while ep_idx < args.episodes:
        if scene_rng is None:
            rows = min(args.envs, args.episodes - ep_idx)
        else:
            # every row in one env batch shares a variant, so trim the batch to
            # the cycle boundary and rebuild cfg/env on the variant
            cycle = ep_idx // args.scene_every
            rows = min(args.envs, args.episodes - ep_idx,
                       args.scene_every - ep_idx % args.scene_every)
            variant = scene_rng.variant(cycle)
            scene_log[cycle] = {"file": str(variant["path"]),
                                "desc": variant["desc"]}
            # build_cfg sets both cfg.env.scene.model_file and the module-level
            # override that StereoCam compiles; rebuilding keeps them paired
            cfg, override, params, _act_cfg = ev.build_cfg(
                args.cfg_seed, args.radius, list(args.serve_speed),
                scene_file=variant["path"])
        pool_seed = args.pool_seed + batch
        _spawn, _outcome, attach, restore = tb.install_fixed_serves(
            params, rows, rows, pool_seed, park=False)
        env = None
        cam = None
        try:
            env, state = ev.make_env(cfg, override, rows)
            attach(env)
            teacher = ev.TeacherSource(_act_cfg) if args.drive == "teacher" else None
            if teacher is not None:
                teacher.attach(env)
            cam = ev.StereoCam(env)
            # The serve spawns behind (or inside) the visual far wall for some
            # pool entries; the wall is contype=0 so the ball flies through it
            # unseen.  Labels must not claim those frames are visible.
            import mujoco

            wall_id = mujoco.mj_name2id(cam.model, mujoco.mjtObj.mjOBJ_GEOM,
                                        "far_wall_low")
            wall_face = (float(cam.model.geom_pos[wall_id, 0]
                               - cam.model.geom_size[wall_id, 0])
                         if wall_id >= 0 else np.inf)
            wall_face_meta = min(wall_face_meta, wall_face)
            if dr is not None:
                dr.resample()
                cam.dr = dr
            buffers = [[] for _ in range(rows)]
            active = np.ones(rows, dtype=bool)
            zero = torch.zeros((rows, 3), dtype=torch.float32, device=env.device)
            steps = 0
            while active.any() and steps < args.max_steps:
                snapshot = np.asarray(env.get_physics_state_snapshot())
                obs = state.obs["obs"][:, :6].detach().cpu().numpy()
                robot_xy = gs.HOME + 5.0 * obs[:, 0:2]
                yaw = np.arctan2(obs[:, 4], obs[:, 5])
                ball_np = met._ball(env)[0].detach().cpu().numpy()

                labels = [None] * rows
                sampled = (steps % args.stride) == 0
                if sampled:
                    for row in np.flatnonzero(active):
                        views = []
                        for lateral in (geom.BASE_LATERAL, -geom.BASE_LATERAL):
                            pr = learned.project_band(ball_np[row], robot_xy[row],
                                                      yaw[row], lateral)
                            if pr is None:
                                views.append((0.0, 0.0, False))
                                continue
                            u, v, _s = pr
                            vis = (MARGIN <= u < BAND_W - MARGIN
                                   and MARGIN <= v < BAND_H - MARGIN
                                   and ball_np[row][0] < wall_face - 0.02)
                            views.append((u, v, bool(vis)))
                        labels[row] = views
                neg_pick = (sampled and args.neg_stride > 0
                            and (steps // max(args.stride, 1)) % args.neg_stride == 0)
                pos_rows = [r for r in np.flatnonzero(active)
                            if labels[r] is not None
                            and any(view[2] for view in labels[r])]
                neg_rows = [r for r in np.flatnonzero(active)
                            if labels[r] is not None and neg_pick
                            and not any(view[2] for view in labels[r])]

                if pos_rows or neg_rows:
                    left, right = cam.render(snapshot)
                    for row in pos_rows:
                        lab = labels[row]
                        u2 = np.asarray([lab[0][0], lab[1][0]], dtype=np.float32)
                        v2 = np.asarray([lab[0][1], lab[1][1]], dtype=np.float32)
                        vis2 = np.asarray([lab[0][2], lab[1][2]], dtype=bool)
                        for view, band in enumerate((left[row], right[row])):
                            if not vis2[view]:
                                continue
                            b = geom.blob(band)          # full-res sanity check
                            if b is not None:
                                bu, bv, _n = b
                                errors.append((bu - u2[view],
                                               (bv - geom.CROP[0]) - v2[view]))
                        buffers[row].append((
                            learned.downsample(left[row], args.scale),
                            learned.downsample(right[row], args.scale),
                            u2, v2, vis2, steps))
                    for row in neg_rows:
                        # background-only frame: both views have no ball, so the
                        # trainer learns to suppress walls/clutter detections
                        buffers[row].append((
                            learned.downsample(left[row], args.scale),
                            learned.downsample(right[row], args.scale),
                            np.zeros(2, np.float32), np.zeros(2, np.float32),
                            np.zeros(2, dtype=bool), steps))
                        total_negatives += 1

                action = (zero if teacher is None
                          else teacher.act(env, state, active, None))
                state = env.step(action)
                ended = (state.terminated | state.truncated).detach().cpu().numpy()
                ended = ended.astype(bool)
                for row in np.flatnonzero(ended & active):
                    active[row] = False
                    n = finish_episode(out / f"ep_{ep_idx:04d}.npz", buffers[row])
                    if n:
                        ep_idx += 1
                        total_samples += n
                        per_view[0] += int(sum(s[4][0] for s in buffers[row]))
                        per_view[1] += int(sum(s[4][1] for s in buffers[row]))
                    buffers[row] = []
                ids = np.flatnonzero(ended)
                if teacher is not None:
                    teacher.after_step(ended)
                if ids.size:
                    env.reset(torch.as_tensor(ids, dtype=torch.int64,
                                              device=env.device))
                steps += 1
            # max-steps exit: keep whatever the still-active rows collected
            for row in np.flatnonzero(active):
                n = finish_episode(out / f"ep_{ep_idx:04d}.npz", buffers[row])
                if n:
                    ep_idx += 1
                    total_samples += n
                    per_view[0] += int(sum(s[4][0] for s in buffers[row]))
                    per_view[1] += int(sum(s[4][1] for s in buffers[row]))
        finally:
            if cam is not None:
                cam.close()
            if env is not None:
                env.close()
            restore()
        batch += 1

    sizes = [p.stat().st_size for p in sorted(out.glob("ep_*.npz"))]
    meta = {
        "band_hw": [BAND_H, BAND_W],
        "stored_hw": [stored_h, stored_w],
        "scale": args.scale,
        "episodes": ep_idx,
        "samples": total_samples,
        "negatives": total_negatives,
        "neg_stride": args.neg_stride,
        "labels_per_view": per_view,
        "camera": {
            "W": BAND_W, "H": int(geom.H), "FOVY": geom.FOVY,
            "F_PX": float(geom.F_PX), "CX": float(geom.CX), "CY": float(geom.CY),
            "CROP": list(geom.CROP), "BASE_LATERAL": float(geom.BASE_LATERAL),
            "CAM_XY": list(geom.CAM_XY), "F_PX_note": "full-frame focal length",
        },
        "serve": {"speed_range": list(args.serve_speed), "radius": args.radius,
                  "pool_seed0": args.pool_seed, "max_steps": args.max_steps},
        "stride": args.stride,
        "drive": args.drive,
        "far_wall_face_x": (None if not np.isfinite(wall_face_meta)
                            else float(wall_face_meta)),
        "dr": None if dr is None else {"seed": args.dr_seed,
                                       "strength": args.dr_strength},
        "scene": (None if scene_rng is None else
                  {"seed": args.scene_dr, "every": args.scene_every,
                   "variants": [scene_log[c] for c in sorted(scene_log)]}),
        "sanity": None,
    }
    if errors:
        err = np.asarray(errors)
        dist = np.hypot(err[:, 0], err[:, 1])
        meta["sanity"] = {
            "n": int(dist.size),
            "mean_px": float(dist.mean()),
            "median_px": float(np.median(dist)),
            "p90_px": float(np.percentile(dist, 90)),
            "du_median_px": float(np.median(err[:, 0])),
            "dv_median_px": float(np.median(err[:, 1])),
        }
    (out / "meta.json").write_text(json.dumps(meta, indent=2))

    total_bytes = int(sum(sizes))
    print(f"wrote {ep_idx} episodes, {total_samples} samples to {out}")
    print(f"  band {BAND_W}x{BAND_H} -> stored {stored_w}x{stored_h} (scale {args.scale})")
    if scene_rng is not None:
        print(f"  scene variants seed {args.scene_dr} every {args.scene_every} eps: "
              f"{len(scene_log)} used")
    print(f"  labels per view left/right: {per_view[0]}/{per_view[1]}  "
          f"negatives {total_negatives}")
    print(f"  bytes {total_bytes / 1e6:.1f} MB total, "
          f"{total_bytes / max(ep_idx, 1) / 1e6:.1f} MB/episode")
    if meta["sanity"] is not None:
        s = meta["sanity"]
        print(f"  projected-vs-blob (n={s['n']}): mean {s['mean_px']:.3f} px "
              f"median {s['median_px']:.3f} px p90 {s['p90_px']:.3f} px")
    else:
        print("  projected-vs-blob: no frame where both the projection and "
              "detect.blob returned a value (heavy DR?)")
    print(f"  elapsed {time.perf_counter() - t_start:.1f}s")


if __name__ == "__main__":
    main()
