"""Collect vision-action demonstrations with the model teacher.

One fresh env per batch of 8 rows (cold start: one scored serve per row), the
teacher from ``eval/online_teacher.py`` closed the loop at 50 Hz, and a custom
in-memory narrow camera (``VACam``, fovy 26) rendered 256x192 RGB every control
step.  Everything follows the verified recipes in ``va_sim/API_NOTES.md``.

    PYTHONNOUSERSITE=1 MUJOCO_GL=egl \
      /home/yangg/data/miniforge3/envs/ms/bin/python va_sim/collect.py \
      --name smoke --episodes 8 --ball-stats
    PYTHONNOUSERSITE=1 MUJOCO_GL=egl \
      /home/yangg/data/miniforge3/envs/ms/bin/python va_sim/collect.py \
      --name train --episodes 256 --timebox 2400
    PYTHONNOUSERSITE=1 MUJOCO_GL=egl \
      /home/yangg/data/miniforge3/envs/ms/bin/python va_sim/collect.py \
      --name train_r05 --episodes 256 --serve-radius 0.5 --timebox 1500

Per-episode index entries carry ``ball_visible`` ([first_step, last_step] with
>=4 yellow pixels in the stored frame) and ``serve_y`` (first-bounce y,
measured in the engine simulation) so the model agent can sample inside the
visible approach window.

Output (``va_sim/data/<name>/``): ``index.json``, ``ep_XXXX.npz`` and
``img/ep_XXXX_YYYY.jpg`` (or ``.png`` when PIL is unavailable).  The run stops
at a batch boundary when the timebox expires and the index is flushed after
every batch, so a partial run is always loadable.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sys
import time
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / "eval")]

import mujoco  # noqa: E402
import torch  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402

import online_teacher as ot  # noqa: E402
import teacher_baseline as tb  # noqa: E402
from unilab.base.env_factory import registry_env_factory  # noqa: E402
from unilab.visualization.interactive_playback import (  # noqa: E402
    build_offpolicy_env_cfg_override,
)
from unilab.visualization.playback_state import PhysicsStateApplier  # noqa: E402

TASK = "tc_catch_wheel_narrow/mujoco"
ENVELOPE = {"vmax": [4.0, 5.5, 3.0], "accel": [5.0, 8.0], "decel": [5.0, 8.0],
            "yaw_accel": 3.0}
SERVE_BASE = {"speed_range": [16.0, 20.0], "aim": [-5.6, 0.0]}


def serve_params(radius: float) -> dict:
    return {**SERVE_BASE, "radius": float(radius)}


CFG_SEED = 0
ROWS = 8
POOL_SEED_BASE = 5000
MAX_STEPS = 400                       # env truncates by time_out at 200 steps
STATE_DIM = 12
FRAME_STACK_T = 4

W, H = 256, 192
FOVY = 26.0
CAM_POS = (0.0, -0.24, 0.52)
CAM_PITCH_DEG = 10.0
XML = REPO / "assets" / "tennis_catch_wheel" / "scene_wheel.xml"

#: published teacher model (API_NOTES §2)
BALL_MODEL = dict(kind="component", drag_k=0.02123, cor_a=0.744, cor_b=0.0,
                  tangent_x=1.0, tangent_y=0.859)
MID_BAND = (ot.CAGE_LOW + 0.12, ot.CAGE_HIGH - 0.12)
SAFE = np.array([ot.ROBOT_HALF[0] - 0.35, ot.ROBOT_HALF[1] - 0.75])

DATA_ROOT = Path(__file__).resolve().parent / "data"


# ------------------------------------------------------------------ scene/camera
def quat_from_xyaxes(x_axis, y_axis) -> np.ndarray:
    """Camera quaternion from its x/y axes in the parent (base) frame."""
    x = np.asarray(x_axis, dtype=np.float64)
    y = np.asarray(y_axis, dtype=np.float64)
    z = np.cross(x, y)
    rot = np.stack([x, y, z], axis=1)
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, rot.reshape(-1))
    return quat


def camera_spec() -> dict:
    pitch = math.radians(CAM_PITCH_DEG)
    x_axis = (-1.0, 0.0, 0.0)
    y_axis = (0.0, math.sin(pitch), math.cos(pitch))
    return {
        "name": "VACam",
        "fovy": FOVY,
        "pos": list(CAM_POS),
        "quat": quat_from_xyaxes(x_axis, y_axis).tolist(),
        "quat_xyaxes": [list(x_axis), list(y_axis)],
        "parent_body": "base",
        "width": W,
        "height": H,
    }


def build_camera_model() -> mujoco.MjModel:
    """Scene model plus the in-memory ``VACam`` (no XML edit, follows ``base``)."""
    spec = mujoco.MjSpec.from_file(str(XML))
    cam = spec.body("base").add_camera()
    cam.name = "VACam"
    cam.pos = np.asarray(CAM_POS, dtype=np.float64)
    cam.fovy = FOVY
    cam.quat = quat_from_xyaxes((-1.0, 0.0, 0.0),
                                (0.0, math.sin(math.radians(CAM_PITCH_DEG)),
                                 math.cos(math.radians(CAM_PITCH_DEG))))
    return spec.compile()


# ------------------------------------------------------------------- env config
def make_env_config(serve: dict):
    cfg = tb.compose_cfg(TASK)
    OmegaConf.set_struct(cfg, False)
    p = cfg.env.events.reset_catch.params
    p.speed_range = list(serve["speed_range"])
    p.radius = float(serve["radius"])
    p.aim = list(serve["aim"])
    a = cfg.env.actions.wheel_drive
    a.vmax = list(ENVELOPE["vmax"])
    # the yaml does not spell out the dataclass default; write it explicitly so
    # the teacher's normalized action uses the same gains as the env term
    a.gains = list(a.get("gains", [0.94, 0.93, 0.95]))
    a.accel = list(ENVELOPE["accel"])
    a.decel = list(ENVELOPE["decel"])
    a.yaw_accel = float(ENVELOPE["yaw_accel"])
    cfg.algo.seed = CFG_SEED
    override = build_offpolicy_env_cfg_override("sac", cfg, root_dir=str(REPO))
    override["seed"] = CFG_SEED
    return cfg, p, override


# ---------------------------------------------------------------------- frames
def choose_frame_format() -> str:
    try:
        import PIL  # noqa: F401
    except ImportError:
        return "png"
    return "jpg"


def read_frame_rgb(path: Path) -> np.ndarray:
    try:
        from PIL import Image
    except ImportError:
        import imageio.v3 as iio
        return np.asarray(iio.imread(path))
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"))


def ball_visible_window(frame_paths: list[Path]) -> list[int] | None:
    """First/last frame with >=4 yellow ball pixels (R>140, G>120, B<110).

    Simple stored-frame heuristic the model agent uses to sample training
    windows; returns ``None`` when the ball is never visible in the episode.
    """
    first = last = None
    for k, path in enumerate(frame_paths):
        rgb = read_frame_rgb(path)
        mask = (rgb[..., 0] > 140) & (rgb[..., 1] > 120) & (rgb[..., 2] < 110)
        if mask.sum() >= 4:
            if first is None:
                first = k
            last = k
    return [first, last] if first is not None else None


def frame_writer(fmt: str):
    if fmt == "jpg":
        from PIL import Image

        def write(frame: np.ndarray, path: Path) -> None:
            Image.fromarray(frame).save(path, format="JPEG", quality=90)
    else:
        import imageio.v3 as iio

        def write(frame: np.ndarray, path: Path) -> None:
            iio.imwrite(path, frame)

    return write


def first_bounce_xy(ball_traj: np.ndarray) -> np.ndarray | None:
    """First bounce point (x, y) from a (T, 3) sampled ball path, or None.

    The serve pool solves drag-free ballistics toward its aim, so the
    prediction model's drag does not reproduce the engine landing; the bounce
    is read straight from the simulation instead (first z minimum after the
    ball descends below 1 m).
    """
    prev = ball_traj[0]
    descending = False
    for pos in ball_traj[1:]:
        if not descending and pos[2] < 1.0:
            descending = True
        elif descending and pos[2] - prev[2] > 0.005:
            return prev[:2]
        prev = pos
    return None


class BallPixelStats:
    """Segmentation-render diagnostics: ball screen diameter vs camera distance."""

    BINS = (1.0, 1.5, 2.0, 3.0, 4.0, 5.0, math.inf)

    def __init__(self, model: mujoco.MjModel, renderer: mujoco.Renderer):
        self.renderer = renderer
        self.ball_geom = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "ball")
        self.cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "VACam")
        self.samples: list[tuple[float, float]] = []

    def measure(self, data: mujoco.MjData) -> None:
        self.renderer.enable_segmentation_rendering()
        try:
            self.renderer.update_scene(data, camera="VACam")
            seg = self.renderer.render()
        finally:
            self.renderer.disable_segmentation_rendering()
        area = int((seg[:, :, 0] == self.ball_geom).sum())
        if area:
            dist = float(np.linalg.norm(data.geom_xpos[self.ball_geom]
                                        - data.cam_xpos[self.cam_id]))
            self.samples.append((dist, 2.0 * math.sqrt(area / math.pi)))

    def report(self) -> None:
        if not self.samples:
            print("ball-px: no ball pixels measured")
            return
        arr = np.asarray(self.samples)
        print(f"ball-px: {len(arr)} frames with the ball in view")
        for lo, hi in zip(self.BINS[:-1], self.BINS[1:]):
            sel = arr[(arr[:, 0] >= lo) & (arr[:, 0] < hi)]
            if not sel.size:
                continue
            d = sel[:, 1]
            print(f"  {lo:4.1f}-{hi:5.1f} m: n={len(d):5d} "
                  f"median={np.median(d):5.2f}px min={d.min():5.2f} max={d.max():5.2f}")


# ---------------------------------------------------------------------- batch
def collect_batch(batch: int, params, cfg, override, teacher_model, mj_model,
                  mj_data, renderer, out_dir: Path, args) -> list[dict]:
    """Serve, drive and render one 8-row batch; write its episodes and images."""
    import catch_tasks.manager_terms as met
    from unilab.managers.rng import ManagerRng

    pool_seed = POOL_SEED_BASE + batch
    serve = args.serve
    # ``install_fixed_serves`` returns spawn positions only; the pool draw is
    # deterministic for the seed, so re-draw it first to also keep velocities.
    _, vel_t = met.sample_serves(
        ManagerRng.seeded(pool_seed, device="cpu"), ROWS + 2 * ROWS, "cpu",
        speed_range=tuple(serve["speed_range"]),
        radius=float(serve["radius"]),
        aim=tuple(serve["aim"]),
    )
    serve_vel = vel_t.detach().cpu().numpy().astype(np.float32)

    spawn_t, _outcome, attach, restore = tb.install_fixed_serves(
        params, ROWS, ROWS, pool_seed, park=False)
    env = None
    try:
        env = registry_env_factory(cfg.training.task_name, cfg.training.sim_backend)(
            ROWS, override)
        state = env.init_state()
        env.set_episode_length_buf(torch.zeros(ROWS, dtype=torch.int64,
                                               device=env.device))
        env.set_autoreset(False)
        serve_env = np.array(attach(env), dtype=np.int64).copy()
        applier = PhysicsStateApplier(env, mj_model, env_index=0)

        states = [[] for _ in range(ROWS)]
        actions = [[] for _ in range(ROWS)]
        dones = [[] for _ in range(ROWS)]
        ball_paths = [[] for _ in range(ROWS)]
        frames = [0] * ROWS
        final_caught = np.zeros(ROWS, dtype=bool)
        final_done = np.zeros(ROWS, dtype=bool)

        device = env.device
        age = np.zeros(ROWS, dtype=np.float64)
        goal = np.zeros((ROWS, 2), dtype=np.float64)
        goal_t = np.full(ROWS, np.inf, dtype=np.float64)
        goal_valid = np.zeros(ROWS, dtype=bool)
        active = np.ones(ROWS, dtype=bool)

        steps = 0
        t_render = 0.0
        while active.any() and steps < MAX_STEPS:
            obs = state.obs["obs"]
            ball_t, vel_t_env = met._ball(env)
            pos, quat, lin = met._robot(env)

            ball_np = ball_t.detach().cpu().numpy().astype(np.float64)
            vel_np = vel_t_env.detach().cpu().numpy().astype(np.float64)
            pred, ok = ot.predict_targets(ball_np, vel_np, age, teacher_model,
                                          band=MID_BAND)
            upd = ok & active
            goal[upd] = np.clip(pred[upd, :2], -SAFE, SAFE)
            goal_t[upd] = pred[upd, 2]
            goal_valid[upd] = True
            tgt = torch.as_tensor(np.nan_to_num(goal), dtype=torch.float32,
                                  device=device)
            tgt_t = torch.as_tensor(
                np.nan_to_num(goal_t - ot.ARRIVE_LEAD, nan=1e6, posinf=1e6),
                dtype=torch.float32, device=device)
            row_valid = torch.as_tensor(goal_valid & active, dtype=torch.bool,
                                        device=device)
            action = ot._teacher_action(pos, quat, lin, vel_t_env, tgt, tgt_t,
                                        row_valid, age, cfg.env.actions.wheel_drive)
            action_np = action.detach().cpu().numpy().copy()

            # Observation/action row and its camera frame share the pre-step state.
            snapshot = env.get_physics_state_snapshot()
            obs_np = obs.detach().cpu().numpy()
            t0 = time.perf_counter()
            for row in np.flatnonzero(active):
                states[row].append(obs_np[row, :STATE_DIM].astype(np.float32))
                actions[row].append(action_np[row].astype(np.float32))
                ball_paths[row].append(ball_np[row])
                applier.apply(snapshot[row], mj_data)
                renderer.update_scene(mj_data, camera="VACam")
                frame = renderer.render()
                ep = batch * ROWS + row
                args.write_frame(
                    frame,
                    out_dir / "img" / f"ep_{ep:04d}_{frames[row]:04d}.{args.frame_format}")
                if args.ball_stats is not None:
                    args.ball_stats.measure(mj_data)
                frames[row] += 1
            t_render += time.perf_counter() - t0

            state = env.step(action)
            ended = (state.terminated | state.truncated).detach().cpu().numpy().astype(bool)
            caught = env.termination_manager.get_term(
                "caught").detach().cpu().numpy().astype(bool)
            for row in np.flatnonzero(active):
                dones[row].append(bool(ended[row]))
                if ended[row]:
                    active[row] = False
                    final_caught[row] = bool(caught[row])
                    final_done[row] = True
            age += ot.DT
            age[ended] = 0.0
            done_ids = np.flatnonzero(ended)
            if done_ids.size:
                # autoreset is off, so ended rows must be reset explicitly before
                # the next step (trailing serves of the fixed pool are ignored).
                env.reset(torch.as_tensor(done_ids, dtype=torch.int64,
                                          device=device))
            steps += 1
    finally:
        if env is not None:
            env.close()
        restore()

    spawn = spawn_t.detach().cpu().numpy()
    delivered = []
    for row in range(ROWS):
        if not states[row]:
            continue
        index = batch * ROWS + row
        entry = int(serve_env[row])
        state_arr = np.stack(states[row]).astype(np.float32)
        action_arr = np.stack(actions[row]).astype(np.float32)
        done_arr = np.asarray(dones[row], dtype=bool)
        bounce = first_bounce_xy(np.asarray(ball_paths[row]))
        np.savez_compressed(
            out_dir / f"ep_{index:04d}.npz",
            state=state_arr,
            action=action_arr,
            done=done_arr,
            caught=np.bool_(final_caught[row]),
            serve_entry=np.int64(entry),
            serve_spawn=spawn[entry].astype(np.float32),
            serve_vel=serve_vel[entry],
            batch=np.int64(batch),
            row=np.int64(row),
        )
        paths = [out_dir / "img" / f"ep_{index:04d}_{k:04d}.{args.frame_format}"
                 for k in range(frames[row])]
        delivered.append({
            "index": index,
            "batch": batch,
            "row": row,
            "serve_entry": entry,
            "serve_y": float(bounce[1]) if bounce is not None else None,
            "caught": bool(final_caught[row]),
            "steps": int(state_arr.shape[0]),
            "ended": bool(final_done[row]),
            "ball_visible": ball_visible_window(paths),
            "file": f"ep_{index:04d}.npz",
        })
    caught_n = sum(e["caught"] for e in delivered)
    incomplete = [e["index"] for e in delivered if not e["ended"]]
    print(f"batch {batch:02d} pool_seed={pool_seed} steps={steps} "
          f"episodes={len(delivered)} caught={caught_n}/{len(delivered)} "
          f"render={t_render:.2f}s"
          + (f" not_ended={incomplete}" if incomplete else ""))
    return delivered


# ---------------------------------------------------------------------- index
def write_index(out_dir: Path, cfg, args, pool_seeds: list[int]) -> None:
    index = {
        "name": args.name,
        "task": TASK,
        "task_name": cfg.training.task_name,
        "sim_backend": cfg.training.sim_backend,
        "camera": camera_spec(),
        "T": args.frame_stack,
        "H": H,
        "W": W,
        "ctrl_dt": float(cfg.env.ctrl_dt),
        "fps": 1.0 / float(cfg.env.ctrl_dt),
        "state_dim": STATE_DIM,
        "state_slice": [0, STATE_DIM],
        "state_source": "state.obs['obs'][:, :12] (base_state term)",
        "action_dim": 3,
        "action_units": "normalized env.step action (fwd, vleft, wz) in [-1, 1]",
        "envelope": ENVELOPE,
        "serve": args.serve,
        "seeds": {
            "cfg_seed": CFG_SEED,
            "pool_seed_base": POOL_SEED_BASE,
            "pool_seeds": pool_seeds,
            "rows": ROWS,
        },
        "frame_format": args.frame_format,
        "jpeg_quality": 90 if args.frame_format == "jpg" else None,
        "episodes": args.indices,
    }
    tmp = out_dir / "index.json.tmp"
    tmp.write_text(json.dumps(index, indent=1))
    tmp.replace(out_dir / "index.json")


# ----------------------------------------------------------------------- main
def parse_args(argv=None):
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", default="train", help="dataset name under va_sim/data/")
    ap.add_argument("--episodes", type=int, default=256,
                    help="episode target (rounded up to whole 8-row batches)")
    ap.add_argument("--serve-radius", type=float, default=1.5,
                    help="serve first-bounce radius around the aim point (m)")
    ap.add_argument("--timebox", type=float, default=2400.0,
                    help="wall-clock budget [s]; stop at the next batch boundary")
    ap.add_argument("--frame-stack", type=int, default=FRAME_STACK_T,
                    help="recommended history length T stored in index.json")
    ap.add_argument("--ball-stats", action="store_true",
                    help="segmentation-render and report ball pixel diameter by distance")
    return ap.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    args.frame_format = choose_frame_format()
    args.write_frame = frame_writer(args.frame_format)
    args.serve = serve_params(args.serve_radius)
    want_ball_stats = args.ball_stats

    batches = max(1, math.ceil(args.episodes / ROWS))
    out_dir = DATA_ROOT / args.name
    if out_dir.exists():
        shutil.rmtree(out_dir)
    (out_dir / "img").mkdir(parents=True)

    cfg, params, override = make_env_config(args.serve)
    mj_model = build_camera_model()
    mj_data = mujoco.MjData(mj_model)
    renderer = mujoco.Renderer(mj_model, H, W)
    args.ball_stats = BallPixelStats(mj_model, renderer) if want_ball_stats else None
    teacher_model = ot.BallModel(**BALL_MODEL)

    args.indices = []
    pool_seeds = []
    started = time.monotonic()
    t_collect = 0.0
    print(f"collecting -> {out_dir}  batches={batches} rows={ROWS} "
          f"target={args.episodes} episodes  frame={args.frame_format}")

    for batch in range(batches):
        if time.monotonic() - started > args.timebox:
            print(f"timebox {args.timebox:.0f}s reached before batch {batch}; stopping")
            break
        t0 = time.monotonic()
        delivered = collect_batch(batch, params, cfg, override, teacher_model,
                                  mj_model, mj_data, renderer, out_dir, args)
        args.indices.extend(delivered)
        pool_seeds.append(POOL_SEED_BASE + batch)
        t_collect += time.monotonic() - t0
        write_index(out_dir, cfg, args, pool_seeds)

    if args.ball_stats is not None:
        args.ball_stats.report()
    renderer.close()

    elapsed = time.monotonic() - started
    episodes = args.indices
    caught = sum(1 for e in episodes if e["caught"])
    steps = sum(e["steps"] for e in episodes)
    size = sum(p.stat().st_size for p in out_dir.rglob("*") if p.is_file())
    print(f"\nDONE name={args.name} episodes={len(episodes)} "
          f"caught={caught} ({100.0 * caught / max(1, len(episodes)):.1f}%)")
    print(f"steps={steps} steps/ep={(steps / max(1, len(episodes))):.1f} "
          f"wall={elapsed:.1f}s collect={t_collect:.1f}s "
          f"disk={size / 1e6:.1f} MB frame={args.frame_format}")


if __name__ == "__main__":
    main()
