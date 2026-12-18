"""Closed-loop cold-start evaluation for the VA vision-action policy.

Runs the repo's cold protocol: a fresh env per batch, exactly one scored
episode per row (``count == envs``), a fixed ``cfg.seed``, the episode counters
zeroed right after ``init_state`` (round 1 is not truncated), and a fixed serve
pool per batch (``pool_seed = --pool-seed + batch``).  Defaults are 8 rows x 8
batches = 64 episodes at v2 (speed 16-20 m/s); the aim radius is the task config
value (1.5 m) unless ``--radius`` matches a different training tier.

Modes
-----
``--teacher``   the model-based teacher of ``eval/online_teacher.py`` on this
                harness: every control step calls ``predict_targets`` and
                ``_teacher_action`` (``age`` seconds since serve, reset on
                episode end), exactly the API_NOTES section 2 flow.  This is
                the harness sanity check and must land near the teacher's
                published cold rate (>= 85%).
``--ckpt PATH`` a ``VAPolicy`` checkpoint ``{"model", "meta"}`` (``meta`` holds
                ``T``, ``H``, ``W``, ``state_dim``).  Every control step renders
                the in-memory VACam (fovy 26, API_NOTES section 6) for each
                row at ``H x W``, pushes it into a ``T``-frame ring buffer (the
                first frame is repeated to fill the window), runs the policy on
                ``frames (B,T,3,H,W)`` in [0,1] + ``state.obs["obs"][:, :12]``,
                and steps the env with its action.  ``VAPolicy`` is imported
                lazily from ``va_sim/model.py``; a missing model exits with an
                explanation instead of a traceback.  ``--ball-state``
                chooses what the 12-d state's ball channels (6-11: relative
                position/velocity) carry: ``full``, ``raw-zero`` (raw zero, a
                fixed offset after normalization) or ``mean`` (the training
                mean, i.e. zero normalized ball channels).  Frames are always
                untouched -- the vision-only ablation.  ``--control goal``
                (auto when the checkpoint has a ``goal_head``) replaces the
                learned action with the teacher's own PD
                (``online_teacher._teacher_action``) driven to the policy's
                predicted interception point ``(x, y, t_remaining)`` every step.
``--random``    staging sanity for the visual path: the same camera/ring
                pipeline drives uniform random actions (expected catch rate
                ~0).  ``--frames/--height/--width`` set the window it stages.

Output: the cold catch rate (overall, per batch, per ``|serve y|`` stratum), a
JSON at ``va_sim/runs/eval_<label>.json``, and the wall time.

    PYTHONNOUSERSITE=1 MUJOCO_GL=egl /home/yangg/data/miniforge3/envs/ms/bin/python va_sim/eval_va.py --teacher --radius 0.5
    PYTHONNOUSERSITE=1 MUJOCO_GL=egl /home/yangg/data/miniforge3/envs/ms/bin/python va_sim/eval_va.py --ckpt va_sim/runs/train_r05/va.pt --radius 0.5
    PYTHONNOUSERSITE=1 MUJOCO_GL=egl /home/yangg/data/miniforge3/envs/ms/bin/python va_sim/eval_va.py \
        --ckpt va_sim/runs/train_r05/va.pt --radius 0.5 --ball-state raw-zero --label va_r05_ball_raw_zero
    PYTHONNOUSERSITE=1 MUJOCO_GL=egl /home/yangg/data/miniforge3/envs/ms/bin/python va_sim/eval_va.py --random --batches 2
"""

from __future__ import annotations

import argparse
import inspect
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

# The in-memory camera is rendered with EGL (no display); set before mujoco loads.
os.environ.setdefault("MUJOCO_GL", "egl")

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "eval"))
sys.path.insert(0, str(REPO / "va_sim"))
RUNS = Path(__file__).resolve().parent / "runs"

TASK_PREFIX = "tc_catch_wheel_narrow"
TASK = f"{TASK_PREFIX}/mujoco"


def set_backend(backend: str) -> None:
    """Select the UniLab physics backend used by the task config (mujoco/mjwarp)."""
    global TASK
    if backend not in ("mujoco", "mjwarp"):
        raise ValueError(f"unknown backend {backend!r}; choose mujoco or mjwarp")
    TASK = f"{TASK_PREFIX}/{backend}"


def get_backend() -> str:
    return TASK.rsplit("/", 1)[-1]
BASE_SCENE = REPO / "assets/tennis_catch_wheel/scene_wheel.xml"
_SCENE_FILE: Path | None = None
# v2 serve tier; the aim radius comes from --radius or the task config.
SERVE = {"speed_range": [16.0, 20.0], "aim": [-5.6, 0.0]}
# v2 drive envelope: lateral-only raise (forward axis stays at the stock limit).
ENVELOPE = {"vmax": [4.0, 5.5, 3.0], "accel": [5.0, 8.0],
            "decel": [5.0, 8.0], "yaw_accel": 3.0}
POOL_SEED = 3000
DEFAULT_T, DEFAULT_H, DEFAULT_W = 8, 192, 256
# ``catch_tasks.manager_terms.base_state``: 0-1 base offset, 2-3 base velocity,
# 4-5 heading (sin, cos), 6-8 ball relative position / 5, 9-11 ball relative
# velocity / 20.  The vision-only ablation zeroes 6-11 (frames are untouched).
BALL_STATE_CHANNELS = slice(6, 12)


def set_scene_file(path) -> None:
    """Override the scene XML the env and the render cameras compile.

    ``None`` restores the committed scene; ``build_cfg(..., scene_file=...)``
    sets it so the cameras built afterwards match the env's scene variant.
    """
    global _SCENE_FILE
    _SCENE_FILE = None if path is None else Path(path)


def get_scene_file() -> Path | None:
    """Scene XML override in use (``None``: the committed scene)."""
    return _SCENE_FILE


# --------------------------------------------------------------- env + config
def build_cfg(cfg_seed: int, radius: float | None = None, speed=None,
              phys_dr: bool = False, phys_seed: int = 0,
              phys_strength: float = 1.0, scene_file=None,
              backend: str | None = None):
    """Compose the task cfg with the v2 serve/envelope overrides and the env override.

    ``radius=None`` keeps the task config's aim radius (1.5 m for this task);
    an explicit value matches a policy trained on a different serve tier.
    ``phys_dr`` adds the reset-mode physics randomisation terms from
    ``dr_phys.py`` (default off, so the env is untouched).
    ``scene_file`` swaps the scene XML (a ``dr_scene`` variant) and records it
    for the render cameras, which compile their own model (default: committed).
    """
    from omegaconf import OmegaConf
    from unilab.visualization.interactive_playback import build_offpolicy_env_cfg_override

    import teacher_baseline as tb

    if backend is not None:
        set_backend(backend)
    cfg = tb.compose_cfg(TASK)
    OmegaConf.set_struct(cfg, False)
    params = cfg.env.events.reset_catch.params
    params.speed_range = list(speed if speed is not None else SERVE["speed_range"])
    if radius is not None:
        # scalar = one fixed spread; (lo, hi) pair = per-serve randomisation in
        # reset_catch_wheel (sample_serves accepts both).
        if isinstance(radius, (tuple, list)):
            params.radius = [float(radius[0]), float(radius[1])]
        else:
            params.radius = float(radius)
    params.aim = list(SERVE["aim"])
    act_cfg = cfg.env.actions.wheel_drive
    act_cfg.vmax = list(ENVELOPE["vmax"])
    act_cfg.accel = list(ENVELOPE["accel"])
    act_cfg.decel = list(ENVELOPE["decel"])
    act_cfg.yaw_accel = float(ENVELOPE["yaw_accel"])
    act_cfg.gains = list(act_cfg.get("gains", [0.94, 0.93, 0.95]))
    if phys_dr:
        from dr_phys import inject_physics_dr

        inject_physics_dr(cfg, phys_seed, phys_strength)
    if scene_file is not None:
        cfg.env.scene.model_file = str(Path(scene_file))
        set_scene_file(scene_file)
    cfg.algo.seed = cfg_seed
    override = build_offpolicy_env_cfg_override("sac", cfg, root_dir=str(REPO))
    override["seed"] = cfg_seed
    return cfg, override, params, act_cfg


def make_env(cfg, override, envs: int):
    """Build + init a fresh env and return its first state.

    ``init_state`` performs the bootstrap reset (which serves the first pool
    entries), so the state is kept instead of calling it again.  Zeroed
    episode counters make round 1 untruncated.
    """
    from unilab.base.env_factory import registry_env_factory

    env = registry_env_factory(cfg.training.task_name, cfg.training.sim_backend)(envs, override)
    if int(env.cfg.seed) != int(override["seed"]):
        raise RuntimeError(f"env seed {env.cfg.seed} != requested {override['seed']}")
    from omegaconf import OmegaConf

    phys_seed = OmegaConf.select(cfg, "phys_dr_seed", default=None)
    if phys_seed is not None:
        # Held-out physics-DR stream: seed the reset RNG before the bootstrap
        # reset so the injected terms draw from SEED, not the env seed.
        env.rng.manual_seed(int(phys_seed))
    state = env.init_state()
    env.set_episode_length_buf(torch.zeros(envs, dtype=torch.int64, device=env.device))
    env.set_autoreset(False)
    return env, state


# ------------------------------------------------------------------- camera
def _quat_from_xyaxes(x_axis, y_axis):
    import mujoco

    x = np.asarray(x_axis, dtype=np.float64)
    y = np.asarray(y_axis, dtype=np.float64)
    rot = np.stack([x, y, np.cross(x, y)], axis=1)
    quat = np.zeros(4, dtype=np.float64)
    mujoco.mju_mat2Quat(quat, rot.reshape(-1))
    return quat


class VACam:
    """In-memory VACam (API_NOTES section 6) rendering the env's physics snapshots."""

    def __init__(self, env, height: int, width: int, bg_dr=None, fovy: float | None = None):
        import mujoco
        from unilab.visualization.playback_state import PhysicsStateApplier

        import detect as det

        self.height, self.width = int(height), int(width)
        self.bg_dr = bg_dr
        self.fovy = float(det.FOVY if fovy is None else fovy)
        spec = mujoco.MjSpec.from_file(str(get_scene_file() or BASE_SCENE))
        if self.bg_dr is not None:
            from dr_bg import inject_bg_spec

            inject_bg_spec(spec)
        cam = spec.body("base").add_camera()
        cam.name = "VACam"
        cam.pos = (0.0, -0.24, 0.52)
        cam.fovy = self.fovy
        pitch = det.CAM_PITCH
        cam.quat = _quat_from_xyaxes((-1.0, 0.0, 0.0),
                                    (0.0, math.sin(pitch), math.cos(pitch)))
        self.model = spec.compile()
        self.data = mujoco.MjData(self.model)
        self.applier = PhysicsStateApplier(env, self.model)
        self.renderer = mujoco.Renderer(self.model, self.height, self.width)
        self.cam_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, "VACam")
        self.last_cam_xpos = None
        self.last_cam_xmat = None
        self.dr = None

    def render(self, snapshot: np.ndarray) -> np.ndarray:
        """Render every row of a ``(n, 1+nq+nv)`` snapshot to ``(n, H, W, 3)`` uint8."""
        n = snapshot.shape[0]
        frames = np.empty((n, self.height, self.width, 3), dtype=np.uint8)
        cam_xpos = np.empty((n, 3), dtype=np.float64)
        cam_xmat = np.empty((n, 3, 3), dtype=np.float64)
        if self.dr is not None:
            self.dr.apply(self.model, "VACam")
        for row in range(n):
            if self.bg_dr is not None:
                self.bg_dr.apply_row(self.model, self.renderer._mjr_context, row, n)
            self.applier.apply(snapshot[row], self.data)
            cam_xpos[row] = self.data.cam_xpos[self.cam_id]
            cam_xmat[row] = self.data.cam_xmat[self.cam_id].reshape(3, 3)
            self.renderer.update_scene(self.data, camera="VACam")
            frames[row] = self.renderer.render()
            if self.dr is not None:
                frames[row] = self.dr.perturb(frames[row])
        self.last_cam_xpos = cam_xpos
        self.last_cam_xmat = cam_xmat
        return frames

    def project_world(self, points_w: np.ndarray):
        """Project ``(n, 3)`` world points into ``VACam`` pixels ``(u, v, depth)``."""
        d = np.einsum("nji,nj->ni", self.last_cam_xmat, points_w - self.last_cam_xpos)
        s = -d[:, 2]
        safe_s = np.where(s > 1e-6, s, 1.0)
        f = self.height / (2.0 * math.tan(math.radians(self.fovy) / 2.0))
        u = self.width / 2.0 + f * d[:, 0] / safe_s
        v = self.height / 2.0 - f * d[:, 1] / safe_s
        return u, v, s

    def close(self) -> None:
        self.renderer.close()


class FarCam:
    """VAFarCam: 1080p render of the same viewpoint, cropped to the ball band.

    The ball is 8-29 px in this stream from 20 m to 5 m, so the evaluator can
    hand the policy the early trajectory the 192x256 near stream misses.  The
    band is max-pooled by ``pool`` (the model's stem factor) to keep the ring at
    0.23 MB/frame instead of 3.7 MB.
    """

    # Ball band rows now come from ``detect.CROP`` (HL8046 geometry); kept as
    # a None sentinel for callers that used to read the class attribute.
    CROP = None

    def __init__(self, env, height: int | None = None, width: int | None = None, pool: int = 4,
                 crop=None, bg_dr=None, fovy: float | None = None):
        import mujoco
        from unilab.visualization.playback_state import PhysicsStateApplier

        import detect as det

        if height is None or width is None:
            height, width = det.H, det.W
        self.raw_h, self.raw_w = int(height), int(width)
        self.pool = int(pool)
        self.bg_dr = bg_dr
        self.fovy = float(det.FOVY if fovy is None else fovy)
        if crop is None:
            # the ball band, scaled with the render height (the band is a set of
            # view angles, so the rows scale with the resolution)
            scale = self.raw_h / float(det.H)
            crop = (int(round(det.CROP[0] * scale)), int(round(det.CROP[1] * scale)))
        self.crop = (int(crop[0]), int(crop[1]))
        spec = mujoco.MjSpec.from_file(str(get_scene_file() or BASE_SCENE))
        if self.bg_dr is not None:
            from dr_bg import inject_bg_spec

            inject_bg_spec(spec)
        spec.visual.global_.offwidth = self.raw_w
        spec.visual.global_.offheight = self.raw_h
        spec.visual.quality.offsamples = 4
        cam = spec.body("base").add_camera()
        cam.name = "VAFarCam"
        cam.pos = (0.0, -0.24, 0.52)
        cam.fovy = self.fovy
        pitch = det.CAM_PITCH
        cam.quat = _quat_from_xyaxes((-1.0, 0.0, 0.0),
                                    (0.0, math.sin(pitch), math.cos(pitch)))
        self.model = spec.compile()
        self.data = mujoco.MjData(self.model)
        self.applier = PhysicsStateApplier(env, self.model)
        self.renderer = mujoco.Renderer(self.model, self.raw_h, self.raw_w)
        self.cam_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, "VAFarCam")
        self.last_cam_xpos = None
        self.last_cam_xmat = None
        self.h = self.crop[1] - self.crop[0]
        self.w = self.raw_w
        self.ph, self.pw = self.h // self.pool, self.w // self.pool
        self.dr = None

    def render(self, snapshot: np.ndarray) -> np.ndarray:
        """Rows of ``(H, W, 3)`` -> cropped (and optionally pooled) ``(n, ph, pw, 3)`` uint8."""
        n = snapshot.shape[0]
        out = np.empty((n, self.ph, self.pw, 3), dtype=np.uint8)
        cam_xpos = np.empty((n, 3), dtype=np.float64)
        cam_xmat = np.empty((n, 3, 3), dtype=np.float64)
        if self.dr is not None:
            self.dr.apply(self.model, "VAFarCam")
        for row in range(n):
            if self.bg_dr is not None:
                self.bg_dr.apply_row(self.model, self.renderer._mjr_context, row, n)
            self.applier.apply(snapshot[row], self.data)
            cam_xpos[row] = self.data.cam_xpos[self.cam_id]
            cam_xmat[row] = self.data.cam_xmat[self.cam_id].reshape(3, 3)
            self.renderer.update_scene(self.data, camera="VAFarCam")
            band = self.renderer.render()[self.crop[0]:self.crop[1]]
            if self.dr is not None:
                band = self.dr.perturb(band)
            if self.pool == 1:
                out[row] = band
            else:
                out[row] = band.reshape(self.ph, self.pool, self.pw, self.pool, 3).max(axis=(1, 3))
        self.last_cam_xpos = cam_xpos
        self.last_cam_xmat = cam_xmat
        return out

    def project_world(self, points_w: np.ndarray):
        """Project ``(n, 3)`` world points into ``FarCam`` band pixels ``(u, v, depth)``."""
        d = np.einsum("nji,nj->ni", self.last_cam_xmat, points_w - self.last_cam_xpos)
        s = -d[:, 2]
        safe_s = np.where(s > 1e-6, s, 1.0)
        f = self.raw_h / (2.0 * math.tan(math.radians(self.fovy) / 2.0))
        u_raw = self.raw_w / 2.0 + f * d[:, 0] / safe_s
        v_raw = self.raw_h / 2.0 - f * d[:, 1] / safe_s
        if self.pool == 1:
            return u_raw, v_raw - self.crop[0], s
        u = (u_raw + 0.5) / self.pool - 0.5
        v = ((v_raw - self.crop[0]) + 0.5) / self.pool - 0.5
        return u, v, s

    def close(self) -> None:
        self.renderer.close()


class StereoCam:
    """Two 1080p cameras 0.6 m apart on the base front edge (``va_sim/detect.py``).

    Parallel optical axes, so the pair is rectified: the disparity is the
    horizontal image shift and the depth is ``f * B / disparity``.  Only the
    ball band (rows ``detect.CROP``) is kept, which is all the detector reads.
    """

    def __init__(self, env):
        import mujoco
        from unilab.visualization.playback_state import PhysicsStateApplier

        import detect as det

        self.det = det
        self.band = det.CROP
        self.h = int(det.CROP[1] - det.CROP[0])
        self.w = int(det.W)
        spec = mujoco.MjSpec.from_file(str(get_scene_file() or BASE_SCENE))
        spec.visual.global_.offwidth = det.W
        spec.visual.global_.offheight = det.H
        for name, lateral in (("StereoL", +det.BASE_LATERAL), ("StereoR", -det.BASE_LATERAL)):
            cam = spec.body("base").add_camera()
            cam.name = name
            cam.pos = (float(lateral), det.CAM_XY[0], det.CAM_XY[1])
            cam.fovy = det.FOVY
            cam.quat = _quat_from_xyaxes(tuple(det.X_CAM), tuple(det.Y_CAM))
        self.model = spec.compile()
        self.data = mujoco.MjData(self.model)
        self.applier = PhysicsStateApplier(env, self.model)
        self.renderer = mujoco.Renderer(self.model, det.H, det.W)
        self.dr = None

    def render(self, snapshot: np.ndarray):
        """``(n, 1+nq+nv)`` -> two ``(n, band_h, W, 3)`` uint8 bands."""
        n = snapshot.shape[0]
        left = np.empty((n, self.h, self.w, 3), dtype=np.uint8)
        right = np.empty_like(left)
        if self.dr is not None:
            self.dr.apply(self.model, "StereoL")
            self.dr.apply(self.model, "StereoR")
        for row in range(n):
            self.applier.apply(snapshot[row], self.data)
            self.renderer.update_scene(self.data, camera="StereoL")
            left[row] = self.renderer.render()[self.band[0]:self.band[1]]
            self.renderer.update_scene(self.data, camera="StereoR")
            right[row] = self.renderer.render()[self.band[0]:self.band[1]]
            if self.dr is not None:
                left[row] = self.dr.perturb(left[row])
                right[row] = self.dr.perturb(right[row])
        return left, right

    def close(self) -> None:
        self.renderer.close()


class FastStereoCam:
    """Rectified stereo pair on the base front edge at training resolution.

    Uses the exact geometry from ``va_sim/detect.py`` (HL8046 2592x1944 lens,
    fovy 57.1 deg, baseline 0.60 m, 10 deg pitch) rendered into a cropped ball
    band whose height is a multiple of 4.
    """

    def __init__(self, env, height: int = 360, width: int = 480, crop=None, bg_dr=None,
                 fovy: float | None = None):
        import mujoco
        from unilab.visualization.playback_state import PhysicsStateApplier

        import detect as det

        self.det = det
        self.raw_h, self.raw_w = int(height), int(width)
        self.bg_dr = bg_dr
        self.fovy = float(det.FOVY if fovy is None else fovy)
        self.baseline = float(det.BASELINE)
        if crop is None:
            scale = self.raw_h / float(det.H)
            c0 = int(round(det.CROP[0] * scale))
            c1 = min(self.raw_h, int(round(det.CROP[1] * scale)))
            h = c1 - c0
            h_even = h - (h % 4)
            crop = (c0, c0 + h_even)
        self.crop = (int(crop[0]), int(crop[1]))
        spec = mujoco.MjSpec.from_file(str(get_scene_file() or BASE_SCENE))
        if self.bg_dr is not None:
            from dr_bg import inject_bg_spec

            inject_bg_spec(spec)
        spec.visual.global_.offwidth = self.raw_w
        spec.visual.global_.offheight = self.raw_h
        spec.visual.quality.offsamples = 4
        for name, lateral in (("StereoL", +det.BASE_LATERAL), ("StereoR", -det.BASE_LATERAL)):
            cam = spec.body("base").add_camera()
            cam.name = name
            cam.pos = (float(lateral), det.CAM_XY[0], det.CAM_XY[1])
            cam.fovy = self.fovy
            cam.quat = _quat_from_xyaxes(tuple(det.X_CAM), tuple(det.Y_CAM))
        self.model = spec.compile()
        self.data = mujoco.MjData(self.model)
        self.applier = PhysicsStateApplier(env, self.model)
        self.renderer = mujoco.Renderer(self.model, self.raw_h, self.raw_w)
        self.cam_id_l = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, "StereoL")
        self.cam_id_r = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, "StereoR")
        self.h = self.crop[1] - self.crop[0]
        self.w = self.raw_w
        self.dr = None
        self.last_cam_xpos_l = None
        self.last_cam_xmat_l = None
        self.last_cam_xpos_r = None
        self.last_cam_xmat_r = None

    def render(self, snapshot: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """``(n, 1+nq+nv)`` -> ``(left, right)`` each ``(n, self.h, self.w, 3)`` uint8."""
        n = snapshot.shape[0]
        left = np.empty((n, self.h, self.w, 3), dtype=np.uint8)
        right = np.empty_like(left)
        xpos_l = np.empty((n, 3), dtype=np.float64)
        xmat_l = np.empty((n, 3, 3), dtype=np.float64)
        xpos_r = np.empty((n, 3), dtype=np.float64)
        xmat_r = np.empty((n, 3, 3), dtype=np.float64)
        if self.dr is not None:
            self.dr.apply(self.model, "StereoL")
            self.dr.apply(self.model, "StereoR")
        for row in range(n):
            if self.bg_dr is not None:
                self.bg_dr.apply_row(self.model, self.renderer._mjr_context, row, n)
            self.applier.apply(snapshot[row], self.data)
            xpos_l[row] = self.data.cam_xpos[self.cam_id_l]
            xmat_l[row] = self.data.cam_xmat[self.cam_id_l].reshape(3, 3)
            xpos_r[row] = self.data.cam_xpos[self.cam_id_r]
            xmat_r[row] = self.data.cam_xmat[self.cam_id_r].reshape(3, 3)
            self.renderer.update_scene(self.data, camera="StereoL")
            band_l = self.renderer.render()[self.crop[0]:self.crop[1]]
            self.renderer.update_scene(self.data, camera="StereoR")
            band_r = self.renderer.render()[self.crop[0]:self.crop[1]]
            if self.dr is not None:
                band_l = self.dr.perturb(band_l)
                band_r = self.dr.perturb(band_r)
            left[row] = band_l
            right[row] = band_r
        self.last_cam_xpos_l = xpos_l
        self.last_cam_xmat_l = xmat_l
        self.last_cam_xpos_r = xpos_r
        self.last_cam_xmat_r = xmat_r
        return left, right

    def _project_one(self, points_w: np.ndarray, xpos: np.ndarray, xmat: np.ndarray):
        d = np.einsum("nji,nj->ni", xmat, points_w - xpos)
        s = -d[:, 2]
        safe_s = np.where(s > 1e-6, s, 1.0)
        f = self.raw_h / (2.0 * math.tan(math.radians(self.fovy) / 2.0))
        u = self.raw_w / 2.0 + f * d[:, 0] / safe_s
        v = self.raw_h / 2.0 - f * d[:, 1] / safe_s - self.crop[0]
        return u, v, s

    def project_world(self, points_w: np.ndarray):
        """Project ``(n, 3)`` world points into ``((u_l, v_l, s_l), (u_r, v_r, s_r))``."""
        return (
            self._project_one(points_w, self.last_cam_xpos_l, self.last_cam_xmat_l),
            self._project_one(points_w, self.last_cam_xpos_r, self.last_cam_xmat_r),
        )

    def close(self) -> None:
        self.renderer.close()


class FrameRing:
    """Per-row rolling RGB history; the first frame of an episode fills the window."""

    def __init__(self, envs: int, T: int, H: int, W: int):
        self.T, self.H, self.W = int(T), int(H), int(W)
        self.frames = np.zeros((envs, self.T, self.H, self.W, 3), dtype=np.uint8)
        self.filled = np.zeros(envs, dtype=bool)

    def reset(self, rows: np.ndarray) -> None:
        self.filled[np.asarray(rows, dtype=np.int64)] = False

    def push(self, frame: np.ndarray) -> None:
        """Shift the window left and append the newest frame; refill rows starting up."""
        self.frames[:, :-1] = self.frames[:, 1:]
        self.frames[:, -1] = frame
        fresh = ~self.filled
        if fresh.any():
            self.frames[fresh] = frame[fresh, None]
            self.filled[:] = True

    def window(self) -> torch.Tensor:
        """Current windows as ``(n, T, 3, H, W)`` float32 in [0, 1]."""
        return (torch.from_numpy(self.frames).permute(0, 1, 4, 2, 3)
                .contiguous().float().div_(255.0))


# ------------------------------------------------------------ action sources
def drive_target(env, act_cfg, age, tgt, tgt_t, row_valid):
    """One ``online_teacher`` PD step towards a per-row target point.

    ``tgt`` is world ``(x, y)``, ``tgt_t`` the absolute crossing time minus
    ``ARRIVE_LEAD`` (the teacher's convention), ``row_valid`` the per-row
    enable.  Shared by the predictor teacher and the learned goal head so both
    are steered by exactly the same controller.
    """
    import catch_tasks.manager_terms as met
    import online_teacher as ot

    _ball, vel = met._ball(env)
    pos, quat, lin = met._robot(env)
    return ot._teacher_action(pos, quat, lin, vel, tgt, tgt_t, row_valid, age, act_cfg)


class ActionSource:
    """One control step's actions; visual sources also declare their frame window."""

    visual = False
    T = H = W = None

    def attach(self, env) -> None:
        pass

    def act(self, env, state, active: np.ndarray, frames, far=None) -> torch.Tensor:
        raise NotImplementedError

    def after_step(self, ended: np.ndarray) -> None:
        pass


class TeacherSource(ActionSource):
    """Model-based teacher (API_NOTES section 2): online prediction + velocity feedback."""

    def __init__(self, act_cfg):
        import online_teacher as ot

        self.ot = ot
        self.act_cfg = act_cfg
        self.flight = ot.BallModel(kind="component", drag_k=0.02123, cor_a=0.744, cor_b=0.0,
                                   tangent_x=1.0, tangent_y=0.859)
        self.band = (ot.CAGE_LOW + 0.12, ot.CAGE_HIGH - 0.12)
        self.safe = np.array([ot.ROBOT_HALF[0] - 0.35, ot.ROBOT_HALF[1] - 0.75])

    def attach(self, env) -> None:
        n = env.num_envs
        self.age = np.zeros(n, dtype=np.float64)
        self.goal = np.zeros((n, 2), dtype=np.float64)
        self.goal_t = np.full(n, np.inf, dtype=np.float64)
        self.goal_valid = np.zeros(n, dtype=bool)

    def act(self, env, state, active, frames, far=None, stereo=None):
        import catch_tasks.manager_terms as met

        ball, vel = met._ball(env)
        rpos, _quat, _lin = met._robot(env)
        origin = rpos[:, :2].detach().cpu().numpy().astype(np.float64)
        pred, ok = self.ot.predict_targets(
            ball.detach().cpu().numpy().astype(np.float64),
            vel.detach().cpu().numpy().astype(np.float64),
            self.age, self.flight, band=self.band, origin=origin)
        update = ok & active
        self.goal[update] = np.clip(pred[update, :2], -self.safe, self.safe)
        self.goal_t[update] = pred[update, 2]
        self.goal_valid[update] = True
        tgt = torch.as_tensor(np.nan_to_num(self.goal, nan=0.0), dtype=torch.float32,
                              device=env.device)
        tgt_t = torch.as_tensor(
            np.nan_to_num(self.goal_t - self.ot.ARRIVE_LEAD, nan=1e6, posinf=1e6),
            dtype=torch.float32, device=env.device)
        row_valid = torch.as_tensor(self.goal_valid & active, dtype=torch.bool,
                                    device=env.device)
        return drive_target(env, self.act_cfg, self.age, tgt, tgt_t, row_valid)

    def after_step(self, ended) -> None:
        self.age += self.ot.DT
        self.age[ended] = 0.0
        self.goal_valid[ended] = False
        self.goal_t[ended] = np.inf


class VASource(ActionSource):
    """VA policy: ``policy(frames (B,T,3,H,W), state (B,12)) -> action (B,3)``.

    ``ball_state`` selects what the state's ball channels 6-11 carry:
    ``full`` (unchanged), ``raw-zero`` (raw channels set to 0 -- the model's
    normalization then maps them to a fixed offset), or ``mean`` (raw channels
    set to the checkpoint's ``state_mean``, so the network sees exactly zero
    normalized ball channels).  Frames are untouched in every case.
    """

    visual = True

    def __init__(self, policy, T: int, H: int, W: int, Hf: int = 640, Wf: int = 1920,
                 far_pool: int = 4, ball_state: str = "full"):
        self.policy = policy
        self.T, self.H, self.W = int(T), int(H), int(W)
        self.Hf, self.Wf = int(Hf), int(Wf)
        self.far_pool = int(far_pool)
        self.far_h, self.far_w = self.Hf // self.far_pool, self.Wf // self.far_pool
        self.needs_far = True
        if ball_state == "raw-zero":
            self.ball_fill = torch.zeros(12, dtype=torch.float32)
        elif ball_state == "mean":
            mean = getattr(policy, "state_mean", None)
            if mean is None:
                raise ValueError("--ball-state mean needs a policy with state_mean")
            self.ball_fill = mean.detach().to(torch.float32)
        elif ball_state == "full":
            self.ball_fill = None
        else:
            raise ValueError(f"unknown ball_state {ball_state!r}")
        self.infer_s = 0.0
        self.infer_steps = 0

    def act(self, env, state, active, frames, far=None, stereo=None):
        obs = state.obs["obs"][:, :12].to(dtype=torch.float32)
        if self.ball_fill is not None:
            obs = obs.clone()
            obs[:, BALL_STATE_CHANNELS] = self.ball_fill[BALL_STATE_CHANNELS]
        started = time.perf_counter()
        dev = next(self.policy.parameters()).device
        with torch.no_grad():
            action = self.policy(frames.to(dev), far.to(dev), obs.to(dev))
        self.infer_s += time.perf_counter() - started
        self.infer_steps += 1
        return action.detach().to(device=env.device, dtype=torch.float32)


class GoalSource(VASource):
    """VA goal head + the analytic PD: the policy proposes the interception point.

    ``policy(..., with_goal=True)`` predicts ``(x, y, t_remaining, valid)``; the
    teacher's own controller (``drive_target``) turns that point into wheel
    commands every step.  The terminal correction is therefore the model-based
    PD on a *re-aimed* setpoint, not a learned action -- the fix for "arrives at
    the point and stops".  The predicted point is latched once valid (like the
    predictor teacher) so a momentary dropout cannot zero the drive.
    """

    def __init__(self, policy, act_cfg, T: int, H: int, W: int, Hf: int = 640,
                 Wf: int = 1920, far_pool: int = 4, ball_state: str = "full"):
        if not int(getattr(policy, "goal_dim", 0)):
            raise ValueError("GoalSource needs a checkpoint with a goal head")
        super().__init__(policy, T, H, W, Hf=Hf, Wf=Wf, far_pool=far_pool,
                         ball_state=ball_state)
        import online_teacher as ot

        self.ot = ot
        self.act_cfg = act_cfg
        self.goal_scale = np.asarray(getattr(policy, "goal_scale", (5.0, 5.0, 4.0)),
                                     dtype=np.float64)
        self.goal_mid = np.asarray(getattr(policy, "goal_mid", (0.0, 0.0, 0.0)),
                                   dtype=np.float64)

    def attach(self, env) -> None:
        n = env.num_envs
        self.age = np.zeros(n, dtype=np.float64)
        self.goal = np.zeros((n, 2), dtype=np.float64)
        self.goal_t = np.full(n, np.inf, dtype=np.float64)
        self.goal_valid = np.zeros(n, dtype=bool)

    def act(self, env, state, active, frames, far=None, stereo=None):
        obs = state.obs["obs"][:, :12].to(dtype=torch.float32)
        if self.ball_fill is not None:
            obs = obs.clone()
            obs[:, BALL_STATE_CHANNELS] = self.ball_fill[BALL_STATE_CHANNELS]
        started = time.perf_counter()
        dev = next(self.policy.parameters()).device
        with torch.no_grad():
            _action, goal = self.policy(frames.to(dev), far.to(dev), obs.to(dev),
                                        with_goal=True)
        self.infer_s += time.perf_counter() - started
        self.infer_steps += 1
        g = goal.detach().float().cpu().numpy()
        xy = g[:, :2] * self.goal_scale[:2] + self.goal_mid[:2]
        t_rem = g[:, 2] * self.goal_scale[2]
        upd = (g[:, 3] > 0.0) & active
        self.goal[upd] = xy[upd]
        self.goal_t[upd] = self.age[upd] + t_rem[upd]
        self.goal_valid |= upd
        tgt = torch.as_tensor(np.nan_to_num(self.goal, nan=0.0), dtype=torch.float32,
                              device=env.device)
        tgt_t = torch.as_tensor(
            np.nan_to_num(self.goal_t - self.ot.ARRIVE_LEAD, nan=1e6, posinf=1e6),
            dtype=torch.float32, device=env.device)
        row_valid = torch.as_tensor(self.goal_valid & active, dtype=torch.bool,
                                    device=env.device)
        return drive_target(env, self.act_cfg, self.age, tgt, tgt_t, row_valid)

    def after_step(self, ended) -> None:
        self.age += self.ot.DT
        self.age[ended] = 0.0
        # rows are reused in the live viewer; a new serve starts unlatched
        self.goal_valid[ended] = False


class BallSource(GoalSource):
    """VA detector head + ``predict_targets`` + PD: the net outputs the ball track.

    The head predicts the obs ball channels (world-frame ``ball - robot`` / 5
    and ``ball_vel`` / 20), i.e. exactly what a detector + tracker would give.
    From those six numbers the predictor teacher derives the interception point
    every step and ``drive_target`` steers to it -- the same control path as the
    teacher, with the perception learned instead of read from the sim.
    """

    def __init__(self, policy, act_cfg, T: int, H: int, W: int, Hf: int = 640,
                 Wf: int = 1920, far_pool: int = 4, ball_state: str = "full"):
        super().__init__(policy, act_cfg, T, H, W, Hf=Hf, Wf=Wf, far_pool=far_pool,
                         ball_state=ball_state)
        import goals as gs

        self.flight = gs.ball_model()
        self.band = gs.MID_BAND
        self.safe = gs.SAFE
        self.base_z = gs.BASE_Z
        self.home = gs.HOME

    def act(self, env, state, active, frames, far=None, stereo=None):
        obs = state.obs["obs"][:, :12].to(dtype=torch.float32)
        if self.ball_fill is not None:
            obs = obs.clone()
            obs[:, BALL_STATE_CHANNELS] = self.ball_fill[BALL_STATE_CHANNELS]
        started = time.perf_counter()
        dev = next(self.policy.parameters()).device
        with torch.no_grad():
            _action, pred = self.policy(frames.to(dev), far.to(dev), obs.to(dev),
                                        with_goal=True)
        self.infer_s += time.perf_counter() - started
        self.infer_steps += 1
        g = pred.detach().float().cpu().numpy()
        obs_np = obs.detach().cpu().numpy()
        robot = np.empty((obs_np.shape[0], 3), dtype=np.float64)
        robot[:, :2] = self.home + 5.0 * obs_np[:, 0:2]
        robot[:, 2] = self.base_z
        ball = robot + 5.0 * g[:, :3]
        ball_vel = 20.0 * g[:, 3:6]
        targets, ok = self.ot.predict_targets(ball, ball_vel, self.age,
                                              self.flight, band=self.band)
        update = ok & active
        self.goal[update] = np.clip(targets[update, :2], -self.safe, self.safe)
        self.goal_t[update] = targets[update, 2]
        self.goal_valid[update] = True
        tgt = torch.as_tensor(np.nan_to_num(self.goal, nan=0.0), dtype=torch.float32,
                              device=env.device)
        tgt_t = torch.as_tensor(
            np.nan_to_num(self.goal_t - self.ot.ARRIVE_LEAD, nan=1e6, posinf=1e6),
            dtype=torch.float32, device=env.device)
        row_valid = torch.as_tensor(self.goal_valid & active, dtype=torch.bool,
                                    device=env.device)
        return drive_target(env, self.act_cfg, self.age, tgt, tgt_t, row_valid)


class VRLSource(ActionSource):
    """A ``train_vrl`` PPO checkpoint (v1 legacy or v2 pure-vision recurrent)."""

    visual = True

    def __init__(self, policy, T: int, H: int, W: int, stem: int = 4):
        from train_vrl import prepool

        self.prepool = prepool
        self.policy = policy
        self.meta = dict(getattr(policy, "_meta", {}))
        self.arch = str(self.meta.get("arch", "v1"))
        self.is_v2 = self.arch == "v2"
        self.kind = str(getattr(policy, "obs", "pixels"))
        self.visual = self.kind == "pixels"      # frame ring only for camera obs
        self.T = 2 if self.is_v2 else int(T)
        self.H, self.W = int(H), int(W)
        self.stem = int(stem)
        if self.is_v2:
            self.fovy = float(self.meta.get("stereo_fovy", 57.1))
        else:
            self.fovy = float(self.meta.get("cam_fovy", 26.0))  # v1 legacy lens
        self.use_far = bool(getattr(policy, "far", False))
        self.use_stereo = bool(getattr(policy, "stereo", False))
        self.far_cam = None
        self.stereo_cam = None
        self.far_every = int(self.meta.get("far_every", 1))
        self.far_pool2 = int(self.meta.get("far_pool2", 1 if self.is_v2 else 2))
        self.h_gru = None
        self.prev_far = None
        self.has_prev_far = None
        self.far_cache = None
        self.prev_sl = None
        self.prev_sr = None
        self.has_prev_stereo = None
        self.step_count = None
        self.infer_s = 0.0
        self.infer_steps = 0

    def attach(self, env) -> None:
        dev = next(self.policy.parameters()).device
        if self.is_v2:
            self.h_gru = self.policy.init_hidden(env.num_envs, dev)
            self.prev_far = None
            self.has_prev_far = np.zeros(env.num_envs, dtype=bool)
            self.far_cache = None
            self.prev_sl = None
            self.prev_sr = None
            self.has_prev_stereo = np.zeros(env.num_envs, dtype=bool)
            self.step_count = np.zeros(env.num_envs, dtype=np.int64)
        if self.use_stereo:
            meta = self.meta
            if self.stereo_cam is not None:
                self.stereo_cam.close()
            self.stereo_cam = FastStereoCam(
                env,
                height=int(meta["stereo_render"][0]),
                width=int(meta["stereo_render"][1]),
                crop=meta["stereo_crop"],
                fovy=self.fovy,
            )
            self.stereo_cam.dr = getattr(self, "dr", None)
            return
        if not self.use_far:
            return
        meta = self.meta
        if self.far_cam is not None:
            self.far_cam.close()
        self.far_cam = FarCam(env, height=int(meta["far_render"][0]),
                              width=int(meta["far_render"][1]), pool=1,
                              crop=meta["far_crop"], fovy=self.fovy)
        self.far_cam.dr = getattr(self, "dr", None)
        self.far_pool2 = int(meta.get("far_pool2", 1 if self.is_v2 else 2))

    def act(self, env, state, active, frames, far=None, stereo=None):
        started = time.perf_counter()
        dev = next(self.policy.parameters()).device
        if self.is_v2:
            cur_near = frames[:, 1].to(dev)
            prev_near = frames[:, 0].to(dev)
            near_6 = torch.cat([cur_near - 0.5, cur_near - prev_near], dim=1)
            aux_6 = None
            if self.stereo_cam is not None:
                band_l, band_r = self.stereo_cam.render(
                    np.asarray(env.get_physics_state_snapshot()))
                cur_sl = torch.from_numpy(np.ascontiguousarray(band_l.transpose(0, 3, 1, 2)))
                cur_sl = cur_sl.to(dev).float().div_(255.0)
                cur_sr = torch.from_numpy(np.ascontiguousarray(band_r.transpose(0, 3, 1, 2)))
                cur_sr = cur_sr.to(dev).float().div_(255.0)
                if self.prev_sl is None:
                    self.prev_sl = cur_sl.clone()
                if self.prev_sr is None:
                    self.prev_sr = cur_sr.clone()
                hp_s = torch.as_tensor(self.has_prev_stereo, device=dev)[:, None, None, None]
                prev_l = torch.where(hp_s, self.prev_sl, cur_sl)
                prev_r = torch.where(hp_s, self.prev_sr, cur_sr)
                sl_6 = torch.cat([cur_sl - 0.5, cur_sl - prev_l], dim=1)
                sr_6 = torch.cat([cur_sr - 0.5, cur_sr - prev_r], dim=1)
                self.prev_sl = cur_sl
                self.prev_sr = cur_sr
                self.has_prev_stereo[:] = True
                aux_6 = (sl_6, sr_6)
            elif self.far_cam is not None:
                need_render = (
                    self.far_cache is None
                    or self.far_every <= 1
                    or (~self.has_prev_far).any()
                    or ((self.step_count % self.far_every) == 0).any()
                )
                if need_render:
                    band = self.far_cam.render(np.asarray(env.get_physics_state_snapshot()))
                    if self.far_pool2 > 1:
                        n, h, w, c = band.shape
                        band = band.reshape(n, h // self.far_pool2, self.far_pool2,
                                            w // self.far_pool2, self.far_pool2, c).max(axis=(2, 4))
                    cur_far = torch.from_numpy(np.ascontiguousarray(band.transpose(0, 3, 1, 2)))
                    cur_far = cur_far.to(dev).float().div_(255.0)
                    if self.prev_far is None:
                        self.prev_far = cur_far.clone()
                    hp = torch.as_tensor(self.has_prev_far, device=dev)[:, None, None, None]
                    prev_f = torch.where(hp, self.prev_far, cur_far)
                    far_6 = torch.cat([cur_far - 0.5, cur_far - prev_f], dim=1)
                    self.prev_far = cur_far
                    self.has_prev_far[:] = True
                    self.far_cache = far_6
                else:
                    far_6 = self.far_cache
                aux_6 = far_6
            # STRICT NO-LEAK: actor only ever receives the 6-d robot proprioception.
            prop_6 = state.obs["obs"][:, :6].to(dev, torch.float32)
            with torch.no_grad():
                action, self.h_gru, _ = self.policy.step_act(
                    near_6, aux_6, prop_6, self.h_gru, deterministic=True)
            self.infer_s += time.perf_counter() - started
            self.infer_steps += 1
            return action.to(device=env.device, dtype=torch.float32)

        if self.kind == "pixels":
            obs = self.prepool(frames.to(dev), self.stem)
        else:
            obs = state.obs["obs"][:, 6:12].to(dev, torch.float32)
        far_t = None
        if self.far_cam is not None:
            band = self.far_cam.render(np.asarray(env.get_physics_state_snapshot()))
            if self.far_pool2 > 1:
                n, h, w, c = band.shape
                band = band.reshape(n, h // self.far_pool2, self.far_pool2,
                                    w // self.far_pool2, self.far_pool2, c).max(axis=(2, 4))
            far_t = torch.from_numpy(np.ascontiguousarray(band.transpose(0, 3, 1, 2)))
            far_t = far_t.to(dev).float().div_(255.0)
        prop = state.obs["obs"][:, :12].to(dev, torch.float32)
        with torch.no_grad():
            action = self.policy.act(obs, prop, far_t, deterministic=True)
        self.infer_s += time.perf_counter() - started
        self.infer_steps += 1
        return action.to(device=env.device, dtype=torch.float32)

    def after_step(self, ended: np.ndarray) -> None:
        if not self.is_v2:
            return
        if self.h_gru is not None and ended.any():
            ended_t = torch.as_tensor(ended, device=self.h_gru.device, dtype=torch.bool)
            self.h_gru[:, ended_t, :] = 0.0
        if self.has_prev_far is not None:
            self.has_prev_far[ended] = False
        if self.has_prev_stereo is not None:
            self.has_prev_stereo[ended] = False
        if self.step_count is not None:
            self.step_count[ended] = 0
            self.step_count[~ended] += 1

    def close(self) -> None:
        if self.far_cam is not None:
            self.far_cam.close()
            self.far_cam = None
        if self.stereo_cam is not None:
            self.stereo_cam.close()
            self.stereo_cam = None


class StereoSource(ActionSource):
    """Stereo detector -> 3D ball track -> ``predict_targets`` -> teacher PD.

    The deployment path: no learned policy and no privileged ball state.  Each
    control step renders the two 1080p views, finds the ball in each (yellow
    threshold + intensity-weighted centroid, a learned heatmap checkpoint
    passed as ``detector``, or the frame-difference motion detector
    ``det_mode="motion"``), triangulates the pair with the 0.6 m baseline into
    a world point, filters it (``detect.BallTracker``), and re-predicts the
    interception point exactly like the teacher does.  Estimated vs true ball
    position is recorded for the report (diagnostics only).
    """

    needs_stereo = True
    T = H = W = None

    def __init__(self, act_cfg, max_depth: float = 30.0, detector: Path | None = None,
                 det_mode: str = "rgb", motion_tau: float = 15.0,
                 diag: bool = False):
        import detect as det
        import goals as gs

        if det_mode not in ("rgb", "hsv", "motion"):
            raise ValueError(f"StereoSource: unknown det_mode {det_mode!r}")
        if det_mode == "motion" and detector is not None:
            raise ValueError("StereoSource: motion detection excludes a learned detector")
        self.det = det
        self.gs = gs
        self.act_cfg = act_cfg
        self.flight = gs.ball_model()
        self.band = gs.MID_BAND
        self.safe = gs.SAFE
        self.max_depth = float(max_depth)
        self.det_mode = det_mode
        self.tau = float(motion_tau)
        self.prev_l = self.prev_r = None   # per-row previous band (motion mode)
        self.has_prev = None
        self.trackers = None
        self.err = []
        self.seen = 0
        self.missed = 0
        self.learned = None          # swapped for the colour threshold when set
        self.learn_mod = None
        self.learn_meta = None
        self.learn_sigma = float(self.det.SIGMA_PX)
        # per-row/step diagnostics (--diag-out only); survives per-batch attach
        self.diag = bool(diag)
        self.diag_rows = []
        self.diag_batch = -1
        self.step_i = 0
        self.serve_y = None
        if detector is not None:
            from detector import det as learned_mod

            self.learned = learned_mod.load(detector)
            self.learn_meta = self.learned.meta
            self.learn_mod = learned_mod
            band = (int(self.det.CROP[1] - self.det.CROP[0]), int(self.det.W))
            if tuple(self.learn_meta.get("band_hw", ())) != band:
                raise SystemExit(
                    f"--detector: checkpoint band {self.learn_meta.get('band_hw')} "
                    f"!= stereo band {list(band)}")
            cam = self.learn_meta.get("camera")
            if cam is not None:
                for key, val in (("f_px", float(self.det.F_PX)),
                                 ("cx", float(self.det.CX)),
                                 ("cy", float(self.det.CY)),
                                 ("crop", list(self.det.CROP))):
                    if key in cam and abs(float(cam[key]) - float(val)) > 1e-6                             and key != "crop":
                        raise SystemExit(
                            f"--detector: checkpoint {key}={cam[key]} does not match "
                            f"detect.{key}={val}")
            self.learn_sigma = float(self.learn_meta.get("sigma_px", 0.7))
        # temporal checkpoint (RGB + frame difference): keep the previous band
        # of each view so inference can build the diff; first frame -> zero diff
        self.learn_temporal = (self.learn_meta is not None
                               and int(self.learn_meta.get("in_ch", 3)) > 3)

    def _blob(self, band: np.ndarray, prev: np.ndarray | None = None):
        """One view's detection in full-frame ``(u, v, conf)`` or ``None``."""
        if self.learned is None:
            return self.det.blob(band, mode="hsv" if self.det_mode == "hsv" else "rgb")
        out = self.learn_mod.blob_learned(self.learned, band,
                                          self.learn_meta["scale"],
                                          prev_band=prev)
        if out is None:
            return None
        u, v, conf = out
        return u, v + self.det.CROP[0], conf

    def _motion_blob(self, band: np.ndarray, prev: np.ndarray, has_prev: bool):
        """One view's motion detection; the colour blob covers the first frame
        of a serve and any frame the difference yields no blob."""
        if has_prev:
            out = self.det.motion_blob(prev, band, self.tau)
            if out is not None:
                return out
        return self.det.blob(band, mode="rgb")

    def attach(self, env) -> None:
        n = env.num_envs
        self.age = np.zeros(n, dtype=np.float64)
        self.goal = np.zeros((n, 2), dtype=np.float64)
        self.goal_t = np.full(n, np.inf, dtype=np.float64)
        self.goal_valid = np.zeros(n, dtype=bool)
        self.trackers = [self.det.BallTracker(flight=self.flight) for _ in range(n)]
        if self.learned is not None:
            # consecutive range-gate rejections (see act)
            self.range_reject = np.zeros(n, dtype=np.int64)
        if self.diag:
            self.diag_batch += 1
            self.step_i = 0
        if self.det_mode == "motion":
            shape = (n, int(self.det.CROP[1] - self.det.CROP[0]), int(self.det.W), 3)
            self.prev_l = np.empty(shape, dtype=np.uint8)
            self.prev_r = np.empty(shape, dtype=np.uint8)
            self.has_prev = np.zeros(n, dtype=bool)
        elif self.learn_temporal:
            shape = (n, int(self.det.CROP[1] - self.det.CROP[0]), int(self.det.W), 3)
            self.prev_l = np.empty(shape, dtype=np.uint8)
            self.prev_r = np.empty(shape, dtype=np.uint8)
            self.has_prev = np.zeros(n, dtype=bool)
        # frame interval of the tracker: the env's control period here; a real
        # 60 FPS camera just calls act() 1.2x per control step with dt=1/60
        try:
            self.dt = float(env.cfg.ctrl_dt)
        except AttributeError:
            self.dt = 0.02

    def act(self, env, state, active, frames, far=None, stereo=None):
        import catch_tasks.manager_terms as met
        import online_teacher as ot

        left, right = stereo
        obs = state.obs["obs"][:, :12].detach().cpu().numpy()
        yaw = np.arctan2(obs[:, 4], obs[:, 5])
        robot_xy = self.gs.HOME + 5.0 * obs[:, 0:2]
        true_ball, true_vel = met._ball(env)
        true_np = true_ball.detach().cpu().numpy()
        diag, step = self.diag, self.step_i
        priv = priv_ok = None
        if diag:
            true_vel_np = true_vel.detach().cpu().numpy()
            # privileged reference: the teacher's prediction on the true ball
            # state at this step, same band as the tracker
            n_all = left.shape[0]
            priv = np.full((n_all, 3), np.nan)
            priv_ok = np.zeros(n_all, dtype=bool)
            rows = np.flatnonzero(active)
            if rows.size:
                t_priv, ok_priv = ot.predict_targets(
                    true_np[rows], true_vel_np[rows], self.age[rows],
                    self.flight, band=self.band)
                priv[rows] = t_priv
                priv_ok[rows] = ok_priv
        for row in range(left.shape[0]):
            if not active[row]:
                continue
            if self.det_mode == "motion":
                d_l = self._motion_blob(left[row], self.prev_l[row],
                                        bool(self.has_prev[row]))
                d_r = self._motion_blob(right[row], self.prev_r[row],
                                        bool(self.has_prev[row]))
                self.prev_l[row] = left[row]
                self.prev_r[row] = right[row]
                self.has_prev[row] = True
            elif self.learn_temporal:
                has_prev = bool(self.has_prev[row])
                d_l = self._blob(left[row], self.prev_l[row] if has_prev else None)
                d_r = self._blob(right[row], self.prev_r[row] if has_prev else None)
                self.prev_l[row] = left[row]
                self.prev_r[row] = right[row]
                self.has_prev[row] = True
            else:
                d_l = self._blob(left[row])
                d_r = self._blob(right[row])
            tracker = self.trackers[row]
            tracker.predict(self.age[row])
            tri = (self.det.triangulate((d_l, d_r), robot_xy[row], yaw[row])
                   if d_l is not None and d_r is not None else None)
            depth = float("nan")
            tri_ok = False
            upd = -1                  # -1: no update attempted
            seeded = False
            if tri is not None and tri[1] < self.max_depth:
                p, depth, R_wc = tri
                depth = float(depth)
                # A learned-detector false positive while the ball is out of
                # view can jump the stereo range by metres in one 20 ms step.
                # ``BallTracker.update`` treats a large innovation as a bounce
                # and re-seeds on it, which destroys the track, so reject the
                # measurement when it is far outside the filter's predicted
                # range (5x the range sigma, at least 1 m).  After 5
                # consecutive rejects the track is presumed lost and the next
                # measurement is allowed to re-seed it.
                if self.learned is not None and tracker.pos is not None:
                    cam_o, _ = self.det.camera_pose(robot_xy[row], yaw[row], 0.0)
                    pred_range = float(np.linalg.norm(tracker.pos - cam_o))
                    sig_dep = (depth * depth * self.learn_sigma
                               / (self.det.F_PX * self.det.BASELINE))
                    bound = max(1.0, 5.0 * sig_dep)
                    if (abs(depth - pred_range) > bound
                            and self.range_reject[row] < 5):
                        self.range_reject[row] += 1
                        tri = None
                    else:
                        self.range_reject[row] = 0
            if tri is not None and tri[1] < self.max_depth:
                p, depth, R_wc = tri
                depth = float(depth)
                self.range_reject[row] = 0
                tri_ok = True
                if tracker.pos is None:
                    tracker.reset(p, np.zeros(3), self.age[row], pos_var=0.3,
                                  vel_var=25.0)
                    seeded = True
                else:
                    upd = 1 if tracker.update(p, self.det.measurement_cov(
                        depth, R_wc, sigma_px=self.learn_sigma)) else 0
                self.seen += 1
                if tracker.pos is not None:
                    err = float(np.linalg.norm(tracker.pos - true_np[row]))
                    self.err.append((float(depth), err))
            else:
                self.missed += 1
            pred = np.full(3, np.nan)
            pred_ok = False
            if tracker.pos is not None:
                targets, ok = ot.predict_targets(tracker.pos[None], tracker.vel[None],
                                                 self.age[row:row + 1], self.flight,
                                                 band=self.band)
                if ok[0]:
                    self.goal[row] = np.clip(targets[0, :2], -self.safe, self.safe)
                    self.goal_t[row] = targets[0, 2]
                    self.goal_valid[row] = True
                    pred = targets[0]
                    pred_ok = True
            if diag:
                cam, _ = self.det.camera_pose(robot_xy[row], yaw[row], 0.0)
                trk = tracker.pos
                trkv = tracker.vel
                self.diag_rows.append({
                    "batch": self.diag_batch, "step": int(step), "row": int(row),
                    "serve_y": (float(self.serve_y[row])
                                if self.serve_y is not None else float("nan")),
                    "age": float(self.age[row]),
                    "true_depth": float(np.linalg.norm(true_np[row] - cam)),
                    "depth": depth,
                    "det_l": d_l is not None, "det_r": d_r is not None,
                    "det_lu": (float(d_l[0]) if d_l is not None else float("nan")),
                    "det_lv": (float(d_l[1]) if d_l is not None else float("nan")),
                    "det_lc": (float(d_l[2]) if d_l is not None else float("nan")),
                    "det_ru": (float(d_r[0]) if d_r is not None else float("nan")),
                    "det_rv": (float(d_r[1]) if d_r is not None else float("nan")),
                    "det_rc": (float(d_r[2]) if d_r is not None else float("nan")),
                    "tri_ok": tri_ok, "upd": int(upd), "seeded": seeded,
                    "upd_d2": float(tracker.last_d2) if upd >= 0 else float("nan"),
                    "trk": (np.full(3, np.nan) if trk is None
                            else np.array(trk, dtype=float)),
                    "trkv": (np.full(3, np.nan) if trkv is None
                             else np.array(trkv, dtype=float)),
                    "true": true_np[row].astype(float).copy(),
                    "truev": true_vel_np[row].astype(float).copy(),
                    "pred": pred[:2].astype(float).copy(),
                    "pred_t": float(pred[2]), "pred_ok": pred_ok,
                    "priv": priv[row, :2].astype(float).copy(),
                    "priv_t": float(priv[row, 2]),
                    "priv_ok": bool(priv_ok[row]),
                    "goal_valid": bool(self.goal_valid[row]),
                })
        tgt = torch.as_tensor(np.nan_to_num(self.goal, nan=0.0), dtype=torch.float32,
                              device=env.device)
        tgt_t = torch.as_tensor(
            np.nan_to_num(self.goal_t - ot.ARRIVE_LEAD, nan=1e6, posinf=1e6),
            dtype=torch.float32, device=env.device)
        row_valid = torch.as_tensor(self.goal_valid & active, dtype=torch.bool,
                                    device=env.device)
        return drive_target(env, self.act_cfg, self.age, tgt, tgt_t, row_valid)

    def after_step(self, ended) -> None:
        self.age[ended] = 0.0
        self.age += self.dt
        if self.learned is not None:
            self.range_reject[ended] = 0
        if self.has_prev is not None:
            self.has_prev[ended] = False
        for row in np.flatnonzero(ended):
            self.trackers[row] = self.det.BallTracker(flight=self.flight)
            self.goal_valid[row] = False
        if self.diag:
            self.step_i += 1

    def summary(self) -> dict:
        if not self.err:
            return {"seen": self.seen, "missed": self.missed}
        rows = np.array(self.err)
        d, e = rows[:, 0], rows[:, 1]
        out = {"seen": self.seen, "missed": self.missed,
               "err_median": float(np.median(e)), "err_p90": float(np.percentile(e, 90))}
        for lo, hi in ((0, 8), (8, 15), (15, 30)):
            m = (d >= lo) & (d < hi)
            if m.sum() >= 5:
                out[f"err_{lo}-{hi}m"] = float(np.median(e[m]))
                out[f"n_{lo}-{hi}m"] = int(m.sum())
        return out

    def save_diag(self, path: Path) -> None:
        rows = self.diag_rows
        if not rows:
            print("[diag] no samples recorded")
            return
        scalars = ("batch", "step", "row", "serve_y", "age", "true_depth",
                   "depth", "det_l", "det_r", "det_lu", "det_lv", "det_lc",
                   "det_ru", "det_rv", "det_rc", "tri_ok", "upd", "seeded",
                   "upd_d2", "pred_ok", "pred_t", "priv_ok", "priv_t",
                   "goal_valid")
        vectors = ("trk", "trkv", "true", "truev", "pred", "priv")
        arrs = {name: np.asarray([r[name] for r in rows]) for name in scalars}
        arrs.update({name: np.stack([r[name] for r in rows]) for name in vectors})
        # a step is post-bounce once the true ball's vertical velocity has
        # flipped negative->positive in its episode (the engine's first bounce)
        post = np.zeros(len(rows), dtype=bool)
        prev_vz, key, bounced = None, None, False
        for i in np.lexsort((arrs["step"], arrs["row"], arrs["batch"])):
            k = (int(arrs["batch"][i]), int(arrs["row"][i]))
            if k != key:
                key, prev_vz, bounced = k, None, False
            vz = float(arrs["truev"][i, 2])
            if prev_vz is not None and prev_vz < 0.0 <= vz:
                bounced = True
            post[i] = bounced
            prev_vz = vz
        arrs["post_bounce"] = post
        np.savez_compressed(str(path), **arrs)
        print(f"[diag] wrote {path} ({len(rows)} row-steps)")
        _diag_report(arrs)


class RandomSource(ActionSource):
    """Uniform random actions for the visual-path staging check."""

    visual = True

    def __init__(self, T: int, H: int, W: int, seed: int):
        self.T, self.H, self.W = int(T), int(H), int(W)
        self.generator = torch.Generator().manual_seed(int(seed))

    def act(self, env, state, active, frames, far=None, stereo=None):
        return torch.rand((env.num_envs, 3), generator=self.generator,
                          dtype=torch.float32) * 2.0 - 1.0


# ------------------------------------------------------------------ batch run
def run_batch(source, cfg, override, params, envs: int, pool_seed: int, max_steps: int):
    """One cold batch: fresh env, one scored episode per row from a fixed serve pool."""
    import catch_tasks.manager_terms as met
    from unilab.utils.math import quat_apply_inverse

    import teacher_baseline as tb

    spawn, outcome, attach, restore = tb.install_fixed_serves(
        params, envs, envs, pool_seed, park=False)
    env = None
    camera = None
    try:
        env, state = make_env(cfg, override, envs)
        serve_of_row = attach(env)
        if getattr(source, "diag", False):
            # rows start on spawn[0..envs-1]: the initial serve of row i is i
            source.serve_y = spawn.detach().cpu().numpy()[:envs, 1].astype(np.float64)
        source.attach(env)
        ring = (FrameRing(envs, source.T, source.H, source.W)
                if source.visual and source.T else None)
        far_ring = None
        far_camera = None
        stereo_cam = None
        if getattr(source, "needs_stereo", False):
            stereo_cam = StereoCam(env)
            stereo_cam.dr = getattr(source, "dr", None)
        if source.visual:
            camera = VACam(env, source.H, source.W, fovy=getattr(source, "fovy", None))
            camera.dr = getattr(source, "dr", None)
            if getattr(source, "needs_far", False):
                far_ring = FrameRing(envs, source.T, source.far_h, source.far_w)
                far_camera = FarCam(env, pool=source.far_pool,
                                    fovy=getattr(source, "fovy", None))
                far_camera.dr = getattr(source, "dr", None)
        active = np.ones(envs, dtype=bool)
        stage = None
        diag = [None] * envs
        # per-row minimum distance outside the catch box (<= 0 means inside it)
        cage_min = np.full(envs, np.inf)
        steps = 0
        while active.any() and steps < max_steps:
            frames = None
            far_frames = None
            stereo = None
            if stereo_cam is not None:
                stereo = stereo_cam.render(np.asarray(env.get_physics_state_snapshot()))
            if ring is not None:
                snapshot = np.asarray(env.get_physics_state_snapshot())
                ring.push(camera.render(snapshot))
                frames = ring.window()
                if far_ring is not None:
                    far_ring.push(far_camera.render(snapshot))
                    far_frames = far_ring.window()
                if steps == 0:
                    # the window must start as T copies of the episode's first frame
                    if not np.array_equal(ring.frames[:, 0], ring.frames[:, -1]):
                        raise RuntimeError("frame ring did not repeat the first frame")
                    stage = {"shape": list(frames.shape), "dtype": str(frames.dtype),
                             "min": float(frames.min()), "max": float(frames.max())}
                    if far_frames is not None:
                        stage["far_shape"] = list(far_frames.shape)
            action = source.act(env, state, active, frames, far_frames, stereo)
            state = env.step(action)
            ended = (state.terminated | state.truncated).detach().cpu().numpy().astype(bool)
            caught = env.termination_manager.get_term("caught")
            caught = caught.detach().cpu().numpy().astype(bool)
            rpos, rquat, _ = met._robot(env)
            bpos, _ = met._ball(env)
            rel = quat_apply_inverse(rquat, bpos - rpos).detach().cpu().numpy()
            cage_min = np.minimum(cage_min, np.maximum.reduce([
                np.abs(rel[:, 0]) - met.CAGE_HALF, np.abs(rel[:, 1]) - met.CAGE_HALF,
                met.CAGE_LOW - rel[:, 2], rel[:, 2] - met.CAGE_HIGH]))
            rpos_np = rpos.detach().cpu().numpy()
            bpos_np = bpos.detach().cpu().numpy()
            served = serve_of_row.copy()
            for row in np.flatnonzero(ended):
                serve = int(served[row])
                if 0 <= serve < envs and outcome[serve] < 0:
                    outcome[serve] = int(caught[row])
                    diag[serve] = {
                        "steps": steps + 1,
                        "cage_min": round(float(cage_min[row]), 3),
                        "end_gap": round(float(np.hypot(rpos_np[row, 0] - bpos_np[row, 0],
                                                        rpos_np[row, 1] - bpos_np[row, 1])), 3),
                        "end_rel": [round(float(v), 3) for v in rel[row]],
                    }
            active &= ~ended
            source.after_step(ended)
            cage_min[ended] = np.inf
            ids = np.flatnonzero(ended)
            if ids.size:
                env.reset(torch.as_tensor(ids, dtype=torch.int64, device=env.device))
                if ring is not None:
                    ring.reset(ids)
                if far_ring is not None:
                    far_ring.reset(ids)
            steps += 1
    finally:
        if hasattr(source, "close"):
            source.close()
        if stereo_cam is not None:
            stereo_cam.close()
        if camera is not None:
            camera.close()
        if far_camera is not None:
            far_camera.close()
        if env is not None:
            env.close()
        restore()
    return (spawn.detach().cpu().numpy()[:envs], outcome[:envs].copy(), steps, stage,
            diag)


# --------------------------------------------------------------- policy load
def load_policy(path: Path):
    """Load a ``VAPolicy`` checkpoint; ``model.py`` is imported only here."""
    if not path.is_file():
        sys.exit(f"--ckpt: checkpoint not found: {path}")
    model_py = REPO / "va_sim" / "model.py"
    if not model_py.is_file():
        sys.exit("--ckpt: va_sim/model.py is missing (the model agent owns it); "
                 "train a policy first or run --teacher.")
    sys.path.insert(0, str(model_py.parent))
    try:
        from model import VAPolicy
    except ImportError as exc:
        sys.exit(f"--ckpt: cannot import VAPolicy from {model_py}: {exc}")

    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    meta = checkpoint.get("meta")
    if not isinstance(meta, dict) or not {"T", "H", "W"} <= set(meta):
        sys.exit(f"--ckpt: {path} meta must be a dict with T, H, W (got {meta!r})")
    params = inspect.signature(VAPolicy.__init__).parameters
    policy = VAPolicy(meta) if "meta" in params else VAPolicy(**meta)
    weights = checkpoint.get("model")
    if isinstance(weights, dict):
        policy.load_state_dict(weights)
    elif isinstance(weights, torch.nn.Module):
        policy = weights
    else:
        sys.exit(f"--ckpt: {path} has no model state dict or module under 'model'")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    return policy.to(device).eval(), meta


# ----------------------------------------------------------------- reporting
def _rate(caught: int, n: int) -> float:
    return 100.0 * caught / max(n, 1)


def _strata(serve_y: np.ndarray, outcome: np.ndarray) -> dict:
    abs_y = np.abs(serve_y)
    masks = {
        "|y|<1.5": abs_y < 1.5,
        "|y| 1.5-3": (abs_y >= 1.5) & (abs_y < 3.0),
        "|y|>=3": abs_y >= 3.0,
    }
    report = {}
    for label, mask in masks.items():
        n = int(mask.sum())
        caught = int((outcome[mask] == 1).sum())
        report[label] = {"n": n, "caught": caught, "catch_rate": caught / max(n, 1)}
    return report


def _diag_report(a: dict) -> None:
    """Per-condition table for ``--diag-out``: tracker/prediction error, rejects,
    detector misses, split by true range and by pre/post bounce."""
    pos_err = np.linalg.norm(a["trk"] - a["true"], axis=1)
    vel_err = np.linalg.norm(a["trkv"] - a["truev"], axis=1)
    tgt_err = np.linalg.norm(a["pred"] - a["priv"], axis=1)
    pos_ok = np.isfinite(pos_err)
    vel_ok = np.isfinite(vel_err)
    tgt_ok = np.isfinite(tgt_err) & a["pred_ok"] & a["priv_ok"]
    t_rem_err = np.abs(a["pred_t"] - a["priv_t"])
    attempts = a["upd"] >= 0
    rejected = a["upd"] == 0
    det_miss = ~(a["det_l"] & a["det_r"])
    n = pos_err.size

    def trip(v: np.ndarray, mask: np.ndarray) -> str:
        x = v[mask]
        if x.size == 0:
            return "    -  /  -  /  -  "
        return (f"{np.median(x):5.2f}/{np.percentile(x, 90):5.2f}"
                f"/{x.mean():5.2f}")

    print(f"[diag] {n} row-steps, attempts {int(attempts.sum())}, "
          f"rejected {int(rejected.sum())}, seeded {int(a['seeded'].sum())}, "
          f"target t_rem err median "
          f"{np.median(t_rem_err[tgt_ok]) if tgt_ok.any() else float('nan'):.2f} s")
    print(f"  {'subset':12s} {'n':>5s}  {'pos_err med/p90/mean':21s} "
          f"{'vel_err med/p90/mean':21s} {'tgt_err med/p90/mean':21s} "
          f"{'rej%':>5s} {'miss%':>5s}")

    def line(tag: str, mask: np.ndarray) -> None:
        cnt = int(mask.sum())
        att = attempts[mask]
        rej = 100.0 * rejected[mask].sum() / att.sum() if att.sum() else float("nan")
        miss = 100.0 * det_miss[mask].mean() if cnt else float("nan")
        print(f"  {tag:12s} {cnt:5d}  {trip(pos_err, mask & pos_ok)}  "
              f"{trip(vel_err, mask & vel_ok)}  {trip(tgt_err, mask & tgt_ok)}  "
              f"{rej:5.0f} {miss:5.0f}")

    line("all", np.ones(n, dtype=bool))
    for lo, hi in ((0, 8), (8, 15), (15, 30)):
        line(f"{lo}-{hi}m", (a["true_depth"] >= lo) & (a["true_depth"] < hi))
    line("pre-bounce", ~a["post_bounce"])
    line("post-bounce", a["post_bounce"])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--teacher", action="store_true",
                      help="model-based teacher on this harness (sanity mode)")
    mode.add_argument("--ckpt", type=Path, help="VAPolicy checkpoint path")
    mode.add_argument("--vrl", type=Path, default=None,
                      help="train_vrl PPO checkpoint (visual RL, deterministic)")
    mode.add_argument("--stereo", action="store_true",
                      help="stereo detector + ball track + teacher PD "
                           "(no learned policy, no privileged state)")
    ap.add_argument("--detector", type=Path, default=None,
                    help="--stereo only: learned detector checkpoint "
                         "(default: colour threshold)")
    ap.add_argument("--dr-keep-ball", action="store_true",
                    help="with --dr-eval: randomise backgrounds/lighting but "
                         "keep the ball colour fixed (detector test)")
    ap.add_argument("--det-hsv", action="store_true",
                    help="--stereo only: hue/saturation threshold instead of the "
                         "RGB one (robust to brightness/contrast/gamma shifts)")
    ap.add_argument("--det", choices=("rgb", "hsv", "motion"), default="rgb",
                    help="--stereo only: detector front-end; 'motion' is the "
                         "temporal frame difference (excludes --detector/--det-hsv)")
    ap.add_argument("--motion-tau", type=float, default=15.0,
                    help="--det motion only: per-pixel mean |cur-prev| threshold "
                         "on the 0-255 bands")
    ap.add_argument("--diag-out", type=Path, default=None,
                    help="--stereo only: per-step tracker/prediction diagnostics "
                         "(npz + summary; default off)")
    mode.add_argument("--random", action="store_true",
                      help="uniform random actions through the visual pipeline")
    ap.add_argument("--backend", choices=("mujoco", "mjwarp"), default="mujoco",
                    help="UniLab physics backend (mjwarp = GPU physics; mujoco = CPU)")
    ap.add_argument("--envs", type=int, default=8, help="rows per batch (one serve each)")
    ap.add_argument("--batches", type=int, default=8, help="fresh envs = cold batches")
    ap.add_argument("--pool-seed", type=int, default=POOL_SEED,
                    help="serve-pool seed of batch 0 (batch b gets pool-seed + b)")
    ap.add_argument("--cfg-seed", type=int, default=0, help="fixed env cfg seed")
    ap.add_argument("--radius", type=float, default=None,
                    help="serve aim radius [m]; default: the task config value (1.5)")
    ap.add_argument("--serve-speed", type=float, nargs=2, default=None,
                    metavar=("LO", "HI"),
                    help="serve speed band [m/s] (default 16-20; match the tier a "
                         "policy was trained on, e.g. '12 16')")
    ap.add_argument("--ball-state", choices=("full", "raw-zero", "mean"), default="full",
                    help="--ckpt only: what state channels 6-11 (ball relative pos/vel) "
                         "carry; frames are always untouched (vision-only ablation)")
    ap.add_argument("--control", choices=("auto", "action", "goal", "ball"),
                    default="auto",
                    help="--ckpt only: drive with the learned action head, or with the "
                         "teacher PD on the policy's predicted interception point "
                         "(goal) / on the point derived from its predicted ball state "
                         "(ball); auto follows the checkpoint's goal_kind")
    ap.add_argument("--max-steps", type=int, default=400, help="control steps per batch")
    ap.add_argument("--frames", type=int, default=DEFAULT_T,
                    help="T for --random (a checkpoint's meta owns it otherwise)")
    ap.add_argument("--height", type=int, default=DEFAULT_H,
                    help="frame height for --random (checkpoint meta otherwise)")
    ap.add_argument("--width", type=int, default=DEFAULT_W,
                    help="frame width for --random (checkpoint meta otherwise)")
    ap.add_argument("--label", default=None, help="output label (default: mode / ckpt name)")
    ap.add_argument("--dr-eval", type=int, default=None, metavar="SEED",
                    help="held-out domain-randomised eval: randomise light/colour/"
                         "camera/photometry once from SEED (default: clean)")
    ap.add_argument("--dr-strength", type=float, default=1.0,
                    help="domain-randomisation strength (0 = no-op, 1 = full)")
    ap.add_argument("--dr-photo-only", action="store_true",
                    help="domain randomisation without camera-pose jitter "
                         "(appearance robustness, no calibration error)")
    ap.add_argument("--dr-phys", action="store_true",
                    help="physics DR: reset-randomise body mass, wheel friction, "
                         "joint damping/frictionloss and drive gains (default off)")
    ap.add_argument("--dr-phys-strength", type=float, default=1.0,
                    help="physics-DR strength (0 = no-op, 1 = full bands)")
    ap.add_argument("--scene-eval", type=int, default=None, metavar="SEED",
                    help="evaluate on a generated scene variant "
                         "(dr_scene.SceneRand(SEED).variant(0); default: clean scene)")
    ap.add_argument("--scene-textured", action="store_true",
                    help="with --scene-eval: enable procedural textures and full-gamut walls")
    ap.add_argument("--scene-ood", choices=("warm_wall", "checker_wall", "stripe_bright"),
                    default=None,
                    help="evaluate on a hard held-out OOD preset scene")
    ap.add_argument("--scene-file", type=Path, default=None,
                    help="evaluate on an explicit scene XML (overrides --scene-eval/--scene-ood)")
    args = ap.parse_args()

    started = time.perf_counter()
    if args.ball_state != "full" and not args.ckpt:
        sys.exit("--ball-state applies to --ckpt only (the teacher is state-based).")
    if args.control != "auto" and not args.ckpt:
        sys.exit("--control applies to --ckpt only (the teacher always drives by PD).")
    if args.detector is not None and not args.stereo:
        sys.exit("--detector applies to --stereo only.")
    if args.det != "rgb" and not args.stereo:
        sys.exit("--det applies to --stereo only.")
    if args.det == "motion" and (args.detector is not None or args.det_hsv):
        sys.exit("--det motion excludes --detector and --det-hsv.")
    if args.diag_out is not None and not args.stereo:
        sys.exit("--diag-out applies to --stereo only.")
    det_mode = "hsv" if args.det_hsv else args.det
    # Physics DR is on with --dr-phys alone, or implied by --dr-eval SEED (the
    # held-out seed drives both the visual and the physics draws).
    # --dr-photo-only is an appearance-only test: no physics DR coupling
    phys_dr = bool(args.dr_phys or (args.dr_eval is not None
                                  and not args.dr_photo_only))
    phys_seed = int(args.dr_eval) if args.dr_eval is not None else int(args.cfg_seed)
    phys_strength = float(args.dr_phys_strength)
    phys = dict(phys_dr=phys_dr, phys_seed=phys_seed, phys_strength=phys_strength)
    if args.scene_eval is not None and args.scene_ood is not None:
        sys.exit("--scene-eval and --scene-ood are mutually exclusive.")
    scene_file = None
    scene_desc = None
    scene_id = None
    if args.scene_file is not None:
        if args.scene_eval is not None or args.scene_ood is not None:
            sys.exit("--scene-file excludes --scene-eval/--scene-ood.")
        scene_file = Path(args.scene_file)
        scene_desc = f"custom scene {scene_file}"
        scene_id = scene_file.stem
    elif args.scene_ood is not None:
        from dr_scene import ood_variant

        variant = ood_variant(args.scene_ood)
        scene_file, scene_desc = variant["path"], variant["desc"]
        scene_id = args.scene_ood
    elif args.scene_eval is not None:
        from dr_scene import SceneRand

        variant = SceneRand(int(args.scene_eval), textured=args.scene_textured).variant(0)
        scene_file, scene_desc = variant["path"], variant["desc"]
        scene_id = int(args.scene_eval)
    control = None
    if args.teacher:
        label = args.label or "teacher"
        cfg, override, params, act_cfg = build_cfg(args.cfg_seed, args.radius,
                                                   args.serve_speed, **phys, scene_file=scene_file, backend=args.backend)
        source = TeacherSource(act_cfg)
        mode_name = "teacher"
    elif args.vrl is not None:
        label = args.label or "vrl"
        if args.scene_ood is not None:
            label += f"_ood_{args.scene_ood}"
        elif args.scene_eval is not None:
            label += f"_scene{args.scene_eval}" + ("_tex" if args.scene_textured else "")
        cfg, override, params, act_cfg = build_cfg(args.cfg_seed, args.radius,
                                                   args.serve_speed, **phys, scene_file=scene_file, backend=args.backend)
        sys.path.insert(0, str(REPO / "va_sim"))
        from train_vrl import build_vrl_policy

        ck = torch.load(args.vrl, map_location="cpu", weights_only=False)
        meta = ck["meta"]
        policy = build_vrl_policy(meta)
        policy.load_state_dict(ck["model"])
        policy.eval().to("cuda" if torch.cuda.is_available() else "cpu")
        source = VRLSource(policy, int(meta["T"]), int(meta["H"]), int(meta["W"]),
                           int(meta.get("stem", 4)))
        mode_name = "vrl"
    elif args.stereo:
        label = args.label or "stereo"
        cfg, override, params, act_cfg = build_cfg(args.cfg_seed, args.radius,
                                                   args.serve_speed, **phys, scene_file=scene_file, backend=args.backend)
        source = StereoSource(act_cfg, detector=args.detector,
                              det_mode=det_mode, motion_tau=args.motion_tau,
                              diag=args.diag_out is not None)
        mode_name = "stereo"
    elif args.random:
        label = args.label or "random"
        cfg, override, params, act_cfg = build_cfg(args.cfg_seed, args.radius,
                                                   args.serve_speed, **phys, scene_file=scene_file, backend=args.backend)
        source = RandomSource(args.frames, args.height, args.width, args.pool_seed)
        mode_name = "random"
    else:
        label = args.label or args.ckpt.stem
        policy, meta = load_policy(args.ckpt)
        T, H, W = int(meta["T"]), int(meta["H"]), int(meta["W"])
        cfg, override, params, act_cfg = build_cfg(args.cfg_seed, args.radius,
                                                   args.serve_speed, **phys, scene_file=scene_file, backend=args.backend)
        control = args.control
        if control == "auto":
            control = (str(meta.get("goal_kind", "goal"))
                       if int(meta.get("goal_dim", 0)) else "action")
        if control == "ball":
            source = BallSource(policy, act_cfg, T, H, W, Hf=int(meta.get("Hf", 640)),
                                Wf=int(meta.get("Wf", 1920)),
                                far_pool=int(meta.get("far_prepool", 4)),
                                ball_state=args.ball_state)
        elif control == "goal":
            source = GoalSource(policy, act_cfg, T, H, W, Hf=int(meta.get("Hf", 640)),
                                Wf=int(meta.get("Wf", 1920)),
                                far_pool=int(meta.get("far_prepool", 4)),
                                ball_state=args.ball_state)
        else:
            source = VASource(policy, T, H, W, Hf=int(meta.get("Hf", 640)),
                              Wf=int(meta.get("Wf", 1920)),
                              far_pool=int(meta.get("far_prepool", 4)),
                              ball_state=args.ball_state)
        mode_name = "ckpt"
    dr = None
    if args.dr_eval is not None:
        from dr import DomainRand

        dr_geoms = (("court", "ground", "far_wall_low", "far_wall_high",
                     "side_wall_py", "side_wall_ny")
                    if getattr(args, 'dr_keep_ball', False) else None)
        dr = DomainRand(int(args.dr_eval), strength=args.dr_strength,
                        geoms=dr_geoms,
                        camera=not args.dr_photo_only)
        dr.resample()
        source.dr = dr
    serve = {"speed_range": list(params.speed_range), "radius": float(params.radius),
             "aim": list(params.aim)}

    print("=" * 100)
    print(f"VA cold eval  mode={mode_name}  task={TASK}  envs={args.envs}  batches={args.batches}  "
          f"cfg_seed={args.cfg_seed}  pool_seed={args.pool_seed}..{args.pool_seed + args.batches - 1}")
    print(f"serve speed {serve['speed_range']} m/s  radius {serve['radius']}  aim {serve['aim']}  "
          f"action vmax {ENVELOPE['vmax']} accel {ENVELOPE['accel']}")
    if scene_file is not None:
        print(f"scene variant scene={scene_id}: {scene_desc}")
    if phys_dr:
        print(f"physics DR seed {phys_seed} strength {phys_strength}: mass +-10%, "
              "wheel friction +-20%, joint damping/frictionloss +-30%, gains +-10% "
              "(bands at strength 1)")
    if mode_name == "stereo":
        kind = ("frame-difference motion (tau "
                f"{args.motion_tau:g})" if det_mode == "motion"
                else "colour threshold" if args.detector is None
                else f"learned {args.detector}")
        from detect import W as cam_w, H as cam_h, CROP as cam_crop
        print(f"stereo detector: two {cam_w}x{cam_h} views (HL8046), baseline "
              f"{2*0.30:.2f} m, band rows {cam_crop[0]}..{cam_crop[1]}, {kind}")
    if dr is not None:
        print(f"domain randomisation seed {args.dr_eval} strength "
              f"{args.dr_strength}"
              + (" (photo only: no camera pose jitter)" if args.dr_photo_only else ""))
    if source.visual:
        from detect import FOVY as cam_fovy
        print(f"camera VACam fovy {cam_fovy:g}  frames T={source.T} {source.H}x{source.W} (HxW)" +
              ("" if control in (None, "action") else f"  control={control}") +
              ("" if args.ball_state == "full" else
               f"  state ball channels 6-11 = {args.ball_state}"))

    batches, serve_y, outcomes, diags = [], [], [], []
    stage = None
    for b in range(args.batches):
        pool_seed = args.pool_seed + b
        spawn, outcome, steps, batch_stage, batch_diag = run_batch(
            source, cfg, override, params, args.envs, pool_seed, args.max_steps)
        decided = int((outcome >= 0).sum())
        caught = int((outcome == 1).sum())
        diags.extend(batch_diag)
        batches.append({"batch": b, "pool_seed": pool_seed, "steps": steps,
                        "decided": decided, "caught": caught,
                        "catch_rate": caught / max(decided, 1)})
        serve_y.append(spawn[:, 1].copy())
        outcomes.append(outcome.copy())
        if stage is None:
            stage = batch_stage
        print(f"  batch {b} (pool_seed {pool_seed}): {caught}/{decided} = "
              f"{_rate(caught, decided):.1f}%   steps {steps}")

    outcome = np.concatenate(outcomes)
    serve_y = np.concatenate(serve_y)
    decided = int((outcome >= 0).sum())
    caught = int((outcome == 1).sum())
    strata = _strata(serve_y, outcome)

    print("-" * 100)
    print(f"COLD one scored episode per row, fresh env per batch, "
          f"{args.batches} x {args.envs} = {decided} served (requested {args.batches * args.envs})")
    print(f"  catch {caught}/{decided} = {_rate(caught, decided):.1f}%   "
          f"per-batch {[x['caught'] for x in batches]}")
    for name, row in strata.items():
        print(f"  {name:10s} n={row['n']:3d}  {row['caught']:3d} "
              f"({_rate(row['caught'], row['n']):5.1f}%)")
    policy_ms = None
    if mode_name == "ckpt":
        policy_ms = 1000.0 * source.infer_s / max(source.infer_steps, 1)
        print(f"  policy inference {policy_ms:.2f} ms/step ({args.envs} rows, "
              f"{source.infer_steps} steps)")
    misses = [(b, i, diags[b * args.envs + i])
              for b in range(args.batches) for i in range(args.envs)
              if outcome[b * args.envs + i] == 0 and diags[b * args.envs + i] is not None]
    if misses:
        miss_steps = np.array([d["steps"] for _, _, d in misses], dtype=np.float64)
        miss_cage = np.array([d["cage_min"] for _, _, d in misses], dtype=np.float64)
        print(f"  misses n={len(misses)}  end step mean {miss_steps.mean():.0f} "
              f"p90 {np.percentile(miss_steps, 90):.0f} (timeout>=200: "
              f"{int((miss_steps >= 200).sum())})  cage_min mean {miss_cage.mean():.2f} "
              f"p50 {np.percentile(miss_cage, 50):.2f} m (<=0 inside the cage)")
        for b, i, d in misses[:5]:
            print(f"    b{b} s{i} steps={d['steps']} cage_min={d['cage_min']} "
                  f"end_rel={d['end_rel']}")
    if stage is not None:
        print(f"  staged frames {stage['shape']} {stage['dtype']} "
              f"range [{stage['min']:.3f}, {stage['max']:.3f}]")
    if args.diag_out is not None:
        source.save_diag(args.diag_out)
    wall = time.perf_counter() - started
    print(f"elapsed {wall:.1f}s")

    payload = {
        "mode": mode_name,
        "label": label,
        "task": TASK,
        "backend": args.backend,
        "envs": args.envs,
        "batches": args.batches,
        "cfg_seed": args.cfg_seed,
        "pool_seed0": args.pool_seed,
        "serve": serve,
        "action_envelope": ENVELOPE,
        "phys_dr": ({"seed": phys_seed, "strength": phys_strength}
                    if phys_dr else None),
        "scene": ({"seed": scene_id, "file": str(scene_file),
                   "desc": scene_desc} if scene_file is not None else None),
        "state_ball_channels": args.ball_state,
        "control": control,
        "decided": decided,
        "caught": caught,
        "catch_rate": caught / max(decided, 1),
        "policy_ms_per_step": policy_ms,
        "per_batch": batches,
        "strata": strata,
        "per_serve": [
            {"batch": b, "serve": i, "serve_y": float(serve_y[b * args.envs + i]),
             "outcome": int(outcome[b * args.envs + i]),
             **(diags[b * args.envs + i] or {})}
            for b in range(args.batches) for i in range(args.envs)
        ],
        "wall_s": wall,
    }
    if mode_name == "vrl":
        payload["checkpoint"] = str(args.vrl)
        payload["arch"] = str(source.arch)
    if mode_name == "ckpt":
        payload["checkpoint"] = str(args.ckpt)
        payload["frames"] = source.T
        payload["height"] = source.H
        payload["width"] = source.W
    if stage is not None:
        payload["stage"] = stage
    if mode_name == "stereo":
        payload["stereo"] = source.summary()
        payload["detector"] = (None if args.detector is None else str(args.detector))
        print(f"  detector {source.summary()}")
    RUNS.mkdir(parents=True, exist_ok=True)
    out = RUNS / f"eval_{label}.json"
    out.write_text(json.dumps(payload, indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
