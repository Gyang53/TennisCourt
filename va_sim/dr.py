"""Domain randomisation for the VRL pixel policy (default off).

Two halves, both sampled together so the near and far streams of one policy
see the same world:

* ``apply(model, cam_name)`` mutates a compiled ``MjModel`` in place -- the
  sun's diffuse/ambient/heading, the court/ground/ball ``rgba`` and the
  camera's pose.  ``eval_va.VACam``/``FarCam`` each own a model, so the
  perturbation is applied once per render call; the module stores the pristine
  arrays per model so repeated calls do not accumulate jitter.
* ``perturb(img)`` is the photometric jitter shared by both streams.

Every parameter is a linear function of ``strength`` around its identity value,
so ``strength=0`` is a no-op and the ranges listed in ``resample`` are the
``strength=1`` bounds.
"""

from __future__ import annotations

import numpy as np

VACAM = "VACam"
FARCAM = "VAFarCam"
STEREOL = "StereoL"
STEREOR = "StereoR"
GEOMS = ("court", "ground", "ball")


def _rotate(vec: np.ndarray, axis, angle: float) -> np.ndarray:
    """Rodrigues rotation of ``vec`` about ``axis`` by ``angle`` radians."""
    axis = np.asarray(axis, dtype=np.float64)
    axis = axis / np.linalg.norm(axis)
    c, s = np.cos(angle), np.sin(angle)
    return (vec * c + np.cross(axis, vec) * s
            + axis * np.dot(axis, vec) * (1.0 - c))


def _blur3(x: np.ndarray) -> np.ndarray:
    """Separable 3x3 box blur on ``(N, H, W, 3)`` float."""
    p = np.pad(x, ((0, 0), (1, 1), (1, 1), (0, 0)), mode="edge")
    return (p[:, :-2, :-2] + p[:, :-2, 1:-1] + p[:, :-2, 2:]
            + p[:, 1:-1, :-2] + p[:, 1:-1, 1:-1] + p[:, 1:-1, 2:]
            + p[:, 2:, :-2] + p[:, 2:, 1:-1] + p[:, 2:, 2:]) / 9.0


class DomainRand:
    """Randomised light/colour/camera/photo parameters shared by one VRL run."""

    def __init__(self, seed: int, enable: bool = True, strength: float = 1.0,
                 camera: bool = True, geoms=None, *, photometric: bool = True):
        self.seed = int(seed)
        self.enable = bool(enable)
        self.strength = float(strength)
        self.camera = bool(camera)
        self.photometric = bool(photometric)
        self.geoms = tuple(geoms or GEOMS)
        if self.seed < 0:
            raise ValueError(f"dr seed must be >= 0, got {seed}")
        if self.strength < 0.0:
            raise ValueError(f"dr strength must be >= 0, got {strength}")
        self._cycle = 0
        self._base: dict = {}       # id(model) -> pristine arrays
        self._models: dict = {}     # id(model) -> model (keeps ids unique)
        # identity defaults; ``resample`` replaces them
        self.light_diffuse = np.full(3, 0.9)
        self.light_ambient = np.full(3, 0.3)
        self.dir_angles = (0.0, 0.0)
        self.geom_scale = {name: np.ones(3) for name in self.geoms}
        self.cam_pos = {VACAM: np.zeros(3), FARCAM: np.zeros(3),
                        STEREOL: np.zeros(3), STEREOR: np.zeros(3)}
        self.cam_ang = {VACAM: np.zeros(2), FARCAM: np.zeros(2),
                        STEREOL: np.zeros(2), STEREOR: np.zeros(2)}
        self._bright = 0.0
        self._contrast = 1.0
        self._gamma = 1.0
        self._noise = 0.0
        self._blur = False
        self._rng = np.random.default_rng(self.seed)

    def resample(self) -> None:
        """Draw a fresh cycle; re-seeded from (seed, cycle) so runs reproduce."""
        if not self.enable:
            return
        self._cycle += 1
        rng = np.random.default_rng([self.seed, self._cycle])
        s = self.strength

        # Sun: diffuse [0.6, 1.0], ambient [0.15, 0.45], dir jitter +-0.2 rad.
        # Stored raw; apply blends against the pristine model values so
        # strength=0 is an exact no-op.
        self.light_diffuse = rng.uniform(0.6, 1.0) * np.ones(3)
        self.light_ambient = rng.uniform(0.15, 0.45) * np.ones(3)
        self.dir_angles = tuple(s * rng.uniform(-0.2, 0.2, size=2))

        # Court/ground +-15% per channel (hue + scale); ball +-10%.
        jitter = {"court": 0.15, "ground": 0.15, "ball": 0.10,
                  "far_wall_low": 0.20, "far_wall_high": 0.20,
                  "side_wall_py": 0.20, "side_wall_ny": 0.20}
        self.geom_scale = {name: 1.0 + s * rng.uniform(-jitter.get(name, 0.15),
                                                       jitter.get(name, 0.15), size=3)
                           for name in self.geoms}

        # Camera pose: +-0.02 m, yaw/pitch +-2 deg, both cameras (photo-only: none).
        if self.camera:
            for name in (VACAM, FARCAM, STEREOL, STEREOR):
                self.cam_pos[name] = s * rng.uniform(-0.02, 0.02, size=3)
                self.cam_ang[name] = s * rng.uniform(-2.0, 2.0, size=2)  # degrees
        else:
            for name in (VACAM, FARCAM, STEREOL, STEREOR):
                self.cam_pos[name] = np.zeros(3)
                self.cam_ang[name] = np.zeros(2)

        # Photometric jitter, shared by near/far for this cycle.
        self._bright = s * rng.uniform(-0.15, 0.15)
        self._contrast = 1.0 + s * (rng.uniform(0.85, 1.15) - 1.0)
        self._gamma = 1.0 + s * (rng.uniform(0.85, 1.2) - 1.0)
        self._noise = s * rng.uniform(0.0, 6.0)
        self._blur = bool(rng.random() < min(1.0, 0.3 * s))
        self._rng = rng

    def apply(self, model, cam_name: str) -> None:
        """Mutate ``model`` in place for one render call (skips absent names)."""
        if not self.enable:
            return
        import mujoco

        base = self._base.get(id(model))
        if base is None:
            base = {"light": None, "geom": {}, "geom_rgba": {}, "cam": {}}
            self._base[id(model)] = base
            self._models[id(model)] = model   # strong ref: the id cannot be reused

        if base["light"] is None and model.nlight > 0:
            base["light"] = (model.light_dir[0].copy(),
                             model.light_diffuse[0].copy(),
                             model.light_ambient[0].copy())

        if model.nlight > 0:
            s = self.strength
            model.light_diffuse[0] = base["light"][1] + s * (self.light_diffuse
                                                             - base["light"][1])
            model.light_ambient[0] = base["light"][2] + s * (self.light_ambient
                                                             - base["light"][2])
            d = _rotate(base["light"][0], (0.0, 0.0, 1.0), self.dir_angles[0])
            axis = np.cross(d, (0.0, 0.0, 1.0))
            if np.linalg.norm(axis) < 1e-8:
                axis = np.array((1.0, 0.0, 0.0))
            d = _rotate(d, axis, self.dir_angles[1])
            model.light_dir[0] = d / np.linalg.norm(d)

        for name in self.geoms:
            gid = base["geom"].get(name)
            if gid is None:
                gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
                if gid < 0:
                    base["geom"][name] = -1
                    continue
                base["geom"][name] = gid
                base["geom_rgba"][gid] = model.geom_rgba[gid].copy()
            if gid < 0:
                continue
            rgba = base["geom_rgba"][gid].copy()
            rgba[:3] = np.clip(rgba[:3] * self.geom_scale[name], 0.0, 1.0)
            model.geom_rgba[gid] = rgba

        cid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, cam_name)
        if cid < 0:
            return
        cam = base["cam"].get(cam_name)
        if cam is None:
            cam = (model.cam_pos[cid].copy(), model.cam_quat[cid].copy())
            base["cam"][cam_name] = cam
        model.cam_pos[cid] = cam[0] + self.cam_pos[cam_name]

        ang = np.radians(self.cam_ang[cam_name])
        q_yaw = np.zeros(4)
        q_pitch = np.zeros(4)
        q_delta = np.zeros(4)
        q_new = np.zeros(4)
        mujoco.mju_axisAngle2Quat(q_yaw, np.array((0.0, 1.0, 0.0)), ang[0])
        mujoco.mju_axisAngle2Quat(q_pitch, np.array((1.0, 0.0, 0.0)), ang[1])
        mujoco.mju_mulQuat(q_delta, q_yaw, q_pitch)
        mujoco.mju_mulQuat(q_new, cam[1], q_delta)
        model.cam_quat[cid] = q_new

    def perturb(self, img: np.ndarray) -> np.ndarray:
        """Brightness/contrast/gamma/noise/blur jitter; shape and dtype kept."""
        if not self.enable or not self.photometric or self.strength == 0.0:
            return img
        shape = img.shape
        x = img.reshape(-1, *shape[-3:]).astype(np.float32) / 255.0
        x = (x - 0.5) * self._contrast + 0.5 + self._bright
        x = np.clip(x, 0.0, 1.0) ** self._gamma * 255.0
        if self._noise > 0.0:
            x += self._rng.normal(0.0, self._noise, size=x.shape)
        if self._blur:
            x = _blur3(x)
        return np.rint(np.clip(x, 0.0, 255.0)).astype(np.uint8).reshape(shape)
