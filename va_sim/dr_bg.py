"""Fast in-place MuJoCo textured background domain randomisation for VRL v2.

Instead of rebuilding XMLs and recompiling models every cycle, ``inject_bg_spec``
attaches zero-physics (``contype=0 conaffinity=0``) backdrop geoms and mutable
64x64 procedural textures to an ``MjSpec`` before ``compile()``.  At each
iteration ``DynamicBgDR.resample()`` generates ``n_groups`` distinct textured
environments (skybox, court, ground, far/side walls, clutter boxes, sun lighting)
and ``apply_row`` writes them into ``model.tex_data`` / ``geom_pos`` /
``geom_size`` / ``mat_texrepeat`` / ``light_*`` and uploads textures to the
renderer context via ``mujoco.mjr_uploadTexture``.
"""

from __future__ import annotations

import numpy as np

TEX_SIZE = 64
N_CLUTTER = 6
SIDE_Y = 8.6
WALL_HALF = 14.885

TEX_SLOTS = (
    "skybox_tex",
    "court_tex",
    "ground_tex",
    "wall_far_low_tex",
    "wall_far_high_tex",
    "wall_side_tex",
    "clutter_tex",
)


def _rand_color(rng: np.random.Generator, avoid_ball_yellow: bool = False) -> np.ndarray:
    """Sample a vivid or neutral RGB uint8 color across the full gamut."""
    for _ in range(8):
        mode = int(rng.integers(4))
        if mode == 0:
            # Wide RGB gamut including bright whites, warm tans, darks
            c = rng.integers(15, 248, size=3, dtype=np.int32)
        elif mode == 1:
            # Neutral / concrete / bright wall / charcoal
            v = int(rng.integers(25, 248))
            c = np.clip(v + rng.integers(-18, 19, size=3), 10, 250)
        elif mode == 2:
            # Warm earth / terracotta / ochre / wood / tan
            r = int(rng.integers(120, 245))
            g = int(rng.integers(max(30, r - 110), min(230, r + 5)))
            b = int(rng.integers(20, max(25, g - 10)))
            c = np.array([r, g, b], dtype=np.int32)
        else:
            # Cool blue / green / cyan / slate
            b = int(rng.integers(70, 235))
            g = int(rng.integers(60, 220))
            r = int(rng.integers(20, 140))
            c = np.array([r, g, b], dtype=np.int32)
        if not avoid_ball_yellow:
            return c.astype(np.uint8)
        # Keep surfaces distinct from pure saturated tennis-ball neon yellow if needed,
        # though allow warm tans/ochres/whites so the network learns shape+motion.
        if not (c[0] > 185 and c[1] > 185 and c[2] < 80 and abs(int(c[0]) - int(c[1])) < 25):
            return c.astype(np.uint8)
    return c.astype(np.uint8)


def _box_blur_2d(arr: np.ndarray, passes: int = 2) -> np.ndarray:
    """Periodic 3x3 box filter on ``(H, W, 3)`` float32."""
    x = arr
    for _ in range(passes):
        x = (
            np.roll(x, -1, 0) + x + np.roll(x, 1, 0)
            + np.roll(x, -1, 1) + np.roll(x, 1, 1)
            + np.roll(np.roll(x, -1, 0), -1, 1)
            + np.roll(np.roll(x, -1, 0), 1, 1)
            + np.roll(np.roll(x, 1, 0), -1, 1)
            + np.roll(np.roll(x, 1, 0), 1, 1)
        ) / 9.0
    return x


def make_texture_2d(rng: np.random.Generator, size: int = TEX_SIZE,
                    base_rgb: np.ndarray | None = None) -> np.ndarray:
    """Generate a ``(size, size, 3)`` uint8 procedural texture."""
    kind = int(rng.integers(6)) if base_rgb is None else int(rng.choice([0, 4]))
    c1 = _rand_color(rng) if base_rgb is None else np.asarray(base_rgb, dtype=np.uint8)
    c2 = _rand_color(rng)
    # Ensure visible contrast for patterned modes
    if kind in (1, 2, 3) and np.abs(c1.astype(int) - c2.astype(int)).mean() < 30:
        c2 = np.clip(255 - c1.astype(int), 20, 240).astype(np.uint8)

    yy, xx = np.mgrid[0:size, 0:size]
    if kind == 0:
        # Solid color with slight micro-variation
        img = np.broadcast_to(c1, (size, size, 3)).astype(np.float32).copy()
        img += rng.normal(0.0, 4.0, size=img.shape)
    elif kind == 1:
        # Horizontal, vertical, or diagonal stripes
        freq = int(rng.choice([2, 4, 8, 16]))
        orient = int(rng.integers(3))
        if orient == 0:
            coord = yy
        elif orient == 1:
            coord = xx
        else:
            coord = xx + yy
        mask = ((coord // freq) % 2) == 0
        img = np.where(mask[..., None], c1, c2).astype(np.float32)
    elif kind == 2:
        # Checkerboard
        tile = int(rng.choice([2, 4, 8, 16]))
        mask = (((xx // tile) + (yy // tile)) % 2) == 0
        img = np.where(mask[..., None], c1, c2).astype(np.float32)
    elif kind == 3:
        # Brick / grid pattern
        bh = int(rng.choice([8, 16]))
        bw = int(rng.choice([16, 32]))
        row_idx = yy // bh
        x_shift = (xx + (row_idx % 2) * (bw // 2)) % bw
        y_mod = yy % bh
        mortar = (y_mod < 2) | (x_shift < 2)
        img = np.where(mortar[..., None], c2, c1).astype(np.float32)
        img += rng.normal(0.0, 5.0, size=img.shape)
    elif kind == 4:
        # Multi-scale smooth noise around c1
        noise = rng.normal(0.0, 42.0, size=(size, size, 3)).astype(np.float32)
        smooth = _box_blur_2d(noise, passes=int(rng.integers(1, 5)))
        img = c1.astype(np.float32)[None, None, :] + smooth
    else:
        # Smooth vertical or radial gradient
        t = (yy.astype(np.float32) / max(size - 1, 1))[..., None]
        if rng.random() < 0.5:
            t = (xx.astype(np.float32) / max(size - 1, 1))[..., None]
        img = (1.0 - t) * c1.astype(np.float32) + t * c2.astype(np.float32)

    return np.rint(np.clip(img, 0.0, 255.0)).astype(np.uint8)


def make_skybox_tex(rng: np.random.Generator, size: int = TEX_SIZE,
                    clean_like: bool = False) -> np.ndarray:
    """Generate a ``(6*size, size, 3)`` uint8 cubemap skybox texture."""
    if clean_like:
        c_low = np.clip(np.array([107, 140, 184]) + rng.integers(-15, 16, 3), 20, 240).astype(np.float32)
        c_high = np.clip(np.array([219, 224, 235]) + rng.integers(-15, 16, 3), 60, 252).astype(np.float32)
    else:
        c_low = _rand_color(rng).astype(np.float32)
        c_high = _rand_color(rng).astype(np.float32)

    t = np.linspace(0.0, 1.0, size, dtype=np.float32)[:, None, None]
    face = (1.0 - t) * c_low + t * c_high
    face = np.broadcast_to(face, (size, size, 3)).copy()
    if not clean_like and rng.random() < 0.35:
        noise = _box_blur_2d(rng.normal(0.0, 28.0, size=(size, size, 3)).astype(np.float32), passes=3)
        face = np.clip(face + noise, 0.0, 255.0)
    cubemap = np.concatenate([face] * 6, axis=0)
    return np.rint(np.clip(cubemap, 0.0, 255.0)).astype(np.uint8)


def inject_bg_spec(spec) -> None:
    """Attach mutable 64x64 procedural textures and backdrop geoms to an ``MjSpec``."""
    import mujoco

    for tex in spec.textures:
        if tex.type == mujoco.mjtTexture.mjTEXTURE_SKYBOX:
            tex.name = "skybox_tex"
            tex.width = TEX_SIZE
            tex.height = TEX_SIZE

    for slot in TEX_SLOTS[1:]:
        t = spec.add_texture()
        t.name = slot
        t.type = mujoco.mjtTexture.mjTEXTURE_2D
        t.builtin = mujoco.mjtBuiltin.mjBUILTIN_FLAT
        t.width = TEX_SIZE
        t.height = TEX_SIZE
        t.rgb1 = [0.5, 0.5, 0.5]

        mat = spec.add_material()
        mat.name = slot.replace("_tex", "_mat")
        mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = slot
        mat.texrepeat = [4.0, 4.0]
        mat.rgba = [1.0, 1.0, 1.0, 1.0]

    for g in spec.worldbody.geoms:
        if g.name == "court":
            g.material = "court_mat"
            g.rgba = [1.0, 1.0, 1.0, 1.0]
        elif g.name == "ground":
            g.material = "ground_mat"
            g.rgba = [1.0, 1.0, 1.0, 1.0]
        elif g.name == "opp_wall_low":
            g.material = "wall_far_low_mat"
            g.rgba = [1.0, 1.0, 1.0, 1.0]
        elif g.name == "opp_wall_high":
            g.material = "wall_far_high_mat"
            g.rgba = [1.0, 1.0, 1.0, 1.0]

    present = {g.name for g in spec.worldbody.geoms}
    walls = []
    if "opp_wall_low" not in present:
        walls.append(("dr_far_low", "wall_far_low_mat", [14.5, 0.0, -20.0], [0.10, SIDE_Y, 1.5]))
    if "opp_wall_high" not in present:
        walls.append(("dr_far_high", "wall_far_high_mat", [14.5, 0.0, -20.0], [0.10, SIDE_Y, 1.5]))
    walls.extend([
        ("dr_side_py", "wall_side_mat", [0.0, SIDE_Y, -20.0], [WALL_HALF, 0.10, 2.0]),
        ("dr_side_ny", "wall_side_mat", [0.0, -SIDE_Y, -20.0], [WALL_HALF, 0.10, 2.0]),
    ])
    for i in range(N_CLUTTER):
        walls.append((f"dr_clutter_{i}", "clutter_mat", [8.0, 0.0, -20.0], [0.3, 0.3, 0.3]))

    for name, mat_name, pos, size in walls:
        g = spec.worldbody.add_geom()
        g.name = name
        g.type = mujoco.mjtGeom.mjGEOM_BOX
        g.pos = pos
        g.size = size
        g.material = mat_name
        g.rgba = [1.0, 1.0, 1.0, 1.0]
        g.contype = 0
        g.conaffinity = 0


def _rotate(vec: np.ndarray, axis, angle: float) -> np.ndarray:
    axis = np.asarray(axis, dtype=np.float64)
    axis = axis / np.linalg.norm(axis)
    c, s = np.cos(angle), np.sin(angle)
    return vec * c + np.cross(axis, vec) * s + axis * np.dot(axis, vec) * (1.0 - c)


class DynamicBgDR:
    """In-place procedural textured background DR shared across VACam and FarCam."""

    def __init__(self, seed: int = 11, n_groups: int = 4):
        self.seed = int(seed)
        self.n_groups = max(1, int(n_groups))
        if self.seed < 0:
            raise ValueError(f"bg_dr seed must be >= 0, got {seed}")
        self._cycle = 0
        self._groups: list[dict] = []
        self._cache: dict[int, dict] = {}
        self._models: dict[int, object] = {}
        self._last_group_by_model: dict[int, tuple[int, int]] = {}
        self.resample()

    def _sample_group(self, rng: np.random.Generator) -> dict:
        clean_like = bool(rng.random() < 0.15)
        if clean_like:
            court_rgb = np.clip(np.array([41, 82, 133]) + rng.integers(-20, 21, 3), 10, 240)
            ground_rgb = np.clip(np.array([31, 77, 41]) + rng.integers(-20, 21, 3), 10, 240)
            textures = {
                "skybox_tex": make_skybox_tex(rng, TEX_SIZE, clean_like=True),
                "court_tex": make_texture_2d(rng, TEX_SIZE, base_rgb=court_rgb),
                "ground_tex": make_texture_2d(rng, TEX_SIZE, base_rgb=ground_rgb),
                "wall_far_low_tex": make_texture_2d(rng, TEX_SIZE),
                "wall_far_high_tex": make_texture_2d(rng, TEX_SIZE),
                "wall_side_tex": make_texture_2d(rng, TEX_SIZE),
                "clutter_tex": make_texture_2d(rng, TEX_SIZE),
            }
            walls_on = False
            n_clutter = 0
        else:
            textures = {
                "skybox_tex": make_skybox_tex(rng, TEX_SIZE, clean_like=False),
                "court_tex": make_texture_2d(rng, TEX_SIZE),
                "ground_tex": make_texture_2d(rng, TEX_SIZE),
                "wall_far_low_tex": make_texture_2d(rng, TEX_SIZE),
                "wall_far_high_tex": make_texture_2d(rng, TEX_SIZE),
                "wall_side_tex": make_texture_2d(rng, TEX_SIZE),
                "clutter_tex": make_texture_2d(rng, TEX_SIZE),
            }
            walls_on = bool(rng.random() >= 0.15)
            n_clutter = int(rng.integers(0, N_CLUTTER + 1))

        texrepeat = {}
        for slot in TEX_SLOTS[1:]:
            mat_name = slot.replace("_tex", "_mat")
            rx = float(rng.uniform(1.0, 14.0))
            ry = float(rng.uniform(1.0, 14.0))
            texrepeat[mat_name] = np.array([rx, ry], dtype=np.float32)

        geom_pos = {}
        geom_size = {}
        if walls_on:
            far_h = float(rng.uniform(3.0, 9.0))
            far_x = float(rng.uniform(13.5, 16.0))
            geom_size["dr_far_low"] = np.array([0.10, SIDE_Y, far_h / 4.0], dtype=np.float64)
            geom_pos["dr_far_low"] = np.array([far_x, 0.0, far_h / 4.0], dtype=np.float64)
            geom_size["dr_far_high"] = np.array([0.10, SIDE_Y, far_h / 4.0], dtype=np.float64)
            geom_pos["dr_far_high"] = np.array([far_x, 0.0, 3.0 * far_h / 4.0], dtype=np.float64)
            h_py = float(rng.uniform(2.0, 7.0))
            h_ny = float(rng.uniform(2.0, 7.0))
            geom_size["dr_side_py"] = np.array([WALL_HALF, 0.10, h_py / 2.0], dtype=np.float64)
            geom_pos["dr_side_py"] = np.array([0.0, SIDE_Y, h_py / 2.0], dtype=np.float64)
            geom_size["dr_side_ny"] = np.array([WALL_HALF, 0.10, h_ny / 2.0], dtype=np.float64)
            geom_pos["dr_side_ny"] = np.array([0.0, -SIDE_Y, h_ny / 2.0], dtype=np.float64)
        else:
            for gname in ("dr_far_low", "dr_far_high", "dr_side_py", "dr_side_ny"):
                geom_size[gname] = np.array([0.01, 0.01, 0.01], dtype=np.float64)
                geom_pos[gname] = np.array([0.0, 0.0, -20.0], dtype=np.float64)

        for i in range(N_CLUTTER):
            gname = f"dr_clutter_{i}"
            if i < n_clutter:
                hx = float(rng.uniform(0.15, 0.65))
                hy = float(rng.uniform(0.15, 0.65))
                hz = float(rng.uniform(0.15, 0.90))
                x = float(rng.uniform(2.5, 13.0))
                y = float(rng.uniform(-7.5, 7.5))
                geom_size[gname] = np.array([hx, hy, hz], dtype=np.float64)
                geom_pos[gname] = np.array([x, y, hz], dtype=np.float64)
            else:
                geom_size[gname] = np.array([0.01, 0.01, 0.01], dtype=np.float64)
                geom_pos[gname] = np.array([0.0, 0.0, -20.0], dtype=np.float64)

        light_diffuse = rng.uniform(0.55, 1.05) * np.ones(3, dtype=np.float32)
        light_ambient = rng.uniform(0.12, 0.50) * np.ones(3, dtype=np.float32)
        dir_angles = rng.uniform(-0.25, 0.25, size=2)
        return {
            "textures": textures,
            "texrepeat": texrepeat,
            "geom_pos": geom_pos,
            "geom_size": geom_size,
            "light_diffuse": light_diffuse,
            "light_ambient": light_ambient,
            "dir_angles": dir_angles,
        }

    def resample(self) -> None:
        """Sample fresh ``n_groups`` textured backgrounds for the next iteration."""
        self._cycle += 1
        rng = np.random.default_rng([self.seed, self._cycle])
        self._groups = [self._sample_group(rng) for _ in range(self.n_groups)]
        self._last_group_by_model.clear()

    def _init_model_cache(self, model) -> dict:
        import mujoco

        mid = id(model)
        self._models[mid] = model
        tids = {}
        for slot in TEX_SLOTS:
            tid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_TEXTURE, slot)
            if tid >= 0:
                tids[slot] = tid
        mids = {}
        for slot in TEX_SLOTS[1:]:
            mname = slot.replace("_tex", "_mat")
            m_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_MATERIAL, mname)
            if m_id >= 0:
                mids[mname] = m_id
        gids = {}
        far_alias = {"dr_far_low": "opp_wall_low", "dr_far_high": "opp_wall_high"}
        for gname in ("dr_far_low", "dr_far_high", "dr_side_py", "dr_side_ny",
                      *(f"dr_clutter_{i}" for i in range(N_CLUTTER))):
            gid = -1
            alias = far_alias.get(gname)
            if alias is not None:
                gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, alias)
            if gid < 0:
                gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, gname)
            if gid >= 0:
                gids[gname] = gid
        light0 = None
        if model.nlight > 0:
            light0 = model.light_dir[0].copy()
        entry = {"tids": tids, "mids": mids, "gids": gids, "light0": light0}
        self._cache[mid] = entry
        return entry

    def apply_row(self, model, mjr_ctx, row: int, total_envs: int) -> None:
        """Apply the group for ``row`` to ``model`` and upload textures if changed."""
        import mujoco

        mid = id(model)
        cache = self._cache.get(mid)
        if cache is None:
            cache = self._init_model_cache(model)

        group_idx = (int(row) * self.n_groups) // max(int(total_envs), 1)
        group_idx = min(max(group_idx, 0), len(self._groups) - 1)
        key = (self._cycle, group_idx)
        if self._last_group_by_model.get(mid) == key:
            return
        self._last_group_by_model[mid] = key

        g = self._groups[group_idx]
        for slot, tid in cache["tids"].items():
            buf = g["textures"][slot]
            adr = int(model.tex_adr[tid])
            tw = int(model.tex_width[tid])
            th = int(model.tex_height[tid])
            nc = int(model.tex_nchannel[tid])
            sz = tw * th * nc
            flat = np.ascontiguousarray(buf).reshape(-1)
            if flat.size != sz:
                raise ValueError(f"texture {slot} size {flat.size} != expected {sz} ({tw}x{th}x{nc})")
            model.tex_data[adr:adr + sz] = flat
            if mjr_ctx is not None:
                mujoco.mjr_uploadTexture(model, mjr_ctx, tid)

        for mname, m_id in cache["mids"].items():
            model.mat_texrepeat[m_id] = g["texrepeat"][mname]

        for gname, gid in cache["gids"].items():
            model.geom_pos[gid] = g["geom_pos"][gname]
            model.geom_size[gid] = g["geom_size"][gname]

        if model.nlight > 0 and cache["light0"] is not None:
            model.light_diffuse[0] = g["light_diffuse"]
            model.light_ambient[0] = g["light_ambient"]
            d = _rotate(cache["light0"], (0.0, 0.0, 1.0), float(g["dir_angles"][0]))
            axis = np.cross(d, (0.0, 0.0, 1.0))
            if np.linalg.norm(axis) < 1e-8:
                axis = np.array((1.0, 0.0, 0.0))
            d = _rotate(d, axis, float(g["dir_angles"][1]))
            model.light_dir[0] = d / np.linalg.norm(d)
