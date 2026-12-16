"""Scene-level domain randomisation for the VRL pixel policy (default off).

Each ``variant(cycle)`` reads the committed scene XML, patches it into a
generated variant (skybox gradient, court/ground colours, backdrop walls and
clutter) and writes it to a per-(seed, cycle) path.  Only ``worldbody`` geoms
that are added or recoloured -- no bodies, joints or free joints -- so the
physics layout the snapshot/state pipeline assumes is unchanged.

Meshes resolve through an absolute ``meshdir``: the variant lives outside the
repo, so the committed file's repo-relative ``../../`` would break.  Variants
are deterministic per ``(seed, cycle)`` and validated by parsing them with
``mujoco.MjSpec.from_file`` before the path is returned.
"""

from __future__ import annotations

import re
import tempfile
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
BASE = REPO / "assets/tennis_catch_wheel/scene_wheel.xml"
OUT_DIR = Path(tempfile.gettempdir()) / "va_scenes"

# Material families; a variant picks one member per surface and jitters it
# slightly, so repeated cycles stay in the same palette without being identical.
SKYBOX = {
    "grey": ((0.42, 0.45, 0.50), (0.84, 0.85, 0.87)),
    "blue": ((0.36, 0.52, 0.74), (0.83, 0.89, 0.96)),
    "green": ((0.40, 0.55, 0.45), (0.86, 0.90, 0.84)),
    "white": ((0.62, 0.66, 0.70), (0.94, 0.95, 0.96)),
}
COURT = {
    "blue": (0.16, 0.32, 0.52),
    "green": (0.18, 0.40, 0.24),
    "grey": (0.34, 0.35, 0.37),
    "red_brown": (0.55, 0.28, 0.18),
}
GROUND = {
    "green": (0.12, 0.30, 0.16),
    "blue": (0.14, 0.26, 0.42),
    "grey": (0.30, 0.31, 0.32),
    "red_brown": (0.48, 0.26, 0.17),
}
WALL = {
    "dark_green": (0.10, 0.22, 0.14),
    "grey": (0.45, 0.47, 0.50),
    "blue": (0.20, 0.32, 0.48),
    "white": (0.82, 0.84, 0.86),
}

WALL_FULL = {
    **WALL,
    "warm_tan": (0.82, 0.65, 0.35),
    "terracotta": (0.72, 0.34, 0.22),
    "ochre": (0.78, 0.55, 0.20),
    "charcoal": (0.14, 0.15, 0.17),
    "cyan": (0.22, 0.65, 0.72),
    "cream": (0.92, 0.89, 0.80),
}

SIDE_Y = 8.6        # backdrop side-wall lines, just outside the fence (8.485)
WALL_HALF = 14.885  # side walls span the ground plane


def _rgb(rgb) -> str:
    return f"{rgb[0]:.3f} {rgb[1]:.3f} {rgb[2]:.3f}"


def _rgba(rgb) -> str:
    return f"{_rgb(rgb)} 1"


def _pick(rng, family: dict):
    name = tuple(family)[int(rng.integers(len(family)))]
    return name, family[name]


def _jitter(rng, rgb, amount: float = 0.02):
    """Per-channel noise around a family colour, kept inside [0, 1]."""
    return np.clip(np.asarray(rgb) + rng.uniform(-amount, amount, size=3), 0.0, 1.0)


def _patch_skybox(text: str, rgb1, rgb2) -> str:
    tag = ('<texture type="skybox" builtin="gradient" '
           f'rgb1="{_rgb(rgb1)}" rgb2="{_rgb(rgb2)}" width="512" height="512"/>')
    new, n = re.subn(r'<texture type="skybox"[^>]*/>', tag, text, count=1)
    if n != 1:
        raise ValueError(f"{BASE}: expected one skybox texture, patched {n}")
    return new


def _patch_geom_rgba(text: str, name: str, rgba: str) -> str:
    new, n = re.subn(rf'(<geom name="{name}"[^>]*?rgba=")[^"]*(")', rf"\g<1>{rgba}\g<2>",
                     text, count=1)
    if n != 1:
        raise ValueError(f"{BASE}: expected one geom named {name!r}, patched {n}")
    return new


def _patch_geom_material(text: str, name: str, material: str) -> str:
    text = _patch_geom_rgba(text, name, "1 1 1 1")
    new, n = re.subn(rf'(<geom name="{name}"[^>]*?)(/>)', rf'\g<1> material="{material}"\g<2>',
                     text, count=1)
    if n != 1:
        raise ValueError(f"{BASE}: expected one geom named {name!r}, patched {n}")
    return new


def _inject_assets(text: str, asset_tags: list[str]) -> str:
    if not asset_tags:
        return text
    block = "  <asset>\n" + "\n".join(f"    {t}" for t in asset_tags) + "\n  </asset>\n"
    if "  <worldbody>" not in text:
        raise ValueError(f"{BASE}: no worldbody tag")
    return text.replace("  <worldbody>", block + "  <worldbody>", 1)


def _validate_and_write(path: Path, text: str) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    try:
        import mujoco

        mujoco.MjSpec.from_file(str(path))
    except Exception as exc:  # surface the offending file, not just the path
        raise RuntimeError(f"scene variant {path} does not parse: {exc}") from exc


class SceneRand:
    """Generate deterministic scene variants from ``(seed, cycle)``."""

    def __init__(self, seed: int, textured: bool = False):
        self.seed = int(seed)
        self.textured = bool(textured)
        if self.seed < 0:
            raise ValueError(f"scene seed must be >= 0, got {seed}")

    def variant(self, cycle: int = 0) -> dict:
        """Write the variant XML and return ``{path, desc}`` for ``(seed, cycle)``."""
        cycle = int(cycle)
        if cycle < 0:
            raise ValueError(f"scene cycle must be >= 0, got {cycle}")
        rng = np.random.default_rng([self.seed, cycle])

        sky_name, (sky1, sky2) = _pick(rng, SKYBOX)
        court_name, court = _pick(rng, COURT)
        ground_name, ground = _pick(rng, GROUND)
        wall_palette = WALL_FULL if self.textured else WALL

        # Far backdrop behind the opposite baseline: split low/high, each half
        # its own colour so the horizon has an edge the skybox cannot fake.
        walls_on = rng.random() >= 0.2   # keep clean-like scenes in the family
        far_h = float(rng.uniform(3.0, 9.0)) if walls_on else 0.0
        far_x = float(rng.uniform(13.5, 15.0))
        low_name, low = _pick(rng, wall_palette)
        high_name, high = _pick(rng, wall_palette)

        side = []
        for tag, y in (("py", SIDE_Y), ("ny", -SIDE_Y)):
            h = float(rng.uniform(2.0, 6.0))
            name, rgb = _pick(rng, wall_palette)
            side.append((tag, y, h, name, _jitter(rng, rgb)))

        n_clutter = int(rng.integers(0, 4))
        clutter = []
        for i in range(n_clutter):
            hx = float(rng.uniform(0.15, 0.6))
            hy = float(rng.uniform(0.15, 0.6))
            hz = float(rng.uniform(0.15, 0.9))
            x = float(rng.uniform(2.5, 11.5))
            y = float(rng.uniform(-7.0, 7.0))
            name, rgb = _pick(rng, wall_palette)
            clutter.append((i, x, y, hx, hy, hz, _jitter(rng, rgb)))

        text = BASE.read_text()
        text = _patch_skybox(text, _jitter(rng, sky1), _jitter(rng, sky2))
        text = text.replace('meshdir="../../"', f'meshdir="{REPO}"', 1)

        asset_tags = []
        if self.textured:
            builtins = ("checker", "flat", "gradient")
            marks = ("random", "cross", "edge")
            for slot, c1 in (
                ("court", _jitter(rng, court)),
                ("ground", _jitter(rng, ground)),
                ("far_low", _jitter(rng, low)),
                ("far_high", _jitter(rng, high)),
                ("side", side[0][4]),
                ("clutter", _jitter(rng, _pick(rng, wall_palette)[1])),
            ):
                b = builtins[int(rng.integers(len(builtins)))]
                mk = marks[int(rng.integers(len(marks)))]
                _, c2_raw = _pick(rng, wall_palette)
                c2 = _jitter(rng, c2_raw)
                _, mk_raw = _pick(rng, wall_palette)
                mk_rgb = _jitter(rng, mk_raw)
                rep_x = float(rng.uniform(2.0, 12.0))
                rep_y = float(rng.uniform(2.0, 12.0))
                asset_tags.append(
                    f'<texture name="tex_{slot}" type="2d" builtin="{b}" '
                    f'rgb1="{_rgb(c1)}" rgb2="{_rgb(c2)}" '
                    f'mark="{mk}" markrgb="{_rgb(mk_rgb)}" '
                    f'random="0.08" width="128" height="128"/>'
                )
                asset_tags.append(
                    f'<material name="mat_{slot}" texture="tex_{slot}" '
                    f'texrepeat="{rep_x:.2f} {rep_y:.2f}" rgba="1 1 1 1"/>'
                )
            text = _inject_assets(text, asset_tags)
            text = _patch_geom_material(text, "court", "mat_court")
            text = _patch_geom_material(text, "ground", "mat_ground")
        else:
            text = _patch_geom_rgba(text, "court", _rgba(_jitter(rng, court)))
            text = _patch_geom_rgba(text, "ground", _rgba(_jitter(rng, ground)))

        backdrop = []
        if walls_on:
            if self.textured:
                backdrop = [
                    '    <geom name="far_wall_low" type="box" '
                    f'size="0.10 {SIDE_Y} {far_h / 4.0:.3f}" pos="{far_x:.3f} 0 {far_h / 4.0:.3f}" '
                    'material="mat_far_low" contype="0" conaffinity="0"/>',
                    '    <geom name="far_wall_high" type="box" '
                    f'size="0.10 {SIDE_Y} {far_h / 4.0:.3f}" pos="{far_x:.3f} 0 {3.0 * far_h / 4.0:.3f}" '
                    'material="mat_far_high" contype="0" conaffinity="0"/>',
                ]
                for tag, y, h, _name, _rgb_val in side:
                    backdrop.append(
                        f'    <geom name="side_wall_{tag}" type="box" '
                        f'size="{WALL_HALF} 0.10 {h / 2.0:.3f}" pos="0 {y} {h / 2.0:.3f}" '
                        'material="mat_side" contype="0" conaffinity="0"/>')
            else:
                backdrop = [
                    '    <geom name="far_wall_low" type="box" '
                    f'size="0.10 {SIDE_Y} {far_h / 4.0:.3f}" pos="{far_x:.3f} 0 {far_h / 4.0:.3f}" '
                    f'rgba="{_rgba(_jitter(rng, low))}" contype="0" conaffinity="0"/>',
                    '    <geom name="far_wall_high" type="box" '
                    f'size="0.10 {SIDE_Y} {far_h / 4.0:.3f}" pos="{far_x:.3f} 0 {3.0 * far_h / 4.0:.3f}" '
                    f'rgba="{_rgba(_jitter(rng, high))}" contype="0" conaffinity="0"/>',
                ]
                for tag, y, h, _name, rgb in side:
                    backdrop.append(
                        f'    <geom name="side_wall_{tag}" type="box" '
                        f'size="{WALL_HALF} 0.10 {h / 2.0:.3f}" pos="0 {y} {h / 2.0:.3f}" '
                        f'rgba="{_rgba(rgb)}" contype="0" conaffinity="0"/>')
        for i, x, y, hx, hy, hz, rgb in clutter:
            if self.textured:
                backdrop.append(
                    f'    <geom name="clutter_{i}" type="box" '
                    f'size="{hx:.3f} {hy:.3f} {hz:.3f}" pos="{x:.3f} {y:.3f} {hz:.3f}" '
                    'material="mat_clutter" contype="0" conaffinity="0"/>')
            else:
                backdrop.append(
                    f'    <geom name="clutter_{i}" type="box" '
                    f'size="{hx:.3f} {hy:.3f} {hz:.3f}" pos="{x:.3f} {y:.3f} {hz:.3f}" '
                    f'rgba="{_rgba(rgb)}" contype="0" conaffinity="0"/>')

        if "  </worldbody>" not in text:
            raise ValueError(f"{BASE}: no closing worldbody to insert backdrop into")
        text = text.replace("  </worldbody>",
                            "\n".join(backdrop) + "\n  </worldbody>", 1)

        prefix = "scene_tex" if self.textured else "scene"
        path = OUT_DIR / f"{prefix}_{self.seed}_{cycle}.xml"
        _validate_and_write(path, text)

        tex_tag = " [textured]" if self.textured else ""
        if walls_on:
            desc = (f"scene {self.seed}/{cycle}{tex_tag}: sky {sky_name}, court {court_name}, "
                    f"ground {ground_name}, far wall {far_h:.1f} m at x {far_x:.1f} "
                    f"({low_name}/{high_name}), side walls "
                    f"{side[0][2]:.1f}/{side[1][2]:.1f} m ({side[0][3]}/{side[1][3]}), "
                    f"{n_clutter} clutter")
        else:
            desc = (f"scene {self.seed}/{cycle}{tex_tag}: sky {sky_name}, court {court_name}, "
                    f"ground {ground_name}, no walls, {n_clutter} clutter")
        return {"path": path, "desc": desc}


def ood_variant(kind: str) -> dict:
    """Deterministic hard held-out OOD scene presets for generalization eval."""
    text = BASE.read_text()
    text = text.replace('meshdir="../../"', f'meshdir="{REPO}"', 1)

    if kind == "warm_wall":
        text = _patch_skybox(text, (0.85, 0.72, 0.55), (0.98, 0.92, 0.80))
        text = _patch_geom_rgba(text, "court", "0.52 0.28 0.16 1")
        text = _patch_geom_rgba(text, "ground", "0.35 0.28 0.22 1")
        backdrop = [
            '    <geom name="far_wall_ood" type="box" size="0.10 10.0 5.0" pos="14.0 0 5.0" rgba="0.85 0.65 0.25 1" contype="0" conaffinity="0"/>',
            '    <geom name="side_wall_ood1" type="box" size="15.0 0.10 4.0" pos="0 8.6 4.0" rgba="0.75 0.35 0.20 1" contype="0" conaffinity="0"/>',
            '    <geom name="side_wall_ood2" type="box" size="15.0 0.10 4.0" pos="0 -8.6 4.0" rgba="0.20 0.15 0.10 1" contype="0" conaffinity="0"/>',
        ]
        desc = "ood warm_wall: warm sky, ochre far wall, terracotta/dark side walls"
    elif kind == "checker_wall":
        text = _patch_skybox(text, (0.25, 0.28, 0.32), (0.92, 0.92, 0.90))
        assets = [
            '<texture name="tex_chk_wall" type="2d" builtin="checker" rgb1="0.12 0.12 0.14" rgb2="0.90 0.86 0.65" width="128" height="128"/>',
            '<material name="mat_chk_wall" texture="tex_chk_wall" texrepeat="12 6" rgba="1 1 1 1"/>',
            '<texture name="tex_chk_court" type="2d" builtin="flat" rgb1="0.22 0.36 0.28" mark="random" markrgb="0.32 0.48 0.36" random="0.12" width="128" height="128"/>',
            '<material name="mat_chk_court" texture="tex_chk_court" texrepeat="8 8" rgba="1 1 1 1"/>',
            '<texture name="tex_chk_side" type="2d" builtin="checker" rgb1="0.75 0.32 0.24" rgb2="0.92 0.90 0.86" width="128" height="128"/>',
            '<material name="mat_chk_side" texture="tex_chk_side" texrepeat="14 4" rgba="1 1 1 1"/>',
        ]
        text = _inject_assets(text, assets)
        text = _patch_geom_material(text, "court", "mat_chk_court")
        text = _patch_geom_rgba(text, "ground", "0.24 0.25 0.27 1")
        backdrop = [
            '    <geom name="far_wall_chk" type="box" size="0.10 9.0 4.5" pos="14.2 0 4.5" material="mat_chk_wall" contype="0" conaffinity="0"/>',
            '    <geom name="side_wall_chk1" type="box" size="15.0 0.10 3.0" pos="0 8.6 3.0" material="mat_chk_side" contype="0" conaffinity="0"/>',
            '    <geom name="side_wall_chk2" type="box" size="15.0 0.10 3.0" pos="0 -8.6 3.0" material="mat_chk_side" contype="0" conaffinity="0"/>',
            '    <geom name="clutter_0" type="box" size="0.45 0.45 0.70" pos="5.0 3.2 0.70" material="mat_chk_wall" contype="0" conaffinity="0"/>',
            '    <geom name="clutter_1" type="box" size="0.35 0.50 0.55" pos="8.5 -3.8 0.55" material="mat_chk_side" contype="0" conaffinity="0"/>',
            '    <geom name="clutter_2" type="box" size="0.50 0.35 0.80" pos="11.0 4.8 0.80" rgba="0.88 0.78 0.42 1" contype="0" conaffinity="0"/>',
            '    <geom name="clutter_3" type="box" size="0.40 0.40 0.60" pos="6.5 -5.8 0.60" rgba="0.25 0.25 0.28 1" contype="0" conaffinity="0"/>',
        ]
        desc = "ood checker_wall: high-contrast black/yellow-cream checker far wall, striped sides, noisy court, 4 clutter"
    elif kind == "stripe_bright":
        text = _patch_skybox(text, (0.88, 0.92, 0.96), (0.98, 0.99, 1.00))
        assets = [
            '<texture name="tex_str_wall" type="2d" builtin="gradient" rgb1="0.96 0.96 0.98" rgb2="0.28 0.74 0.86" mark="edge" markrgb="0.15 0.22 0.30" width="128" height="128"/>',
            '<material name="mat_str_wall" texture="tex_str_wall" texrepeat="10 8" rgba="1 1 1 1"/>',
        ]
        text = _inject_assets(text, assets)
        text = _patch_geom_rgba(text, "court", "0.72 0.74 0.76 1")
        text = _patch_geom_rgba(text, "ground", "0.84 0.85 0.87 1")
        backdrop = [
            '    <geom name="far_wall_str" type="box" size="0.10 9.0 4.5" pos="13.8 0 4.5" material="mat_str_wall" contype="0" conaffinity="0"/>',
            '    <geom name="side_wall_str1" type="box" size="15.0 0.10 3.5" pos="0 8.6 3.5" material="mat_str_wall" contype="0" conaffinity="0"/>',
            '    <geom name="side_wall_str2" type="box" size="15.0 0.10 3.5" pos="0 -8.6 3.5" material="mat_str_wall" contype="0" conaffinity="0"/>',
            '    <geom name="clutter_0" type="box" size="0.40 0.40 0.65" pos="4.0 -4.2 0.65" rgba="0.94 0.94 0.96 1" contype="0" conaffinity="0"/>',
            '    <geom name="clutter_1" type="box" size="0.45 0.35 0.50" pos="9.5 3.6 0.50" rgba="0.30 0.72 0.82 1" contype="0" conaffinity="0"/>',
            '    <geom name="clutter_2" type="box" size="0.35 0.45 0.75" pos="11.5 -2.8 0.75" rgba="0.90 0.88 0.75 1" contype="0" conaffinity="0"/>',
            '    <geom name="clutter_3" type="box" size="0.50 0.40 0.45" pos="7.0 5.5 0.45" material="mat_str_wall" contype="0" conaffinity="0"/>',
        ]
        desc = "ood stripe_bright: bright white/cyan striped walls, pale grey court/ground, 4 clutter"
    else:
        raise ValueError(f"unknown OOD scene kind {kind!r}")

    text = text.replace("  </worldbody>", "\n".join(backdrop) + "\n  </worldbody>", 1)
    path = OUT_DIR / f"scene_ood_{kind}.xml"
    _validate_and_write(path, text)
    return {"path": path, "desc": desc}

