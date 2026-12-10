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


class SceneRand:
    """Generate deterministic scene variants from ``(seed, cycle)``."""

    def __init__(self, seed: int):
        self.seed = int(seed)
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

        # Far backdrop behind the opposite baseline: split low/high, each half
        # its own colour so the horizon has an edge the skybox cannot fake.
        walls_on = rng.random() >= 0.2   # keep clean-like scenes in the family
        far_h = float(rng.uniform(3.0, 9.0)) if walls_on else 0.0
        far_x = float(rng.uniform(13.5, 15.0))
        low_name, low = _pick(rng, WALL)
        high_name, high = _pick(rng, WALL)

        side = []
        for tag, y in (("py", SIDE_Y), ("ny", -SIDE_Y)):
            h = float(rng.uniform(2.0, 6.0))
            name, rgb = _pick(rng, WALL)
            side.append((tag, y, h, name, _jitter(rng, rgb)))

        n_clutter = int(rng.integers(0, 4))
        clutter = []
        for i in range(n_clutter):
            hx = float(rng.uniform(0.15, 0.6))
            hy = float(rng.uniform(0.15, 0.6))
            hz = float(rng.uniform(0.15, 0.9))
            x = float(rng.uniform(2.5, 11.5))
            y = float(rng.uniform(-7.0, 7.0))
            name, rgb = _pick(rng, WALL)
            clutter.append((i, x, y, hx, hy, hz, _jitter(rng, rgb)))

        backdrop = []
        if walls_on:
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
            backdrop.append(
                f'    <geom name="clutter_{i}" type="box" '
                f'size="{hx:.3f} {hy:.3f} {hz:.3f}" pos="{x:.3f} {y:.3f} {hz:.3f}" '
                f'rgba="{_rgba(rgb)}" contype="0" conaffinity="0"/>')

        text = BASE.read_text()
        text = _patch_skybox(text, _jitter(rng, sky1), _jitter(rng, sky2))
        text = _patch_geom_rgba(text, "court", _rgba(_jitter(rng, court)))
        text = _patch_geom_rgba(text, "ground", _rgba(_jitter(rng, ground)))
        text = text.replace('meshdir="../../"', f'meshdir="{REPO}"', 1)
        if "  </worldbody>" not in text:
            raise ValueError(f"{BASE}: no closing worldbody to insert backdrop into")
        text = text.replace("  </worldbody>",
                            "\n".join(backdrop) + "\n  </worldbody>", 1)

        OUT_DIR.mkdir(parents=True, exist_ok=True)
        path = OUT_DIR / f"scene_{self.seed}_{cycle}.xml"
        path.write_text(text)
        try:
            import mujoco

            mujoco.MjSpec.from_file(str(path))
        except Exception as exc:  # surface the offending file, not just the path
            raise RuntimeError(f"scene variant {path} does not parse: {exc}") from exc

        if walls_on:
            desc = (f"scene {self.seed}/{cycle}: sky {sky_name}, court {court_name}, "
                    f"ground {ground_name}, far wall {far_h:.1f} m at x {far_x:.1f} "
                    f"({low_name}/{high_name}), side walls "
                    f"{side[0][2]:.1f}/{side[1][2]:.1f} m ({side[0][3]}/{side[1][3]}), "
                    f"{n_clutter} clutter")
        else:
            desc = (f"scene {self.seed}/{cycle}: sky {sky_name}, court {court_name}, "
                    f"ground {ground_name}, no walls, {n_clutter} clutter")
        return {"path": path, "desc": desc}
