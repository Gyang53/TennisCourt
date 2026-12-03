"""Reader for VA demonstration datasets written by ``va_sim/collect.py``.

A dataset is ``data/<name>/index.json`` plus ``ep_XXXX.npz`` and
``img/ep_XXXX_YYYY.(jpg|png)``.  Episode arrays are ``state (T,12) float32``,
``action (T,3) float32`` (raw ``env.step`` units) and ``done (T,) bool``.

    from va_sim.dataset import load_index, load_episode, stack_frames
    idx = load_index("train")
    ep = load_episode("train", 0)                 # state/action/done/caught/serve
    frames = stack_frames("train", 0, t=20, T=4)  # (4, 3, H, W) float32 in [0,1]
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

DATA_ROOT = Path(__file__).resolve().parent / "data"

try:  # JPEG/PNG via PIL when available (same choice collect.py makes)
    from PIL import Image as _PILImage
except ImportError:  # pragma: no cover - exercised only without Pillow
    _PILImage = None

try:
    import imageio.v3 as _iio
except ImportError:  # pragma: no cover
    _iio = None


def dataset_dir(name: str | Path, root: str | Path | None = None) -> Path:
    """Resolve ``name`` to a dataset directory (a bare name lives under DATA_ROOT)."""
    path = Path(name)
    if root is not None:
        return Path(root) / path
    if path.is_absolute() or len(path.parts) > 1:
        return path
    return DATA_ROOT / path


def load_index(name: str | Path, root: str | Path | None = None) -> dict:
    """Load and return ``index.json``."""
    path = dataset_dir(name, root) / "index.json"
    if not path.exists():
        raise FileNotFoundError(f"no dataset index at {path}")
    return json.loads(path.read_text())


def episode_entry(index: dict, i: int) -> dict:
    """Return the per-episode metadata dict for episode ``i``."""
    for entry in index["episodes"]:
        if entry["index"] == i:
            return entry
    raise KeyError(f"episode {i} not in {index.get('name', '?')} "
                   f"(have {len(index['episodes'])} episodes)")


def load_episode(name: str | Path, i: int, root: str | Path | None = None) -> dict:
    """Load episode ``i``.

    Returns a dict with ``index``, ``state (T,12)``, ``action (T,3)``,
    ``done (T,)``, ``caught``, ``serve`` (pool entry/spawn/velocity), ``batch``,
    ``row`` and the index ``entry`` (steps, frame count helpers).
    """
    base = dataset_dir(name, root)
    index = load_index(name, root)
    entry = episode_entry(index, i)
    with np.load(base / entry["file"]) as data:
        return {
            "index": int(i),
            "state": data["state"].astype(np.float32),
            "action": data["action"].astype(np.float32),
            "done": data["done"].astype(bool),
            "caught": bool(data["caught"]),
            "serve": {
                "entry": int(data["serve_entry"]),
                "spawn": data["serve_spawn"].astype(np.float32),
                "vel": data["serve_vel"].astype(np.float32),
            },
            "batch": int(data["batch"]),
            "row": int(data["row"]),
            "entry": entry,
        }


def frame_path(name: str | Path, i: int, k: int,
               root: str | Path | None = None) -> Path:
    """Path of frame ``k`` of episode ``i``."""
    base = dataset_dir(name, root)
    fmt = load_index(name, root)["frame_format"]
    return base / "img" / f"ep_{int(i):04d}_{int(k):04d}.{fmt}"


def _read_rgb(path: Path) -> np.ndarray:
    if _PILImage is not None:
        with _PILImage.open(path) as image:
            rgb = np.asarray(image.convert("RGB"))
    elif _iio is not None:
        rgb = np.asarray(_iio.imread(path))
    else:  # pragma: no cover
        raise ImportError("need Pillow or imageio to read dataset frames")
    if rgb.ndim != 3 or rgb.shape[-1] != 3:
        raise ValueError(f"{path}: expected HxWx3 RGB, got {rgb.shape}")
    return rgb.astype(np.float32) / 255.0


def stack_frames(name: str | Path, i: int, t: int, T: int,
                 root: str | Path | None = None) -> np.ndarray:
    """Stack ``T`` frames ending at step ``t`` as ``(T, 3, H, W)`` in [0, 1].

    Steps before 0 repeat the first frame, so the returned history is always
    exactly ``T`` frames long.
    """
    if T < 1:
        raise ValueError(f"T must be >= 1, got {T}")
    base = dataset_dir(name, root)
    index = load_index(name, root)
    entry = episode_entry(index, i)
    steps = int(entry["steps"])
    t = int(t)
    if not 0 <= t < steps:
        raise IndexError(f"t={t} outside episode {i} with {steps} steps")
    fmt = index["frame_format"]
    paths = [base / "img" / f"ep_{int(i):04d}_{max(0, t - T + 1 + j):04d}.{fmt}"
             for j in range(T)]
    frames = np.stack([_read_rgb(path) for path in paths]).astype(np.float32)
    return np.transpose(frames, (0, 3, 1, 2))
