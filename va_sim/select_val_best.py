"""Validation-based checkpoint selector for VRL training runs.

Runs the deterministic cold-start eval (``va_sim/eval_va.py``) on each
``ppo_iter*.pt`` checkpoint across a set of wall scenes and picks the
checkpoint with the highest mean catch rate.  The winning checkpoint is
copied to ``<run_dir>/val_best.pt``; ``ppo_best.pt`` is never touched.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DEFAULT_RUN_DIR = REPO / "va_sim/runs/vrl_v2_thor_hl8046_resid"
EVAL_DIR = REPO / "va_sim/runs"
EVAL_SCRIPT = REPO / "va_sim/eval_va.py"
DEFAULT_PYTHON = "/home/yangg/data/miniforge3/envs/ms/bin/python"
DEFAULT_SCENES = [
    "/tmp/va_wall_variants/scene_wall_green.xml",
    "/tmp/va_wall_variants/scene_wall_darkgreen.xml",
    "/tmp/va_wall_variants/scene_wall_offwhite.xml",
]
DEFAULT_SPEED = [12.0, 16.0]
DEFAULT_RADIUS = 0.5


def scene_name(path: Path) -> str:
    """Short scene name used in labels and tables."""
    stem = path.stem
    return stem[len("scene_wall_"):] if stem.startswith("scene_wall_") else stem


def checkpoint_sort_key(path: Path):
    """Natural order: ppo_iter<NNNN> numeric, then ppo / ppo_best."""
    m = re.fullmatch(r"ppo_iter(\d+)", path.stem)
    if m:
        return (0, int(m.group(1)), path.stem)
    if path.stem == "ppo":
        return (1, 0, path.stem)
    if path.stem == "ppo_best":
        return (1, 1, path.stem)
    return (2, 0, path.stem)


def find_checkpoints(run_dir: Path, include_final: bool) -> list[Path]:
    found = list(run_dir.glob("ppo_iter*.pt"))
    if include_final:
        for name in ("ppo.pt", "ppo_best.pt"):
            p = run_dir / name
            if not p.exists():
                print(f"warning: missing checkpoint {p} (skipped)", flush=True)
            else:
                found.append(p)
    return sorted(found, key=checkpoint_sort_key)


def eval_label(prefix: str, ckpt: Path, scene: Path) -> str:
    return f"{prefix}_{ckpt.stem}_{scene_name(scene)}"


def build_eval_cmd(python: str, ckpt: Path, scene: Path, label: str,
                   args: argparse.Namespace) -> list[str]:
    return [
        python, str(EVAL_SCRIPT),
        "--vrl", str(ckpt),
        "--scene-file", str(scene),
        "--radius", f"{DEFAULT_RADIUS:g}",
        "--serve-speed", f"{args.speed[0]:g}", f"{args.speed[1]:g}",
        "--backend", args.backend,
        "--envs", str(args.envs),
        "--batches", str(args.batches),
        "--label", label,
    ]


def load_eval_result(json_path: Path) -> dict | None:
    """Parse caught/decided/catch_rate from an eval JSON; None on bad file."""
    if not json_path.exists():
        return None
    try:
        data = json.loads(json_path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        print(f"warning: unreadable eval json {json_path}: {exc}", flush=True)
        return None
    caught = data.get("caught")
    decided = data.get("decided")
    rate = data.get("catch_rate")
    if caught is None or decided is None or rate is None:
        print(f"warning: eval json {json_path} lacks caught/decided/catch_rate",
              flush=True)
        return None
    return {
        "status": "ok",
        "caught": int(caught),
        "decided": int(decided),
        "catch_rate": float(rate),
    }


def run_eval(cmd: list[str]) -> tuple[bool, str]:
    """Run one eval subprocess; return (ok, error_message)."""
    proc = subprocess.run(cmd, cwd=str(REPO), capture_output=True, text=True)
    if proc.returncode == 0:
        return True, ""
    tail = (proc.stderr or proc.stdout or "").strip().splitlines()[-5:]
    return False, f"exit {proc.returncode}: " + " | ".join(tail)


def evaluate_scene(ckpt: Path, scene: Path, label: str,
                   args: argparse.Namespace) -> dict:
    json_path = EVAL_DIR / f"eval_{label}.json"
    if args.skip_existing and json_path.exists():
        loaded = load_eval_result(json_path)
        if loaded is not None:
            loaded["reused"] = True
            return loaded
    if not scene.exists():
        print(f"warning: scene XML missing: {scene} (skipped "
              f"{ckpt.stem}/{scene_name(scene)})", flush=True)
        return {"status": "missing", "catch_rate": None}
    cmd = build_eval_cmd(args.python, ckpt, scene, label, args)
    if args.dry_run:
        print("  DRY-RUN: " + " ".join(cmd), flush=True)
        return {"status": "dry-run", "catch_rate": None}
    print(f"  eval {ckpt.stem} on {scene_name(scene)} ...", flush=True)
    ok, err = run_eval(cmd)
    if not ok:
        print(f"  FAILED {ckpt.stem}/{scene_name(scene)}: {err}", flush=True)
        return {"status": "failed", "catch_rate": None, "error": err}
    loaded = load_eval_result(json_path)
    if loaded is None:
        print(f"  FAILED {ckpt.stem}/{scene_name(scene)}: "
              f"missing/unreadable {json_path}", flush=True)
        return {"status": "failed", "catch_rate": None,
                "error": f"missing/unreadable {json_path}"}
    loaded["reused"] = False
    return loaded


def summarize(scene_results: dict[str, dict], scenes: list[str]) -> dict:
    rates = {}
    for sc in scenes:
        res = scene_results.get(sc)
        if res is not None and res.get("status") == "ok":
            rates[sc] = res["catch_rate"]
    if rates:
        mean = sum(rates.values()) / len(rates)
        worst_scene = min(rates, key=lambda sc: rates[sc])
        worst_rate = rates[worst_scene]
    else:
        mean = None
        worst_scene = None
        worst_rate = None
    return {"rates": rates, "mean": mean,
            "worst_scene": worst_scene, "worst_rate": worst_rate}


def _fmt_rate(rate: float | None) -> str:
    return "-" if rate is None else f"{100.0 * rate:5.1f}%"


def print_ranking(scenes: list[str], summaries: dict[str, dict]) -> list[str]:
    """Print the ranking table; return checkpoint names in rank order."""
    def sort_key(name: str):
        s = summaries[name]
        mean = s["mean"]
        if mean is None:
            return (1, 0.0, 0.0, name)
        return (0, -round(mean, 9), -round(s["worst_rate"] or 0.0, 9), name)

    ranked = sorted(summaries, key=sort_key)
    names = [scene_name(Path(sc)) for sc in scenes]
    headers = ["checkpoint"] + names + ["mean", "worst"]
    rows = []
    for name in ranked:
        s = summaries[name]
        worst = (f"{_fmt_rate(s['worst_rate']).strip()}"
                 f" ({s['worst_scene']})"
                 if s["worst_scene"] is not None else "-")
        cells = [name]
        for sc in names:
            res = s.get("details", {}).get(sc, {})
            if res.get("status") in ("failed", "missing"):
                cells.append(res["status"])
            else:
                cells.append(_fmt_rate(s["rates"].get(sc)))
        cells += [_fmt_rate(s["mean"]), worst]
        rows.append(cells)
    widths = [max(len(headers[i]), *(len(r[i]) for r in rows))
              for i in range(len(headers))] if rows else [len(h) for h in headers]
    line = "  ".join(h.ljust(widths[i]) for i, h in enumerate(headers))
    print(line, flush=True)
    print("  ".join("-" * w for w in widths), flush=True)
    for r in rows:
        print("  ".join(c.ljust(widths[i]) for i, c in enumerate(r)), flush=True)
    return ranked


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR,
                    help="run directory with ppo_iter*.pt checkpoints "
                         f"(default: {DEFAULT_RUN_DIR})")
    ap.add_argument("--scenes", nargs="+", default=DEFAULT_SCENES,
                    help="scene XML paths to evaluate")
    ap.add_argument("--envs", type=int, default=8,
                    help="rows per batch passed to eval_va (default: 8)")
    ap.add_argument("--batches", type=int, default=8,
                    help="cold batches passed to eval_va (default: 8)")
    ap.add_argument("--speed", type=float, nargs=2, default=DEFAULT_SPEED,
                    metavar=("LO", "HI"),
                    help="serve speed band (default: 12 16)")
    ap.add_argument("--backend", default="mujoco",
                    help="physics backend passed to eval_va (default: mujoco)")
    ap.add_argument("--label-prefix", default="val",
                    help="eval JSON label prefix (default: val)")
    ap.add_argument("--include-final", action="store_true",
                    help="also evaluate ppo.pt and ppo_best.pt")
    ap.add_argument("--dry-run", action="store_true",
                    help="print planned commands and copy, run nothing")
    ap.add_argument("--python", default=DEFAULT_PYTHON,
                    help=f"python interpreter for eval_va (default: {DEFAULT_PYTHON})")
    ap.add_argument("--skip-existing", action="store_true",
                    help="reuse existing eval_<label>.json files")
    args = ap.parse_args()

    run_dir = args.run_dir if args.run_dir.is_absolute() else REPO / args.run_dir
    if not run_dir.is_dir():
        sys.exit(f"run directory not found: {run_dir}")
    scenes = [Path(s) for s in args.scenes]
    if not scenes:
        sys.exit("no scenes given")
    for scene in scenes:
        if not scene.exists():
            print(f"warning: scene XML missing: {scene}", flush=True)

    checkpoints = find_checkpoints(run_dir, args.include_final)
    if not checkpoints:
        sys.exit(f"no checkpoints found in {run_dir}")

    print(f"selecting val_best from {run_dir}", flush=True)
    print(f"checkpoints: {[p.stem for p in checkpoints]}", flush=True)
    print(f"scenes: {[scene_name(sc) for sc in scenes]}", flush=True)

    summaries: dict[str, dict] = {}
    for ckpt in checkpoints:
        print(f"\n== {ckpt.name} ==", flush=True)
        details: dict[str, dict] = {}
        for scene in scenes:
            label = eval_label(args.label_prefix, ckpt, scene)
            res = evaluate_scene(ckpt, scene, label, args)
            details[scene_name(scene)] = res
        s = summarize(details, [scene_name(sc) for sc in scenes])
        s["details"] = details
        summaries[ckpt.stem] = s

    scene_names = [scene_name(sc) for sc in scenes]
    print("\nRanking (mean catch rate across evaluated scenes):", flush=True)
    ranked = print_ranking(scenes, summaries)

    if args.dry_run:
        eligible = [n for n in ranked if summaries[n]["mean"] is not None]
        if not eligible:
            print("DRY-RUN: no evaluable checkpoints; no copy planned", flush=True)
        else:
            src = next(p for p in checkpoints if p.stem == eligible[0])
            dst = run_dir / "val_best.pt"
            print(f"DRY-RUN: would copy {src} -> {dst}", flush=True)
        return

    eligible = [n for n in ranked if summaries[n]["mean"] is not None]
    if not eligible:
        print("no checkpoint produced a valid eval; val_best.pt not written",
              flush=True)
        sys.exit(1)
    winner = eligible[0]
    src = next(p for p in checkpoints if p.stem == winner)
    dst = run_dir / "val_best.pt"
    shutil.copy2(src, dst)
    print(f"\nwinner: {winner}  mean={_fmt_rate(summaries[winner]['mean'])}",
          flush=True)
    print(f"copied {src} -> {dst}", flush=True)


if __name__ == "__main__":
    main()
