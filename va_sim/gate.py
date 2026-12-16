"""Acceptance gate: one model, the held-out scene suite, one number per scene.

Every pass/fail in this repo's VA work uses the same rule: a policy is only
"scene-general" if it clears the scene suite **without seeing those scenes in
training**.  This wraps ``eval_va.py`` over the fixed suite (clean original +
held-out variant seeds) and prints a table with a PASS/FAIL per scene.

    PYTHONNOUSERSITE=1 /home/yangg/data/miniforge3/envs/ms/bin/python \
      va_sim/gate.py --vrl va_sim/runs/vrl_scene/ppo.pt
    # detector route (same gate, blob swapped):
    ... va_sim/gate.py --detector va_sim/runs/detv2_variant5/detector.pt --scenes 5 9

Thresholds are per scene (fraction of scored episodes caught); the default
suite is scenes ``7`` and ``13`` (walled variants used for milestone Q) plus
``0`` (no-wall variant) and ``clean`` (the committed scene), gate 0.70.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PY = sys.executable
EVAL = REPO / "va_sim" / "eval_va.py"
RUNS = REPO / "va_sim" / "runs"


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--vrl", type=Path, default=None, help="VRL checkpoint")
    ap.add_argument("--detector", type=Path, default=None, help="detector checkpoint")
    ap.add_argument("--scenes", type=int, nargs="*", default=[7, 13, 0],
                    help="held-out variant seeds (default 7 13 0); 'clean' always ran")
    ap.add_argument("--batches", type=int, default=8)
    ap.add_argument("--threshold", type=float, default=0.70)
    ap.add_argument("--label", default="gate")
    ap.add_argument("--radius", type=float, default=0.5)
    ap.add_argument("--serve-speed", type=float, nargs=2, default=[12.0, 16.0])
    ap.add_argument("--textured", action="store_true", help="use textured SceneRand variants")
    ap.add_argument("--ood", action="store_true", help="also evaluate held-out OOD presets")
    return ap.parse_args()


def run_eval(extra: list[str], label: str, read_label: str) -> dict:
    cmd = [PY, str(EVAL), "--radius", str(args.radius_rad), "--serve-speed",
           *[str(v) for v in args.speed], "--label", label, *extra]
    subprocess.run(cmd, check=True, cwd=REPO)
    for name in (read_label, label):   # some eval branches append _scene<seed>
        path = RUNS / f"eval_{name}.json"
        if path.exists():
            return json.loads(path.read_text())
    sys.exit(f"eval wrote no result json for label {label!r}")


def main() -> None:
    global args
    args = parse_args()
    if args.vrl is None and args.detector is None:
        sys.exit("pass --vrl or --detector")
    base = ["--batches", str(args.batches)]
    if args.vrl is not None:
        base += ["--vrl", str(args.vrl)]
    if args.detector is not None:
        base += ["--stereo", "--detector", str(args.detector)]
    args.radius_rad = args.radius
    args.speed = args.serve_speed
    model = args.vrl or args.detector

    rows = []
    tex_flag = ["--scene-textured"] if args.textured else []
    jobs = [("clean", [], "")] + [
        (f"s{s}", ["--scene-eval", str(s), *tex_flag],
         f"_scene{s}" + ("_tex" if args.textured else ""))
        for s in args.scenes
    ]
    if args.ood:
        for k in ("warm_wall", "checker_wall", "stripe_bright"):
            jobs.append((f"ood_{k}", ["--scene-ood", k], f"_ood_{k}"))
    for name, extra, suffix in jobs:
        label = f"{args.label}_{name}"
        payload = run_eval(base + extra, label, label + suffix)
        rows.append((name, payload["caught"], payload["decided"],
                     payload["catch_rate"], payload.get("scene"), label))

    print("\n" + "=" * 60)
    print(f"GATE {model.name}  batches={args.batches}  threshold={args.threshold:.0%}")
    ok = True
    for name, caught, decided, rate, scene, _label in rows:
        passed = rate >= args.threshold
        ok = ok and passed
        desc = "" if scene is None else f"  [{scene.get('desc', '')}]"
        print(f"  {name:<7} {caught:>3}/{decided:<3} = {rate*100:5.1f}%  "
              f"{'PASS' if passed else 'FAIL'}{desc}")
    print(f"RESULT: {'PASS' if ok else 'FAIL'}")
    print("=" * 60)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    sys.exit(main())
