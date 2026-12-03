# Repository Guidelines

Mecanum-wheel tennis ball-collector: a simulated 41-link robot on a standard court catches served balls into a front cage. Two toolchains share one physics vocabulary — a CPU **MotrixSim** stack (hand-rolled env/PPO/BC, numpy) and a GPU **UniLab/mjwarp** stack (Hydra configs + vendored manager terms, torch). Almost all work here is physics- or policy-shaped; read measured numbers in `README.md`/`docs/` before changing rewards, gains, or the ball model.

## Project Overview

- Goal: intercept legal serves (16–20 m/s) and funnel them into the cage; secondary task is model-based return to the baseline centre.
- Shipped artifact: `policies/catch_bc_big.pt` (61-dim obs, hidden 256) — 92/100/54 % on the three reference tiers.
- Everything is a research rig: scripts print measurements, there is no CI, no packaging, no pytest suite. Treat `README.md` numbers as experimental records, not contracts.
- Two entry points matter: `catch_env.py` (executable spec of obs/reward/frames for the CPU stack) and `unilab_conf/sac/task/tc_catch_wheel/{base,mjwarp}.yaml` (the config contract for the GPU stack).

## Architecture & Data Flow

Two disjoint stacks, one set of physical constants.

**MotrixSim / reference stack (`.venv`, numpy + motrixsim)**
```
ball_physics.py  (pure numpy: drag, bounce impulse, serve planner, analytic catch)
      |
   catch_env.py  CatchEnv — one batched SceneData(model, batch=[N]);
      |          host-side ball drag/bounce edits every 0.5 ms substep
      |          -> obs/reward/done, auto-reset inside step()
      +--> teacher_oracle.py / env.teacher_action   (scripted demos)
      +--> train/{bc_train,dagger_train,train_catch}.py
      +--> eval/{eval_catch,eval_cross_engine}.py
      +--> view/{demo_live,demo_catch,demo_frames}.py
```
The MJCF ball contact is **deliberately critically damped** (`solref="0.002 1.0"`): the engine never bounces the ball. Drag and restitution are applied as explicit velocity impulses on the host (or patched in `catch_env_gpu._patched_xml`). Any new ball env must do the same.

**UniLab / GPU stack (conda `ms`, torch + hydra + mjwarp)**
```
unilab_conf/sac/task/tc_<variant>/{base,mjwarp}.yaml
      |  dotted refs: catch_tasks.manager_terms.<term>, WheelDriveActionCfg
      v
catch_tasks/manager_terms.py   (obs / reward / terminations / events / actions)
catch_tasks/__init__.py        registry: MecanumCatchWheel, MecanumCatchReturn, ...
      v
assets/tennis_catch_wheel/scene_wheel.xml   (self-contained raised-cage scene)
```
Stateful per-env bookkeeping (ball path buffer, goal, phase, hold counter) lives in `_CatchState` inside a `weakref.WeakKeyDictionary` keyed by env — **not** on the env object. Terms read through `root_body_view(...)` and write through mask-based `write_*_to_sim(..., mask)`. YAML is the only config surface here; never add module-level tunables that a YAML param should own.

**Deployment**: `ros2_bridge.py` re-implements drag/bounce/`plan_serve` for the ROS2 twin (topics in `README.md`). `gen_mjcf.py` / `gen_net.py` produce the committed XML/meshes both stacks load.

**Checkpoint bridge**: `policies/*.pt` (ours) ⇄ SKRL/MotrixLab checkpoints via `train/export_skrl_warmstart.py`, `export_value_warmstart.py`, `import_skrl_to_policy.py`.

## Key Directories

| Path | Role |
|---|---|
| `catch_env.py`, `ball_physics.py`, `motion.py` | reference batched env, ball model, legacy single-env drive |
| `catch_env_gpu.py` | mjwarp clone; used **only** by `eval/calibrate_mjwarp.py` |
| `catch_tasks/` | UniLab manager terms, env registry, `ReturnController` |
| `unilab_conf/sac/task/tc_*` | Hydra task variants (`tc_catch_wheel`, `_fast`, `tc_catch_return`, `_fast`, `tc_show`, `tc_return_only`) |
| `train/` | BC, DAgger, hand-rolled PPO, SKRL checkpoint import/export |
| `eval/` | reference-env scoring, three-tier protocol, GPU probes/calibration |
| `view/` | live demos, headless frame capture, cross-engine policy viewers |
| `assets/tennis_catch_wheel/` | UniLab scene (raised cage, 26 kg chassis) |
| `gen_mjcf.py`, `gen_net.py`, `meshes/`, `*.xml` | asset generators and their committed output |
| `docs/` | handover + reports; read `unilab-motrixsim-guide.md` first, then `HANDOVER.md` |
| `tests/` | local-only diagnostic scripts (gitignored, not pytest) |
| `va_sim/` | vision-action policy research: rendered-camera BC + closed-loop cold eval (`README.md` has milestone numbers) |

## Development Commands

No build, no install, no lockfile. Scripts bootstrap `sys.path` with the repo root, so **run from the repo root**.

```bash
# CPU reference stack
.venv/bin/python train/bc_train.py --episodes 400          # -> policies/catch_bc.pt
.venv/bin/python train/train_catch.py --envs 48 --iters 400 --init policies/catch_bc_big.pt
.venv/bin/python eval/eval_catch.py --episodes 48 --policy policies/catch_bc_big.pt
.venv/bin/python view/demo_live.py --episodes 10           # needs a display
.venv/bin/python view/demo_catch.py --episodes 32          # headless stats + top-down plot

# GPU UniLab stack (conda env `ms`, UniLab installed at ~/data/dev/UniLab)
python -m unilab.scripts.train_sac task=tc_catch_wheel/mjwarp \
  "hydra.searchpath=[file://$PWD/unilab_conf/sac]" algo.num_envs=512
python view/view_unilab_twostage.py --catch-ckpt <run>/model_56000.pt
python eval/eval_unilab_sac.py --ckpt <run>/model_66000.pt \
  --task tc_catch_wheel_fastv2/mjwarp --fixed-serves 1024

# ROS2 twin
.venv/bin/python ros2_bridge.py [--headless]   # then: ros2 topic pub -r 20 /mecanum/cmd_vel ...

# Assets (regenerate only if the URDF or mesh specs change; output is committed)
python gen_mjcf.py tennis_robot.xml rally_court.xml
python gen_net.py
```

Editor checks: nothing is configured. `ruff`/`pytest` exist only in the `ms` env with default settings; do not invent a lint config.

## Code Conventions & Common Patterns

- **Frames (the #1 source of bugs).** World = court frame: origin at the robot's baseline centre, `+X` toward the net, `+Y` left, `+Z` up, net at `x = 0`, baselines `x = ±11.885`. The MJCF base body is yawed +90° relative to the *vehicle* frame, whose forward is base `-Y`. Actions and ROS use vehicle `(fwd, left, yaw)`; `catch_env._drive` maps `vx_b = left, vy_b = -fwd`. Quaternions are `(i,j,k,w)` in motrixsim/mujoco code, `(w,x,y,z)` in torch code.
- **The action contract.** Policies emit normalised `[-1,1]`; `CatchEnv.step` takes raw units. Callers multiply by `VMAX = [4.0, 4.5, 3.0]` (`train_catch.py`) — never feed normalised actions to the env directly.
- **Observation modes are keyed by dim.** `OBS_MODES = {"state":12, "traj":55, "both":61}`; a checkpoint stores `obs_dim`, and evaluators recover the mode with `OBS_MODE_FOR_DIM`. Adding an obs channel means updating both maps **and** the checkpoint's `obs_dim`, or every loader silently misreads.
- **Checkpoint format (ours):** `{"model": state_dict, "obs_dim": int, "hidden": int}`. `ActorCritic` keys: `trunk.0/2.*`, `actor.*`, `critic.*`, `log_std`. `policies/catch_bc.pt` has **no** `hidden` key (legacy 12-dim consumer only). SKRL format is `{"policy": {"net.*","mean_layer.*","log_std_parameter"}, "observation_preprocessor": {...}}`.
- **Constants are config-free and duplicated.** `VMAX_*`, `ACCEL_*`, `DECEL_*`, `WHEEL_SLEW`, `CAGE_HALF`, `CATCH_Z`, `DRAG_K`, `G_FORE/G_LAT/G_YAW` are re-declared in `ball_physics.py`, `catch_env.py`, `catch_env_gpu.py`, `motion.py`, `manager_terms.py`, `ros2_bridge.py`. The cage windows differ *on purpose* (reference scene `-0.06..0.36`, raised cage `0.344..0.704`); do not "unify" without checking which scene a file serves. When changing a gain, grep for the value everywhere and update `docs/`.
- **New term (reward / termination / obs / event):** add `(env, **kwargs) -> torch.Tensor` in `catch_tasks/manager_terms.py`, make every knob a kwarg with a default, register it in the YAML by dotted path. Events take `(env, env_ids, **kwargs)`, early-return on empty, build `mask = env.event_term_mask_buffer.scatter(env_ids)`, and finish with `catch_state(env).reset_rows(...)`.
- **New action space:** `@dataclass(kw_only=True) class XCfg(ActionTermCfg)` + `build()` returning an `ActionTerm` implementing `action_dim`, `raw_action`, `process_actions`, `validate_actions`, `apply_actions`, `reset`. Copy `WheelDriveActionCfg` (`manager_terms.py:780`).
- **New Hydra variant:** create `unilab_conf/sac/task/tc_<name>/{base,mjwarp}.yaml` (mjwarp `defaults: [/task/tc_<name>/base, _self]`), register the env name in `catch_tasks/__init__.py`, and set `training.task_name` to that name. The `tc_` prefix prevents shadowing UniLab's `mecanum_catch_*`.
- **Style actually used:** `from __future__ import annotations`; module-level UPPER_CASE constants; short prose docstrings explaining *why* (measured slip, fitted drag) rather than param tables; `# ---- section` banners in long files; plain `argparse` per script with kebab-case flags; `nargs=2` for ranges; `print(..., flush=True)` rather than logging; normalisation baked into obs/action rather than wrapped. numpy in the reference stack, batched torch `(n, ...)` in `catch_tasks`. Error handling is sparse and intentional: `ValueError`/`TypeError` on bad action shapes, `SystemExit` on missing assets.
- **Determinism:** `train_catch`/`dagger_train` seed torch/np/env; `bc_train` does not seed torch (its default `collect` mode uses `CatchEnv(seed=1)` and ignores `--seed`); `eval_three_tiers` defaults to a random seed. State it when comparing runs.

## Important Files

- `catch_env.py` — reference env: `step`/`_drive`/`_obs`/`_ball_impulse`/`intercept`. Start at `CatchEnv.step` for the canonical contract.
- `ball_physics.py` — single source of truth for flight, bounce COR, `plan_serve` (exact eval serve) vs `sample_serve` (cheap training serve), `first_catchable`.
- `catch_tasks/manager_terms.py` — all UniLab terms; `catch_tasks/return_controller.py` — model-based return.
- `train/train_catch.py` — `ActorCritic`, `VMAX`, `pick_device`, `apply_phase`, PPO loop, curriculum; every other trainer/evaluator imports from it.
- `eval/eval_three_tiers.py` — `TIERS = [(12–16 m/s, r0.5), (12–16, r1.5), (16–20, r4.9)]`; the reported protocol.
- `policies/bc_teacher.pt` — distilled catch policy (61→512→256→128→3), 98.4 % cold at 16-20 m/s r1.5 with the lateral envelope (vmax 4.0/5.5/3.0, accel 5/8). `train/bc_teacher.py` reproduces it (teacher demos + DAgger).
- `policies/bc_catch_return.pt` — two-stage policy: 95.3 % catch / 99.2 % drive-home, no teleport on success; task `tc_catch_wheel_return_narrow`, `train/bc_teacher.py --twostage`.
- `docs/AGENT_UNILAB_RL.md` — agent-oriented runbook: work loop, hard invariants, symptom→fix table, change boundaries, acceptance checks.
- `docs/UNILAB_RL_GUIDE.md` — current UniLab RL training/evaluation guide (stack, task contract, cold protocol, teacher→BC/DAgger, SOP, pitfalls).
- `docs/CATCH_CONTROLLER_2026-12-01.md` (model + commands), `docs/RL_LESSONS.md` (protocol lessons and SOP) — read before changing rewards or the eval loop.
- `eval/eval_unilab_sac.py` — UniLab SAC checkpoint eval in the training env. `--fixed-serves N` makes every checkpoint face the same seeded serve pool (paired A/B); use it, the stock sampler's serving noise is ±5 pts.
- `unilab_conf/sac/task/tc_catch_wheel_fastv2/` — fast tier on the raised drive envelope (vmax 5.0/5.5/3.6, accel 8.0, decel 6.0, yaw_accel 4.5). Numbers in `docs/RESULTS_FAST_ENVELOPE.md`.
- `assets/tennis_catch_wheel/scene_wheel.xml` — the GPU-stack scene; `meshdir="../../"` so it must stay in its subfolder.
- `docs/HANDOVER.md` — operational state, known pitfalls, next steps. `docs/unilab-motrixsim-guide.md` — onboarding/tutorial.

## Runtime/Tooling Preferences

- **Two interpreters, not interchangeable.**
  - `.venv/bin/python` — CPython 3.12 (uv-managed), `motrixsim 0.10.1`, `mujoco 4.0.1`, `mujoco_warp 3.10.0.1`, `numpy`. **No torch, no hydra, no unilab, no pytest.** Use for `catch_env`, `train/bc_train.py`, `train/train_catch.py`, `eval/eval_catch.py`, `view/demo_*`, `ros2_bridge.py`, tests.
  - conda `ms` — torch 2.11+cu128, `unilab 1.5.11`, `unisim-core`, `hydra-core`, `mujoco 3.11.0`, `mjwarp 3.11.0`, `pytest`, `ruff`. Required for `unilab.scripts.train_sac`, `view/view_unilab_*`, `eval/eval_three_tiers.py`, `eval/eval_fastsac.py`, `train/export_value_warmstart.py`.
- UniLab is *installed* into `ms`; `view_unilab_twostage.py` additionally hardcodes `CONF=/home/yangg/data/dev/UniLab/src/unilab/conf/sac` and expects `PYTHONPATH=.` from the UniLab tree.
- Packages are unpinned (no `pyproject.toml`/`requirements.txt`/`uv.lock`). Don't add one casually; the two envs have deliberately divergent mujoco/mjwarp versions.
- GPU: RTX 5060, CUDA 12.8. The policy update uses it (`--device ""` = auto); MotrixSim physics is CPU, so GPU throughput gains come only from the optimiser.
- Display: most `view/` scripts use `RenderApp(headless=False)`; `demo_frames.py` and `demo_catch.py` (without `--render-seeds`) are headless. `view_unilab_twostage.py` needs X for `mujoco.viewer`.

## Testing & QA

- **There is no test suite.** `tests/test_sim.py` and `tests/test_motion.py` are measurement scripts, executed at import, with no asserts and no `__main__`; they are gitignored and untracked. Run them as diagnostics only:
  ```bash
  .venv/bin/python tests/test_sim.py [scene.xml]   # link/joint counts, wheel pattern displacements, stability
  .venv/bin/python tests/test_motion.py            # measured accel/vmax/t90 vs DEFAULT_LIMITS (needs motion.py)
  ```
  `test_motion.py` imports `motion.py`, which is also gitignored — it is absent on a fresh clone.
- **Verification in practice** is an eval run plus the sanity probes:
  ```bash
  .venv/bin/python eval/eval_catch.py --episodes 48     # reference env, exact legal serves
  .venv/bin/python eval/drive_probe.py --model assets/tennis_catch_wheel/scene_wheel.xml --engine mujoco
  ```
- **Acceptance checklist for physics/assets** (from `docs/unilab-motrixsim-guide.md`): finite poses, correct actuator types, commanded wheel pattern produces the expected body displacement, 2.54 m drop rebounds ≈1.35 m, 15 m/s retains ≈0.857 speed, obs batch shapes `(n, dim)`, and the same checkpoint yields the same catch rate.
- **mjwarp transfers to MuJoCo, not to MotrixSim.** One checkpoint measures 49.0% in mjwarp and 48.0% on the `mujoco` backend (same 512-serve pool), but catches 1 of 10 episodes in `view/view_unilab_catch.py` (MotrixSim). The UniLab `motrix` backend cannot reset the ball (`reset root-state layout` capability is missing), so the MotrixSim path can only be checked through the hand-written viewer. Use `unilab.scripts.play_interactive --sim mujoco` for live inspection; it needs the three `unilab.tasks...` term overrides recorded in `docs/RESULTS_FAST_ENVELOPE.md`.
- **Two drive envelopes coexist on purpose.** The reference stack (`catch_env.py`, `motion.py`, `ros2_bridge.py`, the shipped `catch_bc_big.pt`) stays at vmax 4.0/4.5, accel 3.5/2.5; only `tc_catch_wheel_fastv2` raises it. Measured: the raised envelope is worth ~+5 pts at r4.9 and nothing (slightly worse) at r1.5 — see `docs/RESULTS_FAST_ENVELOPE.md`.
- **The env is not cold-start clean.** The first episode per row catches ~19-26%; later rounds 55-67% (same policy, rotated serve pools, roller joints also reset). Never average multiple rounds: evaluate one scored episode per row (see `eval/teacher_baseline.py --cold-batches`, `eval/online_teacher.py`), fix `cfg.seed`, and zero `state.info["steps"]`/`episode_length_buf` after `init_state`.
- **Catch-rate ceiling is not physics.** A model-based teacher reaches 97% cold at 16-20 m/s r1.5 (online-prediction variant 89.5%), versus 19-26% for the RL policies; use `eval/teacher_baseline.py` and `eval/online_teacher.py` as the reference bar.
- **Same-policy servings vary a lot.** One checkpoint scored 23.9 % vs 35.1 % at 192 vs 512 random episodes. Compare checkpoints with `eval_unilab_sac.py --fixed-serves N`, never with loose episode counts.
- **Catch rates are only comparable within one evaluator.** `eval_catch`, `eval_three_tiers`, `eval_fastsac`, and training-internal `catch_rate` use different serve samplers/scenes; `docs/HANDOVER.md` records the unresolved discrepancy. Quote the script name with any number.
- Changing `gen_mjcf.py`/`gen_net.py` must regenerate byte-identical output unless the change is intentional; verify with `git diff`.

## Traps Checklist (read before editing)

- `CatchEnv.step` **auto-resets** done rows and returns the new episode's obs. Per-episode stats must use `done`/`info = {"caught","timeout","out"}`, never the returned obs.
- `train_catch.py`'s default `--out` is `policies/catch_ppo.pt` (overwrites a committed checkpoint) with `--hidden 128`, while shipped checkpoints are 256-wide. Always pass explicit `--out`/`--hidden`.
- `README`'s `train_catch --init policies/catch_bc.pt` fails: the env builds 61-dim `ActorCritic`, the checkpoint is 12-dim. `--init` also overwrites `log_std`.
- `eval_three_tiers`/`eval_tier --ours` require the `hidden` key → `KeyError` on `catch_bc.pt`; `eval_catch` is the tolerant one.
- Never warm-start SAC across serve bands: fine-tuning the wide-window (r4.9) checkpoint on r1.5 dropped it from 58.7 % to 34.7 % within 1000 iterations (`docs/RESULTS_FAST_ENVELOPE.md`). Resume only on the same distribution, or train from scratch.
- Naive PPO fine-tuning of the BC policy collapses it (0–2 %). Do not retune the hand-rolled PPO; use the SKRL/MotrixLab path documented in `docs/HANDOVER.md`.
- `catch_tasks.manager_terms.reset_catch` is broken (`NameError: smooth`); use `reset_ball_serve` / `reset_catch_wheel` / `reset_return_only`.
- `catch_env_gpu.CatchEnvGPU` is *not* interface-compatible with `CatchEnv`: `step` returns `(done, reward, info)`, obs is 12-dim, actions are world-frame. Only `eval/calibrate_mjwarp.py` uses it.
- `gen_mjcf.py` decides court vs robot-only from the **output filename** (`"rally_court" in basename`), reads an absolute URDF under `/home/yangg/data/mecanum_tutorial/`, and requires pre-converted `meshes/urdf_*.obj`. `gen_net.py` writes meshes **at import**.
- `view_unilab_catch.py` hardcodes an external UniLab scene path; `catch_tasks._postcatch_states()` reads `/tmp/postcatch_states.npz`; `eval_catch --render` writes PNGs to an absolute path in the repo root.
- Absolute numbers in `README.md` describe past checkpoints (some 12-dim). Do not treat them as the current policy's performance.
