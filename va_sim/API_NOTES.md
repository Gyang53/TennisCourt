# VA recon — verified APIs (tennis_robot / UniLab mujoco, task tc_catch_wheel_narrow)

Everything below was executed in this env: `cd ~/data/tennis_robot && PYTHONNOUSERSITE=1 /home/yangg/data/miniforge3/envs/ms/bin/python ...`.
measured: compose+override 0.21 s, env build+init (8 rows) 0.29 s, teacher+predict 5.7 ms/step (CPU),
snapshot 0.019 ms/step, headless render 0.14–0.29 ms/frame @256×192. mujoco 3.11.0, torch 2.14 cu130.

## 1. Minimal env build (8 rows, fixed seed, v2 envelope)
```python
import sys; sys.path[:0] = [".", "eval"]
from omegaconf import OmegaConf
from unilab.visualization.interactive_playback import build_offpolicy_env_cfg_override
from unilab.base.env_factory import registry_env_factory
import teacher_baseline as tb, online_teacher as ot

ENV = dict(vmax=[4.0,5.5,3.0], accel=[5.0,8.0], decel=[5.0,8.0], yaw_accel=3.0)
cfg = tb.compose_cfg("tc_catch_wheel_narrow/mujoco")       # teacher_baseline.py:70 (hydra compose)
OmegaConf.set_struct(cfg, False)
p = cfg.env.events.reset_catch.params                     # speed_range/radius/aim live here
p.speed_range=[16.0,20.0]; p.radius=1.5; p.aim=[-5.6,0.0]
a = cfg.env.actions.wheel_drive
a.vmax=list(ENV["vmax"]); a.accel=list(ENV["accel"]); a.decel=list(ENV["decel"]); a.yaw_accel=ENV["yaw_accel"]
cfg.algo.seed = 0                                          # CFG_SEED
ov = build_offpolicy_env_cfg_override("sac", cfg, root_dir=".")
ov["seed"] = 0
env = registry_env_factory(cfg.training.task_name, cfg.training.sim_backend)(8, ov)  # ->MecanumCatchWheelFast/mujoco
state = env.init_state()
env.set_episode_length_buf(torch.zeros(8, dtype=torch.int64, device=env.device))  # untruncate round 1
env.set_autoreset(False)
```
`cfg.training.task_name=="MecanumCatchWheelFast"`, `sim_backend=="mujoco"`. `state.obs["obs"]` is `(8,61)` float32;
`env.num_envs==8`, `env.cfg.seed==0`, `env.cfg.ctrl_dt==0.02`, device cpu.

## 2. Teacher action — exact signature & per-step call
`eval/online_teacher.py:650`
```python
def _teacher_action(pos, quat, lin, ball_vel, tgt, tgt_t, row_valid, age, act_cfg):
    # returns torch (n,3) in [-1,1] (fwd,vleft,wz) / (vmax*gains)
```
`predict_targets(ball_pos(n,3), ball_vel(n,3), age(n,), model:BallModel, *, band=(lo,hi), origin=None, select="first") -> (targets(n,3)=(x,y,t_abs), ok(n,))` (online_teacher.py:256).
Per control step (mirrors `train/bc_teacher.py:273-296`), run on the env obs:
```python
import catch_tasks.manager_terms as met
ball_t, vel_t = met._ball(env)            # (n,3) world pos, vel
pos, quat, lin = met._robot(env)          # (n,3),(n,4),(n,3)
pred, ok = ot.predict_targets(ball.numpy(), vel.numpy(), age, model, band=MID_BAND)
goal[ok&active] = np.clip(pred[ok&active,:2], -SAFE, SAFE); goal_t[ok&active]=pred[ok&active,2]; goal_valid[ok&active]=True
tgt   = torch.nan_to_num(goal, nan=0.0); tgt_t = torch.nan_to_num(goal_t-ot.ARRIVE_LEAD, nan=1e6, posinf=1e6)
row_valid = torch.as_tensor(goal_valid & active, dtype=torch.bool)
act = ot._teacher_action(pos, quat, lin, vel_t, tgt, tgt_t, row_valid, age, act_cfg)
state = env.step(act); age += ot.DT; age[ended]=0.0        # bookkeeping
```
Constants: `ot.DT=0.02`, `ot.ARRIVE_LEAD=0.10`, `MID_BAND=(ot.CAGE_LOW+0.12, ot.CAGE_HIGH-0.12)=(0.464,0.584)`,
`SAFE=[ot.ROBOT_HALF[0]-0.35, ot.ROBOT_HALF[1]-0.75]`. `model=ot.BallModel(kind="component", drag_k=0.02123, cor_a=0.744, cor_b=0.0, tangent_x=1.0, tangent_y=0.859)` (published).
`age` = seconds since serve, reset to 0 at each `ended`.

## 3. Reset / serve control (one scored episode per row)
`install_fixed_serves(params, count, envs, pool_seed, park=False)` (teacher_baseline.py:90) patches `met.sample_serves` +
`met.reset_catch_wheel`; pool drawn from `ManagerRng.seeded(pool_seed, "cpu")`; `pool_seed = seed0 + batch` per fresh env. Returns
`(spawn, outcome, attach, restore)`; `serve_env = attach(env)` is the live row->pool-entry map (`serve_env[i]==i` on first reset).
```python
_,_,attach,restore = tb.install_fixed_serves(params, 8, 8, pool_seed, park=False)
...
ended  = (state.terminated | state.truncated).numpy()        # bool per row
caught = env.termination_manager.get_term("caught").numpy()   # bool per row
for r in np.flatnonzero(ended): outcome[serve_env[r]] = int(caught[r]);  active[r]=False
env.reset(torch.as_tensor(np.flatnonzero(ended), dtype=torch.int64, device=env.device))
restore()  # unpatch at end
```
Verified: 8 fresh rows, pool seed 1234, teacher -> 116 steps, **8/8 caught**, `serve_env==[0..7]`.

## 4. MuJoCo model + per-row state (num_envs>1)
`from unilab.scripts.play_interactive import _load_viewer_model`  (play_interactive.py:564)
`from unilab.visualization.playback_state import PhysicsStateApplier`  (playback_state.py:53)
`PhysicsStateApplier(env, model, env_index=i).apply(row_snapshot, data)`.
`env_index` is used **only for mocap** (`get_playback_mocap_state`); this scene has `nmocap==0`, so any `env_index` works and
row `i` state is carried entirely by snapshot row `i` (verified: 8 distinct rows). `env.get_playback_model(0)` returns one shared
`MjModel` (nq=54, nv=52, cameras LeftCam/RightCam on body `base`).
```python
mj = env.get_playback_model(0)
d  = mujoco.MjData(mj)
app = PhysicsStateApplier(env, mj, env_index=i)     # i arbitrary here (nmocap=0)
app.apply(env.get_physics_state_snapshot()[i], d)   # d now = env row i
```

## 5. Headless rendering (EGL)
`MUJOCO_GL=egl` works (no display). `mujoco.Renderer(model,192,256)` + `update_scene(d, camera="LeftCam")` + `render()`.
`/tmp/va_recon.png` = stock LeftCam of a live rollout state (ball ~3 m out, wide fov, ball <5 px).
Measured per-frame (warm, 256×192): stock **0.14 ms**, custom cam **0.21–0.29 ms**.

## 6. Camera geometry (ball pixel Ø, ball on optical axis at z≈0.6)
Stock `LeftCam` (fovy 57.47, at base (±0.20,-0.19,0.4395)): **6.6 / 4.2 / 2.3 px** at 2/3/5 m — too small.
Custom in-memory cam (no XML edit; `MjSpec.from_file` + `base.add_camera()` + `compile()`):
```python
m = mujoco.MjSpec.from_file("assets/tennis_catch_wheel/scene_wheel.xml")
c = m.body("base").add_camera(); c.name="VACam"; c.fovy=26.0
c.pos = (0.0,-0.24,0.52)            # front edge of the base, above deck
c.quat = quat_from_xyaxes((-1,0,0),(0,sin10,cos10))   # base -X right, pitched 10 deg up
mj_model = m.compile()              # add_camera on body => camera follows base
```
Measured ball Ø: **14.5 / 10.3 / 6.0 px** at 2/3/5 m (>=8 px at 3 m ✓). `mujoco.Renderer(mj_model,...)` + `camera="VACam"`.
`/tmp/va_recon_custom.png` = VACam of a real serve, ball ~3.0 m out. Per-step over 8 real serves, ball in-frame **92%** of the
1.5–4 m approach; at ~3 m the ball was **9.1–9.3 px** (min 9.1).

## 7. Per-step dump + restore (for offline rendering)
`env.get_physics_state_snapshot()` -> float32 `(n,107)`, layout `[time, qpos(54), qvel(52)]`
(`layout.nq=54,nv=52,nmocap=0`; `get_physics_state_layout().split_state(row)` gives `.time/.qpos/.qvel`).
Restore a row (needs contiguous float32; `data.time` NOT restored, set via `d.time` if you need it):
```python
S = env.get_physics_state_snapshot()          # (8,107) — 3424 B/step
rows = torch.arange(8, dtype=torch.int64)
env._backend.set_state_tensor(rows,
    torch.as_tensor(S[:,1:55].copy(),  dtype=torch.float32),
    torch.as_tensor(S[:,55:].copy(),   dtype=torch.float32))
```
Round-trip |qpos|/|qvel| diff = 0.0. Bit-exact replay of recorded actions requires also restoring the wheel-drive term
internal state (else drift starts ~0.24 m/step): `term = env.action_manager.get_term("wheel_drive")`;
dump/restore `term._v_cmd, term._wheel_ref, term._wz, term._raw`. With those, 10-step replay matched to float32 eps (≤9.5e-6).
`get_playback_model(0)`/snapshot layout identical across the 8 rows, so the custom VACam model renders any row.

## Caveats
- `env.reset(...)` re-serves from the patched pool AND clears the action term; to restore a mid-episode row for exact replay
  call `set_state_tensor` + the four term buffers (above), not `env.reset`.
- `MUJOCO_GL` must be `egl`; `mujoco.Renderer.__del__` logs a harmless EGL free warning on exit (close explicitly).
