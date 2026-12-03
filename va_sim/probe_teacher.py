"""End-to-end: 8 fresh env rows, fixed serve pool, model-based teacher, snapshot dump."""
import sys, time, math
from pathlib import Path
import numpy as np, torch, mujoco
REPO = Path('/home/yangg/data/tennis_robot')
for p in (REPO, REPO/'eval'): sys.path.insert(0, str(p))
from omegaconf import OmegaConf
from unilab.visualization.interactive_playback import build_offpolicy_env_cfg_override
from unilab.base.env_factory import registry_env_factory
from unilab.visualization.playback_state import PhysicsStateApplier
from unilab.base import registry as _registry
_registry.ensure_registries()
import catch_tasks.manager_terms as met
import teacher_baseline as tb
import online_teacher as ot

ENVELOPE = {"vmax": [4.0,5.5,3.0], "accel":[5.0,8.0], "decel":[5.0,8.0], "yaw_accel":3.0}
MID_BAND = (ot.CAGE_LOW+0.12, ot.CAGE_HIGH-0.12)
SAFE = np.array([ot.ROBOT_HALF[0]-0.35, ot.ROBOT_HALF[1]-0.75])
PUBLISHED = dict(kind="component", drag_k=0.02123, cor_a=0.744, cor_b=0.0,
                 tangent_x=1.0, tangent_y=0.859)
N, POOL_SEED, CFG_SEED = 8, 1234, 0

def setup():
    cfg = tb.compose_cfg('tc_catch_wheel_narrow/mujoco')
    OmegaConf.set_struct(cfg, False)
    params = cfg.env.events.reset_catch.params
    params.speed_range=[16.0,20.0]; params.radius=1.5; params.aim=[-5.6,0.0]
    a = cfg.env.actions.wheel_drive
    a.vmax=list(ENVELOPE['vmax']); a.gains=list(a.get('gains',[0.94,0.93,0.95]))
    a.accel=list(ENVELOPE['accel']); a.decel=list(ENVELOPE['decel']); a.yaw_accel=3.0
    cfg.algo.seed = CFG_SEED
    override = build_offpolicy_env_cfg_override('sac', cfg, root_dir=REPO)
    if override is not None: override['seed']=CFG_SEED
    return cfg, override, params, a

cfg, override, params, act_cfg = setup()
model = ot.BallModel(**PUBLISHED)
_, _, attach, restore = tb.install_fixed_serves(params, N, N, POOL_SEED, park=False)
env = registry_env_factory(cfg.training.task_name, cfg.training.sim_backend)(N, override)
state = env.init_state()
env.set_episode_length_buf(torch.zeros(N, dtype=torch.int64, device=env.device))
env.set_autoreset(False)
serve_env = attach(env)
print('first serves (pool entry == row):', serve_env[:N])
device = env.device

# custom camera model (same XML + VACam) built once
XML = str(REPO/'assets/tennis_catch_wheel/scene_wheel.xml')
C,S = math.cos(math.radians(10)), math.sin(math.radians(10))
def quat_from_xyaxes(xa, ya):
    x=np.asarray(xa,float); y=np.asarray(ya,float); z=np.cross(x,y)
    R=np.stack([x,y,z],axis=1); q=np.zeros(4); mujoco.mju_mat2Quat(q,R.reshape(-1)); return q
spec = mujoco.MjSpec.from_file(XML)
cam = spec.body('base').add_camera()
cam.name='VACam'; cam.pos=np.array([0.0,-0.24,0.52]); cam.fovy=26.0
cam.quat = quat_from_xyaxes((-1,0,0),(0,S,C))
mj_model = spec.compile()
mj_data = mujoco.MjData(mj_model)
applier = PhysicsStateApplier(env, mj_model, env_index=0)   # works: nq/nv match
renderer = mujoco.Renderer(mj_model, 192, 256)
ball_gid = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_GEOM, 'ball')
print('warmup'); mujoco.mj_forward(mj_model, mj_data)

age = np.zeros(N); goal = np.zeros((N,2)); goal_t = np.full(N, np.inf); goal_valid = np.zeros(N,bool)
active = np.ones(N, bool); outcome = np.full(N,-1,np.int8)
snapshots, actions, obs_hist, ball_hist = [], [], [], []
steps=0; caught_total=0
t_loop=0.0; t_teacher=0.0; t_shot=0.0; t_snap=0.0
while active.any() and steps < ot.MAX_STEPS:
    obs = state.obs['obs']
    ball_t, vel_t = met._ball(env)
    pos, quat, lin = met._robot(env)
    t0=time.perf_counter()
    ball_np = ball_t.detach().cpu().numpy().astype(np.float64)
    vel_np = vel_t.detach().cpu().numpy().astype(np.float64)
    pred, ok = ot.predict_targets(ball_np, vel_np, age, model, band=MID_BAND)
    upd = ok & active
    goal[upd] = np.clip(pred[upd,:2], -SAFE, SAFE); goal_t[upd]=pred[upd,2]; goal_valid[upd]=True
    tgt = torch.as_tensor(np.nan_to_num(goal), dtype=torch.float32, device=device)
    tgt_t = torch.as_tensor(np.nan_to_num(goal_t-ot.ARRIVE_LEAD, nan=1e6, posinf=1e6), dtype=torch.float32, device=device)
    row_valid = torch.as_tensor(goal_valid & active, dtype=torch.bool, device=device)
    teacher_a = ot._teacher_action(pos, quat, lin, vel_t, tgt, tgt_t, row_valid, age, act_cfg)
    t_teacher += time.perf_counter()-t0
    # snapshot BEFORE the step + a render of row 0 on this state
    t0=time.perf_counter(); snap = env.get_physics_state_snapshot(); t_snap += time.perf_counter()-t0
    snapshots.append(snap.copy()); actions.append(teacher_a.detach().cpu().numpy().copy())
    obs_hist.append(obs.detach().cpu().numpy().copy())
    ball_hist.append(ball_np.copy())
    t0=time.perf_counter()
    if steps < 3:
        applier.apply(snap[0], mj_data); renderer.update_scene(mj_data, camera='VACam'); frame = renderer.render().copy()
    t_shot += time.perf_counter()-t0
    state = env.step(teacher_a)
    ended = (state.terminated | state.truncated).detach().cpu().numpy().astype(bool)
    caught = env.termination_manager.get_term("caught").detach().cpu().numpy().astype(bool)
    caught_total += int((caught & ended & active).sum())
    serve_of_row = serve_env.copy()
    for row in np.flatnonzero(ended):
        s=int(serve_of_row[row])
        if 0 <= s < N and outcome[s] < 0: outcome[s]=int(bool(caught[row]))
    active &= ~ended
    age += ot.DT; age[ended]=0.0
    ids = np.flatnonzero(ended)
    if ids.size: env.reset(torch.as_tensor(ids, dtype=torch.int64, device=device))
    steps += 1
print(f'steps={steps} episodes={int((outcome>=0).sum())} caught={int((outcome==1).sum())}/{N} outcomes={outcome.tolist()}')
print(f'wall total {t_loop:.2f}s  teacher+pred per step {t_teacher/steps*1000:.2f}ms  '
      f'snapshot per step {t_snap/steps*1000:.3f}ms  render(3 frames) {t_shot/3*1000:.2f}ms')
print('steps/s', steps/ (t_loop if t_loop else 1))
S = np.stack(snapshots)  # (T, N, 107)
print('snapshot array', S.shape, S.dtype, 'bytes/step', S[0].nbytes)
np.savez_compressed('/tmp/va_recon_rollout.npz', snap=S, act=np.stack(actions),
                    obs=np.stack(obs_hist), ball=np.stack(ball_hist), serve=serve_env)

# --- restore determinism: restore step-5 state and replay the teacher steps 6..12
# (teacher targets depend on python bookkeeping, so just check pure physics replay
#  with the recorded actions)
NQ, NV = mj_model.nq, mj_model.nv
def restore_rows(S, k, rows):
    # layout: snapshot = [time, qpos(NQ), qvel(NV)]; contiguous float32 required
    env._backend.set_state_tensor(rows,
        torch.as_tensor(S[k,:,1:1+NQ].copy(), dtype=torch.float32),
        torch.as_tensor(S[k,:,1+NQ:].copy(), dtype=torch.float32))
rows = torch.arange(N, dtype=torch.int64, device=device)
env.reset(rows)   # fresh (re-serves), then overwrite the full physics state
restore_rows(S, 5, rows)
_snap = env.get_physics_state_snapshot()
print('  restore fidelity: |qpos| max', np.abs(_snap[:,1:1+NQ]-S[5,:,1:1+NQ]).max(),
      ' |qvel| max', np.abs(_snap[:,1+NQ:]-S[5,:,1+NQ:]).max(),
      ' |time| max', np.abs(_snap[:,0]-S[5,:,0]).max())
for k in range(6, 13):
    env.step(torch.as_tensor(np.stack(actions[k-1]), dtype=torch.float32, device=device))
    q = np.stack([np.asarray(env.get_physics_state_snapshot()[i,1:1+mj_model.nq]) for i in range(N)])
    dd = np.abs(q - S[k,:,1:1+NQ]); i = np.unravel_index(dd.argmax(), dd.shape)
    print(f'  replay step {k}: ball qpos (47:54) {dd[:,47:54].max():.2e}  base pos {dd[:,:3].max():.2e}  '
          f'base quat {dd[:,3:7].max():.2e}  joint angles {dd[:,7:47].max():.2e}')
env.close(); restore()
