import sys, numpy as np, torch
from pathlib import Path
REPO=Path('/home/yangg/data/tennis_robot')
for p in (REPO, REPO/'eval'): sys.path.insert(0,str(p))
from unilab.base import registry as _registry; _registry.ensure_registries()
import catch_tasks.manager_terms as met, teacher_baseline as tb
from omegaconf import OmegaConf
from unilab.visualization.interactive_playback import build_offpolicy_env_cfg_override
from unilab.base.env_factory import registry_env_factory
N=8
cfg=tb.compose_cfg('tc_catch_wheel_narrow/mujoco'); OmegaConf.set_struct(cfg,False)
params=cfg.env.events.reset_catch.params
params.speed_range=[16.,20.]; params.radius=1.5; params.aim=[-5.6,0.]
cfg.algo.seed=0
ov=build_offpolicy_env_cfg_override('sac',cfg,root_dir=REPO); ov['seed']=0
env=registry_env_factory(cfg.training.task_name,cfg.training.sim_backend)(N,ov)
state=env.init_state(); env.set_episode_length_buf(torch.zeros(N,dtype=torch.int64,device=env.device)); env.set_autoreset(False)
zero=torch.zeros((N,3),device=env.device)
for _ in range(5): state=env.step(zero)
LAY=env.get_physics_state_layout(); nq,nv=LAY.nq,LAY.nv
S0=env.get_physics_state_snapshot().copy()
# round trip
parts=LAY.split_state(np.asarray(S0[0],np.float64))
print('layout qpos == snapshot[1:1+nq]:', np.array_equal(parts.qpos, S0[0,1:1+nq]),
      '| qvel == snapshot[1+nq:]', np.array_equal(parts.qvel, S0[0,1+nq:]))
rows=torch.arange(N,dtype=torch.int64,device=env.device)
def set_rows(S):
    env._backend.set_state_tensor(rows, torch.as_tensor(S[:,1:1+nq].copy(),dtype=torch.float32),
                                  torch.as_tensor(S[:,1+nq:].copy(),dtype=torch.float32))
set_rows(S0)
S1=env.get_physics_state_snapshot().copy()
print('round-trip max abs diff', np.abs(S1-S0).max(), 'time channel', S0[0,0], S1[0,0])
# step once from restored vs from original (identical now); capture next state
st_a=env.step(zero); A=env.get_physics_state_snapshot().copy()
# now reset, restore S0, step -> should match A
env.reset(rows)
set_rows(S0)
st_b=env.step(zero); B=env.get_physics_state_snapshot().copy()
diff=np.abs(A-B)
print('post-step max diff', diff.max(), 'robot qpos diff', diff[:,1:4].max(), 'ball qpos diff', diff[:,48:51].max())
print('A time', A[0,0], 'B time', B[0,0])
# ball joint index
bj=mujoco_id=None
print('qpos slice for ball', LAY.split_state(np.asarray(S0[0],np.float64)).qpos[47:54])
env.close()
