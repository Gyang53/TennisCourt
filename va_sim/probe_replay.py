"""Bit-exact offline replay: dump (snapshot, action-term buffers) per control step."""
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
LAY=env.get_physics_state_layout(); NQ,NV=LAY.nq,LAY.nv
term=env.action_manager.get_term('wheel_drive')
rows=torch.arange(N,dtype=torch.int64,device=env.device)

def dump_act():
    return (term._v_cmd.clone(), term._wheel_ref.clone(), term._wz.clone(), term._raw.clone())
def set_state(S):
    env._backend.set_state_tensor(rows, torch.as_tensor(S[:,1:1+NQ].copy(),dtype=torch.float32),
                                  torch.as_tensor(S[:,1+NQ:].copy(),dtype=torch.float32))
    # no substep counter; time is not restored (see notes)
def set_act(a):
    term._v_cmd.copy_(a[0]); term._wheel_ref.copy_(a[1]); term._wz.copy_(a[2]); term._raw.copy_(a[3])

# random-but-recorded actions drive a real trajectory
gen=torch.Generator().manual_seed(7)
acts=[torch.rand((N,3),generator=gen)*2-1 for _ in range(30)]
snaps=[]; bufs=[]
for a in acts:
    snaps.append(env.get_physics_state_snapshot().copy()); bufs.append(dump_act())
    state=env.step(a.to(env.device))
snaps.append(env.get_physics_state_snapshot().copy())

# replay from step 10
k0=10
env.reset(rows)
set_state(snaps[k0]); set_act(bufs[k0])
err=[]
for k in range(k0+1, 21):
    env.step(acts[k-1].to(env.device))
    s=env.get_physics_state_snapshot()
    err.append((np.abs(s[:,1:1+NQ]-snaps[k][:,1:1+NQ]).max(),
                np.abs(s[:,1+NQ:]-snaps[k][:,1+NQ:]).max()))
print('bit-exact replay with action-term buffers:')
for k,(e1,e2) in zip(range(k0+1,21), err):
    print(f'  step {k}: max|qpos diff|={e1:.2e} max|qvel diff|={e2:.2e}')

# and without restoring the buffers, for comparison
env.reset(rows); set_state(snaps[k0])
env.step(acts[k0].to(env.device))
s=env.get_physics_state_snapshot()
print('without buffers after 1 step: max|qpos diff| =',
      np.abs(s[:,1:1+NQ]-snaps[k0+1][:,1:1+NQ]).max())
env.close()
