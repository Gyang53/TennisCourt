import sys, time, math
from pathlib import Path
import numpy as np, torch
REPO = Path('/home/yangg/data/tennis_robot')
for p in (REPO, REPO/'eval'):
    sys.path.insert(0, str(p))
from omegaconf import OmegaConf
from unilab.visualization.interactive_playback import build_offpolicy_env_cfg_override
import teacher_baseline as tb
import online_teacher as ot

ENVELOPE = {"vmax": [4.0, 5.5, 3.0], "accel": [5.0, 8.0],
            "decel": [5.0, 8.0], "yaw_accel": 3.0}
CFG_SEED = 0
N = 8
t0=time.perf_counter()
cfg = tb.compose_cfg('tc_catch_wheel_narrow/mujoco')
OmegaConf.set_struct(cfg, False)
params = cfg.env.events.reset_catch.params
params.speed_range = [16.0, 20.0]; params.radius = 1.5; params.aim = [-5.6, 0.0]
act_cfg = cfg.env.actions.wheel_drive
act_cfg.vmax = list(ENVELOPE['vmax'])
act_cfg.gains = list(act_cfg.get('gains', [0.94,0.93,0.95]))
act_cfg.accel = list(ENVELOPE['accel'])
act_cfg.decel = list(ENVELOPE['decel'])
act_cfg.yaw_accel = float(ENVELOPE['yaw_accel'])
cfg.algo.seed = CFG_SEED
override = build_offpolicy_env_cfg_override('sac', cfg, root_dir=REPO)
if override is not None: override['seed'] = CFG_SEED
print('compose+override', time.perf_counter()-t0, 's')
print('task_name', cfg.training.task_name, 'backend', cfg.training.sim_backend)
print('override keys', sorted(override.keys())[:20])
print('override seed', override.get('seed'))

from unilab.base.env_factory import registry_env_factory
t0=time.perf_counter()
env = registry_env_factory(cfg.training.task_name, cfg.training.sim_backend)(N, override)
state = env.init_state()
env.set_episode_length_buf(torch.zeros(N, dtype=torch.int64, device=env.device))
print('env build+init', time.perf_counter()-t0, 's')
print('num_envs', env.num_envs, 'device', env.device, 'ctrl_dt', env.cfg.ctrl_dt, 'seed', env.cfg.seed)
print('obs', state.obs['obs'].shape, state.obs['obs'].dtype)
print('init_state type', type(state).__name__)
import catch_tasks.manager_terms as met
p,q,v = met._robot(env); print('robot', p.shape, q.shape, v.shape, p[0].cpu().numpy())
b,bv = met._ball(env); print('ball', b.shape, b[0].cpu().numpy(), bv[0].cpu().numpy())
print('play_capabilities', env.play_capabilities)
print('snapshot shape', env.get_physics_state_snapshot().shape, env.get_physics_state_snapshot().dtype)
LAY = env.get_physics_state_layout()
print('layout nq nv nmocap', LAY.nq, LAY.nv, LAY.nmocap)
print('has set_state_tensor', hasattr(env._backend, 'set_state_tensor'))
env.close()
