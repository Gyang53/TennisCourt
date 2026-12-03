import sys, time
from pathlib import Path
import numpy as np, torch
REPO = Path('/home/yangg/data/tennis_robot')
for p in (REPO, REPO/'eval'):
    sys.path.insert(0, str(p))
import mujoco
from omegaconf import OmegaConf
from unilab.visualization.interactive_playback import build_offpolicy_env_cfg_override
import teacher_baseline as tb
ENVELOPE = {"vmax": [4.0, 5.5, 3.0], "accel": [5.0, 8.0], "decel": [5.0, 8.0], "yaw_accel": 3.0}
N = 8
cfg = tb.compose_cfg('tc_catch_wheel_narrow/mujoco')
OmegaConf.set_struct(cfg, False)
params = cfg.env.events.reset_catch.params
params.speed_range = [16.0,20.0]; params.radius=1.5; params.aim=[-5.6,0.0]
a = cfg.env.actions.wheel_drive
a.vmax=list(ENVELOPE['vmax']); a.accel=list(ENVELOPE['accel']); a.decel=list(ENVELOPE['decel']); a.yaw_accel=3.0
cfg.algo.seed = 0
override = build_offpolicy_env_cfg_override('sac', cfg, root_dir=REPO); override['seed']=0
from unilab.base.env_factory import registry_env_factory
env = registry_env_factory(cfg.training.task_name, cfg.training.sim_backend)(N, override)
state = env.init_state()
env.set_episode_length_buf(torch.zeros(N, dtype=torch.int64, device=env.device))
env.set_autoreset(False)

mj_model = env.get_playback_model(0)
print('playback model', type(mj_model).__name__, 'nq', mj_model.nq, 'nv', mj_model.nv, 'nmocap', mj_model.nmocap,
      'ncam', mj_model.ncam, [mujoco.mj_id2name(mj_model, mujoco.mjtObj.mjOBJ_CAMERA, i) for i in range(mj_model.ncam)])
print('cameras in playback model body', [mujoco.mj_id2name(mj_model, mujoco.mjtObj.mjOBJ_BODY, mj_model.cam_bodyid[i]) for i in range(mj_model.ncam)])

from unilab.visualization.playback_state import PhysicsStateApplier
app = [PhysicsStateApplier(env, mj_model, env_index=i) for i in range(N)]
data = [mujoco.MjData(mj_model) for _ in range(N)]

import catch_tasks.manager_terms as met
for i in range(N):
    snap = env.get_physics_state_snapshot()
    app[i].apply(snap[i], data[i])
    p,_,_ = met._robot(env); b,bv = met._ball(env)
    print(i, 'data.qpos[0:3]', data[i].qpos[:3], 'robot', p[i].cpu().numpy(), 'ball', b[i].cpu().numpy().round(3),
          '|qpos ball|', np.abs(data[i].qpos - snap[i][:mj_model.nq]).max())

# does row i's snapshot equal row i's env state?
print('rows identical?', np.allclose(env.get_physics_state_snapshot()[0], env.get_physics_state_snapshot()[1]))
# restore round trip
qpos = np.array([d.qpos.copy() for d in data])
qvel = np.array([d.qvel.copy() for d in data])
from unilab.base.torch_env import TorchEnv
rows = torch.arange(N, dtype=torch.int64, device=env.device)
env._backend.set_state_tensor(rows, torch.as_tensor(qpos, dtype=torch.float32), torch.as_tensor(qvel, dtype=torch.float32))
p,_,_ = met._robot(env)
print('after restore robot0', p[0].cpu().numpy(), 'robot7', p[7].cpu().numpy())
env.close()
