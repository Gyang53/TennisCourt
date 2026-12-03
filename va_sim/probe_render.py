import sys, time, os
from pathlib import Path
REPO = Path('/home/yangg/data/tennis_robot'); sys.path.insert(0, str(REPO))
import numpy as np, mujoco
xml = REPO/'assets/tennis_catch_wheel/scene_wheel.xml'
m = mujoco.MjModel.from_xml_path(str(xml))
d = mujoco.MjData(m)
print('model nq', m.nq, 'nv', m.nv, 'nbody', m.nbody, 'ncam', m.ncam)
print('cams', [(mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_CAMERA, i),
               m.cam_pos[i].round(4).tolist(), float(m.cam_fovy[i])) for i in range(m.ncam)])
W,H = 256,192
r = mujoco.Renderer(m, H, W)
t0=time.perf_counter()
for _ in range(10):
    r.update_scene(d, camera='LeftCam')
    img = r.render()
t_build = time.perf_counter()-t0
print('first-frame build+10 frames', t_build)
t0=time.perf_counter()
for _ in range(50):
    r.update_scene(d, camera='LeftCam'); img = r.render()
print('per frame (warm)', (time.perf_counter()-t0)/50*1000, 'ms', img.shape, img.dtype)
import imageio.v3 as iio
iio.imwrite('/tmp/va_recon.png', img)
print('saved /tmp/va_recon.png')
print('GL', os.environ.get('MUJOCO_GL'))
