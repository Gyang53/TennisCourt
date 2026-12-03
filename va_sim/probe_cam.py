import sys, os, time
from pathlib import Path
REPO = Path('/home/yangg/data/tennis_robot'); sys.path.insert(0, str(REPO))
import numpy as np, mujoco
import imageio.v3 as iio
XML = str(REPO/'assets/tennis_catch_wheel/scene_wheel.xml')
W,H = 256,192
ROBOT_X = -11.885
FEET = W/H

def ball_mask(renderer, model, data, cam, geom_id, mode='rgb'):
    if mode=='seg':
        renderer.enable_segmentation_rendering()
    else:
        renderer.disable_segmentation_rendering()
    renderer.update_scene(data, camera=cam)
    img = renderer.render()
    if mode!='seg':
        return img, None
    return img, (img[:,:,0] == geom_id)

def diam(renderer, model, data, cam, geom_id):
    _, mask = ball_mask(renderer, model, data, cam, geom_id, 'seg')
    if mask is None or not mask.any():
        return 0, 0.0, (0,0)
    ys, xs = np.nonzero(mask)
    area = mask.sum()
    return int(area), 2*np.sqrt(area/np.pi), (int(xs.max()-xs.min()+1), int(ys.max()-ys.min()+1))

m = mujoco.MjModel.from_xml_path(XML)
d = mujoco.MjData(m)
gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, 'ball')
qadr = m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT,'ball_free')]
print('ball geom id =', gid, 'qpos adr', qadr, 'nq', m.nq)
rd = mujoco.Renderer(m, H, W)
for dist in (2.0,3.0,5.0):
    d.qpos[qadr:qadr+3] = (ROBOT_X+dist, 0.0, 0.60)
    mujoco.mj_forward(m,d)
    a,dm,bb = diam(rd, m, d, 'LeftCam', gid)
    print(f'STOCK LeftCam fovy={m.cam_fovy[0]:.2f} d={dist}m area={a}px diam={dm:.2f}px bbox={bb}')
# stock render + save
d.qpos[qadr:qadr+3] = (ROBOT_X+3.0, 0.0, 0.60); mujoco.mj_forward(m,d)
img,_ = ball_mask(rd, m, d, 'LeftCam', gid, 'rgb')
iio.imwrite('/tmp/va_recon.png', img)
rd.close()

def quat_from_xyaxes(xa, ya):
    x = np.asarray(xa,float); y = np.asarray(ya,float); z = np.cross(x,y)
    R = np.stack([x,y,z], axis=1)          # columns = camera axes in parent frame
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, R.reshape(-1))
    return q

def build_custom(pos, xa, ya, fovy):
    spec = mujoco.MjSpec.from_file(XML)
    cam = spec.body('base').add_camera()
    cam.name = 'VACam'
    cam.pos = np.asarray(pos, float)
    cam.quat = quat_from_xyaxes(xa, ya)
    cam.fovy = float(fovy)
    return spec.compile()

C,S = np.cos(np.radians(10)), np.sin(np.radians(10))
CAM_POS = (0.0, -0.24, 0.52)
CAM_X = (-1,0,0); CAM_Y = (0,S,C)
CAM_FOVY = 26.0
m2 = build_custom(CAM_POS, CAM_X, CAM_Y, CAM_FOVY)
d2 = mujoco.MjData(m2)
cid = mujoco.mj_name2id(m2, mujoco.mjtObj.mjOBJ_CAMERA, 'VACam')
gid2 = mujoco.mj_name2id(m2, mujoco.mjtObj.mjOBJ_GEOM, 'ball')
qadr2 = m2.jnt_qposadr[mujoco.mj_name2id(m2, mujoco.mjtObj.mjOBJ_JOINT,'ball_free')]
print('custom ncam', m2.ncam, names := [mujoco.mj_id2name(m2,mujoco.mjtObj.mjOBJ_CAMERA,i) for i in range(m2.ncam)])
print('VACam world pos', m2.cam_pos[cid].round(4), 'fovy', m2.cam_fovy[cid])
print('VACam world xpos/xmat\n', d2.cam_xpos[cid].round(4), '\n', d2.cam_xmat[cid].reshape(3,3).round(4))
r2 = mujoco.Renderer(m2, H, W)
for dist in (2.0,3.0,5.0):
    for z,label in ((0.60,'z0.60'),(1.60,'z1.60'),(2.30,'z2.30')):
        d2.qpos[qadr2:qadr2+3] = (ROBOT_X+dist, 0.0, z)
        mujoco.mj_forward(m2,d2)
        a,dm,bb = diam(r2, m2, d2, 'VACam', gid2)
        print(f'CUSTOM d={dist}m {label} area={a}px diam={dm:.2f}px bbox={bb}')
d2.qpos[qadr2:qadr2+3] = (ROBOT_X+3.0, 0.0, 0.60); mujoco.mj_forward(m2,d2)
img2,_ = ball_mask(r2, m2, d2, 'VACam', gid2, 'rgb')
iio.imwrite('/tmp/va_recon_custom.png', img2)
t0=time.perf_counter()
for _ in range(50):
    r2.update_scene(d2, camera='VACam'); r2.render()
print('custom per-frame 256x192', (time.perf_counter()-t0)/50*1000, 'ms')
r2.close()
