"""Render recorded rollout states through the in-memory VACam; measure visibility."""
import sys, math, time
from pathlib import Path
import numpy as np, mujoco, torch
import imageio.v3 as iio
REPO=Path('/home/yangg/data/tennis_robot'); sys.path.insert(0,str(REPO))
XML=str(REPO/'assets/tennis_catch_wheel/scene_wheel.xml')
W,H=256,192
C,S=math.cos(math.radians(10)), math.sin(math.radians(10))
def quat_xy(xa,ya):
    x=np.asarray(xa,float); y=np.asarray(ya,float); z=np.cross(x,y)
    R=np.stack([x,y,z],1); q=np.zeros(4); mujoco.mju_mat2Quat(q,R.reshape(-1)); return q
spec=mujoco.MjSpec.from_file(XML)
cam=spec.body('base').add_camera(); cam.name='VACam'
cam.pos=np.array([0.0,-0.24,0.52]); cam.fovy=26.0; cam.quat=quat_xy((-1,0,0),(0,S,C))
m=spec.compile(); d=mujoco.MjData(m)
gid=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_GEOM,'ball')
NQ,NV=m.nq,m.nv
Z=np.load('/tmp/va_recon_rollout.npz')
snap,act,ball,serve=Z['snap'],Z['act'],Z['ball'],Z['serve']
T,N,_=snap.shape
print('loaded', snap.shape, 'serves', serve.tolist())

def apply_row(S,row):
    d.qpos[:]=S[row,1:1+NQ]; d.qvel[:]=S[row,1+NQ:]; mujoco.mj_forward(m,d)

r=mujoco.Renderer(m,H,W)
def ball_px():
    r.enable_segmentation_rendering(); r.update_scene(d,camera='VACam'); seg=r.render()
    mask=seg[:,:,0]==gid; r.disable_segmentation_rendering()
    return int(mask.sum()), 2*math.sqrt(mask.sum()/math.pi)

# ball relative distance from camera, per step, per row (camera at base + (0.24 fwd?))
# camera world pos: base pos + R*(0,-0.24,0.52)
def cam_world(pos,quat):
    w,x,y,z=quat; R=np.array([
      [1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],
      [2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],
      [2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])
    return pos+R@np.array([0.0,-0.24,0.52])

rows_stat={}
inview=0; tot=0
for row in range(N):
    vis=[]
    for k in range(0,T,4):
        if snap[k,row,0]==0 and k>0: break
        apply_row(snap[k],row)
        pos=snap[k,row,1:4]; quat=snap[k,row,4:8]
        cp=cam_world(pos,quat)
        b=ball[k,row]; dist=float(np.linalg.norm(b-cp))
        area,dia=ball_px()
        vis.append((k,dist,area,dia))
    arr=np.array(vis)
    rows_stat[row]=arr
    near=arr[(arr[:,1]>1.5)&(arr[:,1]<3.5)]
    print(f'row {row} serve {serve[row]}: steps {len(arr)}  near-approach(1.5-3.5m) frames {len(near)}  '
          f'in-frame {int((near[:,2]>0).sum())}  median px {np.median(near[near[:,2]>0,3]) if (near[:,2]>0).any() else 0:.2f}'
          f'  min px {near[near[:,2]>0,3].min() if (near[:,2]>0).any() else 0:.1f}')

# save 3 frames from row 3 (a real serve) at the moment the ball is ~3 m out
row=3; arr=rows_stat[row]
k=int(arr[np.abs(arr[:,1]-3.0).argmin(),0])
apply_row(snap[k],row); r.update_scene(d,camera='VACam'); iio.imwrite('/tmp/va_recon_custom.png', r.render())
apply_row(snap[k],row); iio.imwrite('/tmp/va_recon_below.png', r.render()) if False else None
print('saved /tmp/va_recon_custom.png at step', k, 'ball-cam dist', arr[np.abs(arr[:,1]-3.0).argmin(),1])

# timing over the full dump
t0=time.perf_counter(); nf=0
for k in range(0,T,2):
    apply_row(snap[k],0); r.update_scene(d,camera='VACam'); r.render(); nf+=1
dt=time.perf_counter()-t0
print(f'render+apply {nf} frames in {dt:.2f}s = {dt/nf*1000:.2f} ms/frame')
# --- per-step visibility during approach (every control step, all rows) ---
tot=inview=0; px_at_3=[]
for row in range(N):
    for k in range(T):
        if k>0 and snap[k,row,0]==0: continue
        apply_row(snap[k],row)
        pos=snap[k,row,1:4]; quat=snap[k,row,4:8]; cp=cam_world(pos,quat)
        dist=float(np.linalg.norm(ball[k,row]-cp))
        if 1.5<=dist<=4.0:
            tot+=1; area,dia=ball_px()
            inview+=int(area>0)
            if abs(dist-3.0)<0.15: px_at_3.append(dia)
print(f'per-step approach (1.5-4m): {inview}/{tot} frames in-frame, '
      f'{100*inview/tot:.0f}%,  px-at-3m n={len(px_at_3)} min {min(px_at_3):.1f} median {np.median(px_at_3):.1f}')
r.close()
