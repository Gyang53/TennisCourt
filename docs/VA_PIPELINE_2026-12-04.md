# VA 接球链路：谁在学习、谁不是（2026-12-04）

> 本文回答一个容易混淆的问题：`va_sim/` 里 79.7% 的接球到底是不是"视觉强化学习 / 端到端 VA 策略"。
> **答案：不是。** 79.7% 那条链路没有学习成分（手写检测 + 双目几何 + 弹道滤波 + 解析控制）。
> 真正的端到端 VA 策略是另几条 checkpoint，同池成绩 7.8–15.6%，且是**行为克隆**而非 RL。

## 1. 三条路线的界定

| 路线 | 输入 → 输出 | 学习方式 | 在仓库哪里 | 同池成绩（r0.5、64 局） |
|---|---|---|---|---|
| **端到端 VA（BC）** | 相机帧 + 12 维本体 → 3 维轮速 | 行为克隆（MSE 对教师动作） | `va_sim/model.py` `train_va.py` | 16–20：10/64；12–16：5/64 |
| **感知前端 + 模型控制**（本次 79.7%） | 双目帧 → 球 3D → 拦截点 → PD | **无学习**（阈值/几何/EKF/PD） | `va_sim/detect.py` `eval_va.py` | 16–20：41/64；12–16：51/64 |
| **RL**（PPO / SAC） | 61 维状态（**不含像素**）→ 动作 | 强化学习 | `train/train_catch.py`、UniLab SAC 配置（`unilab_conf/sac/task/tc_*`） | 不在本 harness，见 `docs/RESULTS_*` |

判断依据：`va_sim/train_va.py` 的 loss 只有 `MSE(pred_action, teacher_action)` 与可选的拦截点/球状态 L1，
没有奖励、没有 rollout、没有价值函数；`va_sim/eval_va.py --stereo` 的 `StereoSource` 里没有任何网络权重。

## 2. 本次实测（同一发球池 pool_seed 3000..3007、cfg_seed 0、r0.5、8×8=64 局冷启动）

| 策略 | 12–16 m/s | 16–20 m/s | 备注 |
|---|---|---|---|
| 教师（特权球状态 + 解析 PD） | 64/64 | 64/64 | 控制上限 |
| **立体检测 + 弹道 EKF + 解析 PD** | **51/64 = 79.7%** | **41/64 = 64.1%** | 无学习、无特权状态 |
| 端到端动作头（BC） | 5/64 = 7.8% | 10/64 = 15.6% | 像素 → 轮速 |
| 拦截点头 + PD（BC，4 epoch） | — | 0/64 | 会退化成"预测自己在哪" |
| 球状态头 + PD（BC，6 epoch） | 0/32 | 1/64 | 球状态误差 0.29–0.48 m |

感知误差（本次，64 局平均，诊断用）：立体估计 vs 真值 **中位 1.7 cm / p90 5.1–5.8 cm**；
按距离 0–8 m 1.5 cm、8–15 m 1.4 cm、15–30 m 2.5 cm。对比端到端球状态头的 0.29–0.48 m —— 差一个量级。

## 3. 为什么手写前端能赢（三个可复用的结论）

1. **单目球径测距不可用**：1080p、f=2339 px 下球径 7.8 px@20 m；实测球径反演距离偏 +20~60%
   （阈值切边 + 运动模糊），2–4 px 的 blob 无法支撑 cm 级深度。
2. **0.6 m 基线就够**：双目视差 1 px ⇒ 0.29 m@20 m、0.07@10 m、0.018@5 m；再经 EKF 多帧平滑，
   位置误差落到 1.7 cm。相机装在底座前缘 x=±0.30、y=−0.28、z=0.75（前唇之上），光轴平行（已校正）。
3. **滤波必须用弹道模型**：第一版"常速 KF + 重力"只接住 1/16（`cage_min` 0.09 m）——位置对、**速度被阻力偏置**；
   预测换成仓库拟合的 drag+重力模型（`online_teacher.advance`，数值 Jacobian）后同一批 12/16。
   末端 5 cm 的残差就是这一步吃掉的。

## 4. 代码地图

| 文件 | 作用 |
|---|---|
| `va_sim/detect.py` | 颜色阈值 + 强度加权亚像素质心；`triangulate`；`BallTracker`（弹道 EKF）；相机内外参常量 |
| `va_sim/eval_va.py` | `StereoCam`（两台 1080p）、`StereoSource`（检测→EKF→`predict_targets`→`drive_target`）、`--stereo`；`--serve-speed` |
| `eval/online_teacher.py` | `predict_targets`（弹道外推找第一个可达穿越点）、`_teacher_action`（PD）——被上面复用 |
| `va_sim/goals.py` | 从 12 维 obs 精确重建教师每步拦截点（BC 训练的标签，\|Δaction\|=0） |
| `va_sim/model.py` / `train_va.py` | 端到端 VA 网络（BC）；可选 goal/ball 头、`--far-pool`、`--ball-mask`、`--freeze-trunk` |
| `va_sim/view_va.py` | MuJoCo 实时窗口；`--stereo` 走检测器，`--ckpt` 走学习策略 |

## 5. 复现

```bash
PY=/home/yangg/data/miniforge3/envs/ms/bin/python
export PYTHONNOUSERSITE=1 MUJOCO_GL=egl
cd ~/data/tennis_robot

# 感知前端（无学习）
$PY va_sim/eval_va.py --stereo --serve-speed 12 16 --radius 0.5 --label stereo_r05_slow
$PY va_sim/eval_va.py --stereo --radius 0.5 --label stereo_r05_fast

# 端到端 VA（BC，对照）
$PY va_sim/eval_va.py --ckpt va_sim/runs/train_r05_slow/va.pt --control action \
    --serve-speed 12 16 --radius 0.5 --label action_r05_slow
$PY va_sim/eval_va.py --ckpt va_sim/runs/train_r05_far2/va.pt --control action \
    --radius 0.5 --label far_at_slow --serve-speed 12 16

# 实时看
DISPLAY=:0 MUJOCO_GL=glfw $PY va_sim/view_va.py --stereo --episodes 20 --serve-speed 12 16 --speed 0.6
DISPLAY=:0 MUJOCO_GL=glfw $PY va_sim/view_va.py --ckpt va_sim/runs/train_r05_far2/va.pt --episodes 20 --speed 0.6
```

结果 JSON：`va_sim/runs/eval_stereo_r05_slow.json`、`eval_stereo_r05_fast.json`、
`eval_action_r05_slow.json`、`eval_far_at_slow.json`、`eval_teacher_r05*.json`。

## 6. 已知限制与下一步

1. **末端 5 cm**：16–20 的 23 次失误里 21 次跑满 200 步、`cage_min` 中位 0.05 m。
   属伺服/时序（`ARRIVE_LEAD`、增益、末段重瞄准），不是感知。
2. **颜色阈值只在该仿真成立**：真实球面高光、场地黄色线条、光照变化都会破坏。
   真实部署应替换 `detect.blob` 为一个小检测网络（输入 1080p 帧，输出球心 + 置信度），
   `BallTracker`/`predict_targets`/`drive_target` 不需要改。
3. **标定**：真机需外参（两台相机的 R、t）与基线；本文的 0.6 m 是仿真安装位，真机按车宽取 0.4–0.6 m 并重新标定。
4. **帧率**：仿真里相机/检测/控制同频 **50 Hz**（`ctrl_dt: 0.02`，`tc_catch_wheel_narrow/base.yaml:20`，
   每个控制步渲染一帧、检测一帧）。真机相机 60 FPS：`BallTracker` 用真实帧间隔预测，
   每控制步 1.2 次观测，
   `dt=1/60` 即可，代码无需改动；帧率越高速度估计越好。
5. **若要真的"视觉 RL"**：需要把像素接进 RL（例如 UniLab SAC 的视觉 encoder + 特权状态蒸馏），
   目前仓库里没有这条链路；现有 RL 全部是 61 维状态输入。

## 7. 视觉 RL 链路（2026-12-04 新增）

前 6 节是"感知前端 + 解析控制"。本节是**真 · 视觉 RL**：策略网络直接吃相机帧，用任务的
`CatchReward` 做 PPO，不模仿任何教师动作。

### 结构（`va_sim/train_vrl.py`）

| 项 | 值 |
|---|---|
| 观测 | `pixels`：VACam 192×256 × T=4 帧（4× max-pool 后 48×64，12 通道）+ 12 维本体；`track`：6 维球状态（特权，消融） |
| 动作 | 3 维 tanh-Gaussian，环境契约 [-1,1] |
| 奖励 | 任务自带 `CatchReward`（距离势 + 穿越奖励 + 接住 +1 + goal_pull 0.3 + 出界/倒计时罚） |
| 算法 | PPO：γ0.99、λ0.95、clip0.2、4 epoch、minibatch 256、lr 3e-4、GAE |
| 规模 | 16–32 envs × 128–256 步/轮；~500 env-step/s（含 EGL 渲染） |
| 评测 | `va_sim/eval_va.py --vrl <ckpt>`（与教师/BC 完全同一个冷启动 harness） |

### 实测（12–16 档、r0.5）

| 策略 | 训练规模 | 训练内接球 | 冷启动 64 局 |
|---|---|---|---|
| 视觉 RL（pixels，纯 RL） | 16 envs × 100 iter ≈ 0.2 M 步 | 3/1398 = 0.2% | **1/64 = 1.6%** |
| 视觉 RL（pixels + 远场 + 教师正则，最终） | 0.97 M 步（2 h） | 累计 49.1% | **56/64 = 87.5%** |
| 视觉 RL（track，特权球状态） | 32 envs × 44 iter ≈ 0.36 M 步 | 0/2522 | **0/64** |
| **视觉 RL + 教师正则（`--bc-weight 2.0`）** | 16 envs × 60 iter ≈ 0.13 M 步 | **96/811 = 11.8%** | **13/64 = 20.3%** |
| 参考：教师 | — | — | 64/64 |
| 参考：立体检测 + 解析 PD | — | — | 51/64 |

**教师正则**：每步额外算 `MSE(mean action, 教师 PD 动作)`（教师用特权状态，策略只看像素）
并加进 PPO loss。它把探索问题绕开：训练内接球 0.2% → 11.8%，冷启动 1.6% → 20.3%；
分层 `|y|<1.5` 38.9%、1.5–3 13.3%、≥3 12.5% —— 大横向仍学不动（同 BC 的瓶颈）。
同一档位下仍低于立体检测 + 解析 PD（79.7%），差距全部在感知（近场相机只看得到最后 0.5 s）。

**奖励通路已核对**：把教师动作直接喂进同一环境，单局回报 **+1.20**（接住 +1 + 塑形），
随机策略约 −0.05。所以信号存在，差的是样本量与调参，不是接线。

### 两个已修的实现坑

1. **动作设备**：UniLab 的 mujoco 后端是 CPU env，动作张量必须 `.to(env.device)`，
   否则 `TorchEnv action device must be cpu`。
2. **初始噪声**：`log_std=0`（σ=1）在 50 Hz 下等于全幅随机轮速，势能塑形被噪声平均掉、
   价值函数塌到均值（实测熵钉在 4.3、1400 局 0.2%）。改成 σ≈0.13 后奖励/步由负转正（+0.0008）。

### 远场观测进策略（`--far`，2026-12-04）

观测加一路窄视场远场带：`FarCam` 720p（f=1559 px，球 5.2 px@20 m）→ 裁带 294..720 →
2× 池化存 213×640 → 策略内 3→16→32 ch 卷积 + (6,12) avg/max 读出（模型 5.2 M 参数）。
远场按 `--far-every 2` 缓存（早期弹道每步只动 ~0.3 m）。

| 配置 | 吞吐 | 训练量 | 冷启动 |
|---|---|---|---|
| 近场 only + 教师正则 | ~315 env-step/s | 0.13 M | 13/64 = 20.3% |
| 近场 + 远场 + 教师正则（720×1280，隔 2 步） | ~91 env-step/s | 0.025 M（仅 12 轮） | 13/64 = 20.3% |
| 近场 + 远场（720×960，隔 3 步，B 方案）— 中期 | ~140 env-step/s | 0.25 M | 23/32 = 71.9% |
| **近场 + 远场（720×960，隔 3 步）— 最终（2 h，473 轮）** | ~140 env-step/s | **0.97 M** | **56/64 = 87.5%** |

**结论：远场把视觉 RL 推过了所有感知前端。** 2 小时 / 0.97 M env-step 的最终 checkpoint
冷启动 **56/64 = 87.5%**（|y|<1.5: 83.3%、1.5–3: 86.7%、≥3: 93.8%），
比近场 only（20.3%）高 4.3 倍，也超过立体检测 + 解析 PD（79.7%），距教师（100%）还差 12 个点。
8 次失误里 6 次跑满 200 步、`cage_min` 中位 0.05 m —— 与解析管线同一个末端 5 cm 残差。

注意训练日志里的"接球率"是**累计平均**（含早期差策略，终点 49.1%），不是当前策略水平；
判断策略必须用冷启动评测。

工程约束：远场卷积激活使 minibatch 必须 32–64（256 会 OOM，8 GB 显存）；渲染是吞吐瓶颈（见上表）。

### 差距分析与下一步

现有 RL 预算 0.3–0.7 M env-step；仓库里跑通的 SAC 是 512 envs × 上万轮（差 2–3 个数量级）。
要让视觉 RL 有竞争力：

1. **规模**：物理用 mjwarp（GPU）跑 128–512 envs，渲染按需（每 k 步一张）或降分辨率；
   当前 500 env-step/s（EGL 渲染占大头），0.13–0.7 M 步只够"从先验起步"；
2. **奖励归一化**（running mean/std）+ 优势归一化已在用，但 1e-3 量级的塑形需要 scale 放大；
3. **BC 热启动**：`--init` 已接，先把近场 CNN + 动作头从 `runs/train_r05_slow/va.pt` 灌进去再 PPO；
4. **课程**：radius 0 → 0.5、speed 10–12 → 12–16；
5. 感知侧仍建议保留 `--obs pixels` + 远场缩略图，否则球只在最后 0.5 s 可见。

## 8. 一句话

本次提升（7.8%→79.7%、15.6%→64.1%）来自**把感知做成前端**（双目 + 弹道滤波）并**复用解析控制**，
不是来自学习；端到端 VA 仍是 BC 训练，且在同池上明显落后。要做"视觉 RL"，得另建训练链路。
