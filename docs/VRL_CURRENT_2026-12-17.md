# VRL v2 当前逻辑与训练方案（2026-12-17）

本文记录 Thor 上 `vrl_v2_thor_hl8046_resid` 这一轮训练所用的**纯视觉 VRL v2 逻辑、末端残差修复项、训练超参和产物路径**。本地代码与 Thor 运行代码已逐文件核对。

## 1. 确认：当前是纯视觉策略（actor 不读取特权球状态）

结论：**是。** actor 只接收相机像素 + 6 维机器人本体状态；12 维特权状态只用于训练期 critic / 辅助监督 / 教师 BC 标签，不进入 actor。

证据：

| 位置 | 事实 |
|---|---|
| `va_sim/train_vrl.py` 文件头 | v2 = pure-vision recurrent policy with zero privileged ball state in the actor |
| `VRLPolicyV2.__init__` | `self.state_dim = 6`；`in_proj` 输入为视觉特征 + 6 维 proprio |
| `VRLPolicyV2.step_act` | 防御性截取 `prop_6 = prop[:, :6]` |
| `VRLPolicyV2.step_dist_value` | `prop_6 = priv_12[:, :6]` 进 actor；`priv_12` 只进 `self.critic` |
| `va_sim/eval_va.py` `VRLSource.act` | 注释 `STRICT NO-LEAK: actor only ever receives the 6-d robot proprioception.`，实际传 `state.obs["obs"][:, :6]` |
| checkpoint meta（最新 `ppo.pt` / `ppo_best.pt`） | `arch=v2, state_dim=6, mask_ball_state=True, obs=pixels, stereo=True, stereo_world=False` |

说明：
- 特权 12 维状态（机器人位置/速度/航向 + 球相对位置/速度）仅用于：
  1. 训练期非对称 critic 的价值估计；
  2. 训练期监督辅助头（2D 热图定位 + `ball3d` 预测头，不在推理时喂给 actor）；
  3. 教师 `TeacherSource` 生成 BC prior 动作（仅作为训练标签，推理不读教师）。
- `stereo_world=False`：推理时立体几何特征由**模型自身热图预测**的左右像素坐标 + 本体 yaw 计算，不读仿真真实球位置。
- 因此当前 actor 走的是相机图像 → CNN 热图/视觉特征 → GRU → 3 维轮速，属于视觉检测/端到端视觉策略，不是特权状态策略。

## 2. 当前 VRL 逻辑

### 2.1 输入与网络
- 近场相机 `VACam`：384×512，6 通道 `[cur-0.5, cur-prev]`（帧差）。
- 双目带 `FastStereoCam`：渲染 729×972，裁剪 rows 112..616 → 2×504×972 band；左右各 6 通道 `[cur-0.5, cur-prev]`；HL8046 参数：FOVY 57.1°，基线 0.60 m，相机 pitch 10°。
- 编码器：`near_enc` + 共享 `stereo_enc`，`CamEncoder` = GroupNorm CNN + top-k 空间读出（13 维/路）+ 2D 球热图。
- 立体几何特征（6 维）：视差/深度、归一化像素坐标、视差一致性等；`stereo_world=False` 时不额外加入 base-frame 3D 坐标。
- 融合向量：`vis`（3×13 + 6 = 45）+ `prop_6`（x/y 位置、速度、sin/cos yaw）→ MLP → GRU(256) → `out_norm` → actor mean（tanh，3 维动作）+ 可学习 `log_std`。
- 训练期辅助头：2D 热图定位损失（focus/coord smooth L1）；ball3d 辅助头从 GRU 预测球 3D 位置/速度。

### 2.2 奖励 / 教师 / 末端残差修复
- 环境任务：`tc_catch_wheel_narrow/mjwarp`，12–16 m/s，radius 0.5，r0.5 周期；动作驱动 3 维归一化轮速，envelope vmax `[4.0, 5.5, 3.0]`、accel `[5.0, 8.0]`。
- 奖励 `CatchReward`（`catch_tasks/manager_terms.py`）：
  - 水平球-机器人距离 potential（0.25）、CATCH_Z 交叉奖励（0.8）、入框 catch_reward（1.0）、out penalty（0.5）、facing/yaw 项、`goal_pull=0.3`、**`miss_penalty=0.5`（新加）**。
- 教师/BC prior（`eval_va.TeacherSource`）：
  - `TeacherSource.act` 现在传**机器人实时位置** `origin=rpos[:, :2]` 给 `predict_targets`（修复原先按 HOME 判断可达性导致的后段目标锁死）；
  - `TeacherSource.after_step` 在 episode 结束清 `goal_valid/goal_t`（避免跨局复用旧目标）；
  - 教师动作只作为训练期 BC/DAgger 目标，不参与 actor 推理。
- **末端 BC 加权修复**：
  - `va_sim/train_vrl.py` 新增 `--terminal-time 1.5`；
  - 用教师剩余飞行时间 `teacher.goal_t - teacher.age`（无效为 `inf`）线性加权：
    `w_bc = 1 + (terminal_bc_mult - 1) * clamp(1 - t_rem / terminal_time, 0, 1)`；
  - 本轮用 `--terminal-bc-mult 4.0 --terminal-time 1.5 --bc-weight 8.0 --bc-p2-mult 1.0`，覆盖进框前约 0.5–1.5 s 的末端区间（此前 `--terminal-dist 1.5m` 只在最后约 0.1 s 生效，是未覆盖停顿窗口的 bug）。
- GAE：`gamma=0.995, lam=0.99`（延长末段 credit assignment horizon）。

### 2.3 域随机化
- `--bg-dr`：程序化贴图背景 DR，seed 11，`groups=4`；`va_sim/dr_bg.py` 已修复可见墙：`opp_wall_low/high` 绑定 `wall_far_low/high_mat` 并直接由 DR 更新位置/尺寸/纹理，不再被固定墙遮挡。
- `--dr`：cam pose/light/geom 颜色 DR，seed 7，strength 1.0；
- `--photo-aug`：GPU 侧 `photo_augment_chunk`（gain/bias/noise）在 P2 生效（修复原先只 P1 生效）；
- `va_sim/dr.py` 新增 `photometric` 开关，训练在 `--photo-aug` 时跳过 CPU 端重复 `perturb`（原先单帧 22.8 ms，单轮约消耗 55 s CPU；关闭后单轮从 ~116 s 降到 ~52 s，GPU 平均利用率从 22.6% 提到 69%）。`dr.apply` 的相机/光照/几何颜色 DR 保留。

### 2.4 训练代码框架

#### 文件与职责

| 文件 | 职责 |
|---|---|
| `va_sim/train_vrl.py` | 主入口 `main()` → `_train_v2(args, ev)`；包含 `CamEncoder`、`VRLPolicyV2`、`build_vrl_policy`、`compute_gae`、`heatmap_loc_loss`、`photo_augment_chunk`、`_project_targets`；同时保留 legacy `VRLPolicy` / `_train_v1` |
| `va_sim/eval_va.py` | 训练被当作 `import eval_va as ev` 使用：`build_cfg()` / `make_env()` 构造 UniLab 环境；`VACam` / `FastStereoCam` 渲染相机；`TeacherSource` 提供教师 BC 目标；`VRLSource` 用于评估/回放加载 checkpoint；也包含实际评测 CLI |
| `va_sim/dr_bg.py` | `DynamicBgDR`：程序化背景贴图 + 墙色/墙位随机化（`opp_wall_low/high`） |
| `va_sim/dr.py` | `DomainRand`：相机位姿、光照、几何/颜色 DR，`photometric` 开关控制是否做 CPU 光度扰动 |
| `va_sim/dr_phys.py` | 可选物理 DR（本轮未启用 `--dr-phys`） |
| `catch_tasks/manager_terms.py` | UniLab manager terms：`CatchReward` 等奖励项、事件/终止项、`miss_penalty` |
| `catch_tasks/__init__.py` | 注册 `MecanumCatchWheel` 等环境名 |
| `unilab_conf/sac/task/tc_catch_wheel_narrow/{base,mjwarp}.yaml` | 任务配置：`task_name`、动作空间 `WheelDriveActionCfg`、奖励/观测/终止/事件项和 `tc_catch_wheel_narrow/mjwarp` 入口 |
| `va_sim/view_va.py` | 本地 GUI 回放/查看 VRL checkpoint |

#### 训练主流程（`_train_v2`）

```text
main()
 └─ 解析 argparse（--arch v2 --backend mjwarp --stereo ...）
     └─ _train_v2(args, eval_va)
         ├─ build_cfg(seed, radius, serve_speed, backend)   # tc_catch_wheel_narrow/mjwarp
         ├─ make_env(cfg, override, num_envs=24)            # UniLab mjwarp GPU physics
         ├─ DynamicBgDR + DomainRand                        # --bg-dr --dr
         ├─ VACam(384×512) + FastStereoCam(729×972 -> 2×504×972)
         ├─ TeacherSource(act_cfg)                          # BC / terminal 权重
         ├─ VRLPolicyV2(meta) + optional --init 热启动权重
         └─ Adam(lr=1e-4, eps=1e-5)
             └─ for it in range(400):
                 ├─ 每轮 resample bg_dr / dr，并清 has_prev（避免跨 DR 差分）
                 ├─ P1/P2 判定（本轮 --bc-warmup-iters 0 → it=0 起就是 P2）
                 ├─ Rollout：64 steps × 24 envs
                 │   ├─ 每步：snapshot → VACam + FastStereoCam 渲染
                 │   ├─ 构造 6ch 帧差 [cur-0.5, cur-prev]（近场 + 双目）
                 │   ├─ 训练期 GT 投影到归一化像素坐标（只用于 aux 标签）
                 │   ├─ policy.step_dist_value(near, stereo, priv_12, h_gru)
                 │   │   ├─ actor 只用视觉 + priv_12[:, :6]
                 │   │   ├─ critic 用 priv_12（训练期）
                 │   │   └─ sample action → env.step
                 │   ├─ teacher.act(...) 生成 prior 和 terminal 权重
                 │   ├─ 记录 priv/action/logp/value/reward/done/prior/term_w
                 │   ├─ done 行手动 env.reset、清零 h_gru[:, row]、清 teacher 状态
                 │   └─ 累计 caught/played 与 stu_caught/stu_played
                 ├─ 最后一步 bootstrap value → compute_gae(γ, λ)
                 │   adv = (adv - mean) / (std + 1e-8)
                 ├─ PPO/BPTT 更新：chunks=(time_chunk=32) × (env_slice=6)
                 │   for epoch in 5:
                 │     for minibatch group (grad_accum=4):
                 │       H2D 传 uint8 帧 → 拼序列 → GPU photo_augment_chunk
                 │       eval_sequence() 沿时间展开 GRU（按 done_prev 重置 h）
                 │       loss = PPO + 0.5*value_MSE - entropy + BC + ball3d + aux
                 │       backward；clip_grad_norm_(0.5) → Adam.step()
                 │     mean_kl > 1.5*target_kl(0.05) → 提前结束剩余 epoch
                 ├─ 每轮记录 metrics / 每5轮打印 / 每10轮存 ppo.pt + ppo_iterNNNN.pt
                 ├─ P2 滚动 20 轮（至少 50 局）刷新 ppo_best.pt
                 └─ 结束写 metrics.json，关闭 camera/env
```

#### 关键实现约束

- **纯视觉隔离**：rollout 里 `priv_12` 只把前 6 维传给 actor；`eval_sequence` 中 `prop_6 = prop_6_seq[..., :6]`；critic 用 detached GRU 输出 + `priv_12`，不影响 actor 输入。
- **环境 reset**：`env.step` 后对 `ended` 行显式调用 `env.reset(ids)`；GRU hidden 清零、帧差前帧标记为无效、far/stereo 前帧状态重置；teacher 状态清空；避免跨 episode 泄漏。
- **数据缓冲**：CPU 上以 `uint8` 存帧（近场 `(S,N,3,384,512)`，双目 `(S,N,3,504,972)`），训练 minibatch 时才做 H2D 和 float 归一化，节省显存。
- **BPTT 状态**：rollout 在每个 time-chunk 起点缓存 `h_chunk_inits`；更新时每个 chunk 以对应的 detached hidden 初始化，chunk 内按 `done_prev` 重置 hidden；不跨 chunk 反传。
- **Phase 1/2**：
  - P1（`bc_warmup_iters > 0`）：`pg_weight=0`、teacher DAgger 概率 `beta` 从 0.5 衰减，`bc_mult=1`，可选 teacher 动作执行；
  - P2（本轮全程）：`pg_weight=1`、`bc_mult=--bc-p2-mult=1.0`、entropy 生效、标准 PPO；
  - 本轮 `--bc-warmup-iters 0`，所以从 iter 0 直接 P2。
- **loss 公式**：
  ```text
  loss = pg_weight * PPO_clip(ratio, adv)
       + 0.5 * MSE(value, return)
       - entropy_coef * entropy
       + (bc_mult * bc_weight) * mean_over_steps( MSE(mu_action, teacher_prior) * terminal_weight )
       + ball3d_weight * SmoothL1(aux_ball3d, priv_ball6, beta=0.1)
       + aux_weight * (heatmap_focal + coord_smooth_l1)
  ```
  本轮：`bc_weight=8.0`、`bc_mult=1.0`、`terminal_bc_mult=4.0`、`terminal_time=1.5`、`aux_weight=2.0`、`ball3d_weight=2.0`。
- **checkpoint**：保存 `{"model": state_dict, "meta": meta}`；`meta` 记录 `arch/T/H/W/state_dim=6/mask_ball_state=True/action_dim=3/obs/stereo/stereo_world/far/stereo_render/stereo_crop/stereo_h/stereo_w/stereo_baseline/stereo_fovy/cam_pitch_deg/cam_xy/grad_ckpt/serve_speed/radius/task/backend` 等；`ppo_best.pt` 只在 P2 滚动窗口 ≥50 局且超过历史最优时保存。
- **训练日志指标**：`stu_caught/stu_played`、`pg`、`kl`、`bc`、`aux`、`b3d_m`、`near_px`、`sl_px/sr_px`、`st_m`（立体深度误差）、`vis(+/-)`、`ent`、单轮耗时；`metrics.json` 保存每轮 history。

### 2.5 VRL v2 模型结构（`VRLPolicyV2`）

#### 总体结构

```text
near RGB frame (3,384,512) ──┐
prev near frame ─────────────┴─► 6ch [cur-0.5, cur-prev] ─► near_enc (CamEncoder) ─► 13-d + heat
stereo L (3,504,972) ────────┐
prev L ──────────────────────┴─► 6ch ─► stereo_enc (CamEncoder) ─► 13-d + heat(u_l,v_l,vis_l)
stereo R (3,504,972) ────────┐
prev R ──────────────────────┴─► 6ch ─► stereo_enc (共享权重) ─► 13-d + heat(u_r,v_r,vis_r)
                                                       │
                              _stereo_geom_features(u_l,v_l,vis_l,u_r,v_r,vis_r)
                                                       │
                                            6-d stereo geometry*（stereo_world=False 时 6-d）
                                                       │
vis = [near13, L13, R13, geom6] (45-d)                 │
prop_6 = [x, y, vx, vy, sin(yaw), cos(yaw)]             │
        └──────────────────┬───────────────────────────┘
                           ▼
   in_proj: Linear(in_dim→128) + LayerNorm + SiLU
                           ▼
                GRU(input=128, hidden=256)
                           ▼
                   out_norm: LayerNorm(256)
             ┌─────────────┴──────────────────┐
             ▼                                ▼
   actor mean: Linear(256→3), tanh       aux_ball3d: Linear(256→6)  [训练期]
   log_std: Parameter(3), init=-2.0      critic: Linear(256+12→256) [训练期]
             │                                      └─ Linear(256→128)→Linear(128→1)
             ▼
   Gaussian(μ, σ=exp(log_std)) → 采样并 clamp[-1,1]
   推理确定性：action = tanh(mean)
```

`in_dim`（stereo 模式）：
- `stereo_world=False`：`13*3 + 6 + 6 = 51`
- `stereo_world=True`：`13*3 + 9 + 6 = 54`（当前未启用）

#### `CamEncoder`（每路视觉编码器，`OUT_DIM=13`）

输入：`(B, 6, H, W)`，6 通道 = `[RGB_cur - 0.5, RGB_cur - RGB_prev]`。

```text
Conv2d(6→24, k3,s2,p1) → GroupNorm(4,24) → SiLU
Conv2d(24→48, k3,s2,p1) → GroupNorm(8,48) → SiLU
Conv2d(48→48, k3,s1,p1) → GroupNorm(8,48) → SiLU
Conv2d(48→32, k3,s1,p1) → GroupNorm(8,32) → SiLU
    ↓ 特征图 (B,32,gh,gw)，gh/gw = 输入 / 4
ball_head: Conv2d(32→1, k1)   # logits；初始 std=0.01, bias=-3.0
    ↓
top-k=25 个格点 → softmax 权重 w
u_ball = Σ w_i * grid_u_i
v_ball = Σ w_i * grid_v_i
vis_prob = sigmoid(最大 logit)
std_u, std_v = 加权格点标准差
local_feat = Σ w_i * gather(feat_at_selected, 32-d)
ball_feat = vis_prob * (Linear(32→8)+LayerNorm(8)+SiLU)(local_feat)
vec = [u_ball*vis, v_ball*vis, vis, std_u, std_v, ball_feat(8)]  # 2+1+2+8 = 13-d
```

输出：
- `vec`: `(B,13)`（`u/v` 归一化到 `[-1,1]`，未检测到时可见性概率压低）
- `heat`: `(B,1,gh,gw)`（训练时计算 focal + coord loss）
- `u_ball, v_ball, vis_prob`：`(B,)`（用于立体几何和日志）
- 本轮 `--no-grad-ckpt`：`grad_ckpt=False`，近场单独调用，左右双目拼 batch 一次调用共享 `stereo_enc`。

#### 立体几何特征（`_stereo_geom_features`，当前 6-d）

由模型自身左右热图预测得到 `u_l,v_l,vis_l,u_r,v_r,vis_r`，仅使用相机内参元数据（`stereo_render=729×972`、裁剪起点 `112`、`fovy=57.1°`、`baseline=0.60 m`）：

```text
f_px = raw_h / (2*tan(fovy/2))          # raw_h=729
u_px = (u+1) * (W/2) - 0.5              # W=972
v_px = (v+1) * (H/2) - 0.5 + crop_top   # H=504, crop_top=112
disp = u_l_px - u_r_px
dv   = v_l_px - v_r_px
stereo_valid = vis_l * vis_r * sigmoid((disp-4)*0.5) * exp(-(dv/8)^2)
inv_depth    = clamp(disp,0,350) / (f_px*baseline)
depth_m      = f_px*baseline / max(disp,8)
x_cam = depth_m * (u_mid - raw_w/2) / f_px
y_cam = -depth_m * (v_mid - raw_h/2) / f_px
geom = [stereo_valid,
        inv_depth*stereo_valid,
        (depth_m/20)*stereo_valid,
        (x_cam/5)*stereo_valid,
        (y_cam/5)*stereo_valid,
        clamp(dv/20,-2,2)*vis_l*vis_r]
```

- 当前 `stereo_world=False`：不追加 base-frame 3D 坐标（`(rel_wx, rel_wy, rel_wz)/5`）；全部 6 维都由模型自己的像素预测计算，不读取仿真真实球位置。
- 若未来启用 `--stereo-world-frame`：用 `prop_6` 的 `sin/cos yaw` 和 `cam_pitch_deg=10°`、`cam_xy=(-0.28,0.75)` 把相机坐标转到 base frame，几何特征变 9 维，`in_dim=54`。

#### Actor / 策略头

- `in_proj`: `Linear(51→128) + LayerNorm(128) + SiLU`
- `gru`: `nn.GRU(input_size=128, hidden_size=256)`，hidden 初始化为 0；episode reset 时对应行清零
- `out_norm`: `LayerNorm(256)`
- `mean`: `Linear(256→3)`，输出经 `tanh` 得到动作均值 `μ ∈ [-1,1]^3`
- `log_std`: 可学习 `(3,)`，初始 `-2.0`；分布 `Normal(μ, exp(log_std))`，采样后 clamp 到 `[-1,1]`
- 推理：`step_act(..., deterministic=True)` 返回 `μ`（`tanh(mean(h_out))`）
- 训练：`eval_sequence` 跑 BPTT，计算 `dist`、`values`、`aux["ball3d"]` 和各热图 aux

#### 训练期监督/辅助头（critic/ball3d 不进入推理；`CamEncoder.ball_head` 的热图读出在推理仍用于生成视觉向量）

1. **非对称 critic**：
   - 输入 `[h_out.detach(), priv_12]`（256+12=268 维）
   - `Linear(268→256) + LayerNorm(256) + SiLU → Linear(256→128) + SiLU → Linear(128→1)`
   - 只优化 value MSE，梯度不反传到 actor/GRU（对 `h_out` detach）
2. **ball3d 辅助头**：
   - `Linear(256→6)` 接在 `h_seq` 上，预测特权球状态 `priv_seq[..., 6:12]`
   - 损失 `SmoothL1(beta=0.1)`；日志 `b3d_m = 5 * median(||pred_pos - true_pos||)`（仅诊断，不参与推理）
3. **2D 热图定位 loss**（`heatmap_loc_loss`）：
   - 目标：把球中心投影到归一化图像坐标 `u,v ∈ [-1,1]`，生成高斯目标（`sigma_cells=1.5`）
   - CenterNet 风格 focal loss（正样本权重 5，负样本平方项）+ `2 * SmoothL1(pred_uv, gt_uv, beta=0.05)`（只对可见球）
   - 近场可见深度 `0.25–16 m`，`16–28 m` 用 `ignore_mask` 屏蔽；双目 `0.5–35 m`
   - 近场 loss 权重 1.0，左右双目各 0.5 后求和，再乘 `aux_weight=2.0`
4. **teacher BC prior**（`TeacherSource`）：
   - 输入教师 PD 动作 `prior`，对 actor 均值 `dist.mean` 做 MSE；
   - 每步权重 `w_bc` 由 `terminal_time=1.5` 剩余飞行时间线性放大到 `terminal_bc_mult=4.0`；
   - 本轮 `bc_weight=8.0`，总 BC 项在 loss 中再乘 `bc_p2_mult=1.0`。
5. **光度增强**（`photo_augment_chunk`，非模型头）：
   - 对每个 `(L,B,6,H,W)` minibatch：每 env 随机 RGB gain ∈ [0.70,1.30]、bias ∈ [-0.18,0.18]，亮度噪声 std ∈ [0,0.03]；帧差通道按同 gain 缩放后 clamp；只在训练更新时做，rollout 渲染保持原图。

#### 参数量/输入输出速览

| 模块 | 输入 | 输出 |
|---|---|---|
| `near_enc` | `(B,6,384,512)` | 13-d vec + heat `(B,1,96,128)` |
| `stereo_enc`（共享） | 左右各 `(B,6,504,972)`，拼 batch | 各 13-d vec + heat `(B,1,126,243)` |
| stereo geom | 左右预测 `u,v,vis` + 内参元数据 | 6-d（当前）/ 9-d（stereo_world） |
| actor input | 45-d visual + 6-d proprio | `in_proj` 51→128 |
| GRU | `(L,B,128)` + `h0(1,B,256)` | `(L,B,256)` |
| actor head | 256 | 3 维 `μ` + `log_std(3)` |
| critic | 268（`h_out.detach`+priv12） | 1 维 value |
| ball3d aux | 256 | 6 维球状态预测 |
| `CamEncoder` 热图 | `(B,32,gh,gw)` | 1 通道 logits |

- 模型选择：`build_vrl_policy(meta)` 按 `meta["arch"] == "v2"` 构造 `VRLPolicyV2`；旧 `arch=v1` 的 `VRLPolicy`（stacked RGB + 12-d state，支持 `terminal_head`/`residual`）仅作兼容加载，不在本轮训练路径。
- 推理端 `eval_va.VRLSource` 加载同一 checkpoint（完整 `state_dict` 中包含 critic/aux 参数），但推理只调用 `step_act`，不调用 critic/aux 头，不使用教师和真实球状态。

## 3. Thor 当前训练方案

- 代码位置：Thor `~/data/tennis_robot`（本地同路径仓库已同步；关键文件 MD5 已核对一致）
- 运行目录：`va_sim/runs/vrl_v2_thor_hl8046_resid/`
- 进程：PID `617017`，启动 2026-12-17 19:12:25
- 初始化权重：`va_sim/runs/vrl_v2_thor_hl8046_fix_seg3/ppo_best.pt`（67/67 keys）
- 完整命令（本地副本：`va_sim/runs/vrl_v2_thor_hl8046_resid/cmd.sh`）：

```bash
cd /home/asic/data/tennis_robot
export PATH=/usr/local/cuda/bin:$PATH
export PYTHONNOUSERSITE=1
export MUJOCO_GL=egl
/home/asic/data/envs/vrl/bin/python va_sim/train_vrl.py \
  --arch v2 --backend mjwarp --stereo --no-grad-ckpt --bg-dr --dr --photo-aug \
  --bc-weight 8.0 --bc-p2-mult 1.0 --terminal-bc-mult 4.0 --terminal-time 1.5 \
  --aux-weight 2.0 --ball3d-weight 2.0 --bc-warmup-iters 0 --lr 1e-4 \
  --envs 24 --steps 64 --iters 400 --chunk-len 32 --chunk-envs 6 --epochs 5 --grad-accum 4 \
  --gamma 0.995 --lam 0.99 \
  --timebox 86400 --height 384 --width 512 --stereo-height 729 --stereo-width 972 \
  --radius 0.5 --serve-speed 12 16 --seed 0 --save-every 10 \
  --init va_sim/runs/vrl_v2_thor_hl8046_fix_seg3/ppo_best.pt \
  --out va_sim/runs/vrl_v2_thor_hl8046_resid/ppo.pt
```

- 训练协议：
  - PPO + teacher BC prior（`--bc-warmup-iters 0` → 全程 P2 PPO+BC）
  - 24 envs × 64 steps/iter = 1536 env-steps/iter；chunk_len 32、chunk_envs 6、epochs 5、grad_accum 4
  - Adam lr 1e-4，clip 0.2，target_kl 0.05，entropy 1e-3
  - 每 5 迭代写 log；每 10 迭代存 `ppo_iter*.pt`；滚动 20 iter 最优存 `ppo_best.pt`
  - CPU 侧 `photometric_cpu=False`（日志已确认）；GPU side photo aug 生效。
- 本地已保存的当前 run 文件：
  - `va_sim/runs/vrl_v2_thor_hl8046_resid/cmd.sh`
  - `va_sim/runs/vrl_v2_thor_hl8046_resid/train.log`
  - `va_sim/runs/vrl_v2_thor_hl8046_resid/train.pid`
  - `va_sim/runs/vrl_v2_thor_hl8046_resid/ppo.pt`
  - `va_sim/runs/vrl_v2_thor_hl8046_resid/ppo_best.pt`

## 4. 评测方案

```bash
cd /home/yangg/data/tennis_robot
PYTHONNOUSERSITE=1 MUJOCO_GL=egl /home/yangg/data/miniforge3/envs/ms/bin/python \
  va_sim/eval_va.py --vrl va_sim/runs/vrl_v2_thor_hl8046_resid/ppo_best.pt \
  --scene-file /tmp/va_wall_variants/scene_wall_green.xml \
  --batches 8 --envs 8 --radius 0.5 --serve-speed 12 16 \
  --backend mujoco --label eval_vrl_resid_green
```

- 墙色场景：`/tmp/va_wall_variants/scene_wall_{green,darkgreen,offwhite}.xml`
- 协议：`pool_seed 3000..3007`，每色 64 局，冷启动一局一计，r0.5，12–16 m/s。
- 需要比较新 checkpoint 时，分别换 `--scene-file` 与 `--label`；统一用同一后端和发球池。

## 5. 当前状态与尚未做的部分

- 当前 run 仍使用 `--init` 热启动，刚开始运行；日志已见 `vrl-v2 000 P2`（51.2 s）和 `004 P2`（56.6 s，`stu 8/34=23.5%`，`kl 0.0839`）。
- **仍未实现的结构项**：v2 专用 terminal residual head，以及 `--stereo-world-frame` 显式 base-frame 几何特征（当前为 false）。如果末端 BC 时间加权仍不能消除停顿，下一步应实现这两项之一，而不是继续只加 BC 权重。
- 历史 checkpoint 依赖：
  - `va_sim/runs/vrl_v2_thor_hl8046_fix_seg3/`：上一轮（时间窗口修复前）run 存档
  - `va_sim/runs/vrl_v2_thor_hl8046_fix_seg1/`、`_seg2`：更早试跑存档
