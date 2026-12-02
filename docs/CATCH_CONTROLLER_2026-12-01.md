# 接球控制器与策略存档（v1 17:30 / v2 18:08 / 策略 18:32（12-01）/ 两阶段 10:05（12-02））

**状态：可部署。v2 冷启动 96.1%（MuJoCo 与 mjwarp 一致），v1 92.2% 保留可复现。**
基准提交：v1 `21e8ab5`，v2 `online_teacher.py` 默认控制器。本文记录两版的模型、代码与演示方式。

## v2（18:08 CST）：横向专用包线

唯一改动：只放大**横向**驱动包线 `vmax=[4.0, 5.5, 3.0]`、`accel/decel=[5, 8]`（纵向与偏航保持原值），目标选择/预测/控制律不变。

| 冷启动（MuJoCo） | 总体 | \|y\|<1.5 | 1.5–3 | ≥3 |
| --- | --- | --- | --- | --- |
| v1 `--controller legacy` | 92.2%（4×64: 90.2%） | 100% | 97.4% | 84.4%（4×64: 77.6%） |
| **v2 默认** | **96.1%**（4×64: 96.1%） | 100% | 97.4%（4×64: 98.0%） | **100%（4×64: 96.1%）** |
| v2，mjwarp | 96.1%（4×64） | 100% | 97.3% | 97.3% |

原因：预测点比字面首入点深入窗带约 0.5 m，落在原横向可达边缘；机器人横向差 0.18–0.2 m，球擦框。提高横向轴后到达误差 0.125 → 0.03 m，框边余量 0.057 m。

试过但无效的杠杆（同池 2×64）：0.6 s 反弹后锁定 93.0%；字面首入/满窗带 84.4%；最大余量后窗 91.4%；全套放大包线 87.5%。只有横向专用包线有效。

剩余 2 个 1.5–3 m 失球是 x≈−14.45 的场地边缘目标（控制器安全框裁剪，oracle 同样失手）。

## 1. 结果（16–20 m/s 发球，首落点半径 1.5 m）

| 方案 | 冷启动接球率 | 备注 |
| --- | --- | --- |
| **在线预测控制器（MuJoCo）** | **92.2%**（118/128） | 确定性，可精确复现 |
| 在线预测控制器（mjwarp） | 89.8%（230/256） | 两次复跑 89.5/89.8，GPU 接触非确定性 ±1–2% |
| oracle 上界（记录球路） | 96.1%（MuJoCo）/ 96.9%（mjwarp） | 不可部署，仅作上界 |
| 现有 RL 策略 model_58000 | 19–26% | 同协议冷启动 |

分层（在线，MuJoCo）：`|y|<1.5 m` 100%，`1.5–3 m` 97.4%，`|y|≥3 m` 84.4%（oracle 在此层 96.9%）。

## 2. 模型

**任务**：`tc_catch_wheel_narrow/mjwarp|mujoco`，场景 `assets/tennis_catch_wheel/scene_wheel.xml`，控制 50 Hz（0.02 s，40×0.5 ms 子步），原驱动包线 vmax (4.0, 4.5, 3.0)、accel (5,5)、decel (5,5)、yaw_accel 3.0。

**接球判定**：基座坐标系 |x|<0.21、|y|<0.21、z∈[0.344, 0.704]。

**球模型校准**（在 64 条冷启动发球上两阶段拟合，先弹跳无关段拟合阻力、再拟合恢复与切向）：

| 参数 | 拟合值 | 说明 |
| --- | --- | --- |
| 阻力 | 0.02123 1/m（0.953×`DRAG_K`） | mjwarp 的 inertia-box 流体模型是**分量式** `-k·|v_i|·v_i`，不是各向同性 |
| 恢复系数 | 0.744 | 逐球 0.742±0.027，与速度无关 |
| 切向保留 | vx 1.000 / vy 0.859 | 各向异性（绕 x 轴起旋） |

残差：垂直路径 1.4 cm、沿轨迹 0.9 cm、时间 0.023 s。

**预测器**：每控制步读球的当前世界位姿，2 ms Verlet 前向积分（分量阻力＋地板反弹），取"从 home 出发在包线内可达"的第一个接球窗；默认瞄窗带中间三分之一（比字面首入点多约 0.18 m 垂直余量）；每步闭环重算，无预测时保持上一目标。

**控制器**：世界系 P + 速度反馈（到达前按剩余时间放大增益），映射到 3 维动作：`act = v_body / (vmax · gains)`，裁剪 ±1；偏航朝向用同一动作的第三维。到达误差 0.02–0.07 m，倾角 ≤0.5°。

## 3. 代码

| 文件 | 作用 |
| --- | --- |
| `eval/online_teacher.py` | 在线预测控制器；冷启动评测、`--backend`、`--view` 实况 |
| `eval/teacher_baseline.py` | oracle teacher（记录→回放），用于上界对照 |
| `eval/eval_unilab_sac.py` | 策略评测（固定发球池、冷启动、按轮统计） |
| `unilab_conf/sac/task/tc_catch_wheel_narrow/` | 任务配置（mjwarp/mujoco） |

## 4. 复现与演示

```bash
cd /home/yangg/data/tennis_robot
export PYTHONNOUSERSITE=1
PY=/home/yangg/data/miniforge3/envs/ms/bin/python

# 冷启动评测（MuJoCo，确定性）
$PY eval/online_teacher.py --backend mujoco --cold-batches 2

# 冷启动评测（mjwarp）
$PY eval/online_teacher.py --cold-batches 4

# 实况演示：1 个 env + MuJoCo 窗口，50 Hz，只用在线预测
DISPLAY=:0 $PY eval/online_teacher.py --view
```

`--view` 先在同一后端校准（默认 64 球，可 `--envs 16` 加速），随后循环固定种子的发球池（`--view-serves`，默认 8），每局打印：

```
[view] ep   0  serve  0  caught     caught=1  ball-gap 0.184 m  pred-vs-actual 0.018 m  t 1.94 s
```

## 5. 冷启动评测协议（数字可比的前提）

1. 每个 batch 新建 env；每行只计**第一局**（episode == envs），后续局不计分；
2. 固定 `cfg.seed`，`init_state()` 后把 `state.info["steps"]` 和 `episode_length_buf` 清零，避免首局被截断；
3. 服务池种子逐 batch 变化，每批 64 球，4 批合计 256；
4. 绝不使用多轮平均：同一策略第 1 局 18.8%、第 2 局起 55–67%，多轮会虚高约 25 个点（把 36 个辊子关节也复位后仍存在，原因未定位）。

## 6. 已知限制

- 场地边缘目标（x≈−14.45）被控制器安全框裁掉，oracle 同样失手，占 1.5–3 m 层的 2/148。
- v2 依赖横向 5.5 m/s / 8 m/s²，真机需确认麦轮侧向不打滑；v1 保持 4.5/2.5 可随时 `--controller legacy` 回退。
- 恢复系数逐球 ±0.027 的散布在反弹前不可观测，构成不可约的垂直入窗抖动。
- mjwarp 边界碰撞非确定性 ±1–2 球；以 MuJoCo 数字为准。
- `--view` 需要图形会话（`DISPLAY`）。

## 蒸馏策略 `policies/bc_teacher.pt`（18:32 CST）

把 v2 在线控制器蒸馏成 61→512→256→128→3（LayerNorm+SiLU+tanh）策略，格式与 `eval/eval_unilab_sac.py` 直接兼容。

| 阶段 | 数据 | 冷启动（MuJoCo） |
| --- | --- | --- |
| BC | 1600 局 / 164,814 对（teacher 自身 94.9%） | 74.2%（4×64） |
| **BC + DAgger 1 轮** | +640 局 / 76,776 个访问状态（合计 241,590） | **98.4%**（5×64：315/320） |

mjwarp 同口径 98.4%（189/192）。分层：`|y|<1.5` 96.9%、`1.5–3` 99.3%、`≥3` 100%；可达球 99.2%；动作饱和率 0.00%。在 teacher 自己的冷启动池上策略 96.9%，高于 teacher 的 95.3%。

训练耗时（mjwarp，64 envs）：BC 采样+训练 231 s，DAgger 轮 160 s。

```bash
# BC
$PY train/bc_teacher.py --mode all --dagger-rounds 0 --episodes 1600   --data /tmp/bc_teacher/demos.npz --out policies/bc_teacher.pt
# DAgger（从 BC 策略出发）
$PY train/bc_teacher.py --mode dagger --policy-in policies/bc_teacher.pt   --data /tmp/bc_teacher/demos.npz --out policies/bc_teacher.pt   --dagger-episodes 640 --dagger-rounds 1
# 冷启动评测（注意横向包线覆盖）
$PY eval/eval_unilab_sac.py --ckpt policies/bc_teacher.pt --task tc_catch_wheel_narrow/mujoco   --envs 64 --fixed-serves 64 --pool-seed 3000 --seed 0   --vmax 4.0 5.5 3.0 --accel 5.0 8.0 --decel 5.0 8.0 --yaw-accel 3.0
```

注意：策略训练时用的驱动包线是 v2（横向 5.5/8），评测必须带同样的 `--vmax/--accel/--decel` 覆盖，否则动作语义不一致。

策略实况（MuJoCo，1 env，50 Hz，固定发球池循环，v2 包线内置）：

```bash
DISPLAY=:0 $PY train/bc_teacher.py --view --policy-in policies/bc_teacher.pt
# --view-episodes N 可限定局数；--view-serves 控制发球池大小
```

每局输出：`outcome / caught / 累计接球 / 机器人与球最近距离`。验证：8 个固定发球全部接住（8/8，球距 0.08–0.20 m）。

## 两阶段策略：接球 → 自己开回原点 → 下一球（2026-12-02 10:05 CST）

需求：接到球后**不传送**，用速度控制开回 HOME=(-11.885, 0)、对准朝向、保持，再接下一条发球。

环境：`tc_catch_wheel_return_narrow`（16–20 m/s，r1.5，aim -5.6，14 s 回合，v2 包线）。
- 事件 `reset_ball_serve`：只发新球，不传送机器人；仅"返回失败"的行会被放回原点；
- 相位：`catch_state(env).phase` 0 接球 / 1 返回，接住或 4 s 后切返回；
- 终止：`return_complete`（到点+朝向+保持 10 步）、`robot_out`、`time_out`。

训练：两阶段教师（接球段用在线控制器，返回段用 `ReturnController`）采 1600 个完整循环（487,712 条），从 `policies/bc_teacher.pt` 热启动做 BC，再 1 轮 DAgger（320 局、152,711 个访问状态）。小动作加权（`--wsmall/--wscale/--wmin`）解决最后 2–8 cm 的悬停欠驱动。

| 冷启动循环（backend） | 接球 | 返回成功 | 回家耗时中位 | 最终距离 | 最终朝向 | 成功返回中的传送 |
| --- | --- | --- | --- | --- | --- | --- |
| mjwarp（128 循环） | **95.3%** | **99.2%** | 4.26 s | 0.0154 m | 0.02° | 0/127 |
| MuJoCo（128 循环） | **95.3%** | **98.4%** | 4.28 s | 0.0154 m | 0.01° | 0/126 |

失败：mjwarp 1/128（漏接导致返回也失败）、MuJoCo 2/128（1 个返回控制、1 个漏接）；传送次数等于返回失败次数，成功返回全部零传送。

```bash
# 冷启动循环评测（backend 可换 mujoco）
$PY train/bc_teacher.py --twostage --mode eval --policy-in policies/bc_catch_return.pt \
  --task tc_catch_wheel_return_narrow/mjwarp --envs 64 --eval-episodes 128 --eval-seed 5000 --no-calibrate
# 实况：接球→开回→保持→下一球
DISPLAY=:0 $PY train/bc_teacher.py --twostage --view --policy-in policies/bc_catch_return.pt \
  --task tc_catch_wheel_return_narrow/mujoco --view-episodes 12 --view-serves 6 --no-calibrate
```

策略文件 `policies/bc_catch_return.pt`（同一 61→512→256→128→3 格式）。接球率比单接球策略（98.4%）低 3 个点：循环里首球从静止起步、且返回相位占用了部分控制预算；返回本身 98–99%。
