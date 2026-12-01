# 可用版接球控制器存档（2026-12-01 17:30 CST）

**状态：可部署，冷启动 92.2%（MuJoCo）/ 89.8%（mjwarp），已过 85% 门槛。**
基准提交：`21e8ab5`。本文记录该版本的模型、代码与演示方式；横向极端（|y|≥3 m）的改进另起版本，不覆盖此版。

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

- `|y|≥3 m` 只有 84.4%（MuJoCo）：球过 0.42 m 网口约 39 ms，横向大范围时 20 ms 的样本选择/时机误差擦框；预测本身误差 1.4 cm，不是主因。
- 恢复系数逐球 ±0.027 的散布在反弹前不可观测，构成不可约的垂直入窗抖动。
- mjwarp 边界碰撞非确定性 ±1–2 球；以 MuJoCo 数字为准。
- `--view` 需要图形会话（`DISPLAY`）。
