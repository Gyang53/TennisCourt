# 快球档 + 提高运动包线（2026-12-01）

对象：`MecanumCatchWheelFast`（16–20 m/s，首落点半径 4.9 m，抬升篮筐场景）。

## 改动

1. `unilab_conf/sac/task/tc_catch_wheel_fastv2/`：同一发球分布，驱动包线放宽。
   - `vmax` 4.0/4.5/3.0 → **5.0/5.5/3.6 m/s**（增益不变 0.94/0.93/0.95）
   - `accel` 5.0/5.0 → **8.0/8.0 m/s²**，`decel` 5.0 → **6.0**，`yaw_accel` 3.0 → **4.5**
2. `eval/eval_unilab_sac.py`：UniLab SAC checkpoint 评估器。训练日志的 `reward/catch` 是接球奖励项，不是接球率；`view_unilab_catch.py` 用的是另一套场景/发球采样，都不能用来选 checkpoint。

## 包线可行性实测（assets/tennis_catch_wheel/scene_wheel.xml，50 Hz 指令）

| 指令 | 实测 | 备注 |
| --- | --- | --- |
| 前向 4.0 m/s | 3.87 | 原上限 |
| 前向 5.0 m/s | 4.77 | 倾角 <4.5° |
| 前向 5.5 m/s | 5.20 | 轮速 52.7 rad/s < 60 |
| 侧向 4.5 m/s | 4.45 | |
| 侧向 5.5 m/s | 5.44 | |

加速度：指令 8 m/s² 时 0.5 s 到 3.05 m/s（指令 6.0 为 2.43，原 5.0 更低），0.5–1 s 平均约 5 m/s²。选定 8.0 而不是更高：再高只增加打滑/俯仰，0.5 s 后差别 <0.1 m/s。

## 评测协议

每个 checkpoint 面对**同一组 1024 个发球**（`--fixed-serves 1024`，固定种子，按 reset 顺序发放；机器人每局从同一 HOME 位姿出发），因此不同策略比较的是同一批球。

不这样做噪声很大：同一个 checkpoint 192 局与 512 局分别得到 23.9% 与 35.1%。

## 结果（16–20 m/s，r4.9，2048 个固定发球合计）

| checkpoint | 包线 | 接球率 |
| --- | --- | --- |
| model_58000（11-27 快球策略） | 原 (4.0/4.5, a5) | 35.0%（1024×2 池） |
| model_58000 | 新 | **39.9%**（39.3 + 40.6） |
| 60000（续训 +2k） | 新 | 36.3% |
| 62000（+4k） | 新 | 37.5% |
| 64000（+6k） | 新 | 37.0% |
| 66000（+8k） | 新 | 40.2%（41.7 + 38.8，两池） |
| 68000–74000 | 新 | 37.2–38.0% |

- 放宽包线本身：同一策略 +4.6 / +5.3 pt（两个独立发球池），真实有效。
- 续训 16000 迭代：**没有超过基线策略**；66000 与 model_58000 在新包线下打平（同一池内互有胜负）。
- 部署档 r1.5：原包线 57.4%，新包线 56.2%，66000 只有 44.5%。窄窗口瓶颈不是速度，放宽包线无收益且续训后明显退化。

## 结论与后续

- 宽快球档（r4.9）直接用 **model_58000 + 新包线**：39.9% vs 35.0%。
- r1.5 部署档继续用原包线、原策略；不要被"更快"带偏。
- SAC 续训在 36–42% 平台期，需要换训练路径（BC 热启动 + PPO，或加大数据/改奖励）才能继续涨，单纯延长 SAC 迭代无收益。
- 续训 run：`/home/yangg/data/dev/UniLab/logs/MecanumCatchWheelFast/2026-12-01_10-06-08_mjwarp`（model_58000 → 74000）。

复现：

```bash
# 续训
python -m unilab.scripts.train_sac task=tc_catch_wheel_fastv2/mjwarp \
  "hydra.searchpath=[file://$PWD/unilab_conf/sac]" \
  algo.resume=true algo.load_run=<run 目录> +algo.checkpoint=model_58000.pt

# 同池 A/B
python eval/eval_unilab_sac.py --ckpt <ckpt> --task tc_catch_wheel_fastv2/mjwarp \
  --episodes 1024 --envs 256 --fixed-serves 1024
```

## 追加：r1.5 档的续训实验（2026-12-01）

在 r1.5（16–20 m/s，首落点半径 1.5 m，部署档）上做的两次尝试：

| 实验 | 接球率（同一 1024 固定发球池） |
| --- | --- |
| model_58000（宽窗口策略直接打窄窗口） | **58.7%** |
| +1000 迭代续训（59000） | 53.3% |
| +2000 迭代（60000） | 34.7% |
| +4000 迭代（62000） | 40.5% |

结论：**跨发球分布 warm start 是破坏性的**。宽窗口策略在窄窗口上已经比训练中的策略更准，SAC 续训在 1000 迭代内就把它拉低 20 个点。不要用 `algo.resume` 跨档位微调；要么同分布续训，要么从零训。

另外两项测量：

- 同一策略在 r1.5 下换成放宽包线（5.0/5.5、accel 8）：56.2%，yaw |wz| p95 1.50，倾角尖峰 5.9°；原包线 57.4%，p95 1.14，倾角 0.5°。**r1.5 不需要放宽包线**，放大只会让车身更晃。
- 从零训 r1.5（512 envs，`tc_catch_wheel_narrow`）在 8000 迭代只有 20.5%，SAC 在这个任务上样本效率低；对照宽窗口从零训 80k 迭代才到 40%。

## 关键发现：MuJoCo 能复现，MotrixSim 不能（2026-12-01 下午）

同一个 checkpoint（model_58000）、同一档服务（16–20 m/s，r1.5）、同一个 512 发球池：

| 引擎 | 接球率 |
| --- | --- |
| mjwarp（训练） | 49.0% |
| mujoco（CPU MuJoCo 后端） | 48.0% |
| MotrixSim（`view_unilab_catch.py`） | 1/10 |

结论：策略在 **mjwarp → MuJoCo** 之间是忠实的（1 个点差）；演示里"接不到球"是 **MotrixSim** 这一侧的偏差（或其查看器的控制/发球实现），不是包线、也不是策略本身。UniLab 的 `motrix` 后端还无法做同 env 对照：球是第二个 free joint，重置时报 `Entity 'ball' capability 'reset root-state layout' is unavailable on backend 'motrix'`。

MuJoCo 实况查看：

```bash
python -m unilab.scripts.play_interactive --algo sac --task tc_catch_wheel_narrow --sim mujoco \
  "hydra.searchpath=[file://$PWD/unilab_conf/sac]" \
  algo.load_run=<run 目录> +algo.checkpoint=model_58000.pt \
  interactive.action_mode=policy \
  env.observations.policy.terms.ball_path.func=unilab.tasks.catch.mecanum.manager_terms.BallPathObservation \
  env.observations.policy.terms.base_state.func=unilab.tasks.catch.mecanum.manager_terms.base_state \
  env.actions.wheel_drive._target_=unilab.tasks.catch.mecanum.manager_terms.WheelDriveActionCfg
```

后三个 override 是 sim2sim 契约检查要求的：训练 run 记录的是 `unilab.tasks.catch.mecanum.manager_terms.*`，仓库 YAML 用的是等价的 `catch_tasks.*`。

### 本轮所有尝试汇总

| 尝试 | 结果 |
| --- | --- |
| 放宽包线（5.0/5.5, accel 8） | mjwarp r4.9 +5 pt（35.0→39.9）；r1.5 无收益、倾角尖峰 5.9° |
| 同档续训 16k（r4.9） | 36–42% 平台，未超基线 |
| 跨档 warm start（r4.9→r1.5） | 58.7% → 34.7%（1000 迭代内） |
| 从零训 r1.5（24k 预算，停在 18k） | 20.5% → 20.0% → 18.1%，学不动 |
| MuJoCo 复现同一策略 | 48.0%（与 mjwarp 49.0% 一致） |
| MotrixSim 演示同一策略 | 1/10 |

## 85% 目标：模型控制器达成（2026-12-01 晚）

### 评测协议先修

`eval/eval_unilab_sac.py` 此前有三处会污染结论：

1. 每局结果按 reset 之后的 `serve_of_env` 归属，实际记到下一条发球上；
2. `cfg.seed` 为 None，env 自取随机种子，初始 episode 计数器随机（第一局被截断）；
3. 多轮平均把"热身"局混进来。

修复后（固定 seed、清零初始计数器、按 reset 边界用 `prior_serve` 归属、`--round-stats` 分层），同一策略的真实冷启动接球率是 **19–26%**，而多轮平均会到 47%。同一策略按轮次：R1 18.8%、R2 62.5%、R3 54.8%、R4 67.1%；换发球池种子后仍是 32%→58%→72%。把 36 个辊子关节也纳入复位（`tc_catch_wheel_clean`）后现象不消失，说明是训练/评测里某种跨 episode 状态，不是辊子残留。

### teacher：记录球路 → 回放（oracle 上界）

`eval/teacher_baseline.py`：第一遍机器人停远、记录球首次进入接球框的 (x,y,t)；第二遍同一发球，P+速度反馈驱动到该点。

| 方案 | 冷启动接球率（256 球） |
| --- | --- |
| oracle teacher，原包线 | **97.3%**（可达球 99.2%） |
| oracle teacher，放宽包线 | 95.3% |
| 现有 RL 策略 | 19–26% |

到达误差 0.02 m、timing 0.00 s、倾角 ≤0.5°。

### online teacher：只用当前观测（可部署）

`eval/online_teacher.py`：每步用球的当前位姿积分预测接球点，闭环重算；用 64 个记录球校准引擎参数：

- 阻力：mjwarp 的 inertia-box 流体模型是**分量式**的，拟合系数 0.02120 1/m（0.952×`DRAG_K`），1 s 漂移 5 mm；
- 反弹：恢复系数 **0.744**（逐球 0.742±0.027），切向各向异性（vx 保留 0.989、vy 保留 0.857）。

| 指标 | 在线预测 | oracle 对照 |
| --- | --- | --- |
| 冷启动接球率 | **89.5%**（86.7% 字面首窗口规则） | 96.9% |
| 预测误差（垂直路径） | 1.4 cm | — |
| 预测时间误差 | 0.023 s | — |

分层（在线）：`|y|<1.5 m` 100%、`1.5–3 m` 97.3%、`|y|≥3 m` **74.7%**。瓶颈是横向大范围时 20 ms 级的样本选择/时机，不是弹跳模型（模型已到 mm 级）。

结论：**85% 目标是可达的，模型控制器直接达标**；剩余差距集中在 |y|≥3 m，可用"下一跳感知目标"或蒸馏进策略来补。
