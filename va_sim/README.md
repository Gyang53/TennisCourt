# va_sim — 仿真训练的 VA（Vision-Action）策略

相机图像 + 本体状态 → 3 维动作（forward/left/yaw），模仿模型教师（`eval/online_teacher.py`）
在 `tc_catch_wheel_narrow/mujoco`（16–20 m/s）上的接球行为。**不含语言**。
分析依据见 `docs/AGENT_UNILAB_RL.md` 与本目录 `PLAN.md`。

## 里程碑 A 结果（2026-12-03）

### 数据（教师闭环采集，256 局/数据集）

| 数据集 | 发球 | 局数 | 教师接球 | 磁盘 | 耗时 |
|---|---|---|---|---|---|
| `data/train` | r1.5 | 256 | 94.1% | 161 MB | 81 s |
| `data/train_r05` | r0.5 | 256 | 97.7% | 161 MB | 92 s |

- 相机：内存态 `VACam`（MjSpec 加装，fovy 26°，挂在 base 前缘 (0,−0.24,0.52)，仰 10°），256×192，50 Hz；
- 球可见性（≥4 个黄色像素）：**只在接球前 ~0.5 s**（平均 27 步），3 m 处 ~10 px、5 m 外 ~2 px；
- 帧 JPEG q90（~6 KB/帧），`index.json` 带每局 `ball_visible`/`serve_y`。

### 模型（`model.py`，3.15M 参数）

T=16 帧（8×8 max-pool 保留小目标）→ 24×32 卷积 → GRU(640) ⊕ 12 维本体状态 → tanh 输出；
CPU 推理 8.2 ms/步（8 路 × T=16）。

| 运行 | 验证集动作 MAE（fwd/left/yaw） | 相关 |
|---|---|---|
| 全量（r05, 38 验证局） | 0.061 / 0.019 / 0.010（0.23/0.10/0.03 物理单位） | 0.96 / 0.998 / 0.98 |
| 仅状态（无图像） | 0.050 / 0.010 / 0.003 | — |

### 闭环冷启动（64 局，`eval_va.py`，r0.5）

| 运行 | 接球率 | 备注 |
|---|---|---|
| 教师（同 harness） | **100.0%** (64/64) | 11.9 s |
| VA（状态+视觉） | **75.0%** (48/64) | 51.5 s；失误多为 2–9 cm 擦框/超时 |
| 视觉-only 消融（屏蔽球状态） | **0.0%** (0/64) | 策略不追球 |
| 视觉-only 重训（`train_r05_vis`） | **9.4%** (6/64) | 50.5 s；双峰：29 局追到 0.3 m 内欠修正，12 局追错方向 |

**结论**：
- 75% 全部来自 12 维状态里的球位姿/速度（特权信息）；消融 0%。
- 视觉-only 重训 9.4%：球可见窗口内的 left/yaw 动作已接近特权模型（见上表），
  闭环差距来自**获取阶段**——球出现前 ~1 s 无信号、远场 ~2 px、横向 r≥1.5 m 追不上。
- 75% 的失误画像（2–9 cm 擦框、12/16 拖到超时）与状态策略的训练误差量级一致。
- 9.4% 与 75% 的差距即当前相机的感知瓶颈，不是控制头的问题。

### 视觉-only 重训（`runs/train_r05_vis/`，屏蔽球的特权通道）

同架构/数据，训练与推理时 12 维状态的球通道（6–11）恒置均值（模型内实现）。
球可见窗口（994 个验证窗口）的动作 MAE：

| 模型 | fwd | left | yaw |
|---|---|---|---|
| 视觉-only | 0.072 (0.27 m/s) | **0.011** | **0.006** |
| 状态+视觉（特权） | 0.064 | 0.015 | 0.010 |
| 仅本体状态 | 0.125 | 0.016 | 0.013 |

left/yaw 上视觉-only 不输特权模型，fwd 差（球出现前无信息可推）；帧消融证明视觉被真实使用
（零帧后 fwd MAE 0.072→0.185）；闭环冷启动 9.4%（见上表）。

## 里程碑 B：远场双流（2026-12-03）

**动机**：VACam 256×192 只有接球前 ~0.5 s 可见球（5 m 外 ~2 px），视觉-only 闭环 9.4%。

**相机**：新增 `VAFarCam`（同视点 fovy 26°，1920×1080 渲染后裁 1920×640 带）。实测球径：
**7.8 px @20 m / 10.4 @15 m / 15.7 @10 m / 31.3 @5 m**，球从发球起就在画面内（每局平均可见
93 步，近场流 49 步）。

**数据**：`data/train_r05_far`，256 局，736 MB（near 159 + far 576），教师 97.7% 接球。

**模型**（4.49M，球状态通道恒屏蔽）：近场 8×8 stem + 远场 4×4 stem（数据侧 4× 池化到 160×480）
→ 融合 → GRU(T=16) → 动作。最佳 val（epoch 6）：

| 子集 | MAE fwd/left/yaw | corr |
|---|---|---|
| 全部 | 0.108 / 0.034 / 0.012 | 0.87 / 0.99 / 0.97 |
| 弹跳前 | 0.090 / 0.045 / 0.012 | 0.87 / 0.99 / 0.98 |
| 球可见 | 0.135 / 0.023 / 0.013 | 0.61 / 0.90 / 0.82 |

消融：零远场 → `[0.159, 0.145, 0.044]`；零近场 → `[0.215, 0.201, 0.243]`。两路都被使用。

**闭环冷启动**（64 局，r0.5）：

| 策略 | 接球率 |
|---|---|
| 教师 | 100% |
| 状态+视觉（特权球状态） | 75% |
| 视觉-only，近场单流 | 9.4% |
| **视觉-only，近场+远场** | **15.6%** (10/64) |
| 视觉-only，远场修正裁剪（`far2`，球全程在带内） | 10.9% (7/64) |
| \|y\|<1.5 / 1.5–3 / ≥3 | 5.6% / 23.3% / 12.5% |

失误画像：平均 131 步结束、11 局跑满 4 s；`cage_min` 中位数 0.16 m（追到框边但没进去）。
推理 29 ms/步（8 路，prepooled）。

**结论**：远场把视觉-only 从 9.4% 提到 15.6%，方向对但不够。后续把远场裁剪带从
`[200:840]` 修正为 `[440:1080]`（原裁剪在弹跳附近丢球 20+ 帧），数据覆盖修好（仅剩弹跳
瞬间 2 帧 + 最后 15 帧近场流接管），但闭环 10.9% 与 15.6% 在 64 局噪声内、未提升。
限制有三：
1. 训练被 timebox 截在 17/60 epoch（最佳在第 6 轮，之后过拟合）；
2. 远场流数据侧 4× 池化后，20 m 的球只有 ~2 px，**早期获取仍弱**（真正起作用的是 10 m 内）；
3. 没有显式的球位置辅助目标，端到端从像素学"弹道外推"样本效率低。

下一版建议：远场 2× 池化（20 m 球 4 px）或全分辨率 + 浅层；加球位置/速度辅助头（仿真有真值，
几乎免费）；训练时加早停窗口/更长预算。

 > 路线界定（哪些是学习、哪些不是）：`docs/VA_PIPELINE_2026-12-04.md`。

## 里程碑 C：拦截点头 / 球状态头 + 解析 PD（2026-12-03）

**动机**：动作头 15.6% 的失误里 45/64 局追到 0.3 m 内却不进笼（"到点不动"）。教师
`online_teacher._teacher_action` 本身就是每步重瞄准的 PD（增益 8、urgency≥0.6、刹车距离上限），
末端修正一直在——缺的是**设定点**（拦截点）的精度，不是动作头。

**改动**（全部 opt-in，默认路径与里程碑 A/B 完全一致）：

| 文件 | 内容 |
|---|---|
| `goals.py` | 从 12 维 obs 精确重建教师每步的拦截点：`|Δaction| = 0.0000`（无需重采集、不改 npz 格式） |
| `model.py` | 可选 `goal_head`：`(x, y, t_remaining, valid)` 或球状态 6 维（`goal_kind`） |
| `train_va.py` | `--head none|goal|ball`（默认 none）、`--init`、`--freeze-trunk`、`--ball-mask on/off`、`--far-pool 2/4`、`--goal-weight/--action-weight`、指标加 `goal_*`/`ball_*`（米、m/s） |
| `eval_va.py` | `GoalSource`/`BallSource`：网络输出设定点 → `predict_targets` + `_teacher_action` 驱动；`--control auto|action|goal|ball` |
| `view_va.py` | 走同一个 source（checkpoint 的 `goal_kind` 决定 goal/ball/action） |

**实测**（同一 64 发球池：pool_seed 3000..3007、cfg_seed 0、r0.5、冷启动、8×8）：

| 策略 | 感知输入 | 接球 | 设定点/球状态误差 |
|---|---|---|---|
| 教师（`--teacher`） | 全状态 + 弹道外推 + PD | **64/64** | 0 |
| VA 动作头（`train_r05_far2`，17 ep） | 像素 4× 远场 | 10/64 | — |
| VA 动作头，同池前 16 局 | 像素 | 6/16 | — |
| VA 拦截点头 + PD（4 ep） | 像素 4× 远场 | **0/64** | 0.235 m |
| VA 球状态头 + PD（6 ep） | 像素 4× 远场 | **1/64** | 0.29 m（速度 0.55 m/s） |

**结论**：

1. **拦截点头会退化成"预测我在哪"**：演示里机器人到位后 `goal ≈ robot`，回归 goal 的最小
   损失解是复制 proprio。闭环 trace（k=90）pred `(-12.8,-0.6)` vs 真值 `(-13.9,1.35)`，而机器人在
   `(-13.4,-0.5)`——预测点跟着机器人走 ⇒ 站着不动。⇒ 要学就学**与自身无关**的量（球状态）。
2. **球状态头在 4× 池化下只有 0.29 m**（20 m 球径 7.8 px，4× 池化后 2 px）。解析 PD 会把
   0.3 m 的错点"自信地"开到位，比动作头的阻尼更差（1.6% vs 15.6%）。
3. **解析控制要有意义，球轨迹需 ≤0.05 m**（笼窗 ±0.21 m）。已验证：同池教师 100%，即控制
   器本身没有损失；差距全在感知。
4. 训练注意：新头从零开始，Adam 每步≈lr，`2e-4 × 3500 步`只走了 0.7，头会停在"数据集均值"
   （本轮多个实验就吃了这个亏）；新头请用 `--freeze-trunk --lr 5e-3` 或更长预算。
5. `--far-pool 2` 已接线（20 m 球 4 px），但 2× 缓存 24 GB、每轮 I/O 19 min（本机 page cache
   装不下），在 RTX 5060/31 GB 内存上不适合端到端重训。

**下一步（按性价比）**：真实/仿真检测前端输出 6 个数（球相对位姿 + 速度，即 obs 通道 6–11）
→ `BallSource`/`TeacherSource` → 教师级 100%；或远场只对球可见窗口存 2×/原始分辨率。

## 里程碑 D：12–16 档开发验证（2026-12-04）

数据 `data/train_r05_slow`：256 局 / 31700 步 / 教师 255/256（r0.5、12–16 m/s、同一采集管线）。
新增 `--serve-speed LO HI`（`collect.py` 与 `eval_va.py`，默认仍是 16–20）。

同池冷启动（pool_seed 3000..3007、cfg_seed 0、r0.5）：

| 策略 | 接球 | 失误 cage_min 中位 |
|---|---|---|
| 教师 | **64/64** | — |
| 动作头（12–16 训练，9 epoch） | **5/64 = 7.8%** | 0.26 m |
| 动作头（16–20 训练，改在 12–16 测） | 2/64 = 3.1% | 0.26 m |
| 球状态头 + PD（12–16，4× 远场） | 0/32 | 0.59 m（球状态 0.48 m） |
| 对照：动作头在 16–20（同池） | 10/64 = 15.6% | 0.16 m |

**结论：降速不提高 VA 接球率。** 近场球可见窗口从 27 步（~0.5 s）增到 50 步（~1 s）、
训练收敛更快（val MAE 0.054 vs 0.099），但闭环失败画像完全一样：追到 ~0.26 m 后不再修正、
19/64 局跑满 200 步截断。动作头学的是"阻尼追点"，0.2 m 量级的瞄准残差与球速无关；
16–20 训练的策略在 12–16 反而掉到 3.1%，说明它对发球分布高度敏感。
⇒ 12–16 适合作为**省算力/好调参**的开发档，但不会自动抬指标；闸门仍是感知精度。

## 里程碑 E：立体检测前端 + 弹道滤波 + 直接控制（2026-12-04）

**结论：把感知做成前端后，接球率从 7.8–15.6% 跳到 79.7%（12–16）/ 64.1%（16–20），全程不用策略网络、不用特权球状态。**

### 设计（`va_sim/detect.py`）

| 环节 | 做法 | 关键数字 |
|---|---|---|
| 相机 | 底座前缘两台 1920×1080、fovy 26°、光轴平行（已校正），基线 **0.60 m**（base x=±0.30，y=−0.28、z=0.75，即前唇之上） | 球径 7.8 px@20 m、15.7@10 m |
| 检测 | 黄色阈值（R>140, G>120, B<110, R−B>60）+ 强度加权（R+G−2B）亚像素质心 | 重投影误差 1.8 px(p90 3.5) |
| 测距 | **双目三角化**（d = f·B/视差）。单目球径测距实测 +20~60% 偏差，不可用；0.6 m 基线在 20 m 处视差 ~64 px | 1 px ⇒ 0.29 m@20 m、0.07@10 m、0.018@5 m |
| 滤波 | **弹道 EKF**：预测用仓库拟合的 drag+重力模型（`online_teacher.advance`，数值 Jacobian），观测用立体位置 + 几何协方差；大新息（桌面反弹）重播位置并放大速度协方差 | 多帧平滑后位置误差 **中位 1.7 cm / p90 5.1 cm**（0–8 m 1.5 cm、8–15 m 1.4 cm、15–30 m 2.5 cm） |
| 控制 | 滤波后的 (p, v) 直接进 `predict_targets` → 教师 PD（`drive_target`），与教师完全同一条控制律 | — |

**关键教训**：第一版用"常速 KF + 重力"只接住 1/16（`cage_min` 0.09 m）——位置准、**速度被阻力偏置**；换成弹道模型预测后同一批次变 12/16，位置误差也从 2.0 cm → 1.7 cm。末端 5 cm 量级的残差就是这一步吃掉的。

### 实测（同池 pool_seed 3000..3007、cfg_seed 0、r0.5、8×8 = 64 局冷启动）

| 档位 | 立体检测 + 弹道滤波 + PD | 动作网络 | 教师（特权状态） |
|---|---|---|---|
| 12–16 m/s | **51/64 = 79.7%** | 5/64 = 7.8% | 64/64 |
| 16–20 m/s | **41/64 = 64.1%** | 10/64 = 15.6% | 64/64 |

分层（16–20）：|y|<1.5 → 61.1%，1.5–3 → 66.7%，≥3 → 62.5%，说明感知不再是分档瓶颈。
剩余 23 次失误里 21 次跑满 200 步，`cage_min` 中位 0.05 m —— 现在是**末端 5 cm 的伺服/时序**问题，不再是"看不见球"。

### 60 FPS 接法

`BallTracker` 的预测用真实帧间隔 dt（仿真里取 `env.cfg.ctrl_dt`=0.02 s，即 50 Hz 控制）。
真实相机 60 FPS 时：每个控制步调用 1.2 次 `act()`（或把控制周期设成 1/60），dt 相应改成 1/60，
滤波与预测不需要改代码；帧率越高，三角化+EKF 的速度估计越好（当前每局平均 90 次有效观测）。

### 命令

```bash
$PY va_sim/eval_va.py --stereo --serve-speed 12 16 --radius 0.5 --label stereo_r05_slow

# 视觉 RL（PPO）
$PY va_sim/train_vrl.py --envs 16 --steps 128 --iters 300 --obs pixels \
    --serve-speed 12 16 --radius 0.5 --out va_sim/runs/vrl_pixels/ppo.pt
$PY va_sim/train_vrl.py --envs 16 --steps 128 --iters 400 --obs pixels --bc-weight 2.0 \
    --serve-speed 12 16 --radius 0.5 --out va_sim/runs/vrl_prior/ppo.pt   # + 教师正则 20.3%
$PY va_sim/eval_va.py --vrl va_sim/runs/vrl_pixels/ppo.pt --serve-speed 12 16 --radius 0.5
$PY va_sim/eval_va.py --stereo --radius 0.5 --label stereo_r05_fast
```

## 命令

```bash
PY=/home/yangg/data/miniforge3/envs/ms/bin/python
export PYTHONNOUSERSITE=1 MUJOCO_GL=egl
cd ~/data/tennis_robot

$PY va_sim/collect.py --name train_r05 --episodes 256 --radius 0.5   # 采集
$PY va_sim/train_va.py --data train_r05 --out runs/train_r05/va.pt    # 训练
$PY va_sim/eval_va.py --teacher --radius 0.5                          # 教师 sanity
$PY va_sim/eval_va.py --ckpt runs/train_r05/va.pt --radius 0.5        # VA 闭环
$PY va_sim/eval_va.py --ckpt runs/train_r05/va.pt --radius 0.5 \
  --ball-state mean                                                    # 视觉-only 消融

# 里程碑 C：感知头 + 解析 PD
$PY va_sim/train_va.py --data train_r05_far2 --out runs/train_r05_far2/va_ball.pt \
  --init runs/train_r05_far2/va.pt --head ball --lr 5e-4               # 球状态头
$PY va_sim/eval_va.py --ckpt runs/train_r05_far2/va_ball.pt --radius 0.5   # auto → ball
$PY va_sim/eval_va.py --ckpt runs/train_r05_far2/va.pt --control action    # 动作头（对照）
$PY va_sim/eval_va.py --teacher --radius 0.5 --label teacher_r05          # 控制上限 64/64

# 12–16 开发档
$PY va_sim/collect.py --name train_r05_slow --episodes 256 --serve-radius 0.5 --serve-speed 12 16
$PY va_sim/train_va.py --data train_r05_slow --head none --out va_sim/runs/train_r05_slow/va.pt
$PY va_sim/eval_va.py --ckpt va_sim/runs/train_r05_slow/va.pt --serve-speed 12 16 --radius 0.5
```

## 文件

| 文件 | 作用 |
|---|---|
| `API_NOTES.md` | 环境/教师/渲染 API 实测记录（recon，全部 snippet 已执行） |
| `collect.py` `dataset.py` | 教师闭环采集 + 数据集读取 |
| `model.py` `train_va.py` | VAPolicy + BC 训练（可选 goal/ball 头） |
| `goals.py` | 从 obs 重建教师拦截点（训练标签） |
| `eval_va.py` | 闭环冷启动评测（teacher/ckpt/random/stereo/vrl、`--ball-state` 消融、失误遥测） |
| `train_vrl.py` | 视觉 RL（PPO + 相机 encoder，任务奖励；`--obs pixels/track`） |
| `probe_*.py` | recon 阶段的验证脚本（环境、教师、渲染、相机、重放） |
| `data/` `runs/` | gitignored（数据集与 checkpoint/日志） |

## 已知限制与下一步

1. **相机是近场相机**：5 m 外球 ~2 px，策略只有接球前 ~0.5 s（~27 步）的球信息；r1.5 的横向
   1.5 m 无法在 0.35 s 内到达（教师 100% 的前提是知道整个弹道）。r1.5/r4.9 档位需要
   远场检测（1080p 级 + 广角 + 检测/追踪前端），不在本次范围。
2. **视觉获取是瓶颈，不是控制头**：视觉-only 闭环 9.4% 呈双峰——29 局追到 0.3 m 内
   但在最后一米欠修正，12 局追错方向。球可见窗口内 left/yaw 动作已接近特权模型。
   下一步应加历史帧/显式球位置辅助损失覆盖"球出现前 ~1 s"，或把检测前端显式化。
3. 推理 8–10 ms/步（8 路 × T=16），与渲染/环境步合计逼近 50 Hz 预算（评测离线，不阻塞）。
4. 未做 sim2real：真实相机曝光/模糊/标定差异会额外劣化。


| units | command |
|-------|---------|
| runs | number |
| train | number |
| train | number |

| units | pipeline |
|-------|----------|
| camera | VACam 256x256 (near) + 1920x1920 (far), 5m+ visible, ~2px |
| model | VAFar(meta) meta.forward(near (B,T,3,192,192), far (B,T,3,640,1920), state (B,12)) |
| eval | farva_v.py far.frames(near, far, state) ball.visible(T) from meta |
| va_sim/… | collect | 128 + 64 + 128 = 320 units, 5 m visible, ~2px near |
| va_sim/… | teacher | model(11.1.1.1.1) VAFar(meta) → forward (B,T,3,192,640), state (B,12), T (B,T) | 
| va_sim/… | dataset | uint8 (128,64,3,192,192), 128-frame clips |

## 里程碑 E:端到端 VA 冷启动 + 混合速度重训(2026-12-07)

端到端 VA(`--head none --ball-mask on`):相机双流(近 192×256 + 远 640×1920 带 4× 池化)+ 12 维状态
(球通道屏蔽)→ 3 维动作。无检测器/弹道/PD/奖励。评测统一 `eval_va.py --control action --ball-state mean`
(训练时球通道归一化为零,mean 口径与训练一致),同池 8 批 × 8 局。

| 模型 | 训练数据 | 16–20 r0.5 | 12–16 r0.5 | 备注 |
|---|---|---|---|---|
| `runs/va_e2e` | 256 局快球(T=16, stem 8) | 15.6% (10/64) | 3.1% (2/64) | 分布外慢球立即崩 |
| `runs/va_mix` | 快 256 + 慢 256 混合 | **18.8% (12/64)** | **17.2% (11/64)** | 当前最好;失误离框中位 0.11/0.13 m |
| `runs/va_mix_t32` | 混合,T=32 | 6.2% (2/32 探针) | 3.1% (1/32 探针) | 否决:GRU 长序列优化退化,验证 MAE 更差 |
| `runs/va_mix_ball` | 混合 + 辅助球位头(权重 1.0/0.3) | 0% (0/32 探针) | 0% (0/32 探针) | 否决:yaw 相关 0.15,辅助头抢主干容量,闭环原地打转 |
| `runs/va_mix_s4` | 混合,近场 stem 4(3 cm 格) | 6.2% (2/32 探针) | 9.4% (3/32 探针) | 否决:验证 MAE 0.346/0.220 比 stem 8 差,闭环更差 |
| `runs/va_mix_goal` | 混合 + 拦截点头(x,y,t,valid),闭环 `--control goal`(教师 PD 重瞄) | 10.9% (7/64) | 3.1% (2/64) | 否决:拦截点 p50 8 cm / p90 42 cm,PD 追移动设定点仍差;动作头权重 0.3 削弱 |

要点:
1. **训练数据分布决定慢球档**:仅快球训练 → 慢球 3.1%;混合 → 17.2%。快球档同时 +3.2。
2. **评测必须 `--ball-state mean`**:模型训练时球通道置零,`full`(默认)是输入错位;
   实测 va_mix 在两种口径下几乎相同(18.8%),说明模型不依赖状态里的球通道(纯视觉)。
3. **纯像素 BC 的天花板**:~19%(两档)。与同池解析管线 79.7%(双目检测+弹道+PD)、
   特权 RL 87.5%(含球真值)相比,差距在"20 m 处 2 px 球 + 近场 0.5 s 可见窗口"。
   提高分辨率的 stem 4 未改善(过拟合更快)。
4. T=32、球位辅助头、近场 stem 4、goal 头+PD 四个方向均已否决,不要再重复。
5. 还能动的只剩更大的数据量(4× 以上)或显式检测前端(双目解析管线同池 79.7%);纯像素 BC 在现相机配置下的实测天花板 ~19%。
