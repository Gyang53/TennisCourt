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

## 里程碑 F:视觉 RL 末端加权微调(2026-12-08)——阴性

背景:87.5% 的视觉 RL(`vrl_far960`,纯像素+远场+教师正则)仍有 6-8/64 的末端残差
(`cage_min` 中位 0.05 m,跑满 200 步)。尝试用"末端加权教师先验"修:新增
`--terminal-bc-mult`(默认 1.0 = 关闭)/`--terminal-dist`,让球进入最后 1 m 时把
BC 正则权重从 1 线性升到 mult(球通道 6-8 是 rel/5,已修正单位)。

| 运行 | 初始化 | 12–16 r0.5 | 16–20 r0.5 | 训练 |
|---|---|---|---|---|
| `vrl_far960`(基线) | 从零 | **87.5% (56/64)** | **64.1% (41/64)** | 473 轮 × 16 envs,2 h |
| `vrl_terminal`(本次) | 基线续训 | **59.4% (38/64)** | 53.1% (34/64) | 393 轮 × 16 envs,100 min,`--terminal-bc-mult 3` |

**结论:续训式微调把 87.5% 降到了 59.4%,阴性。** 原因是对已收敛策略用同 lr(3e-4)继续
PPO 会过冲(entropy -2.5→-5.3,训练内累计接球 89%→62%),末端加权没能抵消整体退化;
失误仍在 `cage_min` 0.05 m(末端残差未变)。`--terminal-bc-mult` 保留为默认关闭的
实验开关;不要在已收敛 checkpoint 上用同 lr 续训。

下一步(若继续):低 lr(≤1e-4)+ 冻结主干只训末端头,或从零训练时带末端加权 + 混速,
而不是对收敛 checkpoint 续训。

## 里程碑 G:冻结主干 + 门控末端残差头(2026-12-08)

做法(`va_sim/finetune_terminal.py`):加载 `vrl_far960` 冻结全部主干,只训一个门控残差头
`Δ = sigmoid(gate(h)) * head(h)`(加到 `mean(h)` 上,tanh 之前;初始化严格为 0 = 原动作)。
数据:基础策略确定性 rollout 采集,球距 <1 m 的末端样本全部保留(2560 条)+ 非末端 10%,
目标 = 教师动作(末端)/ 基础动作(非末端);40 轮,loss 0.0244,568 s。

| 模型 | 12–16 r0.5 | 16–20 r0.5 |
|---|---|---|
| `vrl_far960`(基线) | 87.5% (56/64) | **64.1% (41/64)** |
| `vrl_terminal_head` | **90.6% (58/64)** | 53.1% (34/64) |

**结论:训练档 +2 局(在 64 局噪声内),但 16–20 掉 7 局。** 残差头在 OOD 快球上也生效
(门控由特征决定,不分速度档),把慢球训练出的末端修正强加到快球上反而更差。未采用;
`vrl_far960`(87.5%/64.1%)仍是最好的通用模型。门控头代码保留为默认关闭的实验开关。
下一步若要继续:门控头用**混合速度**数据训练,或把 `--terminal-dist` 收紧,先在 128 局上
确认 12–16 的 +2 是否真实。

## 里程碑 H:混合速度门控末端头(2026-12-08)——确认提升

在 G 的基础上,把末端样本采集改成**多速度档**(`--bands 12:16 16:20`):门控头同时看两档的
末端教师动作,学"哪档该修、怎么修"。12783 样本(5120 末端),40 轮,loss 0.0199。

| 模型 | 12–16 pool3000 | 16–20 pool3000 | 12–16 pool4000 | 16–20 pool4000 | 128 局合计 |
|---|---|---|---|---|---|
| `vrl_far960`(基线) | 56/64 = 87.5% | 41/64 = 64.1% | 54/64 = 84.4% | 41/64 = 64.1% | 85.9% / 64.1% |
| `vrl_termhead_mix`(新最好) | **58/64 = 90.6%** | **47/64 = 73.4%** | **58/64 = 90.6%** | **50/64 = 78.1%** | **90.6% / 75.8%** |

**结论:两档同向提升**,12–16 +4.7 点、16–20 +11.7 点(128 局),两种发球池一致。
机理:门控由特征决定,混合档训练让它在快球末端也给出合适修正(单档版本在 16–20
反而掉 7 局);末端 `cage_min` 残差仍在 0.05 m,但命中率更高。
产物:`va_sim/runs/vrl_termhead_mix/ppo.pt`(纯像素 + 里程计,末端头随主干一起前向)。
复现:`finetune_terminal.py --ckpt va_sim/runs/vrl_far960/ppo.pt --envs 16 --steps 128 \
--collect-iters 20 --bands 12:16 16:20 --epochs 40 --lr 1e-3 --out ...`。

## 里程碑 I:域随机化(2026-12-08)——确认泛化提升

新增 `va_sim/dr.py`(`DomainRand`):每次迭代随机化光照(漫反射/环境光/方向)、场地与球的
颜色、相机安装位姿(±2 cm/±2°),并做光度抖动(亮度/对比度/gamma/噪声/模糊),强度可调、
默认关闭;评测端 `--dr-eval SEED` 用**保留种子**施加同分布扰动,专测泛化。

训练:`vrl_far960` 续训,lr 1e-4(防过冲)+ 教师先验 2.0,`--dr --dr-seed 7`,170 轮,90 min。

| 64 局/格 | 12–16 clean | 12–16 dr99 | 12–16 dr123 | 16–20 clean | 16–20 dr99 |
|---|---|---|---|---|---|
| 基线 `vrl_far960` | 87.5% | 54.7% | — | 64.1% | 29.7% |
| **`vrl_dr`** | **90.6%** | **93.8%** | **81.2%** | **75.0%** | **76.6%** |

**结论:DR 微调在 held-out 扰动下 +39/+47 点,clean 也不降反升**(16–20 是没训过的速度档,
+10.9)。光强/颜色/相机位姿扰动曾是基线的致命弱点(8/8 → 3/8),现在 8/8 → 8/8。
产物:`va_sim/runs/vrl_dr/ppo.pt`(纯像素 + 里程计,含 DR 鲁棒性)。
复现:`train_vrl.py ... --init va_sim/runs/vrl_far960/ppo.pt --bc-weight 2.0 --lr 1e-4 \
--dr --dr-seed 7 --dr-strength 1.0 --timebox 5400`;评测 `--dr-eval 99`(保留种子)。
注意:`--dr-eval` 对 `--stereo`/教师模式是无操作(它们的相机不同);物理参数(摩擦/质量)
与发球分布随机化未做。

## 里程碑 J:检测前端的扰动鲁棒性(2026-12-08)——不成立

把 `--dr-eval` 接到 `StereoCam`(双目检测 + 弹道 + PD,79.7% 那条),用同一保留种子扰动
(光照/颜色/相机位姿/光度),4 批 32 局:

| 链路 | clean | dr99 held-out |
|---|---|---|
| 双目检测 + PD(`--stereo`) | 25/32 = 78.1% | **1/32 = 3.1%** |
| 学到的 VRL(`vrl_dr`) | 90.6% | 93.8% |

**结论:颜色阈值检测器对光照/颜色/标定漂移比 DR 训过的 CNN 更脆**——阈值被光度变化
直接击穿,相机位姿抖动又破坏三角化几何。要让它泛化,需要自适应阈值/学习检测器 +
标定感知的三角化,而不是依赖"结构鲁棒性"。

## 里程碑 K:物理随机化 + 宽发球档(2026-12-08)——强度 1.0 阴性

新增 `va_sim/dr_phys.py`:用 UniLab 自带的 reset 随机化事件(`randomize_rigid_body_mass`、
`geom_friction`、`pd_gains`,外加两个本地 `dof_damping`/`dof_frictionloss` 项)在每次
reset 重采:底盘/球质量 ±10%、滚轮摩擦 ±20%、轮关节阻尼/摩擦损耗 ±30%、驱动增益 ±10%。
`--dr-phys` 开启(默认关);`--dr-eval SEED` 现在同时施加视觉+物理扰动(保留种子)。
发球分布随机化零代码:`--serve-speed 12 20` 即宽档采样。

| 64 局… 实为 8 局快测 | clean 12–16 | 纯物理扰动(强度 1.0) |
|---|---|---|
| `vrl_dr`(视觉 DR 模型) | 7/8 | **1/8 = 12.5%** |
| `vrl_dr_phys`(视觉+物理+宽档续训 170 轮) | **0/8** | — |

**结论:物理 DR 强度 1.0 对该策略是过强的分布偏移**(±2.6 kg 质量、±30% 阻尼),
微调救不回来反而塌掉;clean 也归零。代码保留为默认关闭的实验开关。
若要继续:强度降到 0.3–0.5 微调,或从零训练全 DR;单独测"只放宽发球档"也是一条
便宜的对照(本次与物理 DR 混在一起,无法归因)。

## 里程碑 L:学习型球检测器(2026-12-08)——未达阈值水平

感知解耦路线的验证:`va_sim/detector/`(投影标签采集 + 60k 参数热图 CNN + 训练 +
`--detector` 接入,保留双目几何/EKF/PD)。采集 60 局外观 DR 数据(1739 样本,投影-vs-阈值
1.27 px),训练 20 轮(val 2.20 px, conf 0.84, 8.5 ms/帧)。

| 16 局/格(1 批,12–16) | clean | photo-only DR 99 |
|---|---|---|
| RGB 阈值(原) | **8/8** | 1/8 |
| HSV 色相阈值(新增 `--det-hsv`) | 6/8 | 1/8 |
| 学习检测器(DR 数据) | 4/8 | **2/8** |

**结论:2.7k 样本/60k 参数的学习检测器,clean 精度(2.2 px)远不如阈值(0.7 px),
深度误差放大后 3D 跟踪变差;扰动下略好(25% vs 12.5%)但都不可用。** HSV 阈值也救不了,
因为外观 DR 连球的颜色本身都随机(±10%)。相机位姿/标定抖动是另一条失败轴,任何检测器
都解决不了(三角化假设标称位姿)。要让它成立:数据量提 1–2 个数量级 + 更高分辨率/更强模型
+ 真实数据增强;干净场景下颜色阈值仍是最优基线。

## 里程碑 M:背景随机+球色固定(2026-12-08)——仍不达标

按"部署时球是已知物体"的假设,把 DR 限定为背景/光照随机(场地/墙/光照),球材质固定
(`DomainRand(geoms=...)`,评测加 `--dr-keep-ball`)。重采 60 局(1730 标签/视图,投影-vs-阈值
2.1 px),重训 20 轮(val 2.03 px)。1 批 16 局/格:

| 检测器 | clean | 背景+光照 DR(球色固定) |
|---|---|---|
| RGB 阈值 | 8/8 | 1/8 |
| 学习检测器(背景 DR) | 1/8 | 0/8 |

**结论:光照变化本身就改变球的渲染颜色,固定色域阈值在背景/光照 DR 下同样崩;学习检测器
在 1.7k 样本/60k 参数下 clean 也不稳(1/8,上一版 4/8,8 局抽样噪声大)。** 该路线要成立
需数据量 1–2 个数量级 + 更强模型;更值得试的是**运动检测**(帧差/光流:静态背景抵消,
球是唯一运动目标,且相机自运动可由里程计补偿)——这可能是背景无关的正确方向。

## 里程碑 N:链路诊断 —— photo-DR 1/8 的真凶是 pd_gains(2026-12-09)

`--diag-out` 逐步行诊断(跟踪位置/速度误差、更新拒绝率、预测目标 vs 特权教师预测)+ 控制实验:

| 控制(同一发球池,1 批 8 局) | 接球 |
|---|---|
| 教师,clean | 8/8 |
| 教师,photo appearance DR | 8/8 |
| 教师,photo DR + 移除 `dr_pd_gains` | **7/8** |
| 教师,仅 `dr_pd_gains`(strength 0!) | **1/8** |

**根因**:`pd_gains` 项从 `bind_actuator_gain_write` 的**声明默认值**写回 kp/kd,而不是当前
模型值——strength 0 也改写,轮驱动响应变差,机器人到不了目标(差 0.2–0.5 m vs 0.21 m 框)。
感知/跟踪被冤枉:扰动下检测误差仅 2–2.7 cm。这也解释了 `vrl_dr_phys`(物理 DR 1.0)的塌陷。

修复后(1 批 8 局):

| | clean | photo appearance DR |
|---|---|---|
| 颜色阈值 | 8/8 | **6/8** |
| 帧差运动检测(`--det motion`) | 8/8 | **7/8** |

`--dr-photo-only` 不再耦合物理 DR;`dr_phys` 移除 `pd_gains`(保留质量/摩擦/阻尼随机化)。
结论:**外观扰动下 stereo 链路是稳的(75–87.5%),运动检测略优;物理 DR 之前被 pd_gains 的
bug 带偏**,去掉后可重新评估物理随机化训练。

## 里程碑 O:物理 DR 重训(pd_gains 修复后)(2026-12-09)

移除 `pd_gains` 后从 `vrl_dr` 续训(视觉 DR + 物理 DR 质量±10%/滚轮摩擦±20%/阻尼±30%,
lr 1e-4 + 教师先验 2.0,170 轮,12–16 档)。训练内累计 67.1%,无塌陷(之前带 pd_gains 的
`vrl_dr_phys` 是 15.8% 且塌掉)——证实 pd_gains 就是之前的元凶。

| 64 局/格 | 12–16 clean | 16–20 clean | held-out 视觉+物理(99) |
|---|---|---|---|
| `vrl_dr` | 90.6% | 75.0% | 1.6% |
| `vrl_phys2` | 81.2% | 37.5% | **70.3%** |

**结论:物理鲁棒性大幅换来(clean 代价,尤其 16–20)。** 物理扰动下 70.3% vs 1.6%,
部署若面对质量/摩擦/阻尼变化应选 `vrl_phys2`;场景固定则 `vrl_dr`。
改进方向:训练加宽发球档(12–20)找回快档,或降物理强度(0.3–0.5)。

## 里程碑 P:宽发球档物理 DR(2026-12-10)

从 `vrl_dr` 续训,视觉+物理 DR,发球档 12–20(宽),lr 1e-4 + 教师先验 2.0,166 轮。
目标:找回被 `vrl_phys2` 稀释的 16–20 档。

| 64 局/格 | 12–16 clean | 16–20 clean | held-out(视觉+物理 99) |
|---|---|---|---|
| `vrl_dr` | 90.6% | 75.0% | 1.6% |
| `vrl_phys2`(12–16+物理) | 81.2% | 37.5% | 70.3% |
| `vrl_phys3`(12–20 宽+物理) | 54.7% | 71.9% | 57.8% |

**结论:宽档找回了快档(37.5→71.9)但稀释了慢档(81.2→54.7)和鲁棒性(70.3→57.8)。**
没有单一最优:部署档与物理不确定性决定选型——
- 场景固定/干净 → `vrl_dr`
- 12–16 为主 + 物理不确定 → `vrl_phys2`
- 16–20 为主 + 物理不确定 → `vrl_phys3`

## 里程碑 Q:场景级 DR —— "任意场景"的答案(2026-12-09)

`va_sim/dr_scene.py`:按 (seed, cycle) 程序化生成场景变体(天空/场地/地面颜色族,
对面底线后 3–9 m 远墙、颜色/位置随机,侧墙,0–3 杂物箱,20% 概率无墙保留干净场景),
`meshdir` 绝对化后写入 /tmp;环境与三路相机经 `scene_file`/`--scene-eval` 加载变体。
训练:`vrl_dr` 续训 + `--dr --scene-dr --scene-dr-every 50`(每 50 轮换一个场景变体,
199 轮,~110 min,训练内累计 77.3%)。

| 64 局/格 | clean 原场景 | held-out 场景 7(带墙) | held-out 场景 13(带墙) | 场景 0(无墙+杂物) |
|---|---|---|---|---|
| `vrl_dr`(训练前) | 90.6% | 0/8 | 0/8 | — |
| **`vrl_scene`** | **95.3%** | **85.9%** | **78.1%** | **96.9%** |

**结论:场景级 DR 一次训练覆盖整个场景族**——clean 反而更高,从未见过的带墙场景
从 0% 到 78–86%。这就是"任意场景"的正确做法:把场景做成训练分布,而不是逐个微调。
复现:`train_vrl.py --init va_sim/runs/vrl_dr/ppo.pt --dr --scene-dr --scene-dr-every 50 \
--scene-seed 11 ...`;评测 `--scene-eval <held-out-seed>`。
注意:变体墙 x∈[13.5,15.0](在发球生成点之后,修复了 P1 重叠);20% 无墙变体保留干净场景。

## 里程碑 R:学习检测器 v2 —— 时序输入 + 场景 DR + 背景负样本(2026-12-10)

v1(val 2.2 px)闭环只有 4/8 / 2/8:无负样本时检测器在墙/杂物上高置信误检,单帧误检又触发
`BallTracker` 的大 innovation 重播种,把 EKF 带飞。v2 的改动(全部在 `va_sim/detector/` 与
`eval_va.StereoSource`,不碰评分/VRL/`model.py`):

- **输入 6 通道**:当前 RGB + 与上一采样帧的有符号帧差;`blob_learned` 保持
  `(u, v_band, conf)`,checkpoint meta 记录 `input_mode/scale/mean/std/sigma`。
- **背景负样本**:两视图都看不到球的采样帧按 `--neg-stride 4` 存为 `vis=False` 的零热图目标,
  训练时压掉墙/杂物响应。
- **teacher 闭环采集**(`--drive teacher`,现为默认):零动作的 v1 数据只有"原地视角",时序帧差
  在部署机器人移动时分布完全不同;让特权教师驾驶后,正/负样本覆盖了部署时的相机运动。
- **场景 DR 采集**(`--scene-dr SEED --scene-every K`):cycle = episode_index // K,环境与
  StereoCam 都编译到变体 XML。
- **EKF 量测噪声用鲁棒 σ**(1.4826·MAD,而非被远场离群点抬高的均值) + **距离连续性门**
  (量测距离偏离预测 > max(1 m, 5σ_depth) 时拒收,避免误检重播种)。
- **GPU 训练**:`train_det.py` 全程 CUDA(确定性 cuDNN 设置,闭环可复现);
  `blob_learned` 在 CUDA 上推理。

| 32 局冒烟(16 eps/2 变体,3 epochs) | 值 |
|---|---|
| 采集(scale 2, teacher) | 16 eps / 802 行 / 739+739 标签 / 63 负样本 / 128 MB / 33 s / 2.0 GB RSS |
| 训练 | 3 epochs,37 s/epoch(RTX 5060,batch 8);val 27.8 px 均值 / **2.17 px 中位**,conf 0.62,neg conf 0.40,σ 1.82 px |
| 闭环 scene 5(训练过) | **6/8**;3D 跟踪误差中位 0.049 m(0–8 m 0.021 m) |
| 闭环 scene 9(held-out) | **7/8**;3D 跟踪误差中位 0.041 m(0–8 m 0.025 m) |
| 参考 | teacher(特权)8/8;颜色阈值在 scene 5 为 0/8 |

`--scale`:scale 2(960×320)16 eps 采集 33 s / 2.0 GB / 143 MB,3 epochs 训练 ~2 min;
scale 4(480×160)采集 21 s / 1.3 GB / 63 MB,训练快 4 倍,但闭环精度不足(val 中位 ~2.7 px,
误检更多)。选 scale 2。训练/推理均 CUDA:训练 batch 8 为 6.6 it/s vs CPU 0.5 it/s(12.9×);
`blob_learned` 960×320 6ch 单帧 21.6 ms(CUDA,含降采样/差分/H2D) vs 102 ms(CPU)。

**全量命令**(600–1000 局;每 8 局换一个场景变体,seed 5 的 variant 0.. 全部进训练,held-out 用
`--scene-eval 9`;不启用球色/光照 DR,球色固定):

```bash
# 600 eps ≈ 4.8 GB、~20 min;1000 eps ≈ 8 GB、~35 min 采集
PYTHONNOUSERSITE=1 MUJOCO_GL=egl python va_sim/detector/collect_det.py \
  --episodes 600 --scene-dr 5 --scene-every 8 --out va_sim/data/det_v2_s5
PYTHONNOUSERSITE=1 MUJOCO_GL=egl python va_sim/detector/collect_det.py \
  --episodes 1000 --scene-dr 5 --scene-every 8 --out va_sim/data/det_v2_s5_1k

# 全量训练(GPU):600 局约 15–20 min/epoch,8–12 epochs 足够(冒烟 3 epochs 已收敛)
PYTHONNOUSERSITE=1 python va_sim/detector/train_det.py \
  --data va_sim/data/det_v2_s5 --epochs 10 --batch 8

# 闭环验收:训练变体 + held-out
PYTHONNOUSERSITE=1 MUJOCO_GL=egl python va_sim/eval_va.py --stereo \
  --detector va_sim/data/det_v2_s5/detector.pt --radius 0.5 --serve-speed 12 16 \
  --batches 1 --scene-eval 5 --label detv2_s5
PYTHONNOUSERSITE=1 MUJOCO_GL=egl python va_sim/eval_va.py --stereo \
  --detector va_sim/data/det_v2_s5/detector.pt --radius 0.5 --serve-speed 12 16 \
  --batches 1 --scene-eval 9 --label detv2_s9
```

注:16 局冒烟已到 6/8 与 7/8,但 8 局一档的接球裕度只有 2–6 cm,换一个训练随机种子会在
4–7/8 间跳动(已用确定性 cuDNN 固定);全量数据的目标是把这个裕度拉开。

## 里程碑 S:检测器路线全量验证(2026-12-10)——背景鲁棒,召回封顶

`det_full` 采集(600 局,75 场景变体,--scene-dr 5,4.7 GB),训练用 `--max-episodes 150`
子采样(解压 90 MB/局,600 局 54 GB 超内存;GPU batch 4 + expandable_segments,4 轮,
val 中位 1.65 px/conf 0.80/σ1.35 px,cuda 推理 6.16 ms/帧)。

| 64 局/格 | clean | s5(训练) | s9(held-out) | s7(held-out) | s13(held-out) |
|---|---|---|---|---|---|
| 检测器路线 | 73.4% | 65.6% | **82.8%** | 62.5% | 70.3% |
| VRL 路线(vrl_scene) | 95.3% | — | — | 85.9% | 78.1% |

检测器 3D 误差中位 3.5–3.7 cm(0-8 m 2.9 cm)——远低于 10 cm 门,**精度不是瓶颈**;
54–59% 帧未检出(15–30 m 球 ~2 px)才是。conf 门 0.5→0.4 无效(60.9% vs 62.5%,
missed 几乎不变)→ 召回是架构/数据问题。结论:**背景鲁棒性已达成**(held-out 全部
62–83%,无 0% 悬崖),但整体水位被召回率封顶,低于场景 DR 的 VRL 路线。
下一步杠杆(按性价比):①远场召回(15–30 m 带专用头/更高分辨率/时序积分);
②跟踪跨缺失滑行(EKF coast,防重播种);③惰性加载后全量 600 局训练。
验收门:`va_sim/gate.py --detector <ckpt> --stereo`(注:eval_va 的 --detector 需配 --stereo)。

## 里程碑 T:VRL v2 纯视觉循环策略 + mjwarp 后端(2026-12-15/16)

`train_vrl.py --arch v2`(默认)重写为纯视觉循环策略:actor 只吃像素 + 6 维本体
(位置/速度/航向),12 维特权球状态只进训练期非对称 critic;每路相机 6 通道
`[cur-0.5, cur-prev]` 经 GroupNorm CNN + top-k 空间读出(13 维),带 2D 热图定位辅助损失
和 GRU 隐状态上的 3D 弹道辅助头;支持近场 + 远场(`--far`)或双目(`--stereo`,
0.60 m 基线,2×212×480 带,可选 `--stereo-world-frame` 9 维几何)。新增 `va_sim/dr_bg.py`:
不重编译 XML 的动态程序化贴图背景 DR(`--bg-dr`),`va_sim/dr_scene.py` 加贴图变体与
OOD 预设(`--scene-textured` / `--scene-ood`)。

**新增 `--backend {mujoco,mjwarp}`**(`eval_va.py` 与 `train_vrl.py`):`mjwarp` 走 UniLab
GPU 物理(`tc_catch_wheel_narrow/mjwarp`,需 CUDA + nvcc/warp);相机仍用 MuJoCo 静态渲染
模型 + `PhysicsStateApplier` 回放快照。meta 记录 backend/task。

12-14 v2 记录(32 局/格冷启动,r0.5,12–16 m/s):

| run | 迭代/wall | clean | s7 | s13 | s0 | OOD warm/checker/stripe |
|---|---|---|---|---|---|---|
| `vrl_v2_bgdr` | 115 it / 30 min | 21.9% | 28.1 | 25.0 | 21.9 | 21.9 / 25.0 / 21.9 |
| `vrl_v2_bgdr_cont` | 160 it / 40 min | 40.6% | 40.6 | 34.4 | 34.4 | 18.8 / 34.4 / 34.4 |
| `vrl_v2_stereo` | 132 it / 55 min | **43.8%** | 40.6 | 34.4 | 40.6 | **50.0** / 34.4 / 31.3 |

v2 仍远低于 v1 `vrl_scene`(95.3% clean),先继续训练再下结论;诊断指标:
`near_px/sl_px/sr_px ≈ 0.65 px`,stereo 深度误差 `st_m ≈ 0.127 m`,3D 头 `b3d_m ≈ 0.5–0.7 m`。
复现/续训命令见 `va_sim/train_vrl.py` docstring;评测 `eval_va.py --vrl <ckpt> --backend mjwarp`。

### Thor (JetPack 7.x / CUDA 13.2 / aarch64) 续训

- 环境:`~/data/envs/vrl`(torch 2.11.0+cu130、mujoco 3.11.0、warp-lang 1.16.0、
  mujoco-warp 3.11.0、unilab 以 editable 装在 `~/data/dev/UniLab`);`cuda-nvcc-13-2`
  装在 `/usr/local/cuda`,warp 首次编译内核约 1–2 min。
- `eval/teacher_baseline.py` / `eval/eval_unilab_sac.py` 的 UniLab conf 路径改为
  `$UNILAB_CONF` → 已安装 `unilab` 包 → 本机 dev 树,不再硬编码 `/home/yangg/...`。
- 训练命令(mjwarp GPU 物理,32 envs × 128 步/轮 = 4096 env-step/轮,约 110–150 s/轮;
  3 路相机 EGL 渲染是瓶颈,不是物理/梯度;`--timebox` 是硬超时,`0` 会立刻退出,
  要跑满 `--iters` 请给一个大于预计时长的秒数,如 86400):

```bash
PATH=/usr/local/cuda/bin:$PATH PYTHONNOUSERSITE=1 MUJOCO_GL=egl \
~/data/envs/vrl/bin/python va_sim/train_vrl.py \
  --arch v2 --backend mjwarp --stereo --no-grad-ckpt --bg-dr --dr --photo-aug \
  --bc-weight 5.0 --bc-warmup-iters 0 --lr 1e-4 --envs 32 --steps 128 \
  --chunk-len 32 --chunk-envs 4 --epochs 3 --timebox 86400 --iters 400 \
  --radius 0.5 --serve-speed 12 16 --seed 0 --save-every 10 \
  --init va_sim/runs/vrl_v2_thor/ppo_iter0010.pt --out va_sim/runs/vrl_v2_thor/ppo.pt
```

(前 10 轮在 `--timebox 21600` 段完成,日志存 `train_seg1.log`;续跑段从 `ppo_iter0010.pt`
开始跑满 400 轮;`epochs 3` 使 400 轮约 13–15 h 内完成。若需从头复现可把 `--init`
换成 `va_sim/runs/vrl_v2_stereo/ppo.pt`。)
- 系统组件(Thor,已实测):`jetson-stats 7.3.0`(`jtop`/`jetson_release`)、
  `cuda-nvcc-13-2`(CUDA 13.2.86)、TensorRT 11.4.1.31(python `tensorrt` + `trtexec`)、
  cuDNN 9.20.0、OpenCV 4.14.0 **with CUDA**(从源码构建到 `/usr/local`,系统
  `/usr/bin/python3` 可 `import cv2`, `cv2.cuda.getCudaEnabledDeviceCount()==1`;
  训练 venv `~/data/envs/vrl` 未链接 cv2,避免 numpy 2.x 与系统 numpy 1.x 的 ABI 冲突;
  仓库脚本不使用 cv2)。`jetson_release` 的 Libraries 行现在显示全部上述版本。
  注意 NVIDIA apt 源已从 `repo.download.nvidia.com` 切到 `repo.download.nvidia.cn`
  (备份 `/tmp/nvidia-l4t-apt-source.list.bak`)。

运行产物:`va_sim/runs/vrl_v2_thor/{train.log,metrics.json,ppo.pt,ppo_iter*.pt}`。


## 里程碑 U:Thor mjwarp v2 续训 400 轮(2026-12-16/17)

从 `vrl_v2_stereo/ppo.pt` 经 `ppo_iter0010.pt` 续训:mjwarp 后端、stereo + bg-dr + dr +
photo-aug、`--bc-weight 5.0 --bc-warmup-iters 0 --lr 1e-4`、32 envs × 128 步、
`--chunk-envs 4 --epochs 3`、`--iters 400`;共 10,885 局、抓 2105(随机策略累计 **19.3%**),
wall 53,869 s(14.96 h,Thor 上约 130–137 s/轮),`ppo_best.pt` 在约第 285 轮(滚动率峰值)。

训练内速度曲线(每 40 轮滚动):12.0% → 15.0 → 16.6 → 17.6 → 19.5 → 21.0 → **25.2%(240-279)**
→ 23.8 → 23.2 → 19.6%(360-399);末段退化,最终 `ppo.pt`(iter 400)不是最好。
感知辅助指标最终:`b3d_m` 3.66→0.61 m、`near_px/sl_px/sr_px ≈ 0.6 px`、entropy −1.69→−1.59。

冷启动评测(32 局/格,pool3000,r0.5,12–16 m/s,envs 8 × 4 批):

| checkpoint | 后端 | clean | s7 | s13 | s0 | OOD warm | checker | stripe |
|---|---|---|---|---|---|---|---|---|
| `vrl_v2_stereo`(起点) | mujoco | 43.8% (14/32) | 40.6 | 34.4 | 40.6 | **50.0** | 34.4 | 31.3 |
| `vrl_v2_thor/ppo_best.pt`(~iter285) | mujoco | **53.1%** (17/32) | **53.1** | **59.4** | **56.2** | 28.1 | **56.2** | **56.2** |
| `vrl_v2_thor/ppo.pt`(iter400) | mujoco | 28.1% (9/32) | — | — | — | — | — | — |
| `vrl_v2_thor/ppo_best.pt` | mjwarp(Thor) | **40.6%** (13/32) | — | — | — | — | — | — |
| `vrl_v2_thor/ppo.pt` | mjwarp(Thor) | 21.9% (7/32) | — | — | — | — | — | — |
| `vrl_v2_stereo` | mjwarp(Thor) | 18.8% (6/32) | — | — | — | — | — | — |

**结论:**
1. **`ppo_best.pt` 是本次训练的最佳产物**:比起点 clean +9.3 点,场景 7/13/0 +12.5/+25.0/+15.6,
   OOD checker/stripe +21.8/+24.9;唯一回退是 `warm_wall`(50.0→28.1)。终点 `ppo.pt` 已退化,应丢弃。
2. **mjwarp 与 mujoco 评测不能直接横比 v2 策略**:同一 `vrl_v2_stereo` checkpoint 在 mujoco 43.8%、
   mjwarp 21.9%(本机;Thor 18.8%)。诊断显示相机渲染几乎一致(帧差 ~0.02/255)、零动作球路
   0.8 s 内差 <1 cm、驱动响应 1 s 内差 <1 mm;差异来自落地反弹后 ~3 cm/s 的速度差在末端
   5 cm 裕度处翻转结果(`cage_min` 多处 0.02–0.09 m)。比较训练前后必须用同一后端;
   mjwarp 训练的策略能迁移回 mujoco(40.6→53.1%)。

## 里程碑 V:相机参数对齐真实 HL8046(2026-12-17)

按模组图纸 `HL8046 PD 结构图 20261030.pdf`(第 1 页参数表)替换仿真相机:
OG05B20 1/2.53"、**2592×1944**、EFL 3.9 mm、F/2.8、FOV **D85/H72/V57.1**;
`va_sim/detect.py` 现在 `W,H=2592,1944`, `FOVY=57.1`, `F_PX≈1786`, `CROP=(300,1650)`
(ball 在 teacher rollout 里 rows 360–1474,留 margin);`VACam`/`FarCam`/`StereoCam`/
`FastStereoCam` 全部改用该 fovy 与 crop 比例,`eval_va.project_world` 不再硬编码 26°;
`train_vrl` 的 v2 meta 记录 `cam_pitch_deg/cam_xy/stereo_fovy/stereo_baseline` 并用之
算世界坐标(不再硬编码 10°/-0.28/+0.75);`collect.py`/`probe_*` 相机常量同步。
仿真仍是理想针孔:未建模 TV 畸变(<0.5%)、定焦/景深(1.5 m,0.68 m~INF)、
CRA/相对照度 67%、传感器噪声/RAW Bayer。安装位姿/基线与 PDF 无关,沿用仿真假设
(双目 ±0.30 m 基线 0.60 m,前缘 y=-0.28,z=0.75,上仰 10°;PDF 为单模块且不含安装孔位)。

全分辨率双目样例图(本地,球在 11.9 m 处约 10 px):
`va_sim/camera_samples/HL8046_left_2592x1944.png`、
`HL8046_right_2592x1944.png`、缩略拼图 `HL8046_pair_preview_648x486_each.png`。

对齐后的 Thor 重训(从 `vrl_v2_thor/ppo_best.pt` 权重迁移,67/67 键):
mjwarp 后端、stereo + bg-dr + dr + photo-aug,`--envs 16 --steps 64 --epochs 2`
(2x 训练渲染分辨率 972×729 -> band 504×972,近场 512×384),`--iters 400 --timebox 86400`:
产物 `va_sim/runs/vrl_v2_thor_hl8046/`。注意 2592×1944 全分辨率每步渲染+CNN 太慢
(实测 16 envs×64 steps×1 epoch 在 972×729 已 113 s/轮),训练流使用 0.375× 下采样
但保持 4:3 画幅、57.1° FOV 与相同像素角度;真实部署时需同样下采样/裁剪。
