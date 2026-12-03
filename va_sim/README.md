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
```

## 文件

| 文件 | 作用 |
|---|---|
| `API_NOTES.md` | 环境/教师/渲染 API 实测记录（recon，全部 snippet 已执行） |
| `collect.py` `dataset.py` | 教师闭环采集 + 数据集读取 |
| `model.py` `train_va.py` | VAPolicy + BC 训练 |
| `eval_va.py` | 闭环冷启动评测（teacher/ckpt/random、`--ball-state` 消融、失误遥测） |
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

