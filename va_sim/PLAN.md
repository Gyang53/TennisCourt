# va_sim — 仿真训练 VA（Vision-Action）策略：里程碑 A

目标：用仿真相机图像 + 本体状态，训练一个 3 维动作策略（forward/left/yaw），模仿
`eval/online_teacher.py` 的模型教师（61 维状态冷启动 98.4%）。**不含语言**。

## 决策链

1. 教师闭环采数据（16–20 m/s，r1.5，`tc_catch_wheel_narrow/mujoco`）；
2. 策略输入 = T 帧历史图像（提供球速）+ 12 维本体状态（借 61 维 obs 的前 12 维）；
3. 输出 = 与教师同单位的 3 维原始动作（`env.step` 直接吃）；
4. MSE 行为克隆；闭环冷启动评测，与教师/状态策略对照。

## 目录契约

```
va_sim/
  API_NOTES.md      recon 实测的环境/教师/渲染 API（先写）
  dataset.py        数据集读取（帧堆叠、归一化）
  xcollect.py       （实现名以 API_NOTES 为准）教师闭环采集 -> data/<name>/
  model.py          VAPolicy: frames(B,T,3,H,W)+state(B,12) -> action(B,3)
  train_va.py       训练；checkpoint {"model", "meta"}
  eval_va.py        闭环冷启动评测；--teacher 模式做同一 harness 的教师 sanity
  README.md         命令 + 数字 + 结论
  data/ runs/       gitignored
```

## 数据集格式

- `data/<name>/index.json`：episode 列表、相机参数、T、H、W、任务、种子；
- `data/<name>/ep_XXXX.npz`：`state (T,12) float32`、`action (T,3) float32`（原始 env 单位）、
  `done (T,) bool`、`caught`、`serve` 元信息；
- 图像：`data/<name>/img/ep_XXXX_YYYY.jpg`（RGB q90；若 PIL 不可用则 npz uint8）。

## 模型契约

- `VAPolicy(frames, state)`，frames = (B,T,3,H,W) ∈ [0,1]，state = (B,12)；
- 输出 (B,3)，范围 = 动作包线（线性头 + 剪切），与数据集 `action` 同单位；
- checkpoint 带 `{"T","H","W","state_dim","action_lo","action_hi"}`，评测端据此重建。

## 验收（里程碑 A）

1. 采集 → 训练 → 评测三步可复现；
2. 同一评测 harness 里教师冷启动 ≥85%（证明 harness 正确）；
3. VA 冷启动 ≥64 局，给出总接球率（任何数字都要如实记录）；
4. 若 <25%，在 README 写清归因（球像素太小 / 动作滞后 / 数据量 / 别的），不做继续调参。

## 相机

优先场景自带 `LeftCam`；若球在 3 m 处 <8 px，则在内存里用 `mujoco.MjSpec` 加一个
窄 FOV 相机（不改 committed XML），参数由 recon 实测确定。

## 里程碑 B：远场双流（2026-12-03）

问题：VACam 256×192 只有接球前 ~0.5 s 可见球（5 m 外 ~2 px），视觉-only 闭环 9.4%。

方案：加 `VAFarCam`（同视点，fovy 26°，1920×1080 渲染后裁垂直带 1920×640），球从发球
（20–25 m）起可见；近场流保留 256×192。

契约：
- 数据 `data/train_r05_far/`：`img/`（near 256×192）+ `img_far/`（far 1920×640），
  `index.json` 带 `near`/`far` 相机块、每局双流 `ball_visible`；
- 模型 `VAPolicy(meta)`：`forward(near (B,T,3,192,256), far (B,T,3,640,1920), state (B,12)) -> (B,3)`；
  meta 含 `T,H,W,Hf,Wf`、`ball_state_masked=true`（球状态通道恒屏蔽，可部署配置）；
- 评测：`eval_va.py` 每步渲染双流，checkpoint meta 决定 T/分辨率；冷启动 64 局。
