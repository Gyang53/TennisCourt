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
