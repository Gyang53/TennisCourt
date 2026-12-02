# AI Agent 操作手册：用 UniLab 训练接球强化学习（2026-12-02）

面向 AI 编程助手。目标：在 `/home/yangg/data/tennis_robot` 里安全地改配置、跑训练、评测、
演示、记录并提交，不走弯路。人类版背景见 `UNILAB_RL_GUIDE.md`。

## 0. 你的默认判断

1. **先确认任务可解，再训练**：用在线教师（`eval/online_teacher.py`）跑冷启动。教师
   <85% 时不要开始训策略，先调任务或教师。
2. **优先蒸馏，不是纯 RL**：教师示范 + BC + 1 轮 DAgger（`train/bc_teacher.py`）在本任务
   是 98% 级；从零 SAC 是 20–40% 级，且跨档续训会崩。
3. **只信冷启动数字**：每行一局、固定 seed、清零初始计数器、固定发球池、按 `|y|` 分层。
   多轮平均会虚高约 25 点。训练日志的 `reward/catch` 不是接球率。
4. **只在最终演示引擎下结论**：mjwarp ≈ MuJoCo（差 1 点）；MotrixSim viewer 不是判据
   （同一 checkpoint 1/10）。要在窗口里看，用 MuJoCo。

## 1. 开工自检（30 秒）

```bash
cd /home/yangg/data/tennis_robot
PY=/home/yangg/data/miniforge3/envs/ms/bin/python
export PYTHONNOUSERSITE=1
$PY -c "import torch, mujoco, unilab; print(torch.__version__, mujoco.__version__)"
git status --short            # 只应有你预期的改动
nvidia-smi --query-gpu=memory.used --format=csv,noheader   # 别和别人抢显存
```

- 解释器只用 `ms`：`.venv` 没有 torch。
- 命令从仓库根执行；Hydra 配置目录是绝对路径，`hydra.searchpath` 指本仓库的 `unilab_conf`。
- 单进程；env 数 ≤64（8 GB 显存）。不要并行跑两个训练。

## 2. 任务与配置的硬约束

| 项 | 值 |
| --- | --- |
| 任务 | `tc_catch_wheel_narrow/{mjwarp,mujoco}`（单接球）、`tc_catch_wheel_return_narrow/*`（两阶段） |
| 场景 | `assets/tennis_catch_wheel/scene_wheel.xml` |
| 观测/动作 | 61 维 / 3 维归一化 `(forward, left, yaw)` |
| 包线 v2 | `vmax [4.0,5.5,3.0]`、`accel/decel [5,8]`、`yaw_accel 3.0`；**训练、评测、演示必须一致** |
| 发球 | 16–20 m/s，首落点半径 1.5 m，aim (-5.6, 0) |
| 终止 | 单接球：caught/ball_out/robot_out/time_out；两阶段：returned/robot_out/time_out |

改任何一项都要同步检查：

- `unilab_conf/sac/task/<task>/*.yaml` 与代码里的默认值；
- 评测命令的 `--vmax/--accel/--decel/--yaw-accel` 覆盖（`eval_unilab_sac.py`）；
- 策略文件里的 `obs_dim/hidden`（本任务 61/512）。

## 3. 标准工作流（每次改动都走）

### 3.1 冒烟（<1 分钟）

```bash
# 配置能否 compose + env 能否构建
$PY eval/eval_unilab_sac.py --ckpt policies/bc_teacher.pt \
  --task <task>/mjwarp --envs 8 --fixed-serves 8 --seed 0 2>&1 | tail -5
```

冒烟失败先修配置，不要开始长跑。

### 3.2 教师冷启动（判断任务是否可解）

```bash
$PY eval/online_teacher.py --backend mujoco --cold-batches 1 --envs 16   # 快
$PY eval/online_teacher.py --backend mujoco --cold-batches 4             # 完整
```

期望：≥90%。低于 85% 时检查横向包线（`--controller legacy` 对照）、发球分布、接球框几何。

### 3.3 采集 + BC + DAgger

```bash
$PY train/bc_teacher.py --twostage --mode train --data /tmp/bc_teacher/twostage_demos.npz \
  --out policies/<name>.pt --init-policy policies/bc_teacher.pt --epochs 80 --no-calibrate
$PY train/bc_teacher.py --twostage --mode dagger --policy-in policies/<name>.pt \
  --data /tmp/bc_teacher/twostage_demos.npz --out policies/<name>.pt \
  --init-policy policies/bc_teacher.pt --dagger-episodes 320 --dagger-seed 2300 --epochs 160 \
  --wsmall 6 --wscale 0.06 --wmin 0.004 --no-calibrate
```

单接球（非两阶段）去掉 `--twostage`，用 `--mode all`。

### 3.4 冷启动评测（必做）

```bash
# 单接球：至少两个 pool seed，两个后端
for s in 3000 3001; do
  $PY eval/eval_unilab_sac.py --ckpt policies/<name>.pt --task tc_catch_wheel_narrow/mujoco \
    --envs 64 --fixed-serves 64 --pool-seed $s --seed 0 \
    --vmax 4.0 5.5 3.0 --accel 5.0 8.0 --decel 5.0 8.0 --yaw-accel 3.0 --stats
done

# 两阶段
$PY train/bc_teacher.py --twostage --mode eval --policy-in policies/<name>.pt \
  --task tc_catch_wheel_return_narrow/mujoco --envs 64 --eval-episodes 128 --eval-seed 5000 --no-calibrate
```

报告必须包含：总体、`|y|` 三层、后端、pool seed。只报一个数字 = 不合格。

### 3.5 演示（MuJoCo）

```bash
DISPLAY=:0 $PY train/bc_teacher.py --view --policy-in policies/<name>.pt \
  --task tc_catch_wheel_narrow/mujoco --view-episodes 8
DISPLAY=:0 $PY train/bc_teacher.py --twostage --view --policy-in policies/<name>.pt \
  --task tc_catch_wheel_return_narrow/mujoco --view-episodes 8 --no-calibrate
```

窗口是留给人的；你要做的是检查日志里的每局结果，并在有人要求时保持窗口运行。

### 3.6 记录 + 提交

- 结果写进 `docs/`（数字、协议、命令、日期；对照 `CATCH_CONTROLLER_2026-12-01.md` 的格式）。
- 提交信息写"改了什么 + 关键数字"，不要写过程叙事。
- 推送 `origin` 与 `asic` 两个远端；`backup_videos/` 不要提交。

## 4. 何时用 RL、何时用蒸馏

```
任务是否可解（教师冷启动 ≥85%）？
├─ 否 → 修任务/教师（包线、发球分布、接球几何），不要开始训练
└─ 是 → 是否有可用的模型教师？
    ├─ 有 → 蒸馏（BC+DAgger），通常 1–2 小时到 90%+
    └─ 无 → 纯 RL 只作最后手段：
         · 从零、同分布、固定 seed
         · 训练日志指标不作数，1000–2000 迭代就用冷启动评测抽检
         · 平台期超过 4000 迭代（相对提升 <1 点）就停，不要加迭代硬堆
```

## 5. 症状 → 检查（按顺序）

| 症状 | 第一个检查 | 修复 |
| --- | --- | --- |
| 接球率 20% 左右且不涨 | 是否用了 v2 横向包线？ | 评测/训练统一 `vmax [4.0,5.5,3.0]` |
| 总体好、`\|y\|≥3 m` 差 | 横向包线/预测点深度 | 只放大横向轴，重训 |
| 两次评测差 5 点 | 发球池/seed 不同 | `--fixed-serves` + 固定 `--pool-seed` |
| 多轮比首局高 25 点 | 跨 episode 隐藏状态 | 只认每行第一局 |
| 结果记到别的发球上 | autoreset 在 step 内换球 | reset 边界记 `prior_serve` |
| 首局很短/被截断 | 初始 episode 计数器随机 | 固定 `cfg.seed`，清零 `steps`/`episode_buf` |
| 训练好、viewer 差 | 引擎差异 | 用 MuJoCo 判断 |
| 返回停在 2–8 cm | 小动作欠驱动 | DAgger + `--wsmall/--wscale/--wmin` |
| `play_interactive` 报契约不匹配 | 旧 run 用 `unilab.tasks...` | 三个 func 覆盖（见 `UNILAB_RL_GUIDE.md` §5.2） |
| motrix 后端 reset 报错 | 双根场景 | 用 mjwarp/mujoco |

## 6. 改动边界

- **可以改**：`unilab_conf/sac/task/tc_*`、`train/`、`eval/`（新增脚本优先）、`policies/`、`docs/`。
- **谨慎改**：`catch_tasks/manager_terms.py`、`unilab_conf` 共享参数——会改变所有任务的语义；
  改完必须重跑单接球与两阶段的冷启动，确认没有回退。
- **不要改**：`assets/*.xml`（生成器输出）、`.venv`、`/home/yangg/data/dev/UniLab`（另一个仓库；
  必须改时在报告里说明）。
- 新任务一律新建目录，不要覆盖旧任务；旧策略必须能用旧配置复现。

## 7. 验收清单（提交前）

- [ ] 配置能 compose，8 环境冒烟通过；
- [ ] 教师或策略冷启动 ≥ 目标，两个 pool seed、两个后端一致；
- [ ] `|y|` 三层都有数字，没有明显塌陷层；
- [ ] 演示日志显示每局结果（接球/返回/耗时/终点误差）；
- [ ] 文档记录了协议、命令、数字与日期；
- [ ] `git status` 干净（除 `backup_videos/`），提交信息含关键数字。

## 8. 常用路径与时间预算

| 操作 | 位置 | 时间（64 envs） |
| --- | --- | --- |
| 教师冷启动 4×64 | `eval/online_teacher.py` | ~2–4 min |
| BC 采集 1600 局 + 训练 | `train/bc_teacher.py --mode train` | ~4 min |
| DAgger 1 轮 | `train/bc_teacher.py --mode dagger` | ~3 min |
| 单接球冷启动 2×64×2 后端 | `eval_unilab_sac.py` | ~1 min |
| 两阶段冷启动 128×2 | `train/bc_teacher.py --mode eval` | ~1–2 min |
| SAC 从零 24k 迭代 | `unilab.scripts.train_sac` | ~1.5 h（且大概率不达标） |

遇到工具或环境异常（命令输出与文档不符、导入失败、GPU 被占用），先复现并记录，再改代码；
不要用"重跑一次看看"代替诊断。
