# UniLab 强化学习指导（接球任务，2026-12-02 版）

本文件是 UniLab 接球任务**当前**的训练与评测指南，取代 `unilab-motrixsim-guide.md`
§6 的旧流程（旧文保留作 MotrixSim 引擎背景）。目标读者：第二天要接着训、接着评的人或
AI 助手。所有命令都在 `/home/yangg/data/tennis_robot` 下执行。

## 0. 先看结论

| 项目 | 当前值 |
| --- | --- |
| 交付策略（单接球） | `policies/bc_teacher.pt`，冷启动 **98.4%**（16–20 m/s，r1.5，MuJoCo=mjwarp） |
| 交付策略（两阶段） | `policies/bc_catch_return.pt`，接球 **95.3%** / 自行返回 **99.2%**，回家 4.3 s |
| 训练方式 | 模型教师 → BC → 1 轮 DAgger（**不是**纯 RL） |
| 纯 RL 天花板 | 从零 SAC 20–40%；跨档 warm start 会崩（58.7% → 34.7%） |
| 评测口径 | 冷启动、固定发球池、按横向分层；多轮平均虚高约 25 点 |

如果只想跑起来：`python train/bc_teacher.py --twostage --view ...`（§4.4）。要训新档位，走 §6 的 SOP。

## 1. 栈与解释器

| 组件 | 位置/用法 |
| --- | --- |
| 解释器 | `/home/yangg/data/miniforge3/envs/ms/bin/python`（torch + uniLab + mjwarp + mujoco） |
| 环境变量 | `PYTHONNOUSERSITE=1` |
| UniLab 源码/配置 | `/home/yangg/data/dev/UniLab/src/unilab`（`ms` 里为 editable 安装） |
| 本仓库任务配置 | `unilab_conf/sac/task/tc_*`（通过 `hydra.searchpath` 注入） |
| 参考栈（MotrixSim/ROS2） | `tennis_robot/.venv`，**没有 torch**，跑不了策略网络 |

两个后端：

- `mjwarp`：训练/批量评测，GPU（RTX 5060），约 3–5k env-steps/s；
- `mujoco`：CPU，结果与 mjwarp 一致（同一 checkpoint 49.0% vs 48.0%），用于确定性评测；
- `motrix`：**不可用**——双根场景（机器人+球）无法重置球，见 §7。

## 2. 任务定义

当前生产任务：`tc_catch_wheel_narrow`（单接球）与 `tc_catch_wheel_return_narrow`（两阶段）。

| 项 | 值 |
| --- | --- |
| 场景 | `assets/tennis_catch_wheel/scene_wheel.xml`（抬升篮筐，40 关节：4 驱动轮 + 36 被动辊子） |
| 发球 | 16–20 m/s，首落点半径 1.5 m，aim (-5.6, 0)，过网余量 0.6–1.0 m |
| 物理 | `sim_dt 0.0005`，`ctrl_dt 0.02`（40 子步/控制步） |
| 观测 | 61 维 = 12（基座位姿/速度/朝向 + 球相对位姿/速度）+ 16×3（球轨迹采样）+ 1（age） |
| 动作 | 3 维归一化 `(forward, left, yaw)`；`WheelDriveAction` 做斜坡 + 麦轮逆解 + 轮速 slew |
| 包线（v2） | `vmax [4.0, 5.5, 3.0]`、`accel/decel [5, 8]`、`yaw_accel 3.0`（横向专用放大） |
| 接球判定 | 基座系 `\|x\|<0.21`、`\|y\|<0.21`、`0.344<z<0.704` |
| 单接球终止 | `caught` / `ball_out` / `robot_out` / `time_out`（4 s） |
| 两阶段 | 接住或 4 s 后切 `phase=1`；`reset_ball_serve` 只发新球不传送；`return_complete`（到点+朝向+保持 10 步）结束 |

### 2.1 怎么构建 env（所有脚本的统一入口）

```python
from hydra import compose, initialize_config_dir
from unilab.base.env_factory import registry_env_factory
from unilab.visualization.interactive_playback import build_offpolicy_env_cfg_override

with initialize_config_dir(config_dir="/home/yangg/data/dev/UniLab/src/unilab/conf/sac", version_base="1.3"):
    cfg = compose(config_name="config", overrides=[
        "task=tc_catch_wheel_narrow/mjwarp",
        "hydra.searchpath=[file:///home/yangg/data/tennis_robot/unilab_conf/sac]",
    ])
override = build_offpolicy_env_cfg_override("sac", cfg, root_dir=REPO)
env = registry_env_factory(cfg.training.task_name, cfg.training.sim_backend)(num_envs, override)
```

要点：

- 仓库 YAML 的 term 路径是 `catch_tasks.*`，UniLab 自带的同名任务用
  `unilab.tasks.catch.mecanum.*`；两份 `manager_terms.py` 内容一致。用仓库配置训练时以仓库为准。
- `sim2sim` 契约检查只在 `play_interactive` 播放 UniLab 旧 run 时触发，需要三个
  `unilab.tasks...` 覆盖（见 §5.2）。
- 想换后端只改 `cfg.training.sim_backend` 或用 `--backend`。

## 3. 评测：唯一可信的口径

### 3.1 冷启动协议（必须）

1. 每个 batch 新建 env；
2. 每行只计**第一局**（episode == envs），后续局不计分；
3. 固定 `cfg.seed`（否则 env 用 `secrets.randbits`），`init_state()` 后清零
   `state.info["steps"]` 与 `env.episode_length_buf`（否则首局被随机截断）；
4. 发球池固定（`--fixed-serves N`，按 reset 顺序发放），逐 batch 换种子；
5. 结果按 `|y|` 分层报告（`<1.5`、`1.5–3`、`≥3`）。

为什么：同一策略冷启动 19–26%，第 2 局起 55–67%，多轮平均 47%；把 36 个辊子关节也复位
（`tc_catch_wheel_clean`）后现象仍在，说明是跨 episode 的隐藏状态。部署是每球冷启动，
所以只认冷启动数字。

### 3.2 常用命令

```bash
PY=/home/yangg/data/miniforge3/envs/ms/bin/python
export PYTHONNOUSERSITE=1

# 策略冷启动评测（注意包线覆盖必须与训练一致）
$PY eval/eval_unilab_sac.py --ckpt policies/bc_teacher.pt \
  --task tc_catch_wheel_narrow/mujoco --envs 64 --fixed-serves 64 \
  --pool-seed 3000 --seed 0 \
  --vmax 4.0 5.5 3.0 --accel 5.0 8.0 --decel 5.0 8.0 --yaw-accel 3.0 --stats

# 两阶段整循环评测
$PY train/bc_teacher.py --twostage --mode eval --policy-in policies/bc_catch_return.pt \
  --task tc_catch_wheel_return_narrow/mujoco --envs 64 --eval-episodes 128 --eval-seed 5000 --no-calibrate
```

### 3.3 脚本与数字的对应

| 脚本 | 测什么 |
| --- | --- |
| `eval/eval_unilab_sac.py` | 单接球策略，固定发球池、冷启动、`--stats` 输出 yaw/倾角 |
| `train/bc_teacher.py --mode eval` | 两阶段整循环（接球/返回/回家时间/终点误差/传送） |
| `eval/teacher_baseline.py` | oracle 教师上界（记录球路） |
| `eval/online_teacher.py` | 在线教师（可部署）与 `--view` |

同一 checkpoint 在 mjwarp 与 MuJoCo 上应一致（49.0 vs 48.0）；**MotrixSim viewer 只用于
目检**（同一 checkpoint 1/10）。

## 4. 当前生产流程：教师 → 蒸馏

### 4.1 教师

`eval/online_teacher.py`：每控制步用球的当前位姿做 2 ms Verlet 积分（含阻力、反弹），
取"从 home 可达"的第一个接球窗；闭环保留最近目标。球模型先用记录数据校准：

| 参数 | 拟合值 | 备注 |
| --- | --- | --- |
| 阻力 | 0.02123 1/m（0.953×`ball_physics.DRAG_K`） | mjwarp 是**分量式** `-k·\|v_i\|·v_i` |
| 恢复系数 | 0.744 | 逐球 ±0.027，与速度无关 |
| 切向保留 | vx 1.000 / vy 0.859 | 各向异性 |

冷启动 96.1%（v2 包线）；预测误差 1.4 cm / 23 ms。

### 4.2 采数据与训练

```bash
$PY train/bc_teacher.py --twostage --mode train --data /tmp/bc_teacher/twostage_demos.npz \
  --out policies/bc_catch_return.pt --init-policy policies/bc_teacher.pt --epochs 80 --no-calibrate

$PY train/bc_teacher.py --twostage --mode dagger --policy-in policies/bc_teacher.pt \
  --data /tmp/bc_teacher/twostage_demos.npz --out policies/bc_catch_return.pt \
  --init-policy policies/bc_teacher.pt --dagger-episodes 320 --dagger-seed 2300 --epochs 160 \
  --wsmall 6 --wscale 0.06 --wmin 0.004 --no-calibrate
```

经验：

- BC 单接球 74%、两阶段返回 86%；**1 轮 DAgger 后**分别到 98.4% 与 99.2%；
- 小动作加权（`--wsmall/--wscale/--wmin`）解决最后 2–8 cm 的悬停欠驱动；
- 数据量级：1600 局 / 24 万条足够，采样+训练约 6 分钟（64 envs）。

### 4.3 网络与格式

61→512→256→128→3（LayerNorm+SiLU+tanh），保存为
`{"actor": state_dict, "obs_dim": 61, "hidden": 512}`；`eval/eval_unilab_sac.py`
与 `train/bc_teacher.py` 的 `SACActor` 直接 strict-load。

### 4.4 实况

```bash
DISPLAY=:0 $PY train/bc_teacher.py --view --policy-in policies/bc_teacher.pt          # 单接球
DISPLAY=:0 $PY train/bc_teacher.py --twostage --view --policy-in policies/bc_catch_return.pt \
  --task tc_catch_wheel_return_narrow/mujoco --view-episodes 12 --view-serves 6 --no-calibrate
```

## 5. 纯 RL 训练（保留路径，但不推荐）

```bash
$PY -m unilab.scripts.train_sac task=tc_catch_wheel_narrow/mjwarp \
  "hydra.searchpath=[file://$PWD/unilab_conf/sac]" \
  training.log_root=/home/yangg/data/dev/UniLab/logs training.no_play=true \
  algo.num_envs=512 algo.max_iterations=24000
```

实测：

| 设置 | 结果 |
| --- | --- |
| 从零 SAC，24k 迭代，r1.5 | 20.5% / 20.0% / 18.1%（8k/12k/16k） |
| 从零 SAC，80k 迭代，r4.9 | ~40% |
| 同档续训 16k | 36–42% 平台 |
| 跨档 warm start（r4.9→r1.5） | 58.7% → 34.7%（1000 迭代内） |

- 训练日志的 `reward/catch` 不是接球率，不能选 checkpoint；
- 续训只在**同分布**上做；否则从零开始；
- 想用上 v2 包线，训练配置必须和评测/部署的 `vmax/accel/decel` 一致。

### 5.1 两个阶段的相位（两阶段任务）

`catch_state(env).phase`：0 接球，1 返回。接住/球出界/4 s 后自动切 1；返回阶段观测里的
球通道被置零，所以单策略可以分辨相位。`reset_ball_serve` 不传送机器人，只有返回失败的行
会被放回原点——这是"不刷新、自己开回"的实现基础。

### 5.2 用 play_interactive 播放旧 run

需要三个覆盖让契约字符串与旧 run 一致：

```bash
$PY -m unilab.scripts.play_interactive --algo sac --task tc_catch_wheel_narrow --sim mujoco \
  "hydra.searchpath=[file://$PWD/unilab_conf/sac]" \
  algo.load_run=<run 目录> +algo.checkpoint=model_58000.pt \
  interactive.action_mode=policy \
  env.observations.policy.terms.ball_path.func=unilab.tasks.catch.mecanum.manager_terms.BallPathObservation \
  env.observations.policy.terms.base_state.func=unilab.tasks.catch.mecanum.manager_terms.base_state \
  env.actions.wheel_drive._target_=unilab.tasks.catch.mecanum.manager_terms.WheelDriveActionCfg
```

## 6. 新档位 SOP

1. 复制 `unilab_conf/sac/task/tc_catch_wheel_narrow/`，改发球分布与包线；
2. 跑在线教师冷启动，确认任务可解（目标 ≥85%）；
3. 采 1000–2000 局教师示范，BC；不足 85% 加 1–2 轮 DAgger；
4. 冷启动 + 分层评测（§3）；
5. MuJoCo `--view` 目检 8–12 局；
6. 数字和命令写进 `docs/`，提交并推 `origin` 与 `asic`。

## 7. 坑与调试

| 现象 | 原因/解法 |
| --- | --- |
| 多轮平均比冷启动高 25 点 | 跨 episode 隐藏状态；只认每行第一局 |
| 同一策略两次评测差 5 点 | 发球池/seed 不同；用 `--fixed-serves` + 固定 `--pool-seed` |
| 结果记到下一条发球 | autoreset 在 step 内换发球；在 reset 边界先记 `prior_serve` |
| `cfg.seed=None` | env 自取随机种子；显式设置并清零初始 episode 计数器 |
| 训练/评测差很多 | 包线 `vmax/accel/decel` 不一致，或观测/reset 不一致 |
| `motrix` 后端报球无法 reset | 双根场景不支持；用 mjwarp/mujoco |
| MotrixSim viewer 几乎接不住 | 引擎差异（1/10）；用 MuJoCo 判断 |
| 策略在 viewer 里抖动 | viewer 缺训练同款 wheel slew；现版本 velocity 模式已补 |
| 动作饱和但接不住 | 先看是否用了横向包线（vmax 第 2 项 5.5） |
| `play_interactive` 报契约不匹配 | 三个 `unilab.tasks...` 覆盖（§5.2） |

## 8. 代码地图

| 路径 | 作用 |
| --- | --- |
| `eval/online_teacher.py` | 在线教师（校准、预测、控制、冷启动评测、实况） |
| `eval/teacher_baseline.py` | oracle 教师（记录→回放）+ 冷启动协议 |
| `eval/eval_unilab_sac.py` | 策略冷启动评测（固定池、分层、`--backend`） |
| `train/bc_teacher.py` | 教师示范采集、BC、DAgger、两阶段、实况 |
| `catch_tasks/manager_terms.py` | 观测/奖励/终止/事件/动作 term |
| `catch_tasks/return_controller.py` | 返回原点的模型控制器（教师用） |
| `unilab_conf/sac/task/tc_*` | 任务配置（narrow / return_narrow / fastv2 / clean / 历史） |
| `policies/bc_teacher.pt`、`policies/bc_catch_return.pt` | 交付策略 |

参考文档：`CATCH_CONTROLLER_2026-12-01.md`（模型参数/命令）、`RL_LESSONS.md`
（经验与反模式）、`RESULTS_FAST_ENVELOPE.md`（包线实验）、
`unilab-motrixsim-guide.md`（MotrixSim 引擎入门，历史流程）。
