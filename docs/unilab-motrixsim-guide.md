# UniLab 强化学习 × MotrixSim 物理仿真入门指南

> 以本项目的麦轮网球机器人为例：同一份 MJCF 既能用 MotrixSim 直接跑，也能交给
> UniLab 做批量强化学习，还能把 UniLab 训出的策略放回 MotrixSim 里看。
>
> 环境基线：Ubuntu 24.04 · Python 3.12 · `motrixsim 0.10.1` ·
> `unilab 1.5.11` · `unisim-core 2.7.2`。API 片段和标注为“实测”的数字都在本机
> 核对过；训练命令按已安装版本整理，首次运行可能需要额外的资源/编译准备。
>
> 读法：第 1–4 章以 MotrixSim 为主，裸引擎就能跑通；第 5–6 章接 UniLab 的
> 任务与训练；第 7–8 章解释后端行为、排错和验收。

---

## 1. 先看清三层结构

### 1.1 三个东西各自负责什么

| 层 | 组件 | 在本项目里的角色 |
|---|---|---|
| 物理引擎 | **MotrixSim** | 解析 MJCF、做多体动力学/接触求解、提供执行器、传感器、相机和交互式渲染器 |
| RL 基础设施 | **UniLab** | Hydra 任务契约、并行环境、SAC/PPO/APPO/FlashSAC 训练、checkpoint、评测与回放 |
| 任务实现 | 本仓库 + UniLab 任务包 | 麦轮底盘、球、球网、接球奖励、发球分布、观测/动作定义 |

MotrixSim 是**引擎**，不是训练框架；UniLab 是**训练框架**，自己不实现物理。
把两者接起来的是 `unisim` 的 `MotrixBackend`：它把 UniLab 的批量控制量写进
`SceneData`，推进若干物理步，再把状态读回 Torch。

```mermaid
flowchart TB
    subgraph Train["训练侧"]
        U["UniLab<br/>Hydra owner YAML<br/>manager terms"]
        L["Learner<br/>SAC / PPO / FlashSAC<br/>CUDA 或 CPU"]
    end
    subgraph Sim["仿真侧"]
        B["unisim.backend.motrix<br/>MotrixBackend"]
        S["MotrixSim<br/>SceneModel + SceneData<br/>CPU / Rust"]
    end
    U --> B
    B -->|"批量 ctrl"| S
    S -->|"dof / link / sensor"| B
    B -->|"packed host bridge"| L
    L -->|"action"| U
```

### 1.2 路线选择

| 你想做的事 | 推荐路线 | 原因 |
|---|---|---|
| 验证模型、调执行器/传感器、看机器人动起来 | **裸 MotrixSim**（本仓库 `.venv`） | 没有训练框架的中间层，问题定位最快 |
| 训练接球策略（当前生产路径） | MotrixSim 批量环境（`train_catch.py` / MotrixLab） | 物理参考与验收一致 |
| 用 UniLab 做 RL 实验、跑单根任务 | **UniLab + mjwarp / motrix**（`ms` conda 环境） | 任务契约、512 并行世界、GPU learner |
| 把训练好的策略放回 MotrixSim 看 | `view_unilab_catch.py` | 用 MotrixSim 的渲染器和物理参考模型做 sim2sim 目检 |

### 1.3 两个 Python 环境

项目里同时存在两套环境，不要混用：

| 环境 | 位置 | 装了什么 | 用途 |
|---|---|---|---|
| 项目 venv | `.venv/` | `motrixsim 0.10.1`、`mujoco 4.0.1`、`numpy` | 裸引擎脚本、渲染、ROS2 桥接 |
| conda `ms` | `~/data/miniforge3/envs/ms` | `unilab 1.5.11`、`unisim-core 2.7.2`、`motrixsim 0.10.1`、`mjwarp`、`torch 2.11` | UniLab 训练/评测 |

UniLab 以 editable 方式装在 `ms` 里，源码指向 `~/data/dev/UniLab`：

```bash
/home/yangg/data/miniforge3/envs/ms/bin/python -c \
  "import unilab, motrixsim; print(unilab.__file__, motrixsim.__file__)"
```

`train` 和 `eval` 是 UniLab 的 console script；`eval` 同时是 shell 内建命令，
所以文档里统一写全路径。

---

## 2. 十分钟跑通 MotrixSim

### 2.1 安装

项目 venv 已经装好。全新环境只需要：

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python motrixsim numpy
```

MotrixSim 是预编译的 Python 包，**不需要 CMake、CUDA 或编译器**；物理在 CPU
上跑（Rust 后端），GPU 只可能用于 learner。

UniLab 侧则用 extra 选择后端：

```bash
cd ~/data/dev/UniLab
uv sync --extra motrix     # 只装 MotrixSim 后端
uv sync --extra mjwarp     # 训练接球任务用的 GPU 物理后端
```

### 2.2 最小可运行示例

在仓库根目录新建 `try_motrix.py`（或直接交互运行）：

```python
import motrixsim as mtx
import numpy as np

model = mtx.load_model("tennis_robot.xml")   # 单体机器人，无球场
data = mtx.SceneData(model)                  # 单环境状态
model.forward_kinematic(data)                # 必须先算一次正向运动学

print(model.num_links, model.num_joints, model.num_dof_pos, model.num_actuators)
print(data.dof_pos[:7])                      # 自由基座：x y z qx qy qz qw
print(model.get_link_poses(data)[0])         # link 0 = base

for _ in range(int(1.0 / model.options.timestep)):   # 推进 1 s
    data.actuator_ctrls = np.zeros(4, dtype=np.float32)
    mtx.step(model, data)

print(model.get_link_poses(data)[0, :3])     # base 的位置
```

本机输出（数值会因版本/模型略有差异）：

```text
41 40 47 4
[0.    0.    0.156 0.    0.    0.    1.   ]
[ 0.     0.     0.156 -0.    -0.    -0.     1. ]
[9.63e-08 1.33e-06 1.56e-01]
```

几个容易误读的点：

- `Motphys profiler initialized: disabled` 是正常提示，不是错误。
- `SceneData(model)` 是**单环境**；`SceneData(model, batch=[N])` 才是 N 个并行世界。
- 单环境下 `get_link_poses` 返回 `(num_links, 7)`；批量下返回 `(N, num_links, 7)`。
- 自由基座的四元数是 **xyzw**（`w` 在最后），而 MJCF 文件里写的是 `wxyz`。

### 2.3 先跑模型，再谈训练

新手最常见的错误是模型还没验证就开始接训练框架。建议顺序固定为：

1. `load_model` 能过；
2. `forward_kinematic` 后位姿不是全 0；
3. 给执行器一个已知指令，机器人按预期方向动；
4. 传感器读数在静止时合理（IMU 加速度 `+9.81`，ROS 约定 `-9.81`）；
5. 再加 batch、加渲染、接 UniLab。

---

## 3. MotrixSim 的三个核心对象

日常只需要记住 `SceneModel`、`SceneData`、`step`：

| 对象 | 含义 | 典型操作 |
|---|---|---|
| `SceneModel` | 静态模型：刚体、关节、geom、执行器、传感器、选项 | `load_model(path)`、按名查询、读 `options` |
| `SceneData` | 动态状态：`dof_pos`、`dof_vel`、`actuator_ctrls` | `SceneData(model[, batch])`、读/写状态、`reset` |
| `step` | 推进一个物理步 | `motrixsim.step(model, data)` 或 `model.step(data)` |

### 3.1 模型侧常用 API

```python
model.link_names          # 所有 link 的名字
model.joint_names         # 所有 joint 的名字
model.actuator_names      # 执行器名字，顺序 = actuator_ctrls 的顺序
model.geom_names
model.site_names

model.get_body("base")    # 按名取对象
model.get_joint("FL_wheel_joint")
model.get_actuator("FL_drive")

model.options.timestep    # 物理步长
model.options.gravity
model.options.max_iterations
```

DoF 布局不要靠猜：

```python
print(model.joint_dof_pos_indices)   # 每个 joint 在 dof_pos 里的起始下标
print(model.joint_dof_pos_nums)      # 每个 joint 占几个位置；free joint 占 7
print([(f.name, list(f.dof_pos_indices)) for f in model.floating_bases])
# rally_court.xml: base_free [0..6], ball_free [47..53]
```

### 3.2 状态侧：读写 DoF

```python
data.dof_pos        # (nq,) 或 (N, nq)
data.dof_vel        # (nv,) 或 (N, nv)
data.actuator_ctrls # (nu,) 或 (N, nu)
```

自由基座在 `dof_pos` 的前 7 位：

```text
[x, y, z, qx, qy, qz, qw, 其余关节...]
```

**`data.dof_pos` 是拷贝，不是视图。** 就地改 `data.dof_pos[0, :3] = ...`
不会写回引擎；必须用：

```python
data.set_dof_pos(values, model)   # 注意第二个参数是 model
data.set_dof_vel(values)
model.forward_kinematic(data)     # 写完状态后重新算运动学
```

整环境重置用 `data.reset(model)`。

### 3.3 执行器：先看类型，再决定控制量含义

`actuator_ctrls` 的顺序与 MJCF 的 `<actuator>` 一致，但**单位取决于执行器类型**：

| MJCF 执行器 | `actuator_ctrls` 的含义 | 本项目 |
|---|---|---|
| `<motor>` | 力矩，N·m | 旧版模型用过 |
| `<velocity>` | 目标关节速度，rad/s | **当前模型**：`kv=2`、`±60 rad/s`、`forcerange ±12 N·m` |
| `<position>` | 目标关节角，rad | 部分 UniLab 任务使用 |

当前仓库的四个轮子都是速度伺服：

```xml
<velocity name="FL_drive" joint="FL_wheel_joint"
          kv="2" ctrlrange="-60 60" forcerange="-12 12"/>
```

所以：

```python
data.actuator_ctrls = np.array([5.0, 5.0, 5.0, 5.0], dtype=np.float32)
```

表示四个轮子目标转速 5 rad/s，不是 5 N·m。检查类型：

```python
print([(a.name, a.typ) for a in model.actuators])
```

如果模型用的是力矩电机，而你想要速度控制，需要自己闭环：

```python
w = np.array([model.get_joint(n).get_dof_vel(data)[0]
              for n in ("FL_wheel_joint", "FR_wheel_joint",
                        "RL_wheel_joint", "RR_wheel_joint")])
data.actuator_ctrls = np.clip(KP * (target_w - w), -12, 12)
```

本项目已经把这层换成 `<velocity>`，目的就是让“动作 = 轮速目标”跨引擎一致，
不再依赖“摩擦产生牵引力”这条引擎相关链路。

### 3.4 查询：位姿、速度、传感器

| 用途 | API | 单环境形状 | 批量形状 |
|---|---|---|---|
| 所有 link 位姿 | `model.get_link_poses(data)` | `(L, 7)` | `(N, L, 7)` |
| 所有 link 速度 | `model.get_link_velocities(data)` | `(L, 6)` | `(N, L, 6)` |
| 单个关节位置/速度 | `model.get_joint(name).get_dof_pos(data)` | `(1,)` | `(N, 1)` |
| 单个传感器 | `model.get_sensor_value(name, data)` | `(k,)` | `(N, k)` |
| 多个传感器拼接 | `model.get_sensor_values(names, data)` | `(sum_k,)` | `(N, sum_k)` |
| 相机位姿 | `model.get_camera_poses(data)` | `(C, 7)` | `(N, C, 7)` |

注意 `get_sensor_values` 的第一个参数是**名字列表**，不是 `data`：

```python
acc = model.get_sensor_value("imu_acc", data)
both = model.get_sensor_values(["imu_acc", "FL_wheel_vel"], data)
```

位姿的第 4–7 位是 `qx, qy, qz, qw`。`get_link_poses` 不保证 link 顺序等于
“base 在最后”，一律按名字找下标：

```python
base_i = model.link_names.index("base")
ball_i = model.link_names.index("ball")
```

### 3.5 批量：一次 step 推进所有世界

```python
data = mtx.SceneData(model, batch=[32])   # 32 个世界
model.forward_kinematic(data)
print(data.dof_pos.shape)                 # (32, nq)
print(model.get_link_poses(data).shape)   # (32, L, 7)
```

批量是 MotrixSim 在 CPU 上扩展吞吐的主要手段：同一个 `step` 调用内由 Rust
后端并行推进所有世界。本项目的 RL 环境就是这么做的（`SceneData(model, batch=[N])`）。

---

## 4. 把 MJCF 做成可训练场景

### 4.1 模型是脚本生成的，不要手改 XML

本项目用 `gen_mjcf.py` 生成两份场景：

| 文件 | 内容 |
|---|---|
| `tennis_robot.xml` | 机器人单独站在无限平面上 |
| `rally_court.xml` | 标准网球场 + 球网 + 机器人 + 网球 |

```bash
python gen_mjcf.py tennis_robot.xml rally_court.xml
```

原因很具体：同一份几何同时出现在**视觉 mesh、碰撞 geom、inertial、site** 四处，
手改容易改漏，出现“看着对、撞起来错”。改一个尺寸参数，重新生成全部派生文件，
比在 XML 里找十处引用可靠。

### 4.2 本项目模型的规模

以 `tennis_robot.xml` 为例（`motrixsim 0.10.1` 实测）：

| 项 | 数量 |
|---|---|
| links | 41 |
| joints | 40 |
| `dof_pos` / `dof_vel` | 47 / 46 |
| actuators | 4（速度伺服） |
| geoms | 232 |
| 每轮辊子 | 9 个 free-spinning hinge |
| 轮组质量 | 1.2 kg（辊子 0.1 + 轮毂 0.3） |
| 整车质量 | 20.86 kg |

坐标系约定：

- 原点 = 机器人所在半场的底线中点（`rally_court.xml` 里是 `(-11.885, 0)`）；
- `+X` 朝向球网；
- `+Y` 沿底线、指向机器人左侧；
- `+Z` 向上。

轮子沿 `±Y` 滚动，所以“朝球网移动”对麦轮来说是**横移**，接球笼开口朝向 `+X`
（与行进方向垂直）。这个约定会一路影响观测、动作和奖励的符号，先写清楚再写代码。

### 4.3 执行器：动作空间就是这四个数

当前 MJCF：

```xml
<actuator>
  <velocity name="FL_drive" joint="FL_wheel_joint" kv="2"
            ctrlrange="-60 60" forcerange="-12 12"/>
  <!-- FR / RL / RR 同上 -->
</actuator>
```

在 UniLab 里，动作有两种接法：

| 动作项 | 维度 | 含义 | 配置 |
|---|---|---|---|
| `FourWheelAction` | 4 | 策略直接输出四个轮速目标，`[-1,1] × 60 rad/s` | `mecanum_catch_wheel4/*` |
| `WheelDriveAction` | 3 | 策略输出 `(前进, 左移, 偏航)`，再经麦轮逆解和加速度斜坡变成四个轮速 | `mecanum_catch_wheel/*` |

两者最终都写 `set_joint_velocity_target(...)`，区别只是“谁来解算麦轮”。

### 4.4 传感器：在 MJCF 里声明，不要自己差分

IMU 是三类 sensor 的组合：

```xml
<sensor>
  <accelerometer site="imu" name="imu_acc"/>
  <gyro          site="imu" name="imu_gyro"/>
  <framequat     objtype="site" objname="imu" name="imu_quat"/>
  <frameangvel   objtype="body" objname="base" name="base_angvel_world"/>
  <jointvel      joint="FL_wheel_joint" name="FL_wheel_vel"/>
</sensor>
```

```python
acc = model.get_sensor_value("imu_acc", data)   # 静止：(0, 0, +9.81)
```

**符号坑**：MuJoCo/MotrixSim 的加速度计输出是比力约定，静止读 `+9.81`；ROS 的
`sensor_msgs/Imu`（REP-145）要求静止 `-9.81`。发布前要三轴取反，否则 RViz 里
重力方向是反的。

能用解析传感器就不要用位姿差分：`framequat`、`gyro`、`accelerometer` 都是引擎
直接给量，差分噪声会大一个量级。

### 4.5 相机与渲染

```python
import motrixsim.render as mr

with mr.RenderApp(headless=False, fps=60) as app:
    app.launch(model, batch=1)
    cam = app.system_camera
    cam.set_view(lookat=(-11.885, 0, 0.15), distance=2.4,
                 elevation=-22, azimuth=120)
    for _ in range(33):                  # 60 fps 下每帧约 33 × 0.5 ms
        model.step(data)
    app.sync(data)                       # 把状态刷到渲染器
```

离屏取图（做数据采集或 CI 验证）：

```python
render_cam = app.get_camera(0)           # MJCF 里第 0 个 <camera>
task = render_cam.capture()              # 异步
img = task.take_image()                  # 还没好时返回 None
if img is not None:
    img.save_to_disk("view.png")
```

物理频率、渲染频率、发布频率是三个独立累加器：本项目物理 2000 Hz、渲染
60 Hz、ROS 发布 120 Hz。不要把 2000 Hz 全喂给渲染或 ROS 回调。

### 4.6 物理选项与两个“引擎不做的部分”

```python
print(model.options.timestep)   # 0.0005 -> 2000 Hz
```

`dt` 由场景里**最快的物体**决定：发球 20–25 m/s 时，2 ms 一步走 50 mm，
超过球半径 33.5 mm，球会穿场或陷进地面；0.5 ms 一步只走 10–12 mm。

两个必须知道的引擎边界：

1. **MotrixSim 0.10.1 不建模 `<option density/viscosity>` 的流体阻力。**
   加载 `scene_wheel.xml` 时会看到警告：
   `option@density ... will be ignored`。所以项目在应用层逐步施加二次阻力
   （`DRAG_K`），`view_unilab_catch.py` 里也是这么做的。
2. **软接触的恢复系数不稳定。** 球落地弹起高度会随撞击相位在 0.1–0.6 之间跳；
   项目把地面接触改成临界阻尼，再在应用层用冲量模型施加 `COR(v)` 弹跳。这样
   球物理是同一份数学，跨引擎可比。

---

## 5. UniLab 的任务是怎么拼出来的

### 5.1 owner YAML：`--algo + --task + --sim` 选中一个文件

UniLab 用 Hydra 组合配置。`--sim` 不是运行时开关，而是**任务 owner 的身份**。
下面的路径相对 UniLab 仓库（`~/data/dev/UniLab`）：

```text
src/unilab/conf/<algo>/task/<task>/<sim>.yaml
```

例如：

```text
src/unilab/conf/sac/task/mecanum_catch_wheel/mjwarp.yaml
src/unilab/conf/sac/task/mecanum_catch_wheel4/motrix.yaml
src/unilab/conf/sac/task/g1_walk_flat/motrix.yaml
```

每个 owner 通常继承一个 `base.yaml`，只覆盖后端相关参数：

```yaml
# mecanum_catch_wheel/mjwarp.yaml
defaults:
  - /task/mecanum_catch_wheel/base
  - _self_

training:
  task_name: MecanumCatchWheel
  sim_backend: mjwarp
algo:
  num_envs: 512
  max_iterations: 6000
```

不要在命令行里用 `training.sim_backend=...` 切后端；正确做法是换 `--sim`，
让 CLI 去选 owner YAML。

### 5.2 一个任务就是一组 manager term

`base.yaml` 里没有 Python 环境类，只有配置（下面截取关键字段）：

```yaml
env:
  scene:
    model_file: src/unilab/assets/scenes/tennis_catch_wheel/scene_wheel.xml
    entities:
      robot:
        root_body_name: base
        body_names: [base]
        joint_names: [FL_wheel_joint, FR_wheel_joint, RL_wheel_joint, RR_wheel_joint]
        actuator_names: [FL_drive, FR_drive, RL_drive, RR_drive]
      ball:
        root_body_name: ball
        body_names: [ball]
  sim_dt: 0.0005
  ctrl_dt: 0.02
  max_episode_seconds: 4.0
  observations:
    policy:
      terms:
        base_state:
          func: unilab.tasks.catch.mecanum.manager_terms.base_state
        ball_path:
          func: unilab.tasks.catch.mecanum.manager_terms.BallPathObservation
  actions:
    wheel_drive:
      _target_: unilab.tasks.catch.mecanum.manager_terms.WheelDriveActionCfg
      entity_name: robot
      joint_names: [FL_wheel_joint, FR_wheel_joint, RL_wheel_joint, RR_wheel_joint]
  events:
    reset_catch:
      func: unilab.tasks.catch.mecanum.manager_terms.reset_catch_wheel
      mode: reset
      params:
        speed_range: [12.0, 16.0]
        radius: 0.5
        aim: [-6.2, 0.0]
  terminations:
    caught:
      func: unilab.tasks.catch.mecanum.manager_terms.is_caught
    out:
      func: unilab.tasks.catch.mecanum.manager_terms.is_out
    time_out:
      func: unilab.envs.mdp.time_out
      time_out: true
reward:
  catch:
    func: unilab.tasks.catch.mecanum.manager_terms.CatchReward
    weight: 1.0
```

五个关键概念：

| 概念 | 作用 | 本项目例子 |
|---|---|---|
| `observations` | 每步读哪些量、怎么缩放 | 12 维车身/球状态 + 16 点球轨迹 + episode age = 61 维 |
| `actions` | 策略输出如何变成引擎指令 | `WheelDriveAction` 或 `FourWheelAction` |
| `events` | reset 时放机器人、发球 | `reset_catch_wheel` 采样合法发球并写两个 root |
| `terminations` | 什么时候结束 episode | 接住、出界、超时 |
| `reward` | 每步奖励 | 势函数 + 接住奖励 + 朝向/偏航惩罚 |

### 5.3 term 的代码入口

`func:` 指向一个普通函数或可调用类，`_target_` 指向一个 dataclass 配置。
以四轮动作为例：

```python
@dataclass(kw_only=True)
class FourWheelActionCfg(ActionTermCfg):
    joint_names: tuple[str, ...]
    wheel_max: float = 60.0
    wheel_slew: float = 10.0

    def build(self, env) -> "FourWheelAction":
        return FourWheelAction(self, env)
```

```python
class FourWheelAction(ActionTerm):
    def apply_actions(self) -> None:
        target = torch.clamp(self._raw, -1.0, 1.0) * self._wheel_max
        target = self._ref + torch.clamp(target - self._ref, -self._slew, self._slew)
        self._ref.copy_(target)
        self._entity.set_joint_velocity_target(target, joint_ids=self._joint_ids)
```

这和裸 MotrixSim 里的 `data.actuator_ctrls = ...` 是同一个动作，只是 UniLab
替你做了 batch 维度、设备放置、slew 限幅和 reset。

### 5.4 数据流

```mermaid
flowchart LR
    Y["owner YAML<br/>Hydra compose"] --> E["ManagerBasedRlEnv<br/>terms + scene"]
    E --> B["MotrixBackend<br/>unisim"]
    B --> S["MotrixSim<br/>SceneData(batch=N)"]
    S -->|"dof / link / sensor"| B
    B -->|"Torch batch"| R["rollout / replay"]
    R --> L["learner"]
    L -->|"action"| E
```

### 5.5 本项目配置与 MJCF 的对应关系

| MJCF | UniLab 配置 | 作用 |
|---|---|---|
| `scene_wheel.xml` | `env.scene.model_file` | 整个场景 |
| `base` body | `entities.robot.root_body_name` | 机器人根 |
| `ball` body | `entities.ball.root_body_name` | 球根 |
| `FL_drive` 等 | `entities.robot.actuator_names` | 四个执行器 |
| `FL_wheel_joint` 等 | `entities.robot.joint_names` | 四个轮子 |
| `sim_dt=0.0005` | `env.sim_dt` | 物理步长 |
| `ctrl_dt=0.02` | `env.ctrl_dt` | 策略控制周期（50 Hz） |
| `max_episode_seconds=4` | `env.max_episode_seconds` | 一个 episode 上限 |

`ctrl_dt / sim_dt = 40`：每个策略动作推进 40 个物理步。这解释了为什么
`view_unilab_catch.py` 里每个控制步循环 40 次 `motrixsim.step`。

---

## 6. 用 UniLab 训练与评估

### 6.1 先跑一个单根任务：`g1_walk_flat`

Motrix 后端目前最适合用来理解流程，而不是直接上多刚体接球任务。先跑官方
canonical 组合，但从 1 iteration 的 smoke 开始：

```bash
cd ~/data/dev/UniLab

/home/yangg/data/miniforge3/envs/ms/bin/train \
  --algo sac --task g1_walk_flat --sim motrix --render-mode none \
  algo.num_envs=8 algo.max_iterations=1 algo.learning_starts=1 \
  algo.batch_size=16 algo.replay_buffer_n=32 \
  algo.algo_params.use_compile=false
```

它验证的是整条链路：owner YAML → `MotrixBackend` → `SceneData(batch=N)` →
Torch learner → checkpoint。确认跑通后去掉这些 override，owner 的默认规模是
2048 worlds / 5000 iterations。

> 首次运行会从 HuggingFace 拉 G1 的资源（本项目实测 61 个文件），网络慢时
> 会卡在 `Fetching 61 files`；这不是死机。

### 6.2 接球任务的 UniLab 训练路径：mjwarp

UniLab 里接球任务的可运行 owner 是 `mecanum_catch_wheel/mjwarp`。项目里有完整
跑通的 run：

```bash
cd ~/data/dev/UniLab

/home/yangg/data/miniforge3/envs/ms/bin/train \
  --algo sac --task mecanum_catch_wheel --sim mjwarp \
  algo.num_envs=512 algo.max_iterations=6000
```

`max_iterations` 的 owner 默认是 6000；下面引用的长 run 把它覆盖成了 80000。

一个已完成的 run（`logs/sac/MecanumCatchWheel/2026-11-26_22-08-33_mjwarp`）：

| 指标 | 值 |
|---|---|
| 环境数 | 512 |
| 迭代数 | 80000 |
| env steps | 40,968,192 |
| 训练墙钟 | 8178 s（约 2 h 16 min） |
| `sim_dt` / `ctrl_dt` | 0.0005 s / 0.02 s |
| 观测 | 61 维（12 状态 + 16×3 轨迹 + 1 age） |
| 动作 | 3 维 `(forward, left, yaw)` |

产物在：

```text
logs/sac/<TaskName>/<timestamp>_<backend>/model_<iter>.pt
logs/sac/<TaskName>/<timestamp>_<backend>/run_config.json
logs/sac/<TaskName>/<timestamp>_<backend>/run_summary.json
```

`run_summary.json` 里有 `completed_iterations`、`total_env_steps`、
`training_wall_time_sec`，比看终端日志可靠。

> 这条路径是**实验/多后端对比**用的。mjwarp 的麦轮辊子接触与 MotrixSim 不一致
> （§7.2）。2026-12-02 起，接球/返回的生产链路改为：在 mjwarp 任务里用模型教师
> 蒸馏（见 §6.6），在 MuJoCo 上验证——`train_catch.py` / MotrixLab FastSAC 只作
> 历史基线保留。

### 6.3 评估

```bash
/home/yangg/data/miniforge3/envs/ms/bin/eval \
  --algo sac --task mecanum_catch_wheel --sim mjwarp \
  --load-run -1 --render-mode record
```

`--load-run -1` 选最近一次 run；`--render-mode` 的语义：

| 模式 | 行为 |
|---|---|
| `none` | 不渲染，只出指标 |
| `record` | 无头录制视频 |
| `interactive` | 交互窗口（motrix/mujoco 的能力不同） |
| `viser` | 浏览器 viewer（需要后端支持） |

评估和训练必须使用同一份 owner 配置、同一套观测缩放、同一套 reset 逻辑。
项目里踩过“离线 98%、训练里 0%”的坑，根因就是训练/验证管线不一致，而不是策略。

### 6.4 把 checkpoint 放回 MotrixSim 看

UniLab 训练在 mjwarp，MotrixSim 用来做物理参考和目检：

```bash
cd /home/yangg/data/tennis_robot

/home/yangg/data/miniforge3/envs/ms/bin/python view_unilab_catch.py \
  --ckpt ~/data/dev/UniLab/logs/sac/MecanumCatchWheel/2026-11-26_22-08-33_mjwarp/model_80000.pt \
  --actions velocity
```

viewer 需要 `torch`，所以用 `ms` 环境的 Python；项目 `.venv` 只有引擎依赖，
跑不了策略网络。

这个 checkpoint 的动作是 3 维 `(forward, left, yaw)`（`WheelDriveAction`），
而 viewer 默认按 4 维轮速加载；`--actions velocity` 会切到 3 维 + 麦轮逆解。
如果换成 `mecanum_catch_wheel4/*` 训出的 4 维 checkpoint，则用默认的
`--actions four_wheel`。

这个 viewer 做了三件事，值得作为“策略接 MotrixSim”的模板：

1. `SceneData(model, batch=[1])`，手动写 `base` 和 `ball` 两个 free joint；
2. 每个控制步推进 40 个物理步（`0.02 / 0.0005`）；
3. 因为 MotrixSim 忽略 `density/viscosity`，每步额外施加 `DRAG_K` 二次阻力。

它还支持 `--actions velocity`（3 维动作 + 麦轮逆解）和 `--actions four_wheel`
（4 维轮速），用来匹配不同 checkpoint 的输出维度。

> **2026-12-02 实测警告**：不要用这个 viewer 判断策略好坏。同一 checkpoint 在
> mjwarp 49.0%、MuJoCo 48.0%，而在这个 MotrixSim viewer 里只有 1/10。viewer 只适合
> 目检动作形态；接球率以 `eval/eval_unilab_sac.py`（mujoco/mjwarp，冷启动协议）为准。
> 另外该 viewer 的 velocity 模式已补上训练一致的 wheel slew（10 rad/s/步）。

### 6.5 关于 `--sim motrix` 跑接球任务

`src/unilab/conf/sac/task/mecanum_catch_wheel4/motrix.yaml` 存在，但当前
`unisim` 的 Motrix 后端对**整份 MJCF** 只发布一个 root（配置里的 `base`），
第二个 root（`ball`）没有公共状态列。实测 reset 会直接报：

```text
NotImplementedError: Entity 'ball' capability 'reset root-state layout' is
unavailable on backend 'motrix': whole-MJCF Motrix public state publishes only
the configured base 'base' root; body 'ball' has no public root columns
```

所以：

- **单根任务**（`g1_walk_flat`、`go2_joystick_flat`）：`--sim motrix` 可用；
- **双根任务**（机器人 + 球）：当前用 `--sim mjwarp` 或 `--sim mujoco`；
- 要在 UniLab 里真正跑 Motrix 双根，需要把场景改成 `entity_assets` 的
  portable 组合，或扩展后端对多 root 的公共状态发布——这是后端开发工作，
  不是改一行 YAML 能解决的。

MotrixSim 本身完全能跑双根（`SceneData` 里两个 free joint 都在），项目里的
`view_unilab_catch.py` 就是证据；限制在 UniLab 的 **motrix 后端适配层**，
不在引擎。

---

### 6.6 当前生产路径：模型教师 → BC/DAgger（2026-12-02）

6.2–6.5 记录的是 UniLab 自带 owner 配置和早期 run，留作背景；当前接球与"接球→返回"
的生产链路在 `tennis_robot` 内，用项目自己的 task 配置跑 UniLab env：

| 任务 | 用途 |
|---|---|
| `unilab_conf/sac/task/tc_catch_wheel_narrow/{mjwarp,mujoco}.yaml` | 16–20 m/s、r1.5 单接球 |
| `unilab_conf/sac/task/tc_catch_wheel_return_narrow/*` | 接球 → 自己开回原点 → 保持 → 下一球 |

流程：

1. **模型教师**（`eval/online_teacher.py`）：每步用球位姿预测接球点；球模型先从数据
   校准（阻力 0.02123 1/m、**分量式**；恢复系数 0.744；切向 vx/vy = 1.000/0.859）。
   冷启动 96.1%（横向专用包线 vmax 4.0/5.5/3.0、accel 5/8）。
2. **蒸馏**（`train/bc_teacher.py`）：教师示范 1000–2000 局 → BC → 1 轮 DAgger；
   返回段需要小动作加权（`--wsmall/--wscale/--wmin`）。
3. **冷启动评测**（`eval/eval_unilab_sac.py` 或 `train/bc_teacher.py --mode eval`）：
   每行一局、固定 `cfg.seed`、清零初始计数器、固定发球池、按 `|y|` 分层。
4. **实况**：MuJoCo 窗口（`--view`）。

结果：

| 策略 | 冷启动 |
|---|---|
| 单接球 `policies/bc_teacher.pt` | 98.4%（mujoco 与 mjwarp 一致） |
| 两阶段 `policies/bc_catch_return.pt` | 接球 95.3% / 返回 99.2%，回家 4.3 s，终点误差 1.5 cm |

与旧文冲突时以本节为准：

- **mjwarp → MuJoCo 忠实**（49.0 vs 48.0）；MotrixSim viewer 是异类（1/10）。
- **多轮平均虚高约 25 点**（同一策略冷启动 19–26%，多轮平均 47%），必须按冷启动口径。
- **纯 RL 从零训练只有 20–40%**；跨发球档 warm start 是破坏性的（58.7% → 34.7%）。

详细数据与命令：`CATCH_CONTROLLER_2026-12-01.md`、`RL_LESSONS.md`、
`RESULTS_FAST_ENVELOPE.md`。

## 7. Motrix 后端内部：批量、桥接与 sim2sim

### 7.1 它到底怎么 step

`unisim.backend.motrix` 的实现要点：

- 模型：`mtx.load_model(scene.model_file)`；
- 状态：`mtx.SceneData(model, batch=[num_envs])`；
- 控制：把 Torch 的 `(N, nu)` 控制量搬到 NumPy，写 `data.actuator_ctrls`；
- 推进：每个控制周期调用 `step_n(data, ctrl_dt / sim_dt)`；
- 读回：`get_link_poses` / `get_link_velocities` / sensor，再打包成 Torch。

它是 **CPU-authoritative packed HOST_BRIDGE**：

```text
Torch action (CPU/GPU) --D2H--> NumPy ctrl --> MotrixSim.step_n
MotrixSim state --H2D--> packed Torch state --> obs / reward / termination
```

每次桥接大约 0.1 ms，真正的瓶颈是原生 `step_n`。官方文档给的量级是 Motrix
约为 MuJoCo/mjbatch 的 53%；本项目的经验是 **吞吐随 batch 增长，但单步
物理成本仍高于 mjbatch**。

### 7.2 批量吞吐与“GPU 不等于物理加速”

本项目的实测（同一份 `rally_court.xml`，500 Hz 物理）：

| 后端 | 规模 | 吞吐 |
|---|---|---|
| MotrixSim CPU | 1024 worlds，完整 36 辊子模型 | 5.2k env-steps/s（40 子步/控制步 → 0.21M 物理子步/s） |
| MotrixSim CPU | 512 worlds，训练实际值 | 3.4–3.7k env-steps/s |
| mjwarp（RTX 5060） | 8192 worlds，裸物理 | 0.67M env-steps/s |
| mjwarp（RTX 5060） | 512 worlds + env 层 | 93k 物理子步/s |

结论不是“GPU 一定更快”，而是：

- MotrixSim 的物理在 CPU；GPU 只能加速 learner，不会加速 `step`；
- mjwarp 的原始物理吞吐高一个量级，但**策略能否迁移取决于接触建模**；
- 本项目的麦轮辊子接触对求解器极敏感：同一份 MJCF，MotrixSim 2 s 前进
  5.27 m，CPU MuJoCo 6.4 m，mjwarp 甚至 0 m（轮子转但无牵引）。所以生产
  训练仍以 MotrixSim 为参考，mjwarp 只适合做球/策略层面的大规模实验。

### 7.3 能力边界（写配置前先查）

| 能力 | Motrix 后端 | 影响 |
|---|---|---|
| 单根场景 | 支持 | `g1_walk_flat` 这类单机器人任务 |
| 多根/多实体整份 MJCF | **不支持**（只发布配置的 base root） | 机器人 + 球的双根任务不能直接 reset |
| portable `entity_assets` 场景 | 有实现（每个实体独立 root） | 需要重组场景，不是整份 MJCF 路径 |
| reset 随机化 | 大部分未支持，fail closed | 不要假设 `reset_root_state_uniform` 一定可用 |
| 固定变体（fixed variants） | portable 模式有实现，support matrix 仍标 `unknown` | 不要当成已测试能力 |
| 原生渲染/视频采集 | 支持 | `--render-mode` 的 motrix 路径 |

判断某个 `task/sim` 组合能不能用，最可靠的办法不是看 YAML 是否存在，而是：

1. 看 UniLab 的 `docs/sphinx/source/zh_CN/5-reference/5-support_matrix.md` 证据等级；
2. 跑 1 iteration smoke；
3. 看它是否在 reset/step 的第一个真实 episode 就报能力错误。

### 7.4 sim2sim 一致性检查清单

把策略从训练后端搬到 MotrixSim，按这个顺序查：

| 检查 | 做法 |
|---|---|
| 同一份 MJCF | 训练和回放用同一个 `model_file`，不要复制出第二份 |
| 同一套 dt | `sim_dt`、`ctrl_dt`、每个控制步的物理步数一致 |
| 执行器类型 | 都是 `<velocity>` 或都是 `<motor>`；混用会改变动作含义 |
| 执行器符号 | mjwarp 对 `<velocity>` 的符号曾与 MotrixSim 相反，需要逐轴验证 |
| 球物理 | 阻力、弹跳、切向损失是不是同一份代码；不要一边靠引擎、一边靠应用层 |
| 初始状态 | reset 后的 base/ball 位置、四元数、速度逐位对齐 |
| 四元数顺序 | 引擎内部 xyzw，MJCF/日志可能是 wxyz |
| 观测归一化 | 训练时的 mean/var 必须和回放时一致 |

验证不要只看视频。用数字：

```python
# 同样给四个轮子 5 rad/s，前进 2 s，比较位移
print(model.get_link_poses(data)[base_i, :3])
```

### 7.5 什么时候该用哪个后端

| 需求 | 选择 |
|---|---|
| 模型/传感器/渲染调试 | 裸 MotrixSim |
| 接球策略生产训练 | MotrixSim 批量（`train_catch.py` / MotrixLab） |
| UniLab RL 实验、单机器人流程验证 | UniLab + motrix / mjwarp |
| 大规模球飞行/策略搜索 | mjwarp（接受接触差异，用 MotrixSim 验收） |
| 跨引擎对比 | 同一份 MJCF，先对齐球物理，再谈策略 |

---

## 8. 常见坑、性能与验收

### 8.1 踩坑表

| # | 现象 | 原因 | 解法 |
|---|---|---|---|
| 1 | link 位姿全是 0 | 建完 `SceneData` 没算正向运动学 | 先 `model.forward_kinematic(data)` |
| 2 | 改了 `data.dof_pos` 没反应 | 属性返回拷贝 | 用 `data.set_dof_pos(values, model)` |
| 3 | 姿态角完全不对 | `get_link_poses` 四元数是 xyzw，w 在最后 | 统一按 `(qx,qy,qz,qw)` 处理 |
| 4 | 取到的是球不是机器人 | `links[-1]` 不保证是 base | `model.link_names.index("base")` |
| 5 | `get_sensor_values(data)` 报参数错误 | 签名是 `(names, data)` | 传名字列表 |
| 6 | 传感器静止 Z 是 +9.81 | 加速度计是比力约定 | 发布 ROS 前取反 |
| 7 | 球飞得太远/落地不弹 | MotrixSim 忽略 `density/viscosity` | 应用层施加 `DRAG_K` 和 `COR(v)` |
| 8 | 双根场景 reset 报错 | Motrix 后端只发布一个 root | 用 mjwarp/mujoco，或改 portable 场景 |
| 9 | 以为 `actuator_ctrls` 是力矩 | 当前模型是 `<velocity>` | 先打印 `[(a.name, a.typ)]` |
| 10 | 球穿场/陷地 | `dt` 太大 | 20 m/s 球用 0.5 ms，不用 2 ms |
| 11 | 画面不更新 | 忘了 `app.sync(data)` | 每帧同步 |
| 12 | 训练/回放结果差很多 | 观测归一化、reset、dt 或执行器不一致 | 按 §7.4 逐项对齐 |

### 8.2 性能建议

| 建议 | 理由 |
|---|---|
| 物理 `dt` 由最快的物体决定 | 本项目 0.5 ms；2 ms 会让 20 m/s 的球穿过球场 |
| 物理、渲染、发布解耦 | 三个独立累加器；2000 Hz 不要全喂给 Python |
| 要并行就开 batch | `SceneData(model, batch=[N])`，一次 step 推进所有世界 |
| 传感器读解析量 | `framequat/gyro/accelerometer` 比位姿差分稳 |
| 结构性改动走生成器 | 视觉/碰撞/inertial 三份数据必须同步 |
| 先用数字验证 | 位置、速度、包围盒、四元数都能断言；截图只作辅助 |

### 8.3 验收清单

一个 MotrixSim 场景达到“可以接训练”的标准：

- [ ] `load_model` + `SceneData` + `forward_kinematic` 无异常，位姿有限且非全 0；
- [ ] 打印 `num_links / num_joints / num_dof_pos / num_actuators`，与 MJCF 对得上；
- [ ] 打印执行器类型和 `ctrlrange`，确认动作单位；
- [ ] 给固定轮速，机器人按约定方向运动，2 s 位移在预期范围；
- [ ] 自由落球 2.54 m，回弹 1.35 m 左右（ITF 标准 1.35–1.47 m；由项目应用层的
      `COR(v)` 冲量模型实现，不是裸引擎的软接触）；
- [ ] 15 m/s 平抛 0.5 s，速度保持约 0.857（应用层二次阻力标定）；
- [ ] `SceneData(model, batch=[32])` 的 `dof_pos` / `poses` 形状正确；
- [ ] 渲染窗口能打开，`app.sync` 后姿态正确；
- [ ] UniLab 里跑 1 iteration smoke，checkpoint 落盘；
- [ ] 同一 checkpoint 在 **MuJoCo 后端**里的接球率与 mjwarp 同量级（实测 49.0 vs
      48.0）；MotrixSim viewer 只用于目检，不作为判据（同一 checkpoint 仅 1/10）。

### 8.4 继续往下读

- 引擎 API 与工程细节：`motrixsim-tech-share.md`（同目录）
- 本项目的交接记录：`../HANDOVER.md`
- UniLab 安装与训练：`~/data/dev/UniLab/README_zh.md`、
  `~/data/dev/UniLab/docs/sphinx/source/zh_CN/2-user_guide/3-backends/2-motrix.md`
- UniLab 支持矩阵：
  `~/data/dev/UniLab/docs/sphinx/source/zh_CN/5-reference/5-support_matrix.md`
- MotrixSim 文档：<https://motrixsim.readthedocs.io>
- UniLab 文档：<https://unilabsim.github.io/UniLab-doc/>

---

## 附：一页速查

```text
模型： load_model(path) -> SceneModel
状态： SceneData(model[, batch=[N]]) -> SceneData
步进： forward_kinematic(data); step(model, data) / step_n(data, n)
执行： data.actuator_ctrls = ...        # 单位看 actuator.typ
读位： get_link_poses(data)             # (L,7) / (N,L,7), quat xyzw
读速： get_link_velocities(data)
读感： get_sensor_value(name, data) / get_sensor_values(names, data)
写态： set_dof_pos(v, model); set_dof_vel(v)
批量： SceneData(model, batch=[N])      # 一次 step 推进 N 个世界

UniLab：train --algo sac --task <task> --sim <backend>
        eval  --algo sac --task <task> --sim <backend> --load-run -1
owner： src/unilab/conf/<algo>/task/<task>/<sim>.yaml
产物： logs/<algo>/<TaskName>/<timestamp>_<backend>/model_<iter>.pt
```
