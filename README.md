# go1-tasks

本项目基于 MuJoCo 和仓库自带的 mjlab，提供 Unitree Go1、Go2 与轮足机器人
As2-W 的速度跟踪训练、评估和独立仿真。

[安装](#克隆与安装) · [任务与命令](docs/tasks/README.md) · [方法文档](docs/README.md) · [仿真验证](sim2sim/README.md) · [测试](tests/README.md)

## Go1 与 Go2 任务

| key | Go1 任务 ID | Go2 任务 ID | 说明 |
| --- | --- | --- | --- |
| `rough` | `Go1-Velocity-Rough` | `Go2-Velocity-Rough` | 崎岖地形速度跟踪基线 |
| `flat` | `Go1-Velocity-Flat` | `Go2-Velocity-Flat` | 平地速度跟踪基线 |
| `mob` | `Go1-Velocity-MoB` | `Go2-Velocity-MoB` | 多行为步态策略 |
| `amp` | `Go1-Velocity-AMP` | `Go2-Velocity-AMP` | 对抗动作先验 |
| `rough_amp` | - | `Go2-Velocity-Rough-AMP` | 崎岖地形AMP |
| `paper_amp_teacher` | - | `Go2-Velocity-Rough-AMP-Teacher` | 论文式特权教师；学生由独立命令蒸馏 |
| `cts` | `Go1-Velocity-CTS` | `Go2-Velocity-CTS` | 并发师生策略 |
| `him` | - | `Go2-Velocity-HIM` | 混合内部模型（HIMLoco）：历史编码器 + 速度回归 + SwAV 嵌入 |
| `dreamwaq` | - | `Go2-Velocity-DreamWaQ` | 五帧历史估计速度和环境隐变量 |
| `dreamwaq_foot_obs` | - | `Go2-Velocity-DreamWaQ-FootObs` | 足端特权观测对照实验 |

Go1 RMA 使用独立的 `go1-train-rma` 命令训练 teacher 和 adaptation module，
不注册为普通 PPO 任务 ID。

轮足机型 As2-W 提供独立的平地、粗糙地形和 HIMLoco 速度跟踪任务，模型参数、训练命令和实机接口约定见 [As2-W 使用说明](docs/as2w.md)。

## 论文与复现范围

| 论文 | 对应任务 | 本仓库实现的核心方法 |
| --- | --- | --- |
| Kumar et al., [*RMA: Rapid Motor Adaptation for Legged Robots* (2021)](https://www.roboticsproceedings.org/rss17/p011.html) | `rma` | 先用特权环境参数训练 teacher，再从本体感觉历史蒸馏 adaptation module。 |
| Margolis & Agrawal, [*Walk These Ways: Tuning Robot Control for Generalization with Multiplicity of Behavior* (2023)](https://proceedings.mlr.press/v205/margolis23a.html) | `mob` | 用行为命令调节步态、姿态和摆腿参数，并训练条件化速度跟踪策略。 |
| Wang et al., [*CTS: Concurrent Teacher-Student Reinforcement Learning for Legged Locomotion* (2024)](https://arxiv.org/abs/2405.10830) | `cts` | 在同一 PPO 训练过程中并发训练特权信息教师和本体感觉历史学生。 |
| Wu et al., [*Learning Robust and Agile Legged Locomotion Using Adversarial Motion Priors* (2023)](https://doi.org/10.1109/LRA.2023.3290509) | `paper_amp_teacher` + LSTM student | AMP 教师将 30 维特权状态和 187 维地形扫描压缩为 24 维 latent，再用 DAgger 将教师蒸馏到只读 45 维本体观测的 LSTM 学生。 |
| Long et al., [*Hybrid Internal Model: Learning Agile Legged Locomotion with Simulated Robot Response* (ICLR 2024)](https://arxiv.org/abs/2312.11460) | `him` | 用 6 帧本体历史回归速度，并用 SwAV 对比学习把"下一帧特权状态"压缩为 16 维隐式嵌入；策略输入为当前 45 维观测 + 3 维速度 + 16 维嵌入，部署时不需要任何特权信息。 |

`rough` 和 `flat` 是本项目的 Go1/Go2 速度跟踪基线，不单独声称复现某篇论文。
`rma`、`mob` 与 `cts` 复现的是上述论文的**核心思路**，并非逐项复现原作者的仿真器、
全部网络与奖励细节、训练设置、实验指标或真机结果。本仓库使用 MuJoCo/mjlab
及自己的 Go1/Go2 配置，需要重新训练和评估，不能直接沿用论文报告的性能数字。
具体实现、与论文的差异及使用方法见 [`docs/rma.md`](docs/rma.md)、
[`docs/mob.md`](docs/mob.md)、[`docs/cts.md`](docs/cts.md) 和
[`docs/go2_paper_amp.md`](docs/go2_paper_amp.md)。

## 项目结构

| 目录 | 内容 |
| --- | --- |
| [src/go1_tasks/](src/go1_tasks/README.md) | Go1 环境、RMA 及 Go2 复用的 AMP、CTS、MoB 算法 |
| [src/go2_tasks/](src/go2_tasks/README.md) | Go2 任务、模型、地形和 [17 段 AMP 参考动作](src/go2_tasks/assets/go2_reference/) |
| [src/as2w_tasks/](src/as2w_tasks/README.md) | As2-W 模型、轮足控制、Flat、Rough 和 HIM 配置 |
| [framework/mjlab/](framework/mjlab/README.md) | 本地 mjlab 1.6.0 框架与 Go1 模型，由 uv 工作区管理 |
| [sim2sim/](sim2sim/README.md) | 独立 MuJoCo 场景、策略推理、地形资源和部署测试 |
| [tools/](tools/README.md) | 数据采集与转换、地形导出和检查点评估 |
| [tests/](tests/README.md) 和 [docs/](docs/README.md) | 训练侧测试与使用文档 |
| `logs/` 和 `wandb/` | 本地训练记录、检查点、采集数据和派生数据集，Git 忽略这两个目录 |

## 克隆与安装

需要 [uv](https://docs.astral.sh/uv/) 与 Python 3.10–3.13。
将下方的 `OWNER` 替换为实际的 GitHub 用户名或组织名。

```bash
git clone https://github.com/OWNER/go1-tasks.git go1-tasks
cd go1-tasks
uv sync --locked
uv run go1-list-tasks
uv run go2-list-tasks
uv run list-envs --keyword As2W
```

`uv sync` 会创建 `.venv`、解析并安装全部依赖，并把 `mjlab`、`go1_tasks`、
`go2_tasks` 和 `as2w_tasks` 以可编辑方式安装进去。MuJoCo 与 MuJoCo Warp 3.11 从 PyPI 安装；
Linux 默认使用 CUDA 12.8 的 torch。若只需 CPU，
把 `pyproject.toml` 里的

```toml
torch = { index = "pytorch-cu128", marker = "sys_platform != 'darwin'" }
```

改为 `pytorch-cpu` 后重新 `uv sync`。

## 任务 ID

[任务索引](docs/tasks/README.md) 按机型列出任务 ID、观测维度、训练与评估命令和 sim2sim 入口。

- Go1 使用 `Go1-Velocity-*`。Rough、Flat、MoB、CTS 同时兼容历史 ID `Mjlab-Velocity-*-Unitree-Go1`。
- Go2 使用 `Go2-Velocity-*`，包含 [DreamWaQ 及足端观测对照实验](docs/tasks/go2_dreamwaq.md)。
- As2-W 使用 `Mjlab-Velocity-*-Unitree-As2W` 及其变体，训练与回放入口为 `train` 和 `play`。

检查点统一在 `logs/rsl_rl/<experiment_name>/<时间戳>/model_<迭代>.pt`，训练器在
同一目录写出 `<时间戳>.onnx` 部署图。

## 训练与播放

```bash
uv run go1-train Go1-Velocity-Rough --env.scene.num-envs 1024
uv run go1-play Go1-Velocity-Rough \
  --checkpoint-file logs/rsl_rl/go1_velocity/YOUR_RUN/model_1000.pt \
  --viewer viser

uv run go2-train Go2-Velocity-Rough --env.scene.num-envs 1024
uv run go2-play Go2-Velocity-Rough \
  --checkpoint-file logs/rsl_rl/go2_rough/YOUR_RUN/model_1000.pt \
  --viewer viser
```

Go2 AMP 使用 `src/go2_tasks/assets/go2_reference` 下的 Go2 MPC/WBC 参考动作（Trot、Flying
Trot、Pace、Dynamic/Static Walk 与左右转向），不能复用 Go1 的参考数据。
参考动作的采集、转换与校验见 [`docs/go2.md`](docs/go2.md)。Go2 的固定关节顺序、
电机限制、策略 I/O 与实机安全要求也见该文档。

不引入师生框架的Rough AMP训练命令为：

```bash
uv run go2-train Go2-Velocity-Rough-AMP --env.scene.num-envs 1024
```

论文式两阶段方法先训练 AMP 教师，再用 DAgger 蒸馏。首次训练前，从包内参考动作生成教师数据集。
已有 `logs/amp/go2_paper_reference/` 时跳过第一条命令。

```bash
uv run python tools/build_go2_paper_amp_dataset.py
uv run go2-train Go2-Velocity-Rough-AMP-Teacher \
  --env.scene.num-envs 1024 \
  --agent.logger tensorboard \
  --agent.upload-model False

uv run go2-train-paper-amp-student \
  --teacher logs/rsl_rl/go2_paper_amp_teacher/YOUR_RUN/model_9999.pt \
  --num-envs 256 \
  --iterations 4000
```

教师使用从现有OCS2数据构建的30秒方向Trot加1.6秒稳定站立集合
`logs/amp/go2_paper_reference`；站立参考约占5.1%，保留5%严格零指令，
零指令也参与AMP风格学习。普通AMP仍使用`src/go2_tasks/assets/go2_reference`。
论文教师的判别器严格采用论文状态与网络：单帧31维、相邻两帧62维输入，
`62 -> 1024 -> 512 -> 1`，隐藏层使用ELU、输出层使用线性单元。
学生训练不再
运行判别器；它模仿已经学到 AMP 风格的教师。完整流程、网络维度和部署状态
管理见 [`docs/go2_paper_amp.md`](docs/go2_paper_amp.md)。

Go2 rough AMP 地形适应专项可从头训练，保留方向 Trot 与站立参考、严格零指令、
域随机化和随机扰动：

```bash
uv run python -m go2_tasks.train_terrain_amp --iterations 8000 --num-envs 1024
```

课程最低起伏减小，最高难度和最终命令范围保持原值。详见
[地形排查与训练说明](docs/go2_paper_amp.md#136-rough-摔倒排查后的从头训练2026-11-05)。

Go2 HIM 任务（HIMLoco）只需一条命令即可训练，播放与独立 MuJoCo 验证：

```bash
uv run go2-train Go2-Velocity-HIM --env.scene.num-envs 1024 \
  --agent.logger tensorboard --agent.upload-model False

uv run go2-play Go2-Velocity-HIM \
  --checkpoint-file logs/rsl_rl/go2_him/YOUR_RUN/model_9999.pt \
  --viewer viser

uv run python sim2sim/go2_sim.py \
  --him logs/rsl_rl/go2_him/YOUR_RUN/model_9999.pt \
  --terrain flat --command 0.4 0 0
```

策略每帧只读 45 维本体观测（命令在最前），控制器维护最近 6 帧的历史；critic
读取 45 维本体 + 真实线速度 + 扰动代理 + 187 维地形扫描。网络维度、观测索引、
与参考实现的差异和部署约定见 [`docs/go2_him.md`](docs/go2_him.md)。

Rough AMP 教师的命令范围会在 0、3500、6000 轮分阶段扩大，并在第 6000 轮
达到完整的 `vx ±1.0 m/s、vy ±0.6 m/s、wz ±1.0 rad/s`。这是因为当前 AMP
判别器输入包含机身速度，而 OCS2 数据的实测速率低于文件名中的手柄输入值。

## 查看训练曲线

默认日志后端是 Weights & Biases，训练启动时会打印 run 链接。需要本地曲线时改用
TensorBoard：

```bash
uv run train Mjlab-Velocity-Flat-Unitree-As2W --env.scene.num-envs 4096 \
  --agent.logger tensorboard --agent.upload-model False

uv run tensorboard --logdir logs/rsl_rl
```

事件文件写在 `logs/rsl_rl/<experiment_name>/<timestamp>/events.out.tfevents.*`；
As2-W 的实验名是 `as2w_flat_velocity`、`as2w_rough_velocity` 和 `as2w_rough_him`，也可以只打开一个：

```bash
uv run tensorboard --logdir logs/rsl_rl/as2w_flat_velocity
```

离线环境使用 W&B 时先 `export WANDB_MODE=offline`，训练结束后用
`uv run wandb sync <run目录>` 上传。`--agent.logger tensorboard` 与 W&B 二选一。

建议优先看这些曲线：

| 曲线 | 含义 |
| --- | --- |
| `Episode_Reward/track_linear_velocity`、`track_angular_velocity` | 速度跟踪奖励，越高越好 |
| `Metrics/twist/error_vel_xy`、`error_vel_yaw` | 指令误差指标，越低越好 |
| `Episode_Reward/upright`、`pose`、`body_ang_vel`、`base_lin_vel_z`、`action_rate_l2` | 姿态、抖动与动作平滑 |
| `Episode_Metrics/base_height_m`、`base_tilt_deg` | 机身高度与倾角，用于排查“姿势奇怪” |
| `Episode_Metrics/four_wheel_support_fraction`、`nonwheel_contact_fraction`、`leg_power_W` | 四轮支撑率、非轮触地、腿部机械功率 |
| `Loss/value`、`Loss/surrogate`、`Policy/mean_std` | 训练稳定性与探索强度 |

## Go2 任务

Go2 任务位于 `src/go2_tasks/`，使用用户提供的 `go2_description` 自包含 MJCF，
不沿用 Go1 的机器人常量：

- 模型总质量约 15.2 kg；质量/惯量、关节限位、armature 和被动阻尼取自源
  MJCF/URDF；训练采用 RobotLab Go2 的 12 关节 DC 电机限幅 `23.5 Nm` 和
  空载速度 `30 rad/s`。源 MJCF 的 hip/thigh/calf 上限分别为
  `23.7/23.7/45.43 Nm`，与训练限幅分开记录。
- 策略 I/O 关节顺序固定为 `FR, FL, RR, RL`；默认姿态
  `[0.0, 0.8, -1.5]`，初始机身高度 `0.38 m`，动作尺度
  `[0.125, 0.25, 0.25]`，PD 增益 `Kp=25, Kd=0.5`。
- 控制周期 50 Hz。Flat 观测为 48 维；CTS/AMP/LSTM 学生的部署 actor 不使用
  机体系线速度，为 45 维。LSTM 学生另外维护各 256 维的 hidden/cell 状态。
- `sim2sim/go2_sim.py` 用同一份模型；测试校验其常量与训练和部署约定一致，
  在独立 MuJoCo 引擎中验证 48 维 Flat 策略。

框架自带的 `train` / `play` 等命令也一并安装，并通过 `mjlab.tasks` 入口点
自动加载 `go1`、`go2` 和 `as2w` 三个任务包，因此也能直接使用：

```bash
uv run train Mjlab-Velocity-Rough-Unitree-Go1 --env.scene.num-envs 1024
```

每个 Go2 任务的操作入口见 [`docs/tasks/`](docs/tasks/README.md)，原理与复现差异见
[`docs/go2_paper_amp.md`](docs/go2_paper_amp.md) 与
[`docs/go2_him.md`](docs/go2_him.md)。

使用已训练的 MoB 策略采集 AMP 参考动作、读取数据并运行 AMP 训练，见
[`docs/amp_tutorial.md`](docs/amp_tutorial.md)；数据字段与采集参数见
[`docs/amp_mob_collection.md`](docs/amp_mob_collection.md)；逐文件的原理与代码
讲解见 [`docs/amp_code_tutorial.md`](docs/amp_code_tutorial.md)。

## Go1 RMA 两阶段训练

先用 `go1-train-rma teacher` 训练教师，再用 `go1-train-rma adaptation` 从 50 帧历史
预测教师的 8 维环境隐变量。回放时需要配套的教师和适应模块检查点。

[快速检查、训练命令、参数和 sim2sim 验证](docs/tasks/go1_rma.md#训练) · [方法与论文差异](docs/rma.md)

## Go1 CTS 评估

```bash
uv run go1-eval-cts /path/to/model_5000.pt --vx 0.5 --seconds 5
```

`--branch teacher` 可以区分策略整体误差与学生编码器误差，`--randomized`
用于带域随机化的对比评估。

## 测试

在仓库根目录运行训练和独立仿真两套测试。分开运行的方法、Warp 缓存和 ROS 插件处理见
[测试说明](tests/README.md)。

```bash
uv run python -m pytest -q
```

## sim2sim

`sim2sim/` 已包含在仓库中，使用独立的 MuJoCo 场景，不依赖训练时的
`mjlab` 环境对象。可先在无检查点时测试模型与地形：

```bash
uv run python sim2sim/go1_sim.py --headless --steps 100
uv run python sim2sim/go1_mob_sim.py --headless --steps 100
uv run python sim2sim/go2_sim.py --headless --steps 100
```

本仓库训练的 Flat（Go1/Go2 均为 48 维观测）、Go1 MoB（1710 维观测）和
Go2 Rough/AMP（45 维盲策略）检查点有对应推理脚本；CTS 用 `--cts` 加载
`<run>.onnx` 导出或 run 目录里的 `model_*.pt`（checkpoint 自带学生编码器，两者等价）；
旧的 235 维 Rough 检查点仍不支持直接运行。
由本仓库 `go1-train-rma` 生成的 RMA teacher/adapter 检查点可由 `go1_sim.py`
加载。Go2 的检查点由 `go2_sim.py` 加载：

```bash
uv run python sim2sim/go2_sim.py \
  --policy logs/rsl_rl/go2_flat/YOUR_RUN/model_9999.pt \
  --terrain flat
```

HIM 检查点使用 `--him`；策略模块内部维护 6 帧历史缓冲，复位时清空：

```bash
uv run python sim2sim/go2_sim.py \
  --him logs/rsl_rl/go2_him/YOUR_RUN/model_9999.pt \
  --terrain rough --command 0.4 0 0
```

论文式 LSTM 学生使用 `--student`；仿真复位时会同步清空 hidden/cell：

```bash
uv run python sim2sim/go2_sim.py \
  --student logs/rsl_rl/go2_paper_amp_student/YOUR_RUN/student_4000.pt \
  --terrain rough \
  --command 0.4 0 0
```

`go2_sim.py` 复用训练用 Go2 MJCF；测试核对它与 `go2_tasks.deployment` 中的
关节顺序、默认姿态、动作尺度、PD 增益和力矩限制，用来在独立的 MuJoCo 引擎中
验证策略接口；它不导入 `mjlab`。命令、控制方式和检查点约定见
[sim2sim/README.md](sim2sim/README.md)。

## 许可与第三方代码

本项目自有代码采用 Apache-2.0 许可，见 [`LICENSE`](LICENSE)。随仓库
分发的第三方代码保留其原有许可：

- `framework/mjlab/` 基于 [mjlab 1.6.0](https://github.com/mujocolab/mjlab/releases/tag/v1.6.0)，
  主体采用 Apache-2.0；其中 3 个源文件保留了 Isaac Lab 的 BSD-3-Clause
  声明，许可文本见 [mjlab Apache 许可](framework/mjlab/LICENSE) 与
  [Isaac Lab BSD 许可](framework/mjlab/LICENSES/BSD-3-Clause.txt)；
- As2-W 模型保留[上游许可](src/as2w_tasks/assets/LICENSE)。
- `sim2sim/terrain_assets/` 中的 rl_sar 场景资源保留
  [上游许可](sim2sim/terrain_assets/RL_SAR_LICENSE)。

再分发时请保留相应的版权声明和许可文件。机器人模型资产的来源与授权还应
在公开发布前单独核对。
