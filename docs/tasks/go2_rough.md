# Go2 崎岖地形盲走

`Go2-Velocity-Rough` 是 Go2 的主线盲策略：actor 只有 45 维本体感觉，不看地形也
不看机身线速度，靠足端接触走完 14 种崎岖地形；critic 保留线速度与 187 维高度扫描，
构成非对称 PPO。与 `Go2-Velocity-Rough-AMP` 的差别是没有 AMP 判别器，与
`Go2-Velocity-HIM` 的差别是没有历史编码器，输入是单帧。

## 任务 ID

| 项 | 值 |
| --- | --- |
| 任务 ID | `Go2-Velocity-Rough` |
| 环境配置 | `src/go2_tasks/env_cfgs/base.py::unitree_go2_rough_env_cfg` |
| Runner | `Go2RoughRunner`（PPO，非对称 actor/critic） |
| 检查点目录 | `logs/rsl_rl/go2_rough/<run>/`，仓库里有 `2026-11-07_20-12-16`（只存了 `model_9999.pt`） |

## 观测与动作

| 项 | 维数 | 说明 |
| --- | ---: | --- |
| `base_ang_vel` | 3 | 噪声 ±0.2 rad/s |
| `projected_gravity` | 3 | 噪声 ±0.05 |
| `joint_pos` | 12 | 相对默认角，噪声 ±0.01 rad |
| `joint_vel` | 12 | 噪声 ±1.5 rad/s |
| `actions` | 12 | 上一控制步动作 |
| `command` | 3 | `[vx, vy, wz]` |
| **actor 合计** | **45** | 单帧历史（`history_length=1`） |
| critic 额外项 | +214 | `base_lin_vel` 3、`height_scan` 187（1.6×1.0 m，0.1 m 网格）、足端四项 24 |
| **critic 合计** | **259** | 无噪声 |
| 动作 | 12 | `q_des = q_default + scale · a`，scale = `[0.125, 0.25, 0.25]` |
| 控制频率 | 50 Hz | 物理步 0.005 s，decimation 4 |
| episode 长度 | 20 s | play 模式为 `1e9` |
| 指令范围（训练） | 初始 x/y ±1.0 m/s，yaw ±1.0 rad/s | 6–10 s 重采样，单轴与组合指令分开采样 |
| 指令范围（play） | x/y ±1.0 m/s，yaw ±1.0 rad/s | 地形换成 5×5 随机块，无课程 |

新训练的 Actor 和 Critic 分别按观测维度累计均值与标准差，输入网络前计算
`(x - mean) / (std + 0.01)`。Play 和 Sim2Sim 的 `--policy` 使用检查点中的统计量。
导出的 ONNX 已包含自动归一化，外部不要重复计算。旧检查点续训会保留原来的
预处理方式，要启用自动归一化请从头训练。

新训练中机身角速度和关节速度直接送入归一化器，Critic 的地形扫描仍先乘以 0.2。
旧版 45 维检查点若包含 `infos.go2_rough_scales`，会恢复记录的固定缩放。
使用这类旧模型导出的 ONNX 时，按 `observation_terms_scale` 元数据处理输入。

仿真侧为刚体接触加严设置：`ccd_iterations=500`、`impratio=10`、椭圆锥、
`contact_sensor_maxmatch=500`、训练时 `nconmax=35`，Play 时 `nconmax=128`，为随机地形初始化预留接触点容量。

## 训练

与平地不同，rough 的注册默认环境数也是 1，训练要显式给 1024。

```bash
uv run go2-train Go2-Velocity-Rough \
  --env.scene.num-envs 1024 \
  --agent.logger tensorboard
```

| 超参 | 值 |
| --- | --- |
| 网络 | actor/critic 512-256-128，ELU，分开进行自动观测归一化 |
| lr | 1e-3，`adaptive`，`desired_kl=0.01` |
| PPO | 5 epochs、4 mini-batches、clip 0.2、entropy 0.01、γ 0.99、λ 0.95、grad-norm 1.0 |
| 采样 | 24 steps/env，`max_iterations=10000`，`save_interval=50` |
| 环境数 | 1024（需手动传） |

### 奖励和权重

沿用 [MJLab 速度奖励](../../framework/mjlab/src/mjlab/tasks/velocity/mdp/rewards.py) 和
[Go1 Rough 基础配置](../../src/go1_tasks/env_cfgs/base.py)。策略可自行选择步态，不指定对角腿同步或迈步周期。

| 目标 | 项目和权重 |
| --- | --- |
| 速度 | `track_linear_velocity` +4、`track_angular_velocity` +3 |
| 姿态 | `upright` +1、`pose` +1 |
| 关节与平滑 | `dof_pos_limits` −1、`action_rate_l2` −0.2 |
| 足端 | `foot_clearance` −0.1、`foot_slip` −0.1、`soft_landing` −0.00001 |
| 碰撞 | `self_collisions`、`shank_collision`、`trunk_head_collision` 各 −0.1 |

`body_ang_vel`、`angular_momentum`、`air_time` 和 `foot_swing_height` 的权重为零。
线速度跟踪误差包含垂直速度，角速度跟踪误差包含横滚和俯仰角速度。
两项的标准差分别为 0.5 和 √0.5。

### 横移、后退与转向

[指令采样](../../src/go2_tasks/rough_tracking.py) 只应用于独立 Rough 任务。
每次重采样按互斥概率选择站立 5%、前进 15%、后退 10%、横移 20%、原地转向 15%、
组合 35%。单轴运动的最低指令幅值为 0.2。组合样本中有 30% 使用目标航向，
平面指令模长不超过 0.2 m/s 时将平面分量清零。Play 保留手动指令控制。

验证时可用下方评估命令把 `--command` 依次换成 `0.5 0 0`、`-0.5 0 0`、
`0 0.5 0`、`0 -0.5 0`、`0 0 0.5`、`0 0 -0.5`，并固定 `--seed 42`。
同一模型需分别检查六个方向，平均地形等级不能反映原地转向质量。

### 课程

- **地形**：14 种地形（`flat` 0.10、上下金字塔台阶各 0.10、上下坡度各 0.07、
  `random_rough`/`wave_terrain` 各 0.07，其余 7 种各 0.06），10 行难度、每格 8×8 m，
  初始等级 0–1。`terrain_levels_vel` 按位移升降级（走满 4 m 升级，
  不足指令距离一半降级）。普通上下台阶每级难度增加 2 cm，最高 18 cm。坡度比从 0 增至 0.5（约 26.6°）。
- **速度**：继承基础三段课程，yaw 保持 ±1.0 rad/s，0 步 x ±1.0，`5000×24` 步 x −1.5…2.0，
  `10000×24` 步 x −2.0…3.0。
- 不使用 AMP 参考动作，也没有教师-学生蒸馏。

终止条件：时间到、`illegal_contact`（大腿碰地）、`out_of_terrain_bounds`（越界算
time-out）。play 模式去掉越界与推力扰动、关闭观测噪声。

## 评估

```bash
uv run go2-play Go2-Velocity-Rough \
  --checkpoint-file logs/rsl_rl/go2_rough/2026-11-07_20-12-16/model_9999.pt \
  --num-envs 4 --viewer viser

uv run python tools/eval_go2_task.py \
  --task Go2-Velocity-Rough \
  --checkpoint logs/rsl_rl/go2_rough/2026-11-07_20-12-16/model_9999.pt \
  --command 0.5 0 0 --terrain-level 5 --steps 300
```

看 `error_vel_xy`、`terminated` 百分比，以及训练日志里的 `Curriculum/terrain_levels/mean`
（应逐步抬升）和 `Episode_Termination/illegal_contact`（过高说明还在摔）。
`--terrain-level` 会把所有环境固定在同一级并关掉地形课程，适合回归对比。

## sim2sim

`--policy` 自动识别 45 维检查点，`go2_rough` 是训练地形的逐格导出：

```bash
uv run python sim2sim/go2_sim.py \
  --policy logs/rsl_rl/go2_rough/2026-11-07_20-12-16/model_9999.pt \
  --terrain go2_rough --terrain-type all --terrain-level 6 \
  --terrain-column open_stairs --command 0.5 0 0
```

支持 `flat`/`rough`/`stairs`/`rl_sar`/`go2_rough` 五种地形；`go2_rough` 可选单列
（`--terrain-type <列名> --terrain-level 0-9`）或 4×4 整图（`--terrain-type all`
加 `--terrain-column`）。只接受 45/48 维 `model_*.pt`；带 187 维扫描的旧 235 维
Rough 检查点会被拒绝，因为独立 MJCF 没有 raycast 传感器。

## 已知限制

- 金字塔上、下台阶的单级高度上限为 `0.18 m`，开放式和随机台阶的配置上限为 `0.14 m`。普通楼梯的通过能力需要单独验证。
- `nconmax=35` 在困难地形上可能丢接触；CTS 与论文式任务都用 128，本任务没有改。
- `--terrain rough` 的 2–10 cm 随机高度场比训练课程（约 5 级）更难，属分布外；
  `docs/go2_him.md` 记录平地 `vx=0.5` 误差 0.096 m/s 属正常量级。
- 日志里有两处 `error_vel_xy`（0.353 与 0.80），对应不同评测器与轮数，口径不一致，
  不能当成本任务的 benchmark。
- `2026-11-07_20-12-16` 只保留 `model_9999.pt`，没有中间检查点；sim2sim 与训练引擎的
  接触、摩擦和电机限幅实现不同，行为差异不能全部归因于策略。

## 参考

- [Go2 训练与部署约定](../go2.md)、[Go2 HIM 文档（含地形选型与同口径评测）](../go2_him.md)
- [CTS 文档（同地形上的对照任务）](../cts.md)
- sim2sim 地形与选格命令：[`sim2sim/README.md`](../../sim2sim/README.md)
