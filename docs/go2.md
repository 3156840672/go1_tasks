# Go2 训练与部署约定

Go2 任务位于 `src/go2_tasks`，模型来自用户提供的
`/home/yue/Desktop/go2_description/mjcf/go2.xml`，仓库中保存了自包含副本
（与源文件逐字节一致）。Go2 与 Go1 共用任务算法，但机器人模型、电机限制、
默认姿态和策略 I/O 顺序均由 Go2 profile 单独定义。

连杆质量/惯量、关节限位、被动阻尼、armature 和 `frictionloss` 保留源
`go2_description` MJCF 的值，总质量约 `15.2 kg`。训练执行器采用本机
`robot_lab` 中 `UNITREE_GO2_CFG` 的 DC 电机配置：全部 12 个关节统一
`Kp=25`、`Kd=0.5`、连续/饱和力矩上限 `23.5 Nm`、空载速度上限
`30 rad/s`。默认站姿 `[0.0, 0.8, -1.5]`，机身初始高度 `0.38 m`，
动作尺度 `[0.125, 0.25, 0.25]`。sim2sim 使用同一 PD 和力矩—速度限幅。

## 任务

```bash
uv run go2-list-tasks
uv run go2-train Go2-Velocity-Flat --env.scene.num-envs 1024
uv run go2-play Go2-Velocity-Flat --checkpoint-file /path/to/model.pt --viewer viser
```

全部训练任务见 [Go2 任务索引](tasks/README.md#go2)。普通 AMP 和 Rough AMP 直接使用
[包内的 17 段参考动作](../src/go2_tasks/assets/go2_reference/)。读取器递归加载所有
`.npz`，因此该目录只存放经过校验的 Go2 片段。

`Go2-Velocity-Rough` 是盲策略：actor 只吃 45 维本体观测（机体系角速度、投影重力、
关节角、关节角速度、上一步动作、速度指令），不含机身线速度和 187 维地形扫描；
critic 保留这两者并额外包含足端高度/腾空/触地/接触力，共 259 维，属于非对称
PPO。因此它的观测布局与 AMP 完全一致，导出的策略可以直接走 sim2sim 的 45 维
通道。

### 从 OCS2 采集多步态参考动作

当前参考集为 50 Hz、每段截取 4.5 s，按 OCS2 实际支持的步态组织：

| 类别 | 片段 | 平均前进速度 | 对角足相关性 |
| --- | --- | ---: | ---: |
| `trot` | `trot_ly_0p30_01`, `trot_ly_0p60_01` | 0.088 / 0.249 m/s | +1.00 |
| `flying_trot` | `flying_trot_ly_0p30_01` | 0.118 m/s | +1.00 |
| `pace` | `pace_ly_0p15_01` | 0.057 m/s | -0.56 |
| `dynamic_walk` | `dynamic_walk_ly_0p30_01` | 0.111 m/s | -0.24 |
| `static_walk` | `static_walk_ly_0p30_01` | 0.105 m/s | -0.18 |
| `turn_left` | `turn_left_ly_0p00_01`, `turn_left_rx_0p60_01` | 约 0，偏航 +0.102 / +0.520 rad/s | +1.00 |
| `turn_right` | `turn_right_ly_0p00_01`, `turn_right_rx_0p60_01` | 约 0，偏航 -0.102 / -0.522 rad/s | +1.00 |
| `side_left` | `side_left_lx_0p30_01`, `side_left_lx_0p60_01` | 横向 +0.063 / +0.182 m/s | - |
| `side_right` | `side_right_lx_0p30_01`, `side_right_lx_0p60_01` | 横向 -0.060 / -0.187 m/s | - |
| `backward_trot` | `backward_trot_ly_0p30_01`, `backward_trot_ly_0p60_01` | -0.093 / -0.250 m/s | +1.00 |
| `stand` | `stand_01` | 约 0 | 四足持续接触 |

对角足相关性为 `(corr(FR,RL) + corr(FL,RR)) / 2`；Trot 类应接近 +1，
walk 类因为四拍支撑序列会接近 0 或为负，这是正常的。Pace 是同侧两拍
（`FR+RR` 与 `FL+RL`），对角相关性应为负、同侧相邻足正相关，并且机身
横向速度摆幅明显大于 Trot；采集器因此对 pace 单独放宽了 `|vy|` 门槛。

先在终端 A 启动 `/home/yue/Desktop/go2_ocs2_ws/verified_humble_ws` 的仿真：

```bash
cd /home/yue/Desktop/go2_ocs2_ws/verified_humble_ws
source env.sh
ros2 launch verified_go2_mujoco sim.launch.py headless:=true rviz:=false
```

终端 B 使用 ROS Humble 的 Python 运行自动采集器；此时不要同时运行键盘或手柄节点：

```bash
cd /home/yue/go1_tasks
source /home/yue/Desktop/go2_ocs2_ws/verified_humble_ws/env.sh
/usr/bin/python3 tools/record_go2_ocs2_trot.py \
  --output logs/amp/go2_ocs2_raw/<name> \
  --motion trot --ly 0.30 --seconds 5
```

`--motion` 可选 `trot`、`flying_trot`、`pace`、`dynamic_walk`、
`static_walk`、`turn_left`、`turn_right`、`side_left`、`side_right`、
`backward_trot`、`stand`。采集器先发送 stance 命令，
确认机身连续站稳约 2 秒，再切换步态；只有当最近约 3 秒内机身高度、倾角、
前进速度（转向时为偏航速度）稳定，且支撑相出现预期的足端交替后才开始
录包。录制中失稳会报错并拒绝这段数据。每次运行必须使用新的 `--output`。

录完的原始 bag 先抽取状态，再转换为 AMP 格式：

```bash
/usr/bin/python3 tools/extract_go2_ocs2_bag.py \
  logs/amp/go2_ocs2_raw/<name> logs/amp/go2_ocs2_raw/<name>_raw.npz
MPLCONFIGDIR=/tmp/mplcache .venv/bin/python tools/convert_go2_ocs2_amp.py \
  logs/amp/go2_ocs2_raw/<name>_raw.npz \
  logs/amp/go2_converted/<category>/<name>.npz --max-seconds 4.5
```

转换器要求关节顺序与 Go2 MJCF 一致（`FL, FR, RL, RR`），用 MuJoCo 正运动学
重新计算足端世界坐标，并输出 `root_*`、`joint_*`、`foot_pos_w`、`fps`、
`joint_names`、`foot_site_names` 字段。新录制的数据先存放在本地，使用
`uv run python tools/validate_go2_amp_dataset.py logs/amp/go2_converted --allow-partial`
校验。确认要更新默认训练集后，再将对应片段放入包内参考目录。

生成前先用可视化检查片段（`--robot go2` 使用 Go2 模型做正运动学）：

```bash
uv run --no-sync python -m go1_tasks.visualize_amp_reference \
  src/go2_tasks/assets/go2_reference/trot/trot_ly_0p60_01.npz --robot go2 \
  --output logs/amp/reference_previews/go2/trot_0p60.gif
```

预览写入本地 `logs/amp/reference_previews/go2/`。Trot 与
Flying Trot 的对角足同相、相邻足反相；Pace 是同侧足同相；Walk 是四拍
支撑；左右转向的偏航速度符号相反。

训练前运行完整数据检查；它会验证字段、50 Hz 帧率、关节/足端顺序、四元数、
世界/机体系速度变换、逐帧足端正运动学以及类别分布：

```bash
uv run python tools/validate_go2_amp_dataset.py
```

Go2 平地 AMP 使用与 MoB 一致的正常速度范围。Rough AMP 和论文式教师最终也
达到前后 `-1.0–1.0 m/s`、侧向 `-0.6–0.6 m/s`、偏航
`-1.0–1.0 rad/s`，但训练从参考数据实际覆盖的 `±0.3、±0.2、±0.55` 开始，
第3500轮和第6000轮分两次扩大。AMP虽然学习风格，普通任务的92维判别器输入
和论文任务的62维判别器输入都包含机身线速度和角速度；如果一开始的命令远超
参考支持范围，判别器会仅凭速度识别真假并使风格奖励消失。论文任务严格采用
`62 -> 1024 -> 512 -> 1`和ELU，具体状态定义见下文链接。

角速度跟踪奖励权重为`2.0`，高斯项使用论文对应的
`exp(-error²/0.15)`，代码参数为`std=sqrt(0.15)`。原先的`std=0.25`实际分母
只有`0.0625`，大误差时奖励与梯度都几乎为零，不利于从不会转向开始学习。

连续均匀采样几乎不会产生严格的零速度命令，因此训练时单独将5%的环境设为
`[0, 0, 0]`，并在参考集中提供稳定站立片段。两者共同训练零命令保持静止；
播放时不随机强制站立，手动命令仍可自由切换。

Go2 AMP训练同时保留域随机化和外部扰动：编码器偏置`±0.015 rad`、机身
质心偏移、机身伪惯量`alpha ±0.05`、PD增益倍率`0.9–1.1`、关节摩擦
`0–0.05`，以及足端滑动/旋转/滚动摩擦随机化。关节重置位置和速度均加入
`±0.1`扰动；每个环境每`4–8 s`施加一次机身速度突变，`x/y/yaw`分别从
`[-0.3, 0.3]`采样。Go2质量为零的foot辅助体不会参与伪惯量随机化，避免
产生奇异惯量和NaN。

OCS2 本身支持横向目标，映射为 `v_y = -lx * targetDisplacementVelocity`。
采集左右侧移可分别使用：

```bash
/usr/bin/python3 tools/record_go2_ocs2_trot.py \
  --motion side_left --lx 0.3 --seconds 5 \
  --output logs/amp/go2_ocs2_raw/side_left_lx_0p30_01

/usr/bin/python3 tools/record_go2_ocs2_trot.py \
  --motion side_right --lx 0.3 --seconds 5 \
  --output logs/amp/go2_ocs2_raw/side_right_lx_0p30_01
```

必须先完成侧移录制、转换和稳定性检查，再根据实测速度决定课程学习的侧向
范围；不能把手柄输入 `lx=0.3` 直接当成 `0.3 m/s`。

完整训练使用：

```bash
uv run go2-train Go2-Velocity-AMP --env.scene.num-envs 1024
```

不使用 W&B 时增加 `--agent.logger tensorboard`。训练启动时应打印
`[AMP] 17 clips, 3825 transitions, 50 Hz`；ONNX 会与检查点一起写入
`logs/rsl_rl/go2_amp/<run>/`。

### 单阶段Rough AMP

`Go2-Velocity-Rough-AMP`在现有AMP上加入崎岖地形和自动地形难度课程，
不包含教师、学生、蒸馏或LSTM。训练从最低地形等级开始，成功移动到足够远后
逐步升级地形；速度命令也按上述三阶段课程扩大到完整正常范围。

Actor仍是可部署的45维本体观测，输入中没有机身线速度和地形扫描。训练Critic
保留机身线速度、187维地形扫描和接触信息，共259维；Critic仅用于训练，导出的
策略和实机部署不需要地形传感器。AMP判别器通过仿真地形扫描计算机身相对局部
地面的高度，避免直接使用世界坐标高度造成不同地形层级之间的错误风格差异。

```bash
uv run go2-train Go2-Velocity-Rough-AMP \
  --env.scene.num-envs 1024 \
  --agent.logger tensorboard
```

检查点和ONNX写入`logs/rsl_rl/go2_rough_amp/<run>/`。播放时使用同一任务ID：

```bash
uv run go2-play Go2-Velocity-Rough-AMP \
  --checkpoint-file logs/rsl_rl/go2_rough_amp/<run>/model_6000.pt \
  --viewer viser
```

论文 [Adversarial Motion Priors Make Good Substitutes for Complex Reward
Functions](https://arxiv.org/html/2203.15103) 的参考数据总计约 4.5 秒，
由 pace、trot、canter 和原地转向的短片段组成；论文没有报告各类别的精确
时长占比。其[公开代码](https://github.com/escontra/AMP_for_hardware/tree/main/datasets/mocap_motions)
另提供六个文件，并为每个文件设置 `MotionWeight`，按文件权重抽样后再从
文件内抽时间。本仓库的每段 4.5 s 取自该量级，但类别更多，不能当作论文
原始比例的精确复刻。OCS2 没有 canter，Flying Trot 是最接近的可用步态。

论文式特权教师不直接读取上述17段多步态数据，而使用
`logs/amp/go2_paper_reference`。该目录由12段方向Trot各截取中间2.5秒组成，
移动部分总计30秒，与 Wu 等人的 Rough AMP 论文报告时长一致；为改善零指令
踏步，另加入1.6秒稳定站立片段，总计31.6秒，站立转移约占5.1%。教师保留
5%严格零指令并启用零指令AMP风格学习。生成和校验命令见
[`go2_paper_amp.md`](go2_paper_amp.md)。

### 论文式特权教师与 LSTM 学生

`Go2-Velocity-Rough-AMP-Teacher`在 Rough AMP 上加入论文的两路编码器：30维
特权状态压缩为8维，187维地形扫描压缩为16维，再与45维本体观测共同输入
低层策略。教师继续使用当前 OCS2 参考目录训练 AMP。训练完成后使用
`go2-train-paper-amp-student`按 DAgger 蒸馏为只读45维本体观测的LSTM学生。

完整命令、网络结构、差异说明、ONNX输入输出和实机状态管理见
[`go2_paper_amp.md`](go2_paper_amp.md)。

## 实机接口

策略和部署端统一使用以下关节顺序：

```text
FR_hip, FR_thigh, FR_calf,
FL_hip, FL_thigh, FL_calf,
RR_hip, RR_thigh, RR_calf,
RL_hip, RL_thigh, RL_calf
```

控制周期为 `0.02 s`（50 Hz）。策略动作转换为：

```text
q_des = q_default + action_scale * action
```

其中每条腿的默认角度为 `[0.0, 0.8, -1.5]`，动作尺度为
`[0.125, 0.25, 0.25]`。策略约定的 PD 参数为 `Kp=25`、`Kd=0.5`。

两组力矩数字的含义不同：

- 本项目 Go2 训练电机输出限幅：12 个关节均为 `23.5 Nm`，参考 RobotLab 的
  `DCMotorCfg`；并采用 `30 rad/s` 力矩—速度曲线。
- 源 Go2 MJCF/URDF 的电机/关节上限：hip/thigh `23.7 Nm`，calf/knee
  `45.43 Nm`；源模型仍保存这些数值，但训练时源 `<motor>` 被 DC 执行器替换。

部署转换常量和函数集中在 `go2_tasks.deployment`；真机控制器需按目标机器的
实测电机限制校验下发命令，并保留急停、通信超时、姿态保护、关节
软限位、速度限制和力矩饱和。未经吊架和低增益测试，不能直接在自由站立状态
加载新策略。

Flat 策略输入为 48 维：机体系线速度 3、角速度 3、投影重力 3、相对关节角
12、关节速度 12、上一动作 12、速度命令 3。所有关节量都必须先映射到上述固定
顺序。机体系线速度需要由实机状态估计器提供；若部署端没有可用的线速度估计，
应改用不含 `base_lin_vel` 的 AMP/CTS 策略（45 维）。MoB 使用历史观测，部署时
必须复用训练端的历史缓冲逻辑。

## sim2sim 验证

`sim2sim/go2_sim.py` 在独立 MuJoCo 引擎中加载同一份 Go2 MJCF，其控制常量
由测试与部署常量核对，不导入 `mjlab`：

```bash
uv run python sim2sim/go2_sim.py --headless --steps 100
uv run python sim2sim/go2_sim.py \
  --policy logs/rsl_rl/go2_flat/YOUR_RUN/model_9999.pt \
  --terrain flat
```

无检查点时机器人保持被动站姿，用于检查模型、地形和执行器接口。`go2_sim.py`
会自动识别48维Flat或45维AMP/Rough/Rough AMP策略；Rough AMP可选择`--terrain rough`
测试独立MuJoCo地形。CTS 用 `--cts` 指向 `<run>.onnx` 或 run 目录里的
`model_*.pt`（checkpoint 内含学生编码器，重建结果与导出图等价）：

```bash
uv run python sim2sim/go2_sim.py \
  --cts logs/rsl_rl/go2_cts/YOUR_RUN/YOUR_RUN.onnx \
  --terrain go2_rough --terrain-type all --terrain-level 6 \
  --terrain-column open_stairs --command 0.5 0 0
```真机部署前应先在sim2sim中验证，并保留急停、通信超时、
姿态保护、关节软限位、速度限制和力矩饱和。
