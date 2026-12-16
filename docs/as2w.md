# 宇树 As2-W 速度跟踪

```bash
uv run list-envs
uv run train Mjlab-Velocity-Flat-Unitree-As2W --env.scene.num-envs 512 --agent.logger tensorboard
uv run train Mjlab-Velocity-Rough-Unitree-As2W --env.scene.num-envs 512 --agent.logger tensorboard
uv run train Mjlab-Velocity-Rough-Unitree-As2W-HIM --env.scene.num-envs 512 --agent.logger tensorboard
```

## 任务一览

| 任务 | 任务 ID | 说明 |
| --- | --- | --- |
| Flat | `Mjlab-Velocity-Flat-Unitree-As2W` | 平地，沿用本项目原有配置 |
| Rough | `Mjlab-Velocity-Rough-Unitree-As2W` | 粗糙地形，基于 robot_lab 的运动学习基线 |
| Rough HIM | `Mjlab-Velocity-Rough-Unitree-As2W-HIM` | 独立的 HIMLoco 配置，横移 ±0.6 m/s，训练启用扰动 |

Flat 与 Rough 的观测维度、动作处理、奖励和随机化都不同，检查点和部署接口不能互换。

## Rough（基于 robot_lab 的运动学习基线）

当前默认配置用于先学稳运动和停车。普通 PPO 在 [rough_env_cfg.py](../src/as2w_tasks/rough_env_cfg.py) 中配置，HIM 在 [him_env_cfg.py](../src/as2w_tasks/him_env_cfg.py) 中独立配置。12 月 5 日的
HIM `model_3550.pt` 固定横移测试发现策略基本不横移，因此进一步拆分速度误差尺度、
减轻横移姿态约束并增加横移升级条件。本轮修改尚未重新训练验证性能。
`make_robotlab_rough_env(baseline=False)` 保留调整前的参考环境，供对照实验使用；
`LegacyClip` 继续保留旧环境和旧动作裁剪。新的默认环境建议开新实验从头训练。
观测与动作维度未变，最近的 57 维 Rough 检查点仍可加载，但加载不会自动学会新奖励。

### 地形

- 使用项目原有的 14 种可盲走地形：平地、上下金字塔台阶、上下坡、随机粗糙面、波浪、离散障碍、随机方格、散落方块、镂空台阶、随机台阶、倾斜方格和 Perlin 起伏，共 **14 种地形 × 10 级**；
- 每种地形一列，难度沿行增加；训练初始等级从 **0–1** 抽取（`max_init_terrain_level=1`）；
- 升降级按整回合累计平面移动距离和速度跟踪质量：指令累计距离至少 1 m、实际累计距离至少 `max(1 m, 0.8 × 指令累计距离)`、跟踪质量 ≥0.85、回合达到最大时长的 80% 且未触发失败终止时升一级；跟踪质量 <0.50 或实际距离不足指令累计距离一半时降一级，跌倒失败也降一级。纯静止和纯转向回合不会因距离不足而降级，但跌倒仍会降级。往返横移不会因终点接近出生点而被误判为未移动；
- 升级还要求回合内累计至少 **2 s** 的横移指令（`|vy_cmd|≥0.1`，包括混合运动），这些时段的横移 MAE ≤ `max(0.05 m/s, 0.35 × 平均 |vy_cmd|)`。若横移 MAE > `max(0.10 m/s, 0.65 × 平均 |vy_cmd|)` 则降级；没有足够横移样本时不能升级，但不因此判为横移失败。该条件防止仅凭前进表现升级；
- `random_rough` 使用 `CurriculumRandomRoughTerrainCfg`，噪声幅度从最小难度的 12.5% 随难度增至 100%，避免最低等级就使用完整噪声；
- 高度场地形的水平分辨率统一设为 **0.15 m**（Perlin 的 `resolution` 同步为 0.15）。MuJoCo warp 对每对“高度场–凸几何”最多保留 50 个接触，As2-W 约 0.5 m 长的机身凸包在 0.1 m 网格上会持续触发 `height field collision overflow` 并丢弃多余接触；0.15 m 能消除该溢出，同时保留坡面与起伏细节。

回放使用 **5×5 随机地形**，每次重生重抽地块；不会因 20 s 超时或离开地形边界而重置，摔倒会重置。Play 配置不启用速度/地形课程。

Rough 和 HIM 的 play 默认关闭周期推扰和持续外力。固定指令评估可用 `--with-disturbances` 恢复这两项扰动，或用 `--no-disturbances --warmup-steps 100` 从零机身速度起步并跳过前 2 秒，测量静止漂移。

### 指令

- 每 **6–10 s** 随机重采样，包括回合中途，覆盖运动后切到零指令；
- `vx ±1.0 m/s、vy ±0.6 m/s、wz ±1.0 rad/s`；
- 互斥采样：10% 完全静止、35% 纯横移、25% 前后移动、15% 原地转向、15% 混合运动；
- 使用机体系速度，关闭 heading 控制，纯横移明确保持 `vx=wz=0`；
- 运动指令模长至少 0.12，避免进入静止奖励的 `<0.1` 门槛，不使用旧的 0.2 m/s 平移死区；
- 当前没有自动速度扩展或扰动恢复课程，先验证低速及 1–3 级表现后再扩展；
- 固定指令评估通过 `mode_sampling=False` 绕过模式采样和最小模长，包括精确零指令。

### 观测

Actor（可部署，**57 维**）：

| 顺序 | 内容 | 维度 | 缩放 |
| --- | --- | ---: | --- |
| 1 | 机体角速度 | 3 | `0.25` |
| 2 | 投影重力 | 3 | 1 |
| 3 | 速度命令 | 3 | 1 |
| 4 | 关节角误差（腿 12 + 轮 4，**轮角度置零**） | 16 | 1 |
| 5 | 关节角速度（腿 + 轮） | 16 | `0.05` |
| 6 | 上一时刻原始动作 | 16 | 1 |
|  | **合计** | **57** | |

Critic（训练特权，**247 维**）= 真实机身线速度 (3) + Actor 的 57 维 + 187 维地形扫描。部署只用 57 维 Actor。

噪声：角速度 ±0.2、投影重力 ±0.05、关节角 ±0.01、关节角速度 ±1.5；命令和上一动作不加噪声。

### 动作

- 腿：髋 `0.125`，大腿/小腿 `0.25`；目标由关节驱动和物理限位约束，训练配置不额外裁剪；
- 轮：速度动作缩放 `8`，训练配置不额外裁剪；
- **不做低通/延迟**，直接 `scale + default offset`；
- PPO 对策略原始输出做 **±100** 限幅（`clip_actions=100`），这是安全护栏，不是目标裁剪。

旧的 Rough 训练曾把腿目标限制在髋 ±0.4、大腿 0.4–1.1、小腿 −2.0–−1.0 rad，并把轮速目标限制在 ±30 rad/s。旧 Rough 检查点须用 `Mjlab-Velocity-Rough-Unitree-As2W-LegacyClip` 回放或评估；新配置需要从头训练，不能用旧检查点直接判断步态改动的效果。HIM 检查点兼容性见 [HIM 配置](as2w_him.md)。

### 普通 Rough 的奖励

| 奖励 | 权重 |
| --- | ---: |
| `track_lin_vel_xy_exp` | 4.0 |
| `track_ang_vel_z_exp` | 2.0 |
| `upward` | 1.0 |
| `lin_vel_z_l2` | −2.0 |
| `ang_vel_xy_l2` | −0.05 |
| `joint_torques_l2`（腿） | −2.5e−5 |
| `joint_acc_l2`（腿） | −2.5e−7 |
| `wheel_acc_l2` | −2.5e−9 |
| `joint_pos_limits`（腿） | −5.0 |
| `joint_power`（腿） | −2e−5 |
| `stand_still`（腿） | −2.0 |
| `joint_pos_penalty`（腿） | −1.0 |
| `joint_mirror`（对角腿） | −0.05 |
| `action_rate_l2` | −0.01 |
| `leg_action_smoothness_l2`（腿部动作二阶差分平方和） | −0.005 |
| `undesired_contacts`（非轮触地） | −1.0 |
| `contact_forces`（轮端 >100 N） | −1.5e−4 |
| `feet_contact_without_cmd`（零指令轮触地） | +0.1 |
| `still_lin_vel`（零指令机体平面速度平方和） | −2.0 |
| `still_yaw_rate`（零指令偏航角速度平方） | −0.5 |
| `still_wheel_vel`（零指令四轮角速度平方和） | −0.002 |

`upward=((1-g_z)/2)^2`，直立 1、侧躺 0.25、倒置 0。停车新增项只在指令模长 <0.1 时启用，不乘直立门控；它们约束实际运动，不额外加强默认腿姿态约束。新增权重是待训练验证的起点。

`track_lin_vel_xy_exp` 使用 `exp(-((vx_cmd-vx)/0.5)^2 - ((vy_cmd-vy)/0.3)^2)`，再乘直立门控。

普通 Rough 对前 12 维腿部原始动作计算 `sum((a[t] - 2*a[t-1] + a[t-2])²)`。
连续匀速变化的动作不会产生该项惩罚，突变或反复换向会产生惩罚。四轮速度不参与这项计算。
用左右横移、机身起伏与移动后停车表现共同检查效果，防止过度抑制迈步。

`joint_pos_penalty` 在 `|vy_cmd|≥0.1` 时额外乘 **0.3**，容许迈步偏离默认腿姿；
前进和零指令下的姿态约束保持原设置。未增加低通、目标裁剪或固定步态。

曲线新增 `Curriculum/terrain_levels/lateral_mae`、`lateral_command_mean`、
`lateral_sample_fraction` 和 `lateral_pass_fraction`。MAE 和通过比例只统计有至少
2 s 横移样本的回合；样本比例为 0 时它们显示 0，不能解释为跟踪完美。
`Episode_Metrics/lateral_error_integral` 是累计误差，不是 MAE。

robot_lab 的 `only_positive_rewards`（把总奖励截断到 ≥0）在 mjlab 中没有直接对应实现，当前未启用。

### 域随机化与扰动

| 项 | 设置 |
| --- | --- |
| 重置机身姿态 | x/y ±0.5 m，z 0.01–0.05 m，roll/pitch ±0.15 rad，yaw ±π |
| 重置机身速度 | x/y ±0.15、z ±0.1 m/s；角速度各 ±0.15 rad/s |
| 重置关节 | 不随机化（位置/速度范围 0） |
| 机身质量 | 每个环境加 −1.0～+3.0 kg |
| 腿/轮质量 | 密度缩放 0.7–1.3，惯量同比变化 |
| 质心 | 机身 x/y/z 各 ±0.05 m |
| 执行器增益 | 每回合 kp/kd 各自 ×0.8–1.2 |
| 持续外力/力矩 | 默认关闭；评估 `--with-disturbances` 恢复 ±10 N / ±10 N·m |
| 推扰 | 默认关闭；评估 `--with-disturbances` 恢复每 10–15 s、x/y ±0.5 m/s |
| 轮地滑动摩擦 | 0.3–1.0，每环境一组、四轮共享 |
| 编码器偏置 | 未加入（robot_lab 同样没有） |
| 恢复系数 | 未随机化。MuJoCo 只能用 `solref` 阻尼比近似，低阻尼在 512 环境下会使轮–高度场接触数值发散 |

### 训练

- PPO：24 步/轮，**20000 轮**，每 100 轮保存；
- 网络 512-256-128，ELU，Gaussian 初始 std 1.0；
- 检查点：`logs/rsl_rl/as2w_rough_velocity/`；
- 曲线：`uv run tensorboard --logdir logs/rsl_rl/as2w_rough_velocity`。
- 训练与 play 均在倾斜超过 70° 且持续 0.3 s 后重置，避免短暂倾斜直接终止；记录 `inverted_fraction` 和 `base_tilt_deg`。
- 应同时查看跟踪误差、地形等级与升级比例、摔倒终止、倒置占比，并单独测左右横移、移动后停车和零指令漂移。总奖励不能直接与旧版比较。

固定横移指令评估（替换为本次新实验的检查点；`--terrain-level` 可取 0–9）：

```bash
uv run python tools/eval_go2_task.py \
  --task Mjlab-Velocity-Rough-Unitree-As2W \
  --checkpoint "logs/rsl_rl/as2w_rough_velocity/<新实验目录>/model_<迭代数>.pt" \
  --terrain-level 5 --command 0 0.3 0 --num-envs 8 --steps 250
```

输出分别给出指令与实际 `vx/vy`、各轴平均绝对误差及重置比例；左右横移应分别评估。默认使用 GPU，只有 CPU 时加 `--device cpu`。

## Flat（保持原配置）

Flat 没有按 robot_lab 改，仍是项目原有的平地任务：

- Actor **53 维**、critic **56 维**；关节角只含 12 个腿关节，命令在观测末尾；
- 指令 3–8 s 重采样，10% 静止、20% 纯前进；速度课程从 `vx ±0.6 / vy ±0.3 / wz ±0.4` 经 6 万、18 万控制步扩到 `±1.5 / ±1.0 / ±1.0`；
- 动作：髋 0.125、大腿/小腿 0.25、轮 8；**目标不裁剪**，并加腿 5 Hz、轮 15 Hz 低通和 0–2 步随机延迟；PPO 对原始动作做 **±100** 限幅（`clip_actions=100`）；
- 奖励与随机化仍为项目原有版本（`track_planar_velocity`、`pose`、`base_lin_vel_z`、腿力矩/功率/加速度、非轮触地、编码器偏置、质心 2.5/3 cm、增益 ±15% 等）；
- 地形为 plane，无地形课程。

Flat play 仍按 20 s 训练回合超时重置；Rough play 已改为不因超时/边界重置。

## HIMLoco 变体

见 [As2-W HIMLoco](as2w_him.md)：6 帧 ×57 维历史（**342 维**），特权 critic **262 维**，HIM 的奖励、指令、随机化和课程可单独调整。

## 模型与规格

模型取自宇树提交 `de7f712acbe0b9dde77ca4e1c35183396c2a9b82`，URDF、18 个 STL 和上游许可证位于 `src/as2w_tasks/assets`。训练和回放直接加载从该 URDF 导出的 `as2w.xml`。模型有浮动基座，使用网格凸包计算接触，包含固定的 JT128，编译后整机质量为 26.0 kg。官网标称含电池约 25 kg、16 个驱动关节、轮胎直径 178 mm。模型前左轮网格外径约 172 mm，仿真保留了原始尺寸。初始机身高度 **0.42 m**，初始腿姿 `(hip 0, thigh 0.75, calf −1.5)`。[官方模型](https://github.com/unitreerobotics/unitree_ros/tree/de7f712acbe0b9dde77ca4e1c35183396c2a9b82/robots/as2w_description) · [产品规格](https://www.unitree.com/As2-W/)

| 关节 | URDF 力矩上限 (N·m) | URDF 转速上限 (rad/s) | URDF 角度范围 (rad) |
| --- | ---: | ---: | --- |
| hip | 60 | 25 | −0.785 至 0.785 |
| thigh | 60 | 25 | 前腿 −2 至 3.492，后腿 −1.3 至 4.19 |
| calf | 90 | 16.67 | −2.7677 至 −0.8133 |
| foot（轮） | 15 | 98.47 | 连续旋转 |

驱动增益采用髋/大腿 `40/2`、小腿 `60/3`、车轮 `0/1`，armature 依次为 `0.026`、`0.038`、`0.005 kg·m²`。车轮使用六维接触（基础切向摩擦 0.8，自旋 0.05，滚动 0.01）；车身和腿使用法向接触。车轮 geom 的接触优先级为 1、地形为 0，MuJoCo 由高优先级 geom 决定轮地接触参数。

## MJCF 资产

项目用 MuJoCo 3.11.0 从保留的官方 `as2w.urdf` 导出 `as2w.xml`。导出时加入浮动基座，将碰撞几何放到组 1 并命名，再加入两对前大腿自碰撞排除。XML 通过相对路径引用原始 STL。任务的接触参数、执行器和初始姿态由 `src/as2w_tasks/robot.py` 配置。

导出时关闭静态刚体合并，使 MJCF 保留原训练场景的刚体结构。`base_link` 为 10.08 kg，固定连接的 JT128 为 0.50 kg。M2Lab Robotics 的 `as2w_model/as2w.xml` 可作为另一份轮足模型对照。[M2Lab As2-W MJCF](https://github.com/M2Lab-Robotics/Unitree-As2w-research/blob/5c36b62ebb7eab7d154bc4e46190d26a673656cc/as2w_model/as2w.xml)

## 实机接入

- Rough Actor 输入顺序和缩放见上；Flat Actor 仍是 53 维，HIM 是 57×6=342 维历史，三者不要混用；
- Flat 部署要对网络输出应用腿 5 Hz / 轮 15 Hz 低通；Rough 和 HIM 不需要；
- 实机还需确认 SDK 电机编号、零位、正方向、IMU 坐标、控制周期、带载半径和持续力矩；
- 当前交付为仿真训练环境，实机驱动和策略跟踪性能尚待验证。

## 已知限制
- 默认 Rough/HIM 已启用持续倒地终止和较小出生倾斜，当前不训练翻身恢复；`baseline=False` 的参考环境仍保留原有大姿态随机化。


- Rough 的 robot_lab 对齐只在 MuJoCo 中实现，未加入恢复系数随机化和 `only_positive_rewards`；这两项在 MuJoCo 中的等价实现需要额外验证。
- Flat 与 Rough 的观测/动作接口不同，检查点不能互换；旧 Rough 检查点使用 `LegacyClip` 任务回放。HIM 需使用匹配 342 维输入的检查点。
- 高横移速度、粗糙地形和高速直行的跟踪效果仍以固定指令回放为准，不能只看训练总奖励。
