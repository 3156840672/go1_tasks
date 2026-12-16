# As2-W HIMLoco（Hybrid Internal Model）

本任务把 HIMLoco 接到轮足 As2-W 的崎岖地形速度任务上，任务 ID 为
`Mjlab-Velocity-Rough-Unitree-As2W-HIM`。

- 论文：*Hybrid Internal Model: Learning Agile Legged Locomotion with
  Simulated Robot Response*（Long et al., ICLR 2024）
- Isaac Lab 移植参考：[IsaacZH/himloco_lab](https://github.com/IsaacZH/himloco_lab)
- 轮式 Go2W 参考：[TrackinBIT/HIMLoco-for-Go2W](https://github.com/TrackinBIT/HIMLoco-for-Go2W)
- 本仓库已有的 Go2 HIM 端口：[docs/go2_him.md](go2_him.md)

方法、估计器和 PPO 更新直接复用本仓库的 `go2_tasks/him.py`（`HIMActor` /
`HIMEstimator` / `HIMPPO`），只把输入维度、观测布局和执行器换成 As2-W 的。
差异集中在 §3。

## 1. 方法

策略不直接读地形或真实速度，而是接收：

```text
[当前 57 维本体观测] + [估计的机身线速度 3 维] + [隐式内部嵌入 16 维]
```

- **历史编码器**吃最近 6 帧本体观测，回归当前机身线速度（3 维）；
- **隐式嵌入**用 SwAV 对比学习训练：用历史编码出的嵌入匹配“下一帧特权状态”
  编码出的嵌入，捕捉地形/摩擦/负载等无法直接观测的响应；
- **策略 MLP** 输入 `57 + 3 + 16 = 76` 维；
- **critic** 只训练时使用，输入 262 维特权观测。

部署只需要 6×57=342 维历史，不需要 critic 和特权信息。

## 2. 观测与接口

### Actor（可部署，6 帧历史）

每帧 57 维，按下面顺序（`HIM_PROPRIO_TERMS`）。内容与 robot_lab 的 57 维
Actor 相同，但 HIM 把命令放在最前面，便于估计器的后继状态丢掉命令块：

| 顺序 | 内容 | 维度 | 缩放 |
| --- | --- | ---: | --- |
| 1 | 速度命令 | 3 | 1 |
| 2 | 机体角速度 | 3 | `0.25` |
| 3 | 投影重力 | 3 | 1 |
| 4 | 关节角误差（腿 12 + 轮 4，**轮角度置零**） | 16 | 1 |
| 5 | 关节角速度（腿 + 轮） | 16 | `0.05` |
| 6 | 上一时刻原始动作 | 16 | 1 |
|  | **合计** | **57** | |

6 帧 → **342 维**。mjlab 按 term 连续存储历史（`[command×6][ang_vel×6]…`），
`HIMActor.frame_major_history()` 会还原成 `[t-5 … t]` 的帧顺序并翻转为
**最新帧在前**送进编码器。

### Critic（特权，单帧 262 维）

```text
[与 actor 相同布局、同缩放的 57 维]
+ [机身真实线速度 3 维 × 2.0]
+ [IMU 线加速度 3 维]                  ← 扰动代理
+ [187 维地形高度扫描]
+ [4 轮 × 3 维接触力，归一化]          ← 与 Go2W HIM 一致
= 262
```

估计器固定按索引取数：

```text
velocity_target = critic[..., 57:60]
successor_state = cat(critic[..., 3:57], critic[..., 57:60])   # 54 + 3 = 57
```

`base_lin_acc` 来自模型里新增的 `robot/imu_lin_acc` 加速度计（只用于训练，
不改变动力学和可部署观测）。

## 3. 与 Go2 HIM / Go2W HIM 的差异

| 项 | Go2 HIM（本仓库） | Go2W HIM | 本任务 |
| --- | --- | --- | --- |
| 单帧观测 | 45 | 57 | **57** |
| `joint_pos` | 12（腿） | 16（轮位置置零） | **16（轮位置置零）** |
| 特权观测 | 238 | 262（含 12 接触力） | **262（含 12 接触力）** |
| 指令 | 速度 + 原地转向采样 | heading 模式，10 s 重采样 | **6–10 s 重采样，10% 静止、25% 横移、25% 前后、15% 转向、25% 混合；vx、vy 为 ±1 m/s，wz 为 ±1 rad/s** |
| 动作 | 12 腿位置 | 12 腿位置 + 4 轮速 | **同 robot_lab As2-W Rough：髋 0.125、大腿/小腿 0.25、轮 8，无额外目标裁剪** |
| 动作滤波 | 无 | 无 | **无（与 robot_lab Rough 一致）** |
| 原始动作护栏 | ±100 | ±100 | **±100**（`clip_actions`，非目标裁剪） |
| 奖励 | Go2 rough + 偏航/L2 | Go2W wheeled 权重 | **参考奖励＋正反面朝向修复＋零指令机体/轮速约束** |

动作历史里存的是策略原始输出。部署时直接执行 `scale + default offset`；
驱动器仍需执行机械关节限位和自身安全限制。

## 4. 训练

```bash
uv run train Mjlab-Velocity-Rough-Unitree-As2W-HIM \
  --env.scene.num-envs 512 \
  --agent.logger tensorboard
```

- 环境由 [him_env_cfg.py](../src/as2w_tasks/him_env_cfg.py) 独立配置，
  14 种地形 × 10 级课程、初始 0–1 级，高度场水平分辨率 0.15 m。
- 训练和 play 从一开始使用全范围指令，保留纯横移等分模式采样，不启用 heading。
- 训练参考 RobotLab As2-W，每回合重采样机身持续外力（各轴 ±10 N）和力矩
  （各轴 ±10 N·m），每 10–15 s 施加 XY 速度扰动（各 ±0.5 m/s）。
  Kp、Kd 倍率在 0.5–2.0 内均匀采样。出生 Z 偏移 0–0.2 m，初始各轴线速度
  ±0.5 m/s、角速度 ±0.5 rad/s。保留跌倒终止，因此 roll/pitch 限为 ±0.3 rad。
- play 关闭上述外力、力矩和周期推扰，保留 0.8–1.2 倍增益和 ±0.15 rad 出生倾角。
  评估工具的 --with-disturbances 只恢复外力、力矩和周期推扰。
- 机身质量增量 −1 至 3 kg，四肢及轮子密度倍率 0.7–1.3，机身质心偏移各轴 ±5 cm。
  MuJoCo 轮地滑动摩擦为 0.3–1.0，未分别模拟 Isaac Lab 的动静摩擦及恢复系数随机化。
- HIM 的 `upward` 使用 `upward_normalized` 乘以权重 4，等效于 RobotLab 的
  `(1 - g_z)²`。乘控制步长前，直立、侧翻、倒置分别为 4、1、0。
- HIM 的 Actor 使用 6×57=342 维历史，Critic 使用 262 维特权观测。
- PPO：24 步/轮、20000 轮、每 **100 轮**保存一次、网络 512-256-128、entropy 0.005、`clip_actions=100`。
- 估计器：4 epochs、batch 512、学习率跟随 PPO、SwAV 32 prototypes、温度 3.0。
- 默认检查点目录：`logs/rsl_rl/as2w_rough_him/`。
- 曲线：`uv run tensorboard --logdir logs/rsl_rl/as2w_rough_him`。

## 5. 部署

- ONNX 输入：`342` 维，帧优先、**最新帧在前**；维护长度为 6 的环形缓冲。
- 每帧按 §2 的顺序和缩放拼接；动作输出 16 维。
- 不做低通；直接 `action × scale + default offset`。
- 新训练配置不额外裁剪动作目标；部署仍须遵守机械限位与驱动器安全限制。
- 只需 actor 的本体观测，部署无需 critic 的特权传感器。

## 6. 已知限制

- HIM 每帧指令优先，不能混用单帧 Rough、Flat 或早期 53 维单帧布局的 HIM 检查点。
- 旧的 342 维 model_20849.pt 接口兼容，但在较小指令范围下训练。新范围和扰动下的
  跟踪及停车表现需要重新验证。
- 持续倾斜超过 70° 达 0.3 s 后终止，当前不训练翻身恢复。
- 估计器依赖下一帧特权观测，`HIMPPO` 会丢弃 done 边界样本；这与参考实现一致。


## 7. 独立 MuJoCo sim2sim

从仓库根目录运行，默认按修改时间选 `logs/rsl_rl/as2w_rough_him/*/model_*.pt`，也可给 `--him` 传具体文件。

```bash
uv run python sim2sim/as2w_sim.py --him latest --terrain flat
uv run python sim2sim/as2w_sim.py --him latest --terrain go2_rough --terrain-type all --terrain-level 3 --terrain-column flat
uv run python sim2sim/as2w_sim.py --him latest --terrain rough --headless --steps 1000 --command 0 0.3 0
```

窗口中按 1 启用策略，0 回到默认姿态控制，R 重置，W/S、A/D、Q/E 分别调前后、横移和转向，空格清零。
无窗口时自动启用策略，统计后半段平均速度。物理 200 Hz，策略 50 Hz。
`rough` 是生成的随机起伏面，`go2_rough` 复用仓库导出的 Go2 地图，不包含训练中的随机扰动。
