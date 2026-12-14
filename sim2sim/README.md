# sim2sim：在独立 MuJoCo 中运行策略

这里用独立的 MuJoCo 场景运行 Go1、Go2 和 As2-W 策略，适合检查训练后的模型在另一套仿真环境中的表现。入口分别是 `go1_sim.py`、`go1_mob_sim.py`、`go2_sim.py` 和 `as2w_sim.py`。运行时不导入 `mjlab` 或 `rsl_rl`。

**从仓库根目录执行下面的命令。** 仓库不附带训练好的策略；示例中的 `YOUR_RUN` 和检查点文件名要换成自己的。

## 1. 先运行起来

安装项目依赖：

```bash
uv sync --locked
```

先检查模型和场景能否加载，无需检查点，也无需图形窗口：

```bash
uv run python sim2sim/go2_sim.py --headless --steps 100
uv run python sim2sim/go1_sim.py --headless --steps 100
uv run python sim2sim/go1_mob_sim.py --headless --steps 100
```

没有检查点时机器人只保持默认站姿，这三条命令不能验证行走效果。要运行训练好的策略，例如：

```bash
uv run python sim2sim/go2_sim.py \
  --policy logs/rsl_rl/go2_flat/YOUR_RUN/model_9999.pt \
  --terrain flat --command 0.3 0 0
```

窗口中按 `1` 启用策略。想直接测速度而不开窗口，在命令末尾加 `--headless --steps 2000`；输出包含后半段的平均速度和指令误差。`--steps` 计的是**物理步**，2000 步约 10 秒。

## 2. 按检查点选择入口

每次只选一种检查点参数。路径必须指向实际存在的文件；`--him latest` 是例外，会查找最新的 HIM 检查点。

| 训练任务或模型 | 入口及参数 | 文件类型 |
| --- | --- | --- |
| Go1 Flat | `go1_sim.py --policy` | `model_*.pt` |
| Go1 RMA | `go1_sim.py --teacher ... --adapter ...` | 第一阶段 `model_*.pt` 和第二阶段 `adapter_*.pt` |
| Go1 CTS | `go1_sim.py --cts` | `model_*.pt` 或导出的 `.onnx` |
| Go1 MoB | `go1_mob_sim.py --policy` | `model_*.pt` |
| Go2 Flat、AMP、盲 Rough、Rough AMP | `go2_sim.py --policy` | `model_*.pt` |
| Go2 论文式 AMP 学生 | `go2_sim.py --student` | `student_*.pt` |
| As2-W HIM | `as2w_sim.py --him` | 342 维历史、16 动作的 `model_*.pt` 或 `latest` |
| Go2 HIM | `go2_sim.py --him` | `model_*.pt` 或 `latest` |
| Go2 CTS | `go2_sim.py --cts` | `model_*.pt` 或导出的 `.onnx` |
| Go2 DreamWaQ | `go2_sim.py --dreamwaq` | `model_*.pt` 或导出的 `.onnx` |

以下是几种常见用法，其他策略只需按上表替换入口和参数：

```bash
# Go1 RMA：必须同时给 teacher 和 adapter
uv run python sim2sim/go1_sim.py \
  --teacher logs/rsl_rl/go1_rma/YOUR_RUN/model_9999.pt \
  --adapter logs/rsl_rl/go1_rma/YOUR_RUN/adapter_1000.pt \
  --terrain rough

# Go2 HIM：自动使用最新的 HIM 检查点
uv run python sim2sim/go2_sim.py --him latest \
  --terrain go2_rough --terrain-type open_stairs --terrain-level 4 \
  --command 0.5 0 0

# Go2 DreamWaQ：可以使用指定轮次的检查点
uv run python sim2sim/go2_sim.py \
  --dreamwaq logs/rsl_rl/go2_dreamwaq/YOUR_RUN/model_999.pt \
  --terrain flat --headless --steps 2000 --command 0.3 0 0
```

CTS 的 `.pt` 和 `.onnx` 都要传给 `--cts`，DreamWaQ 的两种文件都传给 `--dreamwaq`。参数后面直接写文件路径，例如 `--dreamwaq 路径/model_9999.pt`；不要写成 `--dreamwaq --policy 路径/model_9999.pt`。CTS 的检查点也不能交给 `--policy`：它还需要学生编码器。Go2 旧版 235 维 Rough 检查点需要高度扫描，本场景没有对应传感器，不能直接加载。

策略的观测、历史帧顺序和训练命令见 [任务文档](../docs/tasks/README.md)。

## 3. 地形

四个入口都接受 `--terrain`。Go1 默认 `rough`，Go1 MoB、Go2 和 As2-W 默认 `flat`。

| 地形 | 用途 |
| --- | --- |
| `flat` | 平地，适合先检查策略能否正常站立和响应指令 |
| `rough` | 现场生成的随机高度场 |
| `stairs` | 现场生成的台阶 |
| `rl_sar` | 障碍场景，资源与许可见 [地形资源](terrain_assets/README.md) |
| `go2_rough` | 从 Go2 训练课程导出的地形，可按类型和难度选择 |

`--terrain-seed N` 用来改变现场生成地形的布局；对 `go2_rough` 无效。Go1 和 MoB 也能加载 `go2_rough`，但它们没有在这张 Go2 地图上训练，结果应作为额外测试看待。

### 选择 Go2 训练地形

`go2_rough` 有两种看法：

```bash
# 单列：只看 open_stairs，从第 4 级出生
uv run python sim2sim/go2_sim.py --him latest \
  --terrain go2_rough --terrain-type open_stairs --terrain-level 4

# 整图：查看第 6 级的 4×4 地图，从 open_stairs 格出生
uv run python sim2sim/go2_sim.py --him latest \
  --terrain go2_rough --terrain-type all --terrain-level 6 \
  --terrain-column open_stairs
```

`--terrain-level` 可选 `0–9`，数字越大通常越难。单列模式用 `--terrain-type` 指定类型；整图模式设为 `all`，再用 `--terrain-column` 指定出生格。不指定类型时从 `flat` 列第 0 级开始，整图不指定出生格时从 `flat` 格开始。可用地形类型以 `uv run python sim2sim/go2_sim.py --help` 或 [manifest.json](terrain_assets/go2_rough/manifest.json) 为准。

训练地形配置改变后，才需要重新导出资产：

```bash
uv run python tools/export_sim2sim_terrain.py
```

这条导出命令需要训练环境依赖；运行现成的导出地图无需重新导出。导出文件说明见 [terrain_assets/README.md](terrain_assets/README.md)。

## 4. 常用参数与窗口操作

| 参数 | 含义 |
| --- | --- |
| `--command VX VY WZ` | 初始前进、横移速度（m/s）及转向角速度（rad/s），例如 `0.5 0 0` |
| `--headless --steps N` | 不开窗口运行 N 个物理步并打印速度统计 |
| `--camera free\|track\|chase` | 自由、跟随位置或跟随位置与朝向；Go2 默认 `track` |
| `--follow-distance M` | 跟随相机距离，默认 2.2 m |
| `--no-shadows` | 关闭阴影，适合软件渲染较慢或阴影有明显锯齿时 |
| `--joystick ''` | 不使用 Linux 手柄；默认尝试 `/dev/input/js0` |

普通 Go1/Go2 窗口：`1` 启用策略，`0` 切回被动状态，`R` 重置；`W/S` 前后、`A/D` 横移、`Q/E` 转向，空格清零速度指令。MoB 用 `1/2/3/4` 选择 Pronk/Trot/Bound/Pace；额外调节键位会在窗口启动时打印。

### 手柄按键（Linux `/dev/input/js0`）

三种入口共用以下操作，按常见 Xbox 式手柄标注：

| 按键或摇杆 | 操作 |
| --- | --- |
| A | 启用策略 |
| B | 切回被动站立 |
| X | 重置机器人和策略状态 |
| 左摇杆上下、左右 | 前后移动、横向移动 |
| 右摇杆左右 | 转向 |

Go1 MoB 还可以用手柄调步态和参数：

| 按键 | 操作 |
| --- | --- |
| Y 或方向键右 | 下一种步态（Pronk → Trot → Bound → Pace） |
| 方向键左 | 上一种步态 |
| 方向键上／下 | 选择要调的参数：机身高度、俯仰、步频、站姿宽度、摆腿高度 |
| LB／RB | 减小／增大当前参数 |

程序启动时会读取 Linux 设备报告的按钮布局，并在终端打印 `Joystick buttons: A=... B=... X=...` 等实际编号；无法读取布局时才使用旧编号。若 X 仍没有触发重置，用 `--joystick-debug` 启动并按一下 X，终端会打印 `raw=N`。然后加 `--joystick-reset-button N` 指定这个原始编号。摇杆回中后会恢复键盘设置的速度指令，若之前按键盘给过速度，按空格可清零。设备不是 `/dev/input/js0` 时用 `--joystick /dev/input/js1` 等指定；不使用手柄则传 `--joystick ''`。

如果打开 MuJoCo 查看器的接触点、受力箭头或坐标系显示，`go2_rough` 场景已经校正了诊断标记和阴影的场景尺度。箭头长短仍随实际力值变化。阴影和这些显示项只影响画面，不改变物理仿真。

## 5. 遇到问题时

- **找不到检查点**：检查 `YOUR_RUN` 是否已替换，以及文件名是否与训练目录一致。没有训练结果时先运行第 1 节的无检查点命令。
- **能运行但不走**：窗口中按 `1`；无窗口模式加载检查点后会自动启用。再检查检查点对应的参数是否与第 2 节一致。
- **地形加载失败**：检查 [manifest.json](terrain_assets/go2_rough/manifest.json) 中是否有该类型和级数；修改过训练地形时重新导出。
- **速度跟踪差**：先在 `flat` 上以较小指令检查，再换地形。sim2sim 的引擎和训练场景不同，分布外地形上的表现不能直接代表训练成绩。

运行独立部署测试：

```bash
uv run python -m pytest -q sim2sim/tests
```

代码入口在 [quadruped_sim/](quadruped_sim/)；更详细的策略说明、限制和训练方法在 [docs/tasks/](../docs/tasks/README.md)。
