# As2-W 任务包

[任务注册](__init__.py) 提供 Flat、Rough、Rough HIM 和兼容旧检查点的 LegacyClip。
从仓库根目录执行 `uv run list-envs --keyword As2W` 查看任务 ID。

| 文件 | 职责 |
| --- | --- |
| [robot.py](robot.py)、[assets/](assets/) | 机器人模型、关节顺序、执行器和网格 |
| [flat_env_cfg.py](flat_env_cfg.py) | 平地任务与训练器 |
| [rough_env_cfg.py](rough_env_cfg.py)、[him_env_cfg.py](him_env_cfg.py) | 粗糙地形基线与 HIM 变体 |
| [common.py](common.py) | Rough 和 HIM 共享的环境、指标与终止条件 |
| [actions.py](actions.py)、[commands.py](commands.py) | 腿部和车轮动作处理、速度命令采样 |
| [rewards.py](rewards.py)、[terrains.py](terrains.py) | 奖励项、地形课程和跟踪指标 |

[训练与评估](../../docs/as2w.md) · [HIM 观测与部署](../../docs/as2w_him.md) · [测试](../../tests/as2w/)
