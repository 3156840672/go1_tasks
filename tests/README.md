# 测试

从仓库根目录运行全部项目测试和独立 MuJoCo 部署测试：

```bash
uv run python -m pytest -q
```

也可以给命令追加下表中的目录，例如 `uv run python -m pytest -q tests/go2`。

| 目录 | 覆盖范围 |
| --- | --- |
| [tests/go1/](go1/) | Go1 模型、AMP、CTS、MoB 和 RMA |
| [tests/go2/](go2/) | Go2 任务注册、参考动作、地形、HIM、DreamWaQ 和论文式 AMP |
| [tests/as2w/](as2w/) | As2-W 轮足控制、奖励、课程和 HIM |
| [tests/shared/](shared/) | AMP 数据、跨任务回归和训练日志 |
| [sim2sim/tests/](../sim2sim/tests/) | 四个仿真入口、独立 MJCF、策略加载、地形资产和查看器 |

部分环境测试首次运行会编译 Warp 内核，需要可写缓存目录。受限制的环境可用：

```bash
WARP_CACHE_PATH=/tmp/go1_tasks_warp_cache \
  PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
  uv run python -m pytest -q tests sim2sim/tests
```

`PYTEST_DISABLE_PLUGIN_AUTOLOAD=1` 用于避开系统 ROS 安装的 pytest 插件与本项目
Python 环境冲突。运行较慢的环境测试时，缓存首次编译可能耗时较长。
