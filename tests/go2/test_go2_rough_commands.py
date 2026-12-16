"""Check standalone Go2 Rough command sampling."""

from types import SimpleNamespace

import torch

from mjlab.tasks.registry import load_env_cfg

from go2_tasks import TASK_IDS


def test_rough_axis_sampling_and_heading():
  from go2_tasks.rough_tracking import RoughCommandCfg

  cfg = load_env_cfg(TASK_IDS["rough"])
  twist = cfg.commands["twist"]
  assert isinstance(twist, RoughCommandCfg)
  assert twist.ranges.ang_vel_z == (-1.0, 1.0)
  stages = cfg.curriculum["command_vel"].params["velocity_stages"]
  assert all("ang_vel_z" not in stage for stage in stages)
  play = load_env_cfg(TASK_IDS["rough"], play=True)
  assert not isinstance(play.commands["twist"], RoughCommandCfg)
  assert play.commands["twist"].ranges.ang_vel_z == twist.ranges.ang_vel_z
  n = 4096
  robot = SimpleNamespace(data=SimpleNamespace(heading_w=torch.zeros(n)))
  env = SimpleNamespace(num_envs=n, device="cpu", scene={"robot": robot})
  sampler = twist.build(env)
  ids = torch.arange(n)
  with torch.random.fork_rng(devices=[]):
    torch.manual_seed(42)
    sampler._resample_command(ids)
    sampler._update_command()
    x, y, w = sampler.command.unbind(1)
    for axis, a, b in ((x, y, w), (y, x, w), (w, x, y)):
      pure = (a == 0) & (b == 0)
      assert (pure & (axis >= 0.2)).sum() > 150
      assert (pure & (axis <= -0.2)).sum() > 150
    assert (sampler.command[sampler.is_standing_env] == 0).all()
    assert (sampler.command[sampler.is_forward_env, 1:] == 0).all()
    previous = sampler.command.clone()
    sampler._resample_command(ids[::2])
    sampler._update_command()
    torch.testing.assert_close(previous[1::2], sampler.command[1::2])
