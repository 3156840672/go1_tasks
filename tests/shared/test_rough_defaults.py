"""Check final task factories after their command and terrain overrides."""

import pytest
from mjlab.tasks.registry import load_env_cfg

import as2w_tasks
import go1_tasks
import go2_tasks
from go1_tasks.rma_cfg import unitree_go1_rma_env_cfg
from go2_tasks.env_cfgs import unitree_go2_paper_amp_env_cfg
from go2_tasks.train_terrain_amp import training_config


def check_rough(cfg, play=False):
  terrain = cfg.scene.terrain
  if not play:
    assert terrain.max_init_terrain_level == 1
    assert cfg.commands["twist"].resampling_time_range == (6.0, 10.0)
  subs = terrain.terrain_generator.sub_terrains
  for suffix in ("", "_inv"):
    assert subs["pyramid_stairs" + suffix].step_height_range == (0.0, 0.18)
    assert subs["hf_pyramid_slope" + suffix].slope_range == (0.0, 0.5)
  if "open_stairs" in subs:
    assert subs["open_stairs"].step_height_range == (0.02, 0.14)
    assert subs["random_stairs"].step_height_range == (0.03, 0.14)


@pytest.mark.parametrize("task", [
  go1_tasks.TASK_IDS["rough"], go1_tasks.TASK_IDS["cts"],
  *(go2_tasks.TASK_IDS[k] for k in (
    "rough", "rough_amp", "paper_amp_teacher", "cts", "him",
    "dreamwaq", "dreamwaq_foot_obs",
  )),
  as2w_tasks.ROUGH_TASK_ID, as2w_tasks.LEGACY_ROUGH_TASK_ID, as2w_tasks.HIM_TASK_ID,
])
def test_registered_rough_defaults(task):
  check_rough(load_env_cfg(task))
  check_rough(load_env_cfg(task, play=True), play=True)


def test_independent_training_configs():
  check_rough(unitree_go1_rma_env_cfg())
  check_rough(unitree_go2_paper_amp_env_cfg())
  check_rough(training_config().env)
  check_rough(as2w_tasks.make_env(rough=True, legacy_rough=True))


def test_flat_timings_unchanged():
  for ids in (go1_tasks.TASK_IDS, go2_tasks.TASK_IDS):
    assert load_env_cfg(ids["flat"]).commands["twist"].resampling_time_range == (3., 8.)
    assert load_env_cfg(ids["amp"]).commands["twist"].resampling_time_range == (4., 8.)
  assert load_env_cfg(as2w_tasks.TASK_ID).commands["twist"].resampling_time_range == (3., 8.)
