"""Unitree As2-W task registration and public compatibility imports."""

from mjlab.tasks.registry import register_mjlab_task

from .common import LEGACY_ROUGH_LEG_CLIP, LEGACY_ROUGH_WHEEL_CLIP, SustainedBadOrientation
from .flat_env_cfg import TASK_ID, make_env, runner
from .him_env_cfg import (
  HIM_HISTORY_STEPS, HIM_PRIVILEGED_DIM, HIM_PROPRIO_DIM, HIM_PROPRIO_TERMS,
  HIM_TASK_ID, HIM_TERM_DIMS, him_runner, make_him_env,
)
from .rewards import (
  joint_pos_penalty, joint_pos_rel_without_wheel, motion_at_rest,
  track_lin_vel_xy_exp, upward_normalized, wheel_support_at_rest,
)
from .rough_env_cfg import (
  ROUGH_TASK_ID, configure_rough_baseline, make_robotlab_rough_env, rough_runner,
)
from .terrains import lateral_tracking_step, terrain_levels_from_path_tracking

register_mjlab_task(TASK_ID, make_env(), make_env(play=True), runner)


register_mjlab_task(
  ROUGH_TASK_ID, make_robotlab_rough_env(), make_robotlab_rough_env(play=True), rough_runner,
)

LEGACY_ROUGH_TASK_ID = "Mjlab-Velocity-Rough-Unitree-As2W-LegacyClip"
register_mjlab_task(
  LEGACY_ROUGH_TASK_ID,
  make_robotlab_rough_env(legacy_clip=True, baseline=False),
  make_robotlab_rough_env(play=True, legacy_clip=True, baseline=False),
  rough_runner,
)

register_mjlab_task(
  HIM_TASK_ID, make_him_env(), make_him_env(play=True), him_runner,
)
