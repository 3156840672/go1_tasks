"""Flat and rough Go2 AMP environments with bundled reference motions."""

from __future__ import annotations

import math
from copy import deepcopy
from dataclasses import fields
from pathlib import Path

from mjlab.envs import ManagerBasedRlEnvCfg

from go1_tasks.env_cfgs import unitree_go1_amp_env_cfg

from ..terrains import CurriculumRandomRoughTerrainCfg
from .base import (
  _apply_go2_profile,
  unitree_go2_flat_env_cfg,
  unitree_go2_rough_env_cfg,
)

# Every OCS2 gait category lives below this directory; the AMP reader walks it
# recursively, so Trot, Flying Trot, the walks, and both turns share one dataset.
GO2_AMP_REFERENCE_PATH = str(
  Path(__file__).resolve().parents[1] / "assets" / "go2_reference"
)


def unitree_go2_amp_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Create Go2 AMP with a conservative first-stage command distribution."""
  cfg = _apply_go2_profile(unitree_go1_amp_env_cfg(play=play))
  # Use the normal deployable velocity envelope from the MoB task. AMP is a
  # style prior and does not require commands to remain inside demonstration
  # velocities; task rewards drive motions beyond the short OCS2 clips.
  twist = cfg.commands["twist"]
  twist.ranges.lin_vel_x = (-1.0, 1.0)
  twist.ranges.lin_vel_y = (-0.6, 0.6)
  twist.ranges.ang_vel_z = (-1.0, 1.0)
  # Uniform continuous sampling almost never produces an exact zero command.
  # Reserve training environments for strict zero commands so the policy learns
  # to hold still instead of satisfying AMP with an in-place stepping gait.
  twist.rel_standing_envs = 0.0 if play else 0.05
  flat_rewards = unitree_go2_flat_env_cfg(play=play).rewards
  cfg.rewards["track_angular_velocity"] = deepcopy(
    flat_rewards["track_angular_velocity"]
  )
  # Match the paper's exp(-yaw_error^2 / 0.15).  Using std=0.25 made the
  # reward and its gradient nearly zero before the policy learned to turn.
  cfg.rewards["track_angular_velocity"].weight = 2.0
  cfg.rewards["track_angular_velocity"].params["std"] = math.sqrt(0.15)
  if "amp_reference_state_init" in cfg.events:
    cfg.events["amp_reference_state_init"].params["reference_path"] = (
      GO2_AMP_REFERENCE_PATH
    )
  return cfg


def unitree_go2_rough_amp_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Create blind single-stage Go2 AMP on curriculum rough terrain."""
  # The rough task already makes the actor blind; the critic keeps the 187-D
  # terrain scan for asymmetric PPO rather than a teacher policy.
  cfg = unitree_go2_rough_env_cfg(play=play)
  generator = cfg.scene.terrain.terrain_generator
  assert generator is not None
  noise = generator.sub_terrains["random_rough"]
  generator.sub_terrains["random_rough"] = CurriculumRandomRoughTerrainCfg(
    **{field.name: getattr(noise, field.name) for field in fields(noise)}
  )
  cfg.scene.num_envs = 1 if play else 1024
  if not play:
    assert cfg.scene.terrain is not None
    cfg.scene.terrain.max_init_terrain_level = 0

  flat_amp = unitree_go2_amp_env_cfg(play=play)
  cfg.commands["twist"] = deepcopy(flat_amp.commands["twist"])
  if play:
    cfg.curriculum.pop("command_vel", None)
  else:
    # The recorded OCS2 clips actually cover about 0.25 m/s longitudinal,
    # 0.19 m/s lateral, and 0.52 rad/s yaw, regardless of the larger values in
    # their filenames.  Begin inside that support so the discriminator cannot
    # classify policy samples by speed alone, then expand to the deployable
    # envelope after the gait has been learned.
    twist = cfg.commands["twist"]
    twist.ranges.lin_vel_x = (-0.3, 0.3)
    twist.ranges.lin_vel_y = (-0.2, 0.2)
    twist.ranges.ang_vel_z = (-0.55, 0.55)
    cfg.curriculum["command_vel"].params["velocity_stages"] = [
      {
        "step": 0,
        "lin_vel_x": (-0.3, 0.3),
        "lin_vel_y": (-0.2, 0.2),
        "ang_vel_z": (-0.55, 0.55),
      },
      {
        "step": 3500 * 24,
        "lin_vel_x": (-0.6, 0.6),
        "lin_vel_y": (-0.4, 0.4),
        "ang_vel_z": (-0.75, 0.75),
      },
      {
        "step": 6000 * 24,
        "lin_vel_x": (-1.0, 1.0),
        "lin_vel_y": (-0.6, 0.6),
        "ang_vel_z": (-1.0, 1.0),
      },
    ]

  # Use the sparse AMP task objective, while retaining rough-terrain-relative
  # upright/slip terms and safety penalties for non-foot contacts.
  rough_upright = deepcopy(cfg.rewards["upright"])
  rough_upright.weight = flat_amp.rewards["upright"].weight
  rough_slip = deepcopy(cfg.rewards["foot_slip"])
  rough_slip.weight = flat_amp.rewards["foot_slip"].weight
  safety_rewards = {
    name: deepcopy(cfg.rewards[name])
    for name in ("self_collisions", "shank_collision", "trunk_head_collision")
  }
  cfg.rewards = deepcopy(flat_amp.rewards)
  cfg.rewards["upright"] = rough_upright
  cfg.rewards["foot_slip"] = rough_slip
  cfg.rewards.update(safety_rewards)

  # Rough already supplies encoder/COM/friction randomization. Copy the extra
  # AMP dynamics randomization, gentler periodic push, and reference reset.
  for name in (
    "body_inertia_dr",
    "pd_gains_dr",
    "joint_friction_dr",
    "push_robot",
    "amp_reference_state_init",
  ):
    if name in flat_amp.events:
      cfg.events[name] = deepcopy(flat_amp.events[name])
  if not play:
    cfg.events["reset_robot_joints"].params["position_range"] = (-0.1, 0.1)
    cfg.events["reset_robot_joints"].params["velocity_range"] = (-0.1, 0.1)
  return cfg
