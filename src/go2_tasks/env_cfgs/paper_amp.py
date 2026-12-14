"""Go2 rough-terrain AMP teacher and distillation environments."""

from __future__ import annotations

import math
from copy import deepcopy

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs import mdp as envs_mdp
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg

from .. import paper_rewards
from ..paper_amp import paper_privileged_state
from ..paper_curriculum import terrain_levels_from_tracking
from .amp import unitree_go2_rough_amp_env_cfg

GO2_PAPER_AMP_REFERENCE_PATH = "logs/amp/go2_paper_reference"


def unitree_go2_paper_amp_env_cfg(
  play: bool = False, *, baseline: bool = False
) -> ManagerBasedRlEnvCfg:
  """Rough AMP teacher environment with the paper's 30/187 split inputs.

  ``baseline`` keeps the earlier, proven reward and command-curriculum setup
  (narrow commands expanding over training, no heading control, flat-AMP
  regularizers) while retaining the paper teacher observation groups. It is a
  control experiment for isolating AMP and reward changes from the paper's
  wide fixed-command envelope.
  """
  cfg = unitree_go2_rough_amp_env_cfg(play=play)
  # Start episodes from the same motion distribution used by the discriminator.
  if "amp_reference_state_init" in cfg.events:
    cfg.events["amp_reference_state_init"].params["reference_path"] = (
      GO2_PAPER_AMP_REFERENCE_PATH
    )
  if not baseline:
    # Table I terms use physical quantities, not normalized policy actions.
    safety_names = (
      "self_collisions",
      "shank_collision",
      "trunk_head_collision",
      "dof_pos_limits",
    )
    safety = {name: deepcopy(cfg.rewards[name]) for name in safety_names}
    cfg.rewards = {
      "track_linear_velocity": RewardTermCfg(
        func=paper_rewards.planar_tracking,
        weight=1.0,
        params={"command_name": "twist", "std": math.sqrt(0.15)},
      ),
      "track_angular_velocity": RewardTermCfg(
        func=paper_rewards.yaw_tracking,
        weight=0.5,
        params={"command_name": "twist", "std": math.sqrt(0.15)},
      ),
      # The per-step four-foot stride term has a -2 standing baseline.
      # Offset it for alive episodes so shortening an episode is not rewarded.
      "alive": RewardTermCfg(func=envs_mdp.is_alive, weight=2.0),
      "failure": RewardTermCfg(func=envs_mdp.is_terminated, weight=-2.0),
      "joint_torques": RewardTermCfg(func=envs_mdp.joint_torques_l2, weight=-1e-4),
      "joint_acceleration": RewardTermCfg(
        func=envs_mdp.joint_acc_l2, weight=-2.5e-7
      ),
      "joint_position_change": RewardTermCfg(
        func=paper_rewards.joint_position_change, weight=-0.1
      ),
      "stride_duration": RewardTermCfg(
        func=paper_rewards.stride_duration,
        weight=1.0,
        params={"command_name": "twist", "sensor_name": "feet_ground_contact"},
      ),
      **safety,
    }
  # The deployable observation remains exactly the existing 45-D AMP vector.
  cfg.observations["privileged"] = ObservationGroupCfg(
    terms={
      "state": ObservationTermCfg(func=paper_privileged_state),
    },
    concatenate_terms=True,
    enable_corruption=False,
  )
  cfg.observations["terrain"] = ObservationGroupCfg(
    terms={
      "height_scan": deepcopy(cfg.observations["critic"].terms["height_scan"]),
    },
    concatenate_terms=True,
    enable_corruption=False,
  )
  if not play:
    # Wu et al. advance terrain difficulty from locomotion performance. The
    # generic mjlab curriculum uses displacement, which penalizes turning and
    # lateral commands and can advance after poor velocity tracking.
    cfg.curriculum["terrain_levels"].func = terrain_levels_from_tracking
    cfg.curriculum["terrain_levels"].params = {
      "command_name": "twist",
      "reward_name": "track_linear_velocity",
      "promote_threshold": 0.85,
      "demote_threshold": 0.50,
      "minimum_command_speed": 0.10,
    }
    if not baseline:
      # Isolate terrain learning from time-driven command expansion.
      cfg.curriculum.pop("command_vel", None)
      twist = cfg.commands["twist"]
      twist.ranges.lin_vel_x = (-1.0, 1.0)
      twist.ranges.lin_vel_y = (-0.6, 0.6)
      twist.ranges.ang_vel_z = (-1.0, 1.0)
      twist.heading_command = True
      twist.ranges.heading = (-math.pi, math.pi)
      twist.rel_heading_envs = 1.0
      twist.resampling_time_range = (20.0, 20.0)
  return cfg


def unitree_go2_paper_amp_baseline_env_cfg(
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  """Paper teacher observations with the earlier narrow-command baseline."""
  return unitree_go2_paper_amp_env_cfg(play=play, baseline=True)
