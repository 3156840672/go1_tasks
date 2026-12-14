import math
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from go1_tasks.rl_cfg import unitree_go1_ppo_runner_cfg
from .commands import RoughVelocityCommandCfg
from .robot import LEG_JOINTS, WHEELS
from .common import (
  make_reference_env, configure_tracking_metrics, enable_noise_curriculum,
  SustainedBadOrientation,
)
from .rewards import upward_normalized, motion_at_rest


def leg_action_smoothness_l2(env):
  """Squared second difference of raw leg actions, excluding wheel speeds."""
  actions = env.action_manager
  legs = slice(0, len(LEG_JOINTS))
  delta = (
    actions.action[:, legs] - 2 * actions.prev_action[:, legs]
    + actions.prev_prev_action[:, legs]
  )
  return delta.square().sum(dim=1)


def make_robotlab_rough_env(play=False, *, legacy_clip=False, baseline=True):
  cfg = make_reference_env(play, legacy_clip=legacy_clip)
  if baseline:
    configure_rough_baseline(cfg, play=play)
  return cfg


def configure_rough_baseline(cfg, *, play=False):
  """Ordinary PPO settings for the single-frame Rough policy."""
  # Weights are task-local. The reference supplies the term implementations.
  weights = {
    "track_lin_vel_xy_exp": 4.0,
    "track_ang_vel_z_exp": 2.0,
    "lin_vel_z_l2": -2.0,
    "ang_vel_xy_l2": -0.05,
    "joint_torques_l2": -2.5e-5,
    "joint_acc_l2": -2.5e-7,
    "wheel_acc_l2": -2.5e-9,
    "joint_pos_limits": -5.0,
    "joint_power": -2e-5,
    "stand_still": -2.0,
    "joint_pos_penalty": -1.0,
    "joint_mirror": -0.05,
    "action_rate_l2": -0.01,
    "undesired_contacts": -1.0,
    "contact_forces": -1.5e-4,
    "feet_contact_without_cmd": 0.1,
  }
  for name, weight in weights.items():
    cfg.rewards[name].weight = weight
  cfg.rewards["upward"] = RewardTermCfg(func=upward_normalized, weight=1.0)
  cfg.rewards["track_lin_vel_xy_exp"].params.update(std=0.5, std_y=0.3)
  cfg.rewards["leg_action_smoothness_l2"] = RewardTermCfg(
    func=leg_action_smoothness_l2, weight=-0.005,
  )
  cfg.rewards["joint_pos_penalty"].params.update(
    lateral_scale=0.3, lateral_threshold=0.1,
  )
  for name, kind, weight, asset_cfg in (
    ("still_lin_vel", "planar", -2.0, SceneEntityCfg("robot")),
    ("still_yaw_rate", "yaw", -0.5, SceneEntityCfg("robot")),
    ("still_wheel_vel", "wheel", -0.002, SceneEntityCfg("robot", joint_names=WHEELS)),
  ):
    cfg.rewards[name] = RewardTermCfg(
      func=motion_at_rest, weight=weight,
      params={"command_name": "twist", "asset_cfg": asset_cfg, "kind": kind},
    )

  configure_tracking_metrics(cfg)
  cfg.terminations["fell_over"] = TerminationTermCfg(
    func=SustainedBadOrientation,
    params={"limit_angle": math.radians(70), "duration": 0.3},
  )
  cfg.events["reset_base"].params["pose_range"].update(
    z=(0.01, 0.05), roll=(-0.15, 0.15), pitch=(-0.15, 0.15),
  )
  cfg.events["reset_base"].params["velocity_range"] = {
    "x": (-0.15, 0.15), "y": (-0.15, 0.15), "z": (-0.1, 0.1),
    "roll": (-0.15, 0.15), "pitch": (-0.15, 0.15), "yaw": (-0.15, 0.15),
  }
  cfg.events["base_mass"].params["ranges"] = (-1.0, 3.0)
  cfg.events["limb_mass"].params["alpha_range"] = (0.5 * math.log(0.7), 0.5 * math.log(1.3))
  cfg.events["base_com"].params["ranges"] = {axis: (-0.05, 0.05) for axis in range(3)}
  cfg.events["wheel_friction"].params["ranges"] = (0.3, 1.0)
  cfg.events["actuator_gains"].params.update(kp_range=(0.8, 1.2), kd_range=(0.8, 1.2))
  cfg.events.pop("base_wrench", None)
  cfg.events.pop("push_robot", None)
  cfg.commands["twist"] = RoughVelocityCommandCfg(
    entity_name="robot", debug_vis=play, resampling_time_range=(10., 10.),
    rel_standing_envs=0.10, rel_heading_envs=0.0, rel_forward_envs=0.0,
    rel_lateral_envs=0.35, rel_longitudinal_envs=0.25,
    rel_turning_envs=0.15, minimum_motion_command=0.12,
    heading_command=False,
    ranges=RoughVelocityCommandCfg.Ranges(
      lin_vel_x=(-1.0, 1.0), lin_vel_y=(-0.6, 0.6), ang_vel_z=(-1.0, 1.0),
    ),
  )
  terrain = cfg.scene.terrain
  terrain.max_init_terrain_level = None if play else 1
  enable_noise_curriculum(terrain)
  if not play:
    cfg.curriculum["terrain_levels"].params.update(
      minimum_travel_distance=1.0, travel_ratio=0.8,
      minimum_episode_fraction=0.8,
      require_lateral_tracking=True,
    )


ROUGH_TASK_ID = "Mjlab-Velocity-Rough-Unitree-As2W"
rough_runner = unitree_go1_ppo_runner_cfg()
rough_runner.experiment_name = "as2w_rough_velocity"
rough_runner.clip_actions = 100.0
rough_runner.max_iterations = 20_000
rough_runner.save_interval = 100
