import math
from copy import deepcopy
from dataclasses import asdict
from mjlab.envs import mdp
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from go1_tasks.rl_cfg import HimModelCfg, HimPpoAlgorithmCfg, unitree_go1_ppo_runner_cfg
from .commands import RoughVelocityCommandCfg
from .robot import WHEELS
from .common import (
  make_reference_env, configure_tracking_metrics, enable_noise_curriculum,
  SustainedBadOrientation,
)
from .rewards import upward_normalized, motion_at_rest, wheel_contact_forces


# Actor proprio layout: command, base ang vel, projected gravity, joint
# positions (legs + wheels, wheel angles zeroed), joint velocities, previous
# action.  The command block stays first because HIM's successor-state target
# drops it before appending the privileged body velocity.
HIM_PROPRIO_TERMS = (
  "command", "base_ang_vel", "projected_gravity", "joint_pos", "joint_vel",
  "actions",
)
HIM_TERM_DIMS = (3, 3, 3, 16, 16, 16)
HIM_PROPRIO_DIM = sum(HIM_TERM_DIMS)
HIM_HISTORY_STEPS = 6
HIM_PRIVILEGED_DIM = HIM_PROPRIO_DIM + 3 + 3 + 187 + 12


def configure_him_baseline(cfg, *, play=False):
  """Training settings specific to the history-based HIM policy."""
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
  # Restore RobotLab's (1 - g_z)^2 scale for HIM only.
  cfg.rewards["upward"] = RewardTermCfg(func=upward_normalized, weight=2.0)
  cfg.rewards["track_lin_vel_xy_exp"].params.update(std=0.5, std_y=0.3)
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
  if not play:
    # RobotLab allows inverted starts. Keep starts upright for the 70° fall rule.
    reset = cfg.events["reset_base"].params
    reset["pose_range"].update(z=(0.0, 0.2), roll=(-0.3, 0.3), pitch=(-0.3, 0.3))
    reset["velocity_range"] = {
      axis: (-0.5, 0.5) for axis in ("x", "y", "z", "roll", "pitch", "yaw")
    }
    cfg.events["base_wrench"].params.update(
      force_range=(-10.0, 10.0), torque_range=(-10.0, 10.0),
    )
    push = cfg.events["push_robot"]
    push.interval_range_s = (10.0, 15.0)
    push.params["velocity_range"] = {"x": (-0.5, 0.5), "y": (-0.5, 0.5)}
  # make_reference_env already removes both disturbances and narrows play resets.
  gain_range = (0.8, 1.2) if play else (0.5, 2.0)
  cfg.events["actuator_gains"].params.update(kp_range=gain_range, kd_range=gain_range)
  cfg.events["base_mass"].params["ranges"] = (-1.0, 3.0)
  cfg.events["limb_mass"].params["alpha_range"] = (0.5 * math.log(0.7), 0.5 * math.log(1.3))
  cfg.events["base_com"].params["ranges"] = {axis: (-0.05, 0.05) for axis in range(3)}
  cfg.events["wheel_friction"].params["ranges"] = (0.3, 1.0)
  cfg.commands["twist"] = RoughVelocityCommandCfg(
    entity_name="robot", debug_vis=play, resampling_time_range=(10., 10.),
    rel_standing_envs=0.10, rel_heading_envs=0.0, rel_forward_envs=0.0,
    rel_lateral_envs=0.25, rel_longitudinal_envs=0.25,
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


def make_him_env(play=False):
  """As2W robot_lab-aligned rough task with HIMLoco's history actor."""
  cfg = make_reference_env(play)
  configure_him_baseline(cfg, play=play)
  source_actor = cfg.observations["actor"].terms
  source_critic = cfg.observations["critic"].terms

  actor_proprio = {
    name: deepcopy(source_actor[name]) for name in HIM_PROPRIO_TERMS
  }
  critic_proprio = {
    name: deepcopy(source_critic[name]) for name in HIM_PROPRIO_TERMS
  }

  privileged = {
    **critic_proprio,
    "base_lin_vel": deepcopy(source_critic["base_lin_vel"]),
    "base_lin_acc": ObservationTermCfg(
      func=mdp.builtin_sensor,
      params={"sensor_name": "robot/imu_lin_acc"},
    ),
    "height_scan": deepcopy(source_critic["height_scan"]),
    "wheel_contact_forces": ObservationTermCfg(
      func=wheel_contact_forces, params={"sensor_name": "wheel_ground"},
    ),
  }
  privileged["base_lin_vel"].scale = 2.0

  cfg.observations = {
    "actor": ObservationGroupCfg(
      terms=actor_proprio,
      concatenate_terms=True,
      enable_corruption=not play,
      history_length=HIM_HISTORY_STEPS,
      flatten_history_dim=True,
    ),
    "critic": ObservationGroupCfg(
      terms=privileged,
      concatenate_terms=True,
      enable_corruption=False,
    ),
  }
  return cfg


HIM_TASK_ID = "Mjlab-Velocity-Rough-Unitree-As2W-HIM"
him_runner = unitree_go1_ppo_runner_cfg()
him_runner.experiment_name = "as2w_rough_him"
him_runner.actor = HimModelCfg(**asdict(him_runner.actor))
him_runner.actor.class_name = "go2_tasks.him.HIMActor"
him_runner.actor.hidden_dims = (512, 256, 128)
him_runner.actor.num_one_step_obs = HIM_PROPRIO_DIM
him_runner.actor.history_steps = HIM_HISTORY_STEPS
him_runner.actor.term_dims = HIM_TERM_DIMS
him_runner.algorithm = HimPpoAlgorithmCfg(**asdict(him_runner.algorithm))
him_runner.algorithm.class_name = "go2_tasks.him.HIMPPO"
him_runner.algorithm.entropy_coef = 0.005
him_runner.obs_groups = {"actor": ("actor",), "critic": ("critic",)}
him_runner.clip_actions = 100.0
him_runner.num_steps_per_env = 24
him_runner.save_interval = 100
him_runner.max_iterations = 20_000
