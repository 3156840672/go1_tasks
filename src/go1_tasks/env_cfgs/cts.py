"""Concurrent teacher-student observations, rewards and randomization."""

import math
from copy import deepcopy

from mjlab.actuator import BuiltinPositionActuatorCfg
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs import mdp as envs_mdp
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers import TerminationTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.tasks.velocity import mdp
from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg
from mjlab.terrains import BoxPyramidStairsTerrainCfg, HfPyramidSlopedTerrainCfg

from ..cts import (
  feet_regulation,
  linear_velocity_error_l2,
  randomize_trunk_payload,
  standing_missing_foot_contacts,
  student_group_mask,
  track_yaw_velocity,
)
from .base import unitree_go1_rough_env_cfg


def unitree_go1_cts_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Rough Go1 task with separate deployable and privileged observations."""
  cfg = unitree_go1_rough_env_cfg(play=play)
  cfg.scene.num_envs = 1 if play else 1024
  # Rough-terrain contacts can exceed the base task's 35-contact allocation.
  cfg.sim.nconmax = 128
  if not play:
    assert cfg.scene.terrain is not None
    cfg.scene.terrain.max_init_terrain_level = 0
  actor = cfg.observations["actor"]
  actor.terms.pop("base_lin_vel")
  actor.terms.pop("height_scan")

  # Favor commanded translation without removing contact and stability costs.
  cfg.rewards["track_linear_velocity"].weight = 6.0
  cfg.rewards["track_angular_velocity"].weight = 3.0
  cfg.rewards["track_yaw_velocity"] = RewardTermCfg(
    func=track_yaw_velocity,
    weight=2.0,
    params={"command_name": "twist", "std": 0.25},
  )
  cfg.rewards["upright"].weight = 0.1
  cfg.rewards["action_rate_l2"].weight = -0.1
  cfg.rewards["action_acc_l2"] = RewardTermCfg(
    func=envs_mdp.action_acc_l2, weight=-0.02
  )
  cfg.rewards["shank_collision"].weight = -0.3
  for reward_name in ("air_time", "foot_clearance", "foot_swing_height"):
    cfg.rewards.pop(reward_name)
  cfg.rewards["feet_regulation"] = RewardTermCfg(
    func=feet_regulation,
    weight=-0.05,
    params={
      "height_sensor_name": "foot_height_scan",
      "desired_body_height": cfg.scene.entities["robot"].init_state.pos[2],
      "foot_radius": 0.023,
      "asset_cfg": SceneEntityCfg(
        "robot", site_names=("FR", "FL", "RR", "RL"), preserve_order=True
      ),
    },
  )
  cfg.rewards["foot_slip"].weight = -0.3
  cfg.rewards["standing_missing_foot_contacts"] = RewardTermCfg(
    func=standing_missing_foot_contacts,
    weight=-0.3,
    params={"sensor_name": "feet_ground_contact", "command_name": "twist"},
  )
  cfg.rewards["linear_velocity_error_l2"] = RewardTermCfg(
    func=linear_velocity_error_l2,
    weight=-1.0,
    params={"command_name": "twist"},
  )
  assert cfg.scene.terrain is not None
  assert cfg.scene.terrain.terrain_generator is not None
  terrain_generator = deepcopy(cfg.scene.terrain.terrain_generator)
  for name, proportion in {
    "flat": 0.15,
    "pyramid_stairs": 0.275,
    "pyramid_stairs_inv": 0.275,
    "hf_pyramid_slope": 0.075,
    "hf_pyramid_slope_inv": 0.075,
    "random_rough": 0.075,
    "wave_terrain": 0.075,
  }.items():
    terrain_generator.sub_terrains[name].proportion = proportion
  for name in ("pyramid_stairs", "pyramid_stairs_inv"):
    stairs = terrain_generator.sub_terrains[name]
    assert isinstance(stairs, BoxPyramidStairsTerrainCfg)
    stairs.step_height_range = (0.0, 0.08)
    stairs.step_width = 0.35
  for name in ("hf_pyramid_slope", "hf_pyramid_slope_inv"):
    slope = terrain_generator.sub_terrains[name]
    assert isinstance(slope, HfPyramidSlopedTerrainCfg)
    slope.slope_range = (0.0, 0.6)
  cfg.scene.terrain.terrain_generator = terrain_generator
  if not play:
    twist_cmd = cfg.commands["twist"]
    assert isinstance(twist_cmd, UniformVelocityCommandCfg)
    twist_cmd.rel_standing_envs = 0.1
    twist_cmd.rel_heading_envs = 0.1
    twist_cmd.rel_forward_envs = 0.1
    cfg.curriculum["command_vel"].params["velocity_stages"] = [
      {
        "step": 0,
        "lin_vel_x": (-0.3, 0.6),
        "lin_vel_y": (-0.2, 0.2),
        "ang_vel_z": (-0.15, 0.15),
      },
      {
        "step": 1200 * 24,
        "lin_vel_x": (-0.6, 0.8),
        "lin_vel_y": (-0.4, 0.4),
        "ang_vel_z": (-0.3, 0.3),
      },
      {
        "step": 3600 * 24,
        "lin_vel_x": (-1.0, 1.0),
        "lin_vel_y": (-0.7, 0.7),
        "ang_vel_z": (-0.5, 0.5),
      },
      {
        "step": 5600 * 24,
        "lin_vel_x": (-1.0, 1.0),
        "lin_vel_y": (-1.0, 1.0),
        "ang_vel_z": (-0.5, 0.5),
      },
    ]

  history = deepcopy(actor)
  history.history_length = 5
  cfg.observations["cts_history"] = history
  cfg.observations["cts_student"] = deepcopy(actor)
  cfg.observations["cts_student"].terms = {
    "mask": ObservationTermCfg(func=student_group_mask, params={"student_only": play})
  }
  cfg.observations["cts_student"].enable_corruption = False

  robot_cfg = cfg.scene.entities["robot"]
  assert robot_cfg.articulation is not None
  robot_cfg.articulation = deepcopy(robot_cfg.articulation)
  for actuator in robot_cfg.articulation.actuators:
    assert isinstance(actuator, BuiltinPositionActuatorCfg)
    actuator.stiffness = 20.0
    actuator.damping = 0.5
  action = cfg.actions["joint_pos"]
  assert isinstance(action, JointPositionActionCfg)
  action.scale = {
    ".*_hip_joint": 0.125,
    ".*_thigh_joint": 0.25,
    ".*_calf_joint": 0.25,
  }
  cfg.terminations["fell_over"] = TerminationTermCfg(
    func=mdp.bad_orientation,
    params={"limit_angle": math.radians(70.0)},
  )

  if not play:
    cfg.events["cts_link_inertia"] = EventTermCfg(
      mode="startup",
      func=envs_mdp.dr.pseudo_inertia,
      params={
        "asset_cfg": SceneEntityCfg("robot"),
        "alpha_range": (0.5 * math.log(0.9), 0.5 * math.log(1.1)),
      },
    )
    cfg.events["cts_payload"] = EventTermCfg(
      mode="startup",
      func=randomize_trunk_payload,
      params={
        "asset_cfg": SceneEntityCfg("robot", body_names=("trunk",)),
        "mass_range": (-0.5, 2.0),
      },
    )
    # Pseudo-inertia writes body_ipos; apply the COM offset afterwards.
    base_com = cfg.events.pop("base_com")
    base_com.params["ranges"] = {
      0: (-0.05, 0.05),
      1: (-0.035, 0.035),
      2: (-0.035, 0.035),
    }
    cfg.events["base_com"] = base_com
    cfg.events["foot_friction_slide"].params["ranges"] = (0.3, 1.5)
    cfg.events["cts_pd_gains"] = EventTermCfg(
      mode="startup",
      func=envs_mdp.dr.pd_gains,
      params={
        "asset_cfg": SceneEntityCfg("robot"),
        "kp_range": (0.8, 1.2),
        "kd_range": (0.8, 1.2),
      },
    )
    cfg.events["cts_effort_limits"] = EventTermCfg(
      mode="startup",
      func=envs_mdp.dr.effort_limits,
      params={
        "asset_cfg": SceneEntityCfg("robot"),
        "effort_limit_range": (0.8, 1.2),
      },
    )
    for actuator in robot_cfg.articulation.actuators:
      actuator.delay_max_lag = 4
  return cfg
