"""Behavior-conditioned Go1 gait environment."""

from copy import deepcopy
from dataclasses import fields

from mjlab.actuator import BuiltinPositionActuatorCfg
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs import mdp as envs_mdp
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.metrics_manager import MetricsTermCfg
from mjlab.managers.observation_manager import ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import (
  ContactMatch,
  ContactSensorCfg,
)
from mjlab.tasks.velocity import mdp
from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg

from ..mob import BehaviorCommandCfg, body_height_error, mob_reward, phase_clock
from ..mob_curriculum import GridAdaptiveVelocityCommandCfg
from .base import unitree_go1_flat_env_cfg


def unitree_go1_mob_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Flat-ground Go1 with behavior-conditioned locomotion commands."""
  cfg = unitree_go1_flat_env_cfg(play=play)
  cfg.scene.num_envs = 1 if play else 1024
  limb_geoms = tuple(
    f"{leg}_{part}_collision{i}"
    for leg in ("FR", "FL", "RR", "RL")
    for part, indices in (("thigh", (1, 2, 3)), ("calf", (1, 2)))
    for i in indices
  )
  cfg.scene.sensors = (cfg.scene.sensors or ()) + (
    ContactSensorCfg(
      name="limb_ground_contact",
      primary=ContactMatch(mode="geom", pattern=limb_geoms, entity="robot"),
      secondary=ContactMatch(mode="body", pattern="terrain"),
      fields=("force",),
      reduce="none",
      num_slots=1,
    ),
  )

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

  if not play:
    cfg.events["body_inertia_dr"] = EventTermCfg(
      mode="startup",
      func=envs_mdp.dr.pseudo_inertia,
      params={
        "asset_cfg": SceneEntityCfg("robot"),
        "alpha_range": (-0.05, 0.05),
      },
    )
    cfg.events["pd_gains_dr"] = EventTermCfg(
      mode="startup",
      func=envs_mdp.dr.pd_gains,
      params={
        "asset_cfg": SceneEntityCfg("robot"),
        "kp_range": (0.9, 1.1),
        "kd_range": (0.9, 1.1),
      },
    )
    cfg.events["joint_friction_dr"] = EventTermCfg(
      mode="startup",
      func=envs_mdp.dr.joint_friction,
      params={
        "asset_cfg": SceneEntityCfg("robot", joint_names=(".*",)),
        "operation": "abs",
        "ranges": (0.0, 0.05),
      },
    )
    cfg.events["reset_robot_joints"].params["position_range"] = (-0.1, 0.1)
    cfg.events["reset_robot_joints"].params["velocity_range"] = (-0.1, 0.1)
    cfg.events["push_robot"] = EventTermCfg(
      mode="interval",
      func=mdp.push_by_setting_velocity,
      interval_range_s=(4.0, 8.0),
      params={
        "velocity_range": {
          "x": (-0.3, 0.3),
          "y": (-0.3, 0.3),
          "yaw": (-0.3, 0.3),
        },
      },
    )

  twist = cfg.commands["twist"]
  assert isinstance(twist, UniformVelocityCommandCfg)
  twist.heading_command = False
  twist.ranges.heading = None
  twist.rel_heading_envs = 0.0
  twist.rel_forward_envs = 0.0
  twist.ranges.lin_vel_x = (-1.0, 1.0)
  twist.ranges.lin_vel_y = (-0.6, 0.6)
  twist.ranges.ang_vel_z = (-1.0, 1.0)
  if not play:
    cfg.commands["twist"] = GridAdaptiveVelocityCommandCfg(
      **{field.name: deepcopy(getattr(twist, field.name)) for field in fields(twist)}
    )
  cfg.commands["behavior"] = BehaviorCommandCfg(
    resampling_time_range=(1e8, 1e8) if play else (3.0, 8.0),
  )

  actor = cfg.observations["actor"]
  actor.terms.pop("base_lin_vel")
  actor.terms["behavior"] = ObservationTermCfg(
    func=mdp.generated_commands, params={"command_name": "behavior"}
  )
  actor.terms["clock"] = ObservationTermCfg(
    func=phase_clock, params={"command_name": "behavior"}
  )
  actor.history_length = 30

  critic = cfg.observations["critic"]
  critic.terms["behavior"] = ObservationTermCfg(
    func=mdp.generated_commands, params={"command_name": "behavior"}
  )
  critic.terms["clock"] = ObservationTermCfg(
    func=phase_clock, params={"command_name": "behavior"}
  )

  cfg.rewards = {
    "mob": RewardTermCfg(
      func=mob_reward,
      weight=1.0,
      params={
        "command_name": "behavior",
        "velocity_command_name": "twist",
        "contact_sensor_name": "feet_ground_contact",
        "limb_contact_sensor_name": "limb_ground_contact",
        "height_sensor_name": "foot_height_scan",
        "asset_cfg": SceneEntityCfg(
          "robot", site_names=("FR", "FL", "RR", "RL"), preserve_order=True
        ),
      },
    )
  }
  cfg.metrics["body_height_error"] = MetricsTermCfg(
    func=body_height_error, params={"command_name": "behavior"}
  )
  cfg.curriculum.pop("command_vel", None)
  return cfg
