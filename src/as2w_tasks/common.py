import math
from copy import deepcopy
from dataclasses import fields, replace
import torch
from mjlab.envs import mdp
from mjlab.envs.mdp import dr
from mjlab.envs.mdp.actions import JointPositionActionCfg, JointVelocityActionCfg
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.metrics_manager import MetricsTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg, ObjRef
from mjlab.tasks.velocity import mdp as velocity_mdp
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.utils.noise import UniformNoiseCfg as Unoise
from mjlab.tasks.velocity.velocity_env_cfg import make_velocity_env_cfg
from mjlab.terrains import TerrainEntityCfg
from mjlab.terrains.config import ROUGH_TERRAINS_CFG
from go1_tasks.rough_defaults import COMMAND_RESAMPLING_S, configure_rough_terrain
from go2_tasks.terrains import CurriculumRandomRoughTerrainCfg, add_blind_rough_terrains
from .commands import RobotLabVelocityCommandCfg
from .robot import LEG_JOINTS, WHEELS, WHEEL_GEOMS, get_robot_cfg
from .terrains import (
  set_hfield_resolution, terrain_levels_from_path_tracking, planar_distance_step,
  commanded_distance_step, lateral_tracking_step,
)
from .rewards import (
  joint_pos_rel_without_wheel, track_lin_vel_xy_exp, track_ang_vel_z_exp, lin_vel_z_l2,
  ang_vel_xy_l2, joint_power, stand_still, joint_pos_penalty, joint_mirror,
  undesired_contacts, contact_forces, feet_contact_without_cmd, base_tilt_deg,
)


def inverted_fraction(env):
  return (env.scene["robot"].data.projected_gravity_b[:, 2] > 0).float()


class SustainedBadOrientation:
  """End persistent falls while tolerating transient terrain-induced tilts."""

  def __init__(self, cfg, env):
    self.steps = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)

  def __call__(self, env, limit_angle=math.radians(70), duration=0.3):
    bad = mdp.bad_orientation(env, limit_angle=limit_angle)
    self.steps[:] = torch.where(bad, self.steps + 1, 0)
    return self.steps >= max(1, math.ceil(duration / env.step_dt))

  def reset(self, env_ids=None):
    self.steps[slice(None) if env_ids is None else env_ids] = 0


LEGACY_ROUGH_LEG_CLIP = {
  ".*_hip": (-0.4, 0.4), ".*_thigh": (0.4, 1.1), ".*_calf": (-2.0, -1.0),
}
LEGACY_ROUGH_WHEEL_CLIP = {".*": (-30.0, 30.0)}


def make_reference_env(play=False, *, legacy_clip=False):
  """Build fresh robot, terrain and RobotLab reference terms for each task."""
  cfg = make_velocity_env_cfg()
  cfg.scene.entities = {"robot": get_robot_cfg()}
  terrain_scan = cfg.scene.sensors[0]
  cfg.scene.sensors = (
    ContactSensorCfg(
      name="wheel_ground",
      primary=ContactMatch(mode="body", entity="robot", pattern=WHEELS),
      secondary=ContactMatch(mode="body", pattern="terrain"),
      fields=("force",), reduce="netforce", num_slots=1,
    ),
    ContactSensorCfg(
      name="nonwheel_ground",
      primary=ContactMatch(
        mode="body", entity="robot", pattern=("base_link", ".*_(hip|thigh|calf)"),
      ),
      secondary=ContactMatch(mode="body", pattern="terrain"),
      fields=("found", "force"), reduce="maxforce", num_slots=1,
      history_length=cfg.decimation,
    ),
    terrain_scan,
  )
  cfg.sim.nconmax = 256
  cfg.viewer.body_name = "base_link"
  cfg.scene.terrain = TerrainEntityCfg(
    terrain_type="generator",
    max_init_terrain_level=None,
    terrain_generator=replace(ROUGH_TERRAINS_CFG, curriculum=not play),
  )
  # Keep the project's original 14 blind-friendly terrain types.
  add_blind_rough_terrains(cfg)
  configure_rough_terrain(cfg.scene.terrain, play=play)
  set_hfield_resolution(cfg)
  terrain_scan.frame = ObjRef(type="body", name="base_link", entity="robot")

  cfg.actions = {
    "legs": JointPositionActionCfg(
      entity_name="robot", actuator_names=LEG_JOINTS, preserve_order=True,
      scale={".*_hip": 0.125, ".*_thigh": 0.25, ".*_calf": 0.25},
      clip=LEGACY_ROUGH_LEG_CLIP if legacy_clip else None,
    ),
    "wheels": JointVelocityActionCfg(
      entity_name="robot", actuator_names=WHEELS, preserve_order=True,
      scale=8.0, clip=LEGACY_ROUGH_WHEEL_CLIP if legacy_clip else None,
    ),
  }

  actor_terms = {
    "base_ang_vel": ObservationTermCfg(
      func=mdp.base_ang_vel, scale=0.25, noise=Unoise(n_min=-0.2, n_max=0.2),
    ),
    "projected_gravity": ObservationTermCfg(
      func=mdp.projected_gravity, noise=Unoise(n_min=-0.05, n_max=0.05),
    ),
    "command": ObservationTermCfg(
      func=mdp.generated_commands, params={"command_name": "twist"},
    ),
    "joint_pos": ObservationTermCfg(
      func=joint_pos_rel_without_wheel, noise=Unoise(n_min=-0.01, n_max=0.01),
    ),
    "joint_vel": ObservationTermCfg(
      func=mdp.joint_vel_rel, scale=0.05, noise=Unoise(n_min=-1.5, n_max=1.5),
    ),
    "actions": ObservationTermCfg(func=mdp.last_action),
  }
  critic_terms = {
    "base_lin_vel": ObservationTermCfg(func=mdp.base_lin_vel),
    **{name: deepcopy(term) for name, term in actor_terms.items()},
    "height_scan": ObservationTermCfg(
      func=mdp.height_scan, params={"sensor_name": "terrain_scan"},
      scale=1 / terrain_scan.max_distance,
    ),
  }
  for term in critic_terms.values():
    term.noise = None
  cfg.observations = {
    "actor": ObservationGroupCfg(
      terms=actor_terms, concatenate_terms=True, enable_corruption=not play,
    ),
    "critic": ObservationGroupCfg(
      terms=critic_terms, concatenate_terms=True, enable_corruption=False,
    ),
  }

  legs = SceneEntityCfg("robot", joint_names=LEG_JOINTS)
  wheels = SceneEntityCfg("robot", joint_names=WHEELS)
  legs_params = {"asset_cfg": legs}
  cfg.rewards = {
    "track_lin_vel_xy_exp": RewardTermCfg(
      func=track_lin_vel_xy_exp, weight=3.0,
      params={"command_name": "twist", "std": math.sqrt(0.25)},
    ),
    "track_ang_vel_z_exp": RewardTermCfg(
      func=track_ang_vel_z_exp, weight=1.5,
      params={"command_name": "twist", "std": math.sqrt(0.25)},
    ),
    "upward": RewardTermCfg(
      func=velocity_mdp.upright,
      weight=1.0,
      params={"std": math.sqrt(0.2), "asset_cfg": SceneEntityCfg("robot", body_names=("base_link",))},
    ),
    "lin_vel_z_l2": RewardTermCfg(func=lin_vel_z_l2, weight=-2.0),
    "ang_vel_xy_l2": RewardTermCfg(func=ang_vel_xy_l2, weight=-0.05),
    "joint_torques_l2": RewardTermCfg(
      func=mdp.joint_torques_l2, weight=-2.5e-5,
      params={"asset_cfg": SceneEntityCfg("robot", actuator_names=LEG_JOINTS)},
    ),
    "joint_acc_l2": RewardTermCfg(func=mdp.joint_acc_l2, weight=-2.5e-7, params=legs_params),
    "wheel_acc_l2": RewardTermCfg(func=mdp.joint_acc_l2, weight=-2.5e-9, params={"asset_cfg": wheels}),
    "joint_pos_limits": RewardTermCfg(func=mdp.joint_pos_limits, weight=-5.0, params=legs_params),
    "joint_power": RewardTermCfg(func=joint_power, weight=-2e-5, params=legs_params),
    "stand_still": RewardTermCfg(
      func=stand_still, weight=-2.0,
      params={"command_name": "twist", "asset_cfg": legs, "command_threshold": 0.1},
    ),
    "joint_pos_penalty": RewardTermCfg(
      func=joint_pos_penalty, weight=-1.0,
      params={
        "command_name": "twist", "asset_cfg": legs,
        "stand_still_scale": 5.0, "velocity_threshold": 0.5,
        "command_threshold": 0.1,
      },
    ),
    "joint_mirror": RewardTermCfg(
      func=joint_mirror, weight=-0.05,
      params={
        "asset_cfg": SceneEntityCfg("robot"),
        "mirror_joints": [
          ["FR_(hip|thigh|calf)", "RL_(hip|thigh|calf)"],
          ["FL_(hip|thigh|calf)", "RR_(hip|thigh|calf)"],
        ],
      },
    ),
    "action_rate_l2": RewardTermCfg(func=mdp.action_rate_l2, weight=-0.01),
    "undesired_contacts": RewardTermCfg(
      func=undesired_contacts, weight=-1.0,
      params={"sensor_name": "nonwheel_ground", "threshold": 1.0},
    ),
    "contact_forces": RewardTermCfg(
      func=contact_forces, weight=-1.5e-4,
      params={"sensor_name": "wheel_ground", "threshold": 100.0},
    ),
    "feet_contact_without_cmd": RewardTermCfg(
      func=feet_contact_without_cmd, weight=0.1,
      params={"command_name": "twist", "sensor_name": "wheel_ground"},
    ),
  }

  cfg.events = {k: cfg.events[k] for k in (
    "reset_base", "reset_robot_joints", "push_robot", "base_com",
  )}
  cfg.events["reset_base"].params["pose_range"] = {
    "x": (-0.5, 0.5), "y": (-0.5, 0.5), "z": (0.0, 0.2),
    "roll": (-math.pi, math.pi), "pitch": (-math.pi, math.pi),
    "yaw": (-math.pi, math.pi),
  }
  cfg.events["reset_base"].params["velocity_range"] = {
    "x": (-0.5, 0.5), "y": (-0.5, 0.5), "z": (-0.5, 0.5),
    "roll": (-0.5, 0.5), "pitch": (-0.5, 0.5), "yaw": (-0.5, 0.5),
  }
  cfg.events["reset_robot_joints"].params["position_range"] = (0.0, 0.0)
  cfg.events["reset_robot_joints"].params["velocity_range"] = (0.0, 0.0)
  cfg.events["base_com"].params["asset_cfg"] = SceneEntityCfg(
    "robot", body_names=("base_link",),
  )
  cfg.events["base_com"].params["ranges"] = {0: (-0.05, 0.05), 1: (-0.05, 0.05), 2: (-0.05, 0.05)}
  cfg.events["base_mass"] = EventTermCfg(
    mode="startup", func=dr.body_mass,
    params={
      "asset_cfg": SceneEntityCfg("robot", body_names=("base_link",)),
      "ranges": (-1.0, 3.0), "operation": "add",
    },
  )
  cfg.events["limb_mass"] = EventTermCfg(
    mode="startup", func=dr.pseudo_inertia,
    params={
      "asset_cfg": SceneEntityCfg("robot", body_names=(".*_(hip|thigh|calf|foot)",)),
      "alpha_range": (0.5 * math.log(0.7), 0.5 * math.log(1.3)),
    },
  )
  cfg.events["actuator_gains"] = EventTermCfg(
    mode="reset", func=dr.pd_gains,
    params={"kp_range": (0.5, 2.0), "kd_range": (0.5, 2.0)},
  )
  cfg.events["base_wrench"] = EventTermCfg(
    mode="reset", func=mdp.apply_external_force_torque,
    params={
      "asset_cfg": SceneEntityCfg("robot", body_names=("base_link",)),
      "force_range": (-10.0, 10.0), "torque_range": (-10.0, 10.0),
    },
  )
  cfg.events["push_robot"].interval_range_s = (10.0, 15.0)
  cfg.events["push_robot"].params["velocity_range"] = {
    "x": (-0.5, 0.5), "y": (-0.5, 0.5),
  }
  cfg.events["wheel_friction"] = EventTermCfg(
    mode="startup", func=dr.geom_friction,
    params={
      "asset_cfg": SceneEntityCfg("robot", geom_names=WHEEL_GEOMS),
      "operation": "abs", "ranges": (0.3, 1.0), "shared_random": True,
    },
  )
  # Mass randomization rewrites body constants; apply the independent COM
  # offset last.
  cfg.events["base_com"] = cfg.events.pop("base_com")

  base_terminations = cfg.terminations
  cfg.terminations = {
    k: base_terminations[k] for k in ("time_out", "out_of_terrain_bounds")
  }
  if play:
    cfg.curriculum = {}
  else:
    cfg.curriculum = {
      "terrain_levels": CurriculumTermCfg(func=terrain_levels_from_path_tracking),
    }
    cfg.metrics["planar_distance"] = MetricsTermCfg(
      func=planar_distance_step, reduce="sum",
    )
    cfg.metrics["commanded_distance"] = MetricsTermCfg(
      func=commanded_distance_step,
      params={"command_name": "twist"}, reduce="sum",
    )
  cfg.commands["twist"] = RobotLabVelocityCommandCfg(
    entity_name="robot",
    debug_vis=play,
    resampling_time_range=COMMAND_RESAMPLING_S,
    rel_standing_envs=0.02,
    rel_heading_envs=1.0,
    rel_forward_envs=0.0,
    heading_command=True,
    heading_control_stiffness=0.5,
    ranges=RobotLabVelocityCommandCfg.Ranges(
      lin_vel_x=(-1.0, 1.0), lin_vel_y=(-1.0, 1.0), ang_vel_z=(-1.0, 1.0),
      heading=(-math.pi, math.pi),
    ),
  )
  if play:
    cfg.episode_length_s = int(1e9)
    cfg.terminations.pop("out_of_terrain_bounds", None)
    cfg.terminations["fell_over"] = base_terminations["fell_over"]
    cfg.events.pop("push_robot", None)
    cfg.events.pop("base_wrench", None)
    # A viewer should not spawn inverted; keep the large reset randomization
    # for training only.
    cfg.events["reset_base"].params["pose_range"].update(
      z=(0.01, 0.05), roll=(-0.15, 0.15), pitch=(-0.15, 0.15),
    )
    cfg.events["reset_base"].params["velocity_range"] = {
      "x": (-0.15, 0.15), "y": (-0.15, 0.15), "z": (-0.1, 0.1),
      "roll": (-0.15, 0.15), "pitch": (-0.15, 0.15), "yaw": (-0.15, 0.15),
    }
    cfg.events = {
      "randomize_terrain": EventTermCfg(func=mdp.randomize_terrain, mode="reset"),
      **cfg.events,
    }
    cfg.scene.terrain.terrain_generator.num_rows = 5
    cfg.scene.terrain.terrain_generator.num_cols = 5
    cfg.scene.terrain.terrain_generator.curriculum = False
  return cfg


def configure_tracking_metrics(cfg):
  cfg.metrics["inverted_fraction"] = MetricsTermCfg(func=inverted_fraction)
  cfg.metrics["base_tilt_deg"] = MetricsTermCfg(func=base_tilt_deg)
  for name, quantity in (
    ("lateral_duration", "duration"),
    ("lateral_command_distance", "command"),
    ("lateral_error_integral", "error"),
  ):
    cfg.metrics[name] = MetricsTermCfg(
      func=lateral_tracking_step, reduce="sum",
      params={"command_name": "twist", "quantity": quantity},
    )



def enable_noise_curriculum(terrain):
  # The stock uniform heightfield ignores difficulty, so even its level zero
  # has full-amplitude noise. Scale only this task's copy of the preset.
  generator = terrain.terrain_generator
  noise = generator.sub_terrains["random_rough"]
  generator.sub_terrains["random_rough"] = CurriculumRandomRoughTerrainCfg(
    **{field.name: getattr(noise, field.name) for field in fields(noise)}
  )
