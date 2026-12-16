import math
from dataclasses import fields, replace
import torch
from mjlab.envs import mdp
from mjlab.envs.mdp import dr
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationTermCfg
from mjlab.managers.metrics_manager import MetricsTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg, ObjRef
from mjlab.tasks.velocity import mdp as velocity_mdp
from mjlab.tasks.velocity.mdp import commands_vel, illegal_contact
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.tasks.velocity.velocity_env_cfg import make_velocity_env_cfg
from mjlab.terrains import TerrainEntityCfg
from go1_tasks.rl_cfg import unitree_go1_ppo_runner_cfg
from go2_tasks.paper_curriculum import terrain_levels_from_tracking
from go1_tasks.rough_defaults import COMMAND_RESAMPLING_S, configure_rough_terrain
from go2_tasks.terrains import CurriculumRandomRoughTerrainCfg, add_blind_rough_terrains
from .actions import (
  JointPositionDelayedLowPassActionCfg, JointVelocityDelayedLowPassActionCfg,
)
from .commands import As2wVelocityCommandCfg
from .robot import LEG_JOINTS, WHEELS, WHEEL_GEOMS, get_robot_cfg
from .terrains import set_hfield_resolution
from .rewards import (
  leg_mechanical_power, four_wheel_support, base_lin_vel_z_l2, base_height,
  base_tilt_deg, track_lateral_velocity, lateral_gated_illegal_contact,
  LateralGatedPosture, track_planar_velocity, track_yaw_velocity, stand_still,
  wheel_support_at_rest, wheel_impact, straight_leg_symmetry,
)


# Keep most Rough environments on flat ground until the lateral command has
# collected roughly as much experience as the successful Flat run. Stages are
# environment control steps (24 per PPO iteration).
FLAT_MIX_STAGES = (
  (0, 0.98),
  (100_000, 0.98),
  (150_000, 0.5),
  (200_000, 0.2),
  (240_000, 0.1),
)


def _flat_fraction_at(step: int, stages=FLAT_MIX_STAGES) -> float:
  if step <= stages[0][0]:
    return stages[0][1]
  for (s0, v0), (s1, v1) in zip(stages, stages[1:]):
    if step <= s1:
      t = (step - s0) / (s1 - s0)
      return v0 + (v1 - v0) * t
  return stages[-1][1]


def terrain_mix_curriculum(env, env_ids, stages=FLAT_MIX_STAGES):
  """Convert flat-first worlds into the full terrain mix over training.

  The terrain generator allocates columns once at construction. This term
  gradually reassigns flat worlds to a sampled non-flat terrain whenever they
  reset, so the policy first learns lateral/velocity control on flat ground and
  later sees the full 14-terrain distribution. Existing terrain levels are kept
  for worlds already on non-flat terrain; newly converted worlds start at
  level 0.
  """
  terrain = env.scene.terrain
  if terrain is None or terrain.terrain_origins is None:
    return {
      "flat_fraction": torch.tensor(0.0, device=env.device),
      "target_flat_fraction": torch.tensor(0.0, device=env.device),
    }
  generator = terrain.cfg.terrain_generator
  assert generator is not None
  names = list(generator.sub_terrains)
  flat_idx = names.index("flat")

  if isinstance(env_ids, slice):
    env_ids = torch.arange(env.num_envs, device=env.device)[env_ids]
  else:
    env_ids = env_ids.to(device=env.device)

  flat_mask = terrain.terrain_types == flat_idx
  current_flat = int(flat_mask.sum())
  target_fraction = _flat_fraction_at(int(env.common_step_counter), stages)
  target_flat = round(target_fraction * env.num_envs)
  convert = max(0, current_flat - target_flat)

  if convert > 0:
    flat_reset = env_ids[flat_mask[env_ids]]
    if len(flat_reset) > 0:
      n = min(convert, len(flat_reset))
      pick = flat_reset[
        torch.randperm(len(flat_reset), device=env.device)[:n]
      ]
      nonflat = [i for i, name in enumerate(names) if name != "flat"]
      weights = torch.tensor(
        [generator.sub_terrains[names[i]].proportion for i in nonflat],
        device=env.device,
      )
      weights = weights / weights.sum()
      new_types = torch.tensor(nonflat, device=env.device)[
        torch.multinomial(weights, n, replacement=True)
      ]
      terrain.terrain_types[pick] = new_types
      terrain.terrain_levels[pick] = 0
      terrain.env_origins[pick] = terrain.terrain_origins[0, new_types]

  return {
    "flat_fraction": (terrain.terrain_types == flat_idx).float().mean(),
    "target_flat_fraction": torch.tensor(target_fraction, device=env.device),
  }


# Training starts with modest commands and expands to the full range; the
# stages are in environment control steps (24 per policy iteration).
COMMAND_STAGES = [
  {"step": 0, "lin_vel_x": (-0.6, 0.6), "lin_vel_y": (-0.3, 0.3),
   "ang_vel_z": (-0.4, 0.4)},
  {"step": 60_000, "lin_vel_x": (-1.0, 1.0), "lin_vel_y": (-0.6, 0.6),
   "ang_vel_z": (-0.7, 0.7)},
  {"step": 180_000, "lin_vel_x": (-1.5, 1.5), "lin_vel_y": (-1.0, 1.0),
   "ang_vel_z": (-1.0, 1.0)},
]


def command_curriculum():
  return CurriculumTermCfg(
    func=commands_vel,
    params={"command_name": "twist", "velocity_stages": COMMAND_STAGES},
  )


def make_env(play=False, *, rough=False, legacy_rough=False):
  if rough and not legacy_rough:
    from .rough_env_cfg import make_robotlab_rough_env
    return make_robotlab_rough_env(play)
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
  )
  cfg.sim.nconmax = 96
  cfg.viewer.body_name = "base_link"
  cfg.actions = {
    "legs": JointPositionDelayedLowPassActionCfg(
      entity_name="robot", actuator_names=LEG_JOINTS, preserve_order=True,
      scale={".*_hip": 0.125, ".*_thigh": 0.25, ".*_calf": 0.25},
      control_frequency=1. / (cfg.sim.mujoco.timestep * cfg.decimation),
      cut_off_frequency=5., min_delay=0, max_delay=2,
    ),
    "wheels": JointVelocityDelayedLowPassActionCfg(
      entity_name="robot", actuator_names=WHEELS, preserve_order=True,
      scale=8.,
      control_frequency=1. / (cfg.sim.mujoco.timestep * cfg.decimation),
      cut_off_frequency=15., min_delay=0, max_delay=2,
    ),
  }
  for group in cfg.observations.values():
    group.terms = {k: group.terms[k] for k in (
      "base_ang_vel", "projected_gravity", "joint_pos", "joint_vel", "actions", "command")}
    group.terms["base_ang_vel"].func = mdp.base_ang_vel
    group.terms["base_ang_vel"].params = {}
    # Go2-W observation scaling; deployment must apply the same factors.
    group.terms["base_ang_vel"].scale = 0.25
    group.terms["joint_vel"].scale = 0.05
    joint_pos_params = {"asset_cfg": SceneEntityCfg("robot", joint_names=LEG_JOINTS)}
    if group is cfg.observations["actor"]:
      # With encoder-bias randomization the actor must see the biased encoder.
      joint_pos_params["biased"] = True
    group.terms["joint_pos"].params = joint_pos_params
    group.enable_corruption = not play and group is cfg.observations["actor"]
  # The critic may use privileged linear velocity in both tasks; the deployable
  # actor stays blind.
  cfg.observations["critic"].terms["base_lin_vel"] = ObservationTermCfg(
    func=mdp.base_lin_vel,
  )
  cfg.events = {k: cfg.events[k] for k in (
    "reset_base", "reset_robot_joints", "push_robot", "encoder_bias", "base_com")}
  cfg.events["reset_robot_joints"].params["position_range"] = (-0.05, 0.05)
  cfg.events["reset_robot_joints"].params["velocity_range"] = (-0.1, 0.1)
  cfg.events["base_com"].params["asset_cfg"].body_names = ("base_link",)
  # The URDF has no friction data. Randomize each wheel contact axis; spin and
  # roll only act because wheel contacts are six-dimensional.
  cfg.events["wheel_friction_slide"] = EventTermCfg(
    mode="startup",
    func=dr.geom_friction,
    params={
      "asset_cfg": SceneEntityCfg("robot", geom_names=WHEEL_GEOMS),
      "operation": "abs",
      "ranges": (0.3, 1.0),
      "shared_random": True,
    },
  )
  if play:
    cfg.events.pop("push_robot", None)
  else:
    cfg.events["reset_base"].params["pose_range"].update(
      roll=(-0.15, 0.15), pitch=(-0.15, 0.15),
    )
    cfg.events["reset_base"].params["velocity_range"] = {
      "x": (-0.15, 0.15), "y": (-0.15, 0.15), "z": (-0.1, 0.1),
      "roll": (-0.15, 0.15), "pitch": (-0.15, 0.15), "yaw": (-0.15, 0.15),
    }
    cfg.events["push_robot"].interval_range_s = (10.0, 15.0)
    cfg.events["push_robot"].params["velocity_range"] = {
      "x": (-0.5, 0.5), "y": (-0.5, 0.5),
    }
    for name, bodies, scale in (
      ("base_mass", ("base_link",), (0.90, 1.20)),
      ("limb_mass", (".*_(hip|thigh|calf|foot)",), (0.85, 1.15)),
    ):
      cfg.events[name] = EventTermCfg(
        mode="startup", func=dr.pseudo_inertia,
        params={
          "asset_cfg": SceneEntityCfg("robot", body_names=bodies),
          "alpha_range": (0.5 * math.log(scale[0]), 0.5 * math.log(scale[1])),
        },
      )
    cfg.events["actuator_gains"] = EventTermCfg(
      mode="reset", func=dr.pd_gains,
      params={"kp_range": (0.85, 1.15), "kd_range": (0.85, 1.15)},
    )
    cfg.events["base_wrench"] = EventTermCfg(
      mode="reset", func=mdp.apply_external_force_torque,
      params={
        "asset_cfg": SceneEntityCfg("robot", body_names=("base_link",)),
        "force_range": (-5.0, 5.0), "torque_range": (-0.5, 0.5),
      },
    )
    # The inertia event also writes the COM, so apply its independent offset last.
    cfg.events["base_com"] = cfg.events.pop("base_com")

  cfg.rewards = {k: cfg.rewards[k] for k in (
    "track_linear_velocity", "track_angular_velocity", "upright",
    "dof_pos_limits", "action_rate_l2")}
  cfg.rewards["upright"].weight = 1.0
  cfg.rewards["track_linear_velocity"].func = track_planar_velocity
  cfg.rewards["track_angular_velocity"].func = track_yaw_velocity
  cfg.rewards["track_angular_velocity"].params["std"] = 0.5
  cfg.rewards["action_rate_l2"].weight = -0.05
  cfg.rewards["body_ang_vel"] = RewardTermCfg(
    func=velocity_mdp.body_angular_velocity_penalty, weight=-0.05,
    params={"asset_cfg": SceneEntityCfg("robot", body_names=("base_link",))},
  )
  cfg.rewards["base_lin_vel_z"] = RewardTermCfg(
    func=base_lin_vel_z_l2, weight=-2.0,
  )
  cfg.rewards["pose"] = RewardTermCfg(
    func=velocity_mdp.variable_posture, weight=1.0,
    params={
      "asset_cfg": SceneEntityCfg("robot", joint_names=LEG_JOINTS),
      "command_name": "twist",
      "std_standing": {".*_(hip|thigh)": 0.15, ".*_calf": 0.25},
      "std_walking": {".*_(hip|thigh)": 0.35, ".*_calf": 0.55},
      "std_running": {".*_(hip|thigh)": 0.35, ".*_calf": 0.55},
      "walking_threshold": 0.05,
      "running_threshold": 1.5,
    },
  )
  legs = {"asset_cfg": SceneEntityCfg("robot", joint_names=LEG_JOINTS)}
  wheels = {"asset_cfg": SceneEntityCfg("robot", joint_names=WHEELS)}
  cfg.rewards["dof_pos_limits"].weight = -5.0
  cfg.rewards["dof_pos_limits"].params = legs
  contact = {"sensor_name": "nonwheel_ground", "force_threshold": 10.0}
  cfg.rewards.update(
    leg_torque=RewardTermCfg(
      func=mdp.joint_torques_l2, weight=-2.5e-5,
      params={"asset_cfg": SceneEntityCfg("robot", actuator_names=LEG_JOINTS)},
    ),
    leg_power=RewardTermCfg(func=leg_mechanical_power, weight=-2e-5, params=legs),
    leg_acc=RewardTermCfg(func=mdp.joint_acc_l2, weight=-2.5e-7, params=legs),
    wheel_acc=RewardTermCfg(func=mdp.joint_acc_l2, weight=-2.5e-9, params=wheels),
    nonwheel_contact=RewardTermCfg(func=illegal_contact, weight=-1., params=contact),
    stand_still=RewardTermCfg(
      func=stand_still, weight=-0.5, params={**legs, "command_name": "twist"},
    ),
    wheel_support_at_rest=RewardTermCfg(
      func=wheel_support_at_rest, weight=0.1, params={"command_name": "twist"},
    ),
    wheel_impact=RewardTermCfg(
      func=wheel_impact, weight=-1.5e-4, params={"force_threshold": 100.0},
    ),
    straight_leg_symmetry=RewardTermCfg(
      func=straight_leg_symmetry, weight=-0.05,
      params={
        "asset_cfg": SceneEntityCfg("robot", joint_names=LEG_JOINTS, preserve_order=True),
        "command_name": "twist",
      },
    ),
  )
  if rough:
    # Lateral reward and command-gated costs: stepping is required for lateral
    # motion, so do not price leg contact/pose as harshly while vy is commanded.
    cfg.rewards["track_lateral_velocity"] = RewardTermCfg(
      func=track_lateral_velocity, weight=2.5,
      params={"command_name": "twist", "std": 0.15},
    )
    contact_reward = cfg.rewards["nonwheel_contact"]
    contact_reward.func = lateral_gated_illegal_contact
    # Replace rather than mutate: the same params dict is shared with the
    # nonwheel_contact_fraction metric, which still calls illegal_contact.
    contact_reward.params = {
      **contact_reward.params, "command_name": "twist",
      "lateral_threshold": 0.1, "lateral_scale": 0.2,
    }
    pose = cfg.rewards["pose"]
    pose.func = LateralGatedPosture
    pose.params.update({"lateral_threshold": 0.1, "lateral_scale": 0.3})
  cfg.metrics["four_wheel_support_fraction"] = MetricsTermCfg(func=four_wheel_support)
  cfg.metrics["leg_power_W"] = MetricsTermCfg(func=leg_mechanical_power, params=legs)
  cfg.metrics["nonwheel_contact_fraction"] = MetricsTermCfg(
    func=illegal_contact, params=contact,
  )
  cfg.metrics["base_height_m"] = MetricsTermCfg(func=base_height)
  cfg.metrics["base_tilt_deg"] = MetricsTermCfg(func=base_tilt_deg)
  if rough:
    cfg.sim.nconmax = 256
    add_blind_rough_terrains(cfg)
    terrain = cfg.scene.terrain
    assert terrain is not None and terrain.terrain_generator is not None
    generator = terrain.terrain_generator
    # random_rough's noise does not scale with difficulty in the preset; swap
    # in the curriculum version so level 0 is actually easy.
    noise = generator.sub_terrains["random_rough"]
    generator.sub_terrains["random_rough"] = CurriculumRandomRoughTerrainCfg(
      **{field.name: getattr(noise, field.name) for field in fields(noise)}
    )
    set_hfield_resolution(cfg)
    if not play:
      # Flat-first allocation: 98% flat at construction; terrain_mix converts
      # worlds to the full mix over training.
      subs = generator.sub_terrains
      remaining = 0.02
      others = sum(sub.proportion for name, sub in subs.items() if name != "flat")
      scale = remaining / others
      for name, sub in list(subs.items()):
        subs[name] = replace(
          sub, proportion=0.98 if name == "flat" else sub.proportion * scale,
        )
    generator.curriculum = not play
    if play:
      # Play should run until the user stops it or the robot falls; the 20 s
      # training episode timeout and the terrain-bound truncation would
      # otherwise reset the viewer periodically.
      cfg.episode_length_s = int(1e9)
      cfg.terminations.pop("out_of_terrain_bounds", None)
      # Match Go1/Go2 rough play: sample each patch independently from the
      # fourteen terrain types, with a random difficulty on a 5x5 grid.
      terrain.terrain_generator.num_rows = 5
      terrain.terrain_generator.num_cols = 5
      terrain.terrain_generator.border_width = 10.0
      # Pick the new tile before reset_base reads the environment origin.
      cfg.events = {
        "randomize_terrain": EventTermCfg(func=mdp.randomize_terrain, mode="reset"),
        **cfg.events,
      }
    if play:
      terrain.max_init_terrain_level = None
    configure_rough_terrain(terrain, play=play)
    terrain_scan.frame = ObjRef(type="body", name="base_link", entity="robot")
    cfg.scene.sensors += (terrain_scan,)
    cfg.observations["critic"].terms["height_scan"] = ObservationTermCfg(
      func=mdp.height_scan, params={"sensor_name": "terrain_scan"},
      scale=1 / terrain_scan.max_distance,
    )
    cfg.curriculum = (
      {} if play
      else {
        "terrain_levels": CurriculumTermCfg(
          func=terrain_levels_from_tracking,
          params={
            "command_name": "twist",
            "reward_name": "track_linear_velocity",
            "promote_threshold": 0.8,
            "demote_threshold": 0.5,
            "minimum_command_speed": 0.1,
          },
        ),
        "terrain_mix": CurriculumTermCfg(
          func=terrain_mix_curriculum, params={"stages": FLAT_MIX_STAGES},
        ),
      }
    )
  else:
    cfg.scene.terrain = TerrainEntityCfg(terrain_type="plane")
    cfg.terminations.pop("out_of_terrain_bounds")
    cfg.curriculum = {} if play else {"command_vel": command_curriculum()}
  cfg.commands["twist"] = As2wVelocityCommandCfg(
    entity_name="robot",
    debug_vis=play,
    resampling_time_range=COMMAND_RESAMPLING_S if rough else (3., 8.),
    rel_standing_envs=0.02 if rough else 0.1,
    rel_forward_envs=0.0 if rough else 0.2,
    rel_heading_envs=0.,
    ranges=As2wVelocityCommandCfg.Ranges(
      lin_vel_x=(-1., 1.) if rough else (-1.5, 1.5),
      lin_vel_y=(-1., 1.), ang_vel_z=(-1., 1.),
    ),
  )
  return cfg


TASK_ID = "Mjlab-Velocity-Flat-Unitree-As2W"
runner = unitree_go1_ppo_runner_cfg()
runner.experiment_name = "as2w_flat_velocity"
runner.clip_actions = 100.0
