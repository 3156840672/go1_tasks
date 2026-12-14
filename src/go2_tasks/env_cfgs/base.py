"""Go2 robot profile and velocity environments derived from Go1."""

from __future__ import annotations

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.envs.mdp.dr import pseudo_inertia
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactMatch, ObjRef, RayCastSensorCfg

from go1_tasks.env_cfgs import (
  unitree_go1_cts_env_cfg,
  unitree_go1_flat_env_cfg,
  unitree_go1_mob_env_cfg,
  unitree_go1_rough_env_cfg,
)

from ..robots.go2 import (
  BASE_BODY_NAME,
  BASE_GEOM_NAMES,
  CALF_GEOM_NAMES,
  FOOT_GEOM_NAMES,
  GO2_ACTION_SCALE,
  JOINT_NAMES,
  THIGH_GEOM_NAMES,
  get_go2_robot_cfg,
)
from ..terrains import add_blind_rough_terrains

GO2_DR_BODY_NAMES = (BASE_BODY_NAME, ".*_hip", ".*_thigh", ".*_calf")


def _replace_contact_match(sensor, *, primary=None, secondary=None) -> None:
  if primary is not None:
    sensor.primary = primary
  if secondary is not None:
    sensor.secondary = secondary


def _apply_go2_profile(cfg: ManagerBasedRlEnvCfg) -> ManagerBasedRlEnvCfg:
  """Replace Go1-specific entity and semantic names with the Go2 profile."""
  cfg.scene.entities["robot"] = get_go2_robot_cfg()
  cfg.viewer.body_name = BASE_BODY_NAME

  for sensor in cfg.scene.sensors or ():
    if sensor.name == "terrain_scan":
      assert isinstance(sensor, RayCastSensorCfg)
      assert isinstance(sensor.frame, ObjRef)
      sensor.frame.name = BASE_BODY_NAME
    elif sensor.name == "feet_ground_contact":
      _replace_contact_match(
        sensor,
        primary=ContactMatch(
          mode="geom", pattern=FOOT_GEOM_NAMES, entity="robot"
        ),
      )
    elif sensor.name == "self_collision":
      match = ContactMatch(mode="subtree", pattern=BASE_BODY_NAME, entity="robot")
      _replace_contact_match(sensor, primary=match, secondary=match)
    elif sensor.name == "thigh_ground_touch":
      _replace_contact_match(
        sensor,
        primary=ContactMatch(
          mode="geom", pattern=THIGH_GEOM_NAMES, entity="robot"
        ),
      )
    elif sensor.name == "shank_ground_touch":
      _replace_contact_match(
        sensor,
        primary=ContactMatch(
          mode="geom", pattern=CALF_GEOM_NAMES, entity="robot"
        ),
      )
    elif sensor.name == "trunk_ground_touch":
      _replace_contact_match(
        sensor,
        primary=ContactMatch(
          mode="geom", pattern=BASE_GEOM_NAMES, entity="robot"
        ),
      )
    elif sensor.name == "limb_ground_contact":
      _replace_contact_match(
        sensor,
        primary=ContactMatch(
          mode="geom",
          pattern=THIGH_GEOM_NAMES + CALF_GEOM_NAMES,
          entity="robot",
        ),
      )

  for name in ("foot_friction_slide", "foot_friction_spin", "foot_friction_roll"):
    if name in cfg.events:
      cfg.events[name].params["asset_cfg"] = SceneEntityCfg(
        "robot", geom_names=FOOT_GEOM_NAMES
      )
  if "base_com" in cfg.events:
    cfg.events["base_com"].params["asset_cfg"].body_names = (BASE_BODY_NAME,)
  if "cts_payload" in cfg.events:
    cfg.events["cts_payload"].params["asset_cfg"].body_names = (BASE_BODY_NAME,)

  # Go2 keeps the foot links massless (their mass is folded into the calf
  # inertial). Pseudo-inertia randomization on a zero-mass body is singular and
  # yields NaNs, so randomize only bodies with positive mass.
  for event in cfg.events.values():
    if event.func is pseudo_inertia:
      event.params["asset_cfg"].body_names = GO2_DR_BODY_NAMES

  for name in ("upright", "body_ang_vel"):
    if name in cfg.rewards and "asset_cfg" in cfg.rewards[name].params:
      cfg.rewards[name].params["asset_cfg"].body_names = (BASE_BODY_NAME,)
  if "feet_regulation" in cfg.rewards:
    cfg.rewards["feet_regulation"].params["desired_body_height"] = 0.38
    cfg.rewards["feet_regulation"].params["foot_radius"] = 0.022

  action = cfg.actions["joint_pos"]
  assert isinstance(action, JointPositionActionCfg)
  action.actuator_names = JOINT_NAMES
  action.preserve_order = True
  action.scale = GO2_ACTION_SCALE

  # Policy I/O follows the Unitree/RobotLab deployment order FR, FL, RR, RL,
  # independent of the body declaration order in the source MJCF.
  for group in cfg.observations.values():
    for term_name in ("joint_pos", "joint_vel"):
      if term_name in group.terms:
        group.terms[term_name].params["asset_cfg"] = SceneEntityCfg(
          "robot", joint_names=JOINT_NAMES, preserve_order=True
        )
  return cfg


def unitree_go2_rough_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Create the blind Unitree Go2 rough-terrain velocity task.

  The deployable actor sees the 45-D proprioceptive vector only: no base linear
  velocity and no 187-D terrain scan, so it transfers without a perception
  stack and has the same layout as the AMP actor.  The critic keeps both, which
  makes this asymmetric PPO.  The terrain mix is the blind one, whose obstacles
  are crossable from foot contact alone; see ``go2_tasks.terrains``.
  """
  cfg = add_blind_rough_terrains(
    _apply_go2_profile(unitree_go1_rough_env_cfg(play=play))
  )
  actor = cfg.observations["actor"]
  actor.terms.pop("base_lin_vel")
  actor.terms.pop("height_scan")
  actor.history_length = 1
  return cfg


def unitree_go2_flat_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Create the Unitree Go2 flat-terrain velocity task."""
  return _apply_go2_profile(unitree_go1_flat_env_cfg(play=play))


def unitree_go2_mob_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Create the behavior-conditioned Go2 locomotion task."""
  return _apply_go2_profile(unitree_go1_mob_env_cfg(play=play))


def unitree_go2_cts_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Create the concurrent teacher-student Go2 task."""
  cfg = _apply_go2_profile(unitree_go1_cts_env_cfg(play=play))
  if not play:
    # The Go1 config sets this on its actuators, but the Go2 profile replaces
    # the articulation, so re-apply the CTS actuator delay to the Go2 motors.
    robot_cfg = cfg.scene.entities["robot"]
    assert robot_cfg.articulation is not None
    for actuator in robot_cfg.articulation.actuators:
      actuator.delay_max_lag = 4
  return cfg
