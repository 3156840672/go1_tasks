"""The standalone Go2 Rough task uses the original MJLab velocity rewards."""

import math

from mjlab.tasks.registry import load_env_cfg
from mjlab.tasks.velocity import mdp

from go2_tasks import TASK_IDS


def test_rough_reward_configuration():
  expected = {
    "track_linear_velocity": 4.0,
    "track_angular_velocity": 3.0,
    "upright": 1.0,
    "pose": 1.0,
    "body_ang_vel": 0.0,
    "angular_momentum": 0.0,
    "dof_pos_limits": -1.0,
    "action_rate_l2": -0.2,
    "air_time": 0.0,
    "foot_clearance": -0.1,
    "foot_swing_height": 0.0,
    "foot_slip": -0.1,
    "soft_landing": -1e-5,
    "self_collisions": -0.1,
    "shank_collision": -0.1,
    "trunk_head_collision": -0.1,
  }
  for play in (False, True):
    cfg = load_env_cfg(TASK_IDS["rough"], play=play)
    assert {k: v.weight for k, v in cfg.rewards.items()} == expected
    linear = cfg.rewards["track_linear_velocity"]
    angular = cfg.rewards["track_angular_velocity"]
    assert linear.func is mdp.track_linear_velocity
    assert angular.func is mdp.track_angular_velocity
    assert linear.params["std"] == 0.5
    assert angular.params["std"] == math.sqrt(0.5)
