"""DreamWaQ history and privileged critic observations."""

from __future__ import annotations

from copy import deepcopy

import torch
from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg
from mjlab.envs import mdp as envs_mdp
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg

from ..dreamwaq import HISTORY_STEPS as DREAMWAQ_HISTORY_STEPS
from .base import unitree_go2_rough_env_cfg


def _foot_sliding_friction(
  env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg
) -> torch.Tensor:
  robot = env.scene[asset_cfg.name]
  geom_ids = robot.data.indexing.geom_ids[asset_cfg.geom_ids]
  # The startup event shares one sliding coefficient across the four feet.
  return env.sim.model.geom_friction[:, geom_ids, 0].mean(dim=-1, keepdim=True)


def _base_com_offset(
  env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg
) -> torch.Tensor:
  robot = env.scene[asset_cfg.name]
  body_ids = robot.data.indexing.body_ids[asset_cfg.body_ids]
  nominal = env.sim.get_default_field("body_ipos")[body_ids]
  return (env.sim.model.body_ipos[:, body_ids] - nominal).flatten(1)


def unitree_go2_dreamwaq_env_cfg(
  play: bool = False, *, critic_foot_obs: bool = False
) -> ManagerBasedRlEnvCfg:
  """Go2 Rough physics and rewards with the DreamWaQ observation contract."""
  cfg = unitree_go2_rough_env_cfg(play=play)
  actor = cfg.observations["actor"]
  actor.history_length = DREAMWAQ_HISTORY_STEPS
  source = cfg.observations["critic"].terms
  cfg.observations["critic"] = ObservationGroupCfg(
    terms={
      **{name: deepcopy(source[name]) for name in actor.terms},
      "base_lin_vel": deepcopy(source["base_lin_vel"]),
      # Rough applies disturbances by changing velocity. Use body acceleration
      # as the critic's disturbance cue.
      "base_lin_acc": ObservationTermCfg(
        func=envs_mdp.builtin_sensor,
        params={"sensor_name": "robot/imu_lin_acc"},
      ),
      "height_scan": deepcopy(source["height_scan"]),
    },
    concatenate_terms=True,
    enable_corruption=False,
  )
  if critic_foot_obs:
    # Keep the true linear velocity at indices 45:48 for CENet and AdaBoot.
    foot_terms = ("foot_contact", "foot_height", "foot_contact_forces", "foot_air_time")
    cfg.observations["critic"].terms.update(
      {name: deepcopy(source[name]) for name in foot_terms}
    )
    cfg.observations["critic"].terms.update(
      foot_sliding_friction=ObservationTermCfg(
        func=_foot_sliding_friction,
        params={
          "asset_cfg": deepcopy(cfg.events["foot_friction_slide"].params["asset_cfg"])
        },
      ),
      base_com_offset=ObservationTermCfg(
        func=_base_com_offset,
        params={"asset_cfg": deepcopy(cfg.events["base_com"].params["asset_cfg"])},
      ),
    )
  return cfg
