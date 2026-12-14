"""Low-pass filtered, randomly delayed action terms for the As2-W.

The policy output is smoothed before scale/offset, matching the wheel-legged
mjlab recipe (legs 5 Hz, wheels 15 Hz) and reducing the sim-to-real gap. The
delay is training-only robustness; deployment applies the same low-pass filter
without the random delay.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from mjlab.envs.mdp.actions.actions import (
  JointPositionAction,
  JointPositionActionCfg,
  JointVelocityAction,
  JointVelocityActionCfg,
)

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


def _lowpass_weights(control_freq: float, cutoff_freq: float) -> tuple[float, float]:
  alpha = 1.0 - math.exp(-2.0 * math.pi * cutoff_freq / control_freq)
  return alpha, 1.0 - alpha


@dataclass(kw_only=True)
class JointPositionLowPassActionCfg(JointPositionActionCfg):
  control_frequency: float = 50.0
  cut_off_frequency: float = 5.0

  def build(self, env: ManagerBasedRlEnv) -> JointPositionLowPassAction:
    return JointPositionLowPassAction(self, env)


class JointPositionLowPassAction(JointPositionAction):
  def __init__(self, cfg: JointPositionLowPassActionCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg, env)
    self._weights = _lowpass_weights(cfg.control_frequency, cfg.cut_off_frequency)
    self._prev_raw = torch.zeros_like(self._raw_actions)

  def process_actions(self, actions: torch.Tensor):
    filtered = self._weights[0] * actions + self._weights[1] * self._prev_raw
    self._prev_raw[:] = actions
    super().process_actions(filtered)

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    self._prev_raw[env_ids] = 0.0
    super().reset(env_ids)


@dataclass(kw_only=True)
class JointVelocityLowPassActionCfg(JointVelocityActionCfg):
  control_frequency: float = 50.0
  cut_off_frequency: float = 15.0

  def build(self, env: ManagerBasedRlEnv) -> JointVelocityLowPassAction:
    return JointVelocityLowPassAction(self, env)


class JointVelocityLowPassAction(JointVelocityAction):
  def __init__(self, cfg: JointVelocityLowPassActionCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg, env)
    self._weights = _lowpass_weights(cfg.control_frequency, cfg.cut_off_frequency)
    self._prev_raw = torch.zeros_like(self._raw_actions)

  def process_actions(self, actions: torch.Tensor):
    filtered = self._weights[0] * actions + self._weights[1] * self._prev_raw
    self._prev_raw[:] = actions
    super().process_actions(filtered)

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    self._prev_raw[env_ids] = 0.0
    super().reset(env_ids)


@dataclass(kw_only=True)
class JointPositionDelayedLowPassActionCfg(JointPositionLowPassActionCfg):
  min_delay: int = 0
  max_delay: int = 2

  def build(self, env: ManagerBasedRlEnv) -> JointPositionDelayedLowPassAction:
    return JointPositionDelayedLowPassAction(self, env)


class JointPositionDelayedLowPassAction(JointPositionLowPassAction):
  def __init__(
    self, cfg: JointPositionDelayedLowPassActionCfg, env: ManagerBasedRlEnv,
  ):
    super().__init__(cfg, env)
    self.min_delay = cfg.min_delay
    self.max_delay = cfg.max_delay
    self._action_buffer = torch.zeros(
      self.max_delay + 1, self.num_envs, self.action_dim, device=self.device,
    )
    self._active_delays = torch.zeros(
      self.num_envs, dtype=torch.long, device=self.device,
    )
    self.reset_delays(torch.arange(self.num_envs, device=self.device))

  def reset_delays(self, env_ids: torch.Tensor) -> None:
    if self.min_delay == self.max_delay:
      self._active_delays[env_ids] = self.min_delay
    else:
      self._active_delays[env_ids] = torch.randint(
        self.min_delay, self.max_delay + 1, (len(env_ids),),
        dtype=torch.long, device=self.device,
      )

  def process_actions(self, actions: torch.Tensor):
    if self.max_delay > 0:
      self._action_buffer = torch.cat(
        [self._action_buffer[1:], actions.unsqueeze(0)], dim=0,
      )
    else:
      self._action_buffer[0] = actions
    indices = self.max_delay - self._active_delays
    delayed = self._action_buffer[
      indices, torch.arange(self.num_envs, device=self.device)
    ]
    filtered = self._weights[0] * delayed + self._weights[1] * self._prev_raw
    self._prev_raw[:] = delayed
    super(JointPositionLowPassAction, self).process_actions(filtered)

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    if env_ids is None:
      env_ids = torch.arange(self.num_envs, device=self.device)
    elif isinstance(env_ids, slice):
      env_ids = torch.arange(self.num_envs, device=self.device)[env_ids]
    self.reset_delays(env_ids)
    self._action_buffer[:, env_ids] = 0.0
    self._prev_raw[env_ids] = 0.0
    super().reset(env_ids)


@dataclass(kw_only=True)
class JointVelocityDelayedLowPassActionCfg(JointVelocityLowPassActionCfg):
  min_delay: int = 0
  max_delay: int = 2

  def build(self, env: ManagerBasedRlEnv) -> JointVelocityDelayedLowPassAction:
    return JointVelocityDelayedLowPassAction(self, env)


class JointVelocityDelayedLowPassAction(JointVelocityLowPassAction):
  def __init__(
    self, cfg: JointVelocityDelayedLowPassActionCfg, env: ManagerBasedRlEnv,
  ):
    super().__init__(cfg, env)
    self.min_delay = cfg.min_delay
    self.max_delay = cfg.max_delay
    self._action_buffer = torch.zeros(
      self.max_delay + 1, self.num_envs, self.action_dim, device=self.device,
    )
    self._active_delays = torch.zeros(
      self.num_envs, dtype=torch.long, device=self.device,
    )
    self.reset_delays(torch.arange(self.num_envs, device=self.device))

  def reset_delays(self, env_ids: torch.Tensor) -> None:
    if self.min_delay == self.max_delay:
      self._active_delays[env_ids] = self.min_delay
    else:
      self._active_delays[env_ids] = torch.randint(
        self.min_delay, self.max_delay + 1, (len(env_ids),),
        dtype=torch.long, device=self.device,
      )

  def process_actions(self, actions: torch.Tensor):
    if self.max_delay > 0:
      self._action_buffer = torch.cat(
        [self._action_buffer[1:], actions.unsqueeze(0)], dim=0,
      )
    else:
      self._action_buffer[0] = actions
    indices = self.max_delay - self._active_delays
    delayed = self._action_buffer[
      indices, torch.arange(self.num_envs, device=self.device)
    ]
    filtered = self._weights[0] * delayed + self._weights[1] * self._prev_raw
    self._prev_raw[:] = delayed
    super(JointVelocityLowPassAction, self).process_actions(filtered)

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    if env_ids is None:
      env_ids = torch.arange(self.num_envs, device=self.device)
    elif isinstance(env_ids, slice):
      env_ids = torch.arange(self.num_envs, device=self.device)[env_ids]
    self.reset_delays(env_ids)
    self._action_buffer[:, env_ids] = 0.0
    self._prev_raw[env_ids] = 0.0
    super().reset(env_ids)
