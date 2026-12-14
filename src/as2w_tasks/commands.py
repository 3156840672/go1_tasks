"""Body-frame velocity commands for flat wheel-legged locomotion."""

from dataclasses import dataclass

import torch
from mjlab.tasks.velocity.mdp.velocity_command import (
  UniformVelocityCommand, UniformVelocityCommandCfg,
)


class As2wVelocityCommand(UniformVelocityCommand):
  def _resample_command(self, env_ids: torch.Tensor) -> None:
    super()._resample_command(env_ids)
    # Keep the parent's standing, forward, heading and world-frame modes intact.
    eligible = env_ids[~(
      self.is_standing_env[env_ids] | self.is_forward_env[env_ids]
      | self.is_world_env[env_ids] | self.is_heading_env[env_ids]
    )]
    mode = torch.rand(len(eligible), device=self.device)
    turning = eligible[(mode >= 0.25) & (mode < 0.5)]
    if self.cfg.ranges.lin_vel_y != (0.0, 0.0):
      lateral = eligible[mode < 0.25]
      self.vel_command_b[lateral, 0] = 0.0
      self.vel_command_b[lateral, 2] = 0.0
    self.vel_command_b[turning, :2] = 0.0


@dataclass(kw_only=True)
class As2wVelocityCommandCfg(UniformVelocityCommandCfg):
  def build(self, env) -> As2wVelocityCommand:
    return As2wVelocityCommand(self, env)


class RobotLabVelocityCommand(UniformVelocityCommand):
  """RobotLab-style command: heading control and small planar commands zeroed."""

  def _resample_command(self, env_ids: torch.Tensor) -> None:
    super()._resample_command(env_ids)
    planar = self.vel_command_b[env_ids, :2]
    keep = (torch.linalg.vector_norm(planar, dim=1) > 0.2).unsqueeze(1)
    self.vel_command_b[env_ids, :2] = planar * keep


@dataclass(kw_only=True)
class RobotLabVelocityCommandCfg(UniformVelocityCommandCfg):
  def build(self, env) -> RobotLabVelocityCommand:
    return RobotLabVelocityCommand(self, env)


class RoughVelocityCommand(UniformVelocityCommand):
  """Disjoint stop/lateral/longitudinal/turn/mixed samples in body coordinates."""

  def _resample_command(self, env_ids: torch.Tensor) -> None:
    super()._resample_command(env_ids)
    if not self.cfg.mode_sampling:
      return
    # Reassign on every resample, including mid-episode: moving -> stop is
    # learned without resetting the robot's physical velocity.
    mode = torch.rand(len(env_ids), device=self.device)
    stop_end = self.cfg.rel_standing_envs
    lateral_end = stop_end + self.cfg.rel_lateral_envs
    longitudinal_end = lateral_end + self.cfg.rel_longitudinal_envs
    turn_end = longitudinal_end + self.cfg.rel_turning_envs
    stop = mode < stop_end
    lateral = (mode >= stop_end) & (mode < lateral_end)
    longitudinal = (mode >= lateral_end) & (mode < longitudinal_end)
    turn = (mode >= longitudinal_end) & (mode < turn_end)
    self.is_standing_env[env_ids] = stop
    self.is_heading_env[env_ids] = False
    self.is_world_env[env_ids] = False
    self.is_forward_env[env_ids] = False
    command = self.vel_command_b[env_ids].clone()
    command[lateral, 0] = 0.0
    command[lateral, 2] = 0.0
    command[longitudinal, 1:] = 0.0
    command[turn, :2] = 0.0
    command[stop] = 0.0
    # Prevent nonzero, low-speed commands from entering the <0.1 rest-reward
    # gate. Preserve direction and all pure-axis modes. No 0.2 m/s dead zone.
    norm = command.norm(dim=1, keepdim=True)
    command *= (self.cfg.minimum_motion_command / norm.clamp_min(1e-6)).clamp_min(1.0)
    self.vel_command_b[env_ids] = command
    self.vel_command_w[env_ids] = command


@dataclass(kw_only=True)
class RoughVelocityCommandCfg(UniformVelocityCommandCfg):
  mode_sampling: bool = True
  rel_lateral_envs: float = 0.25
  rel_longitudinal_envs: float = 0.25
  rel_turning_envs: float = 0.15
  minimum_motion_command: float = 0.12

  def build(self, env) -> RoughVelocityCommand:
    proportions = (
      self.rel_standing_envs, self.rel_lateral_envs,
      self.rel_longitudinal_envs, self.rel_turning_envs,
    )
    if any(p < 0 for p in proportions) or sum(proportions) > 1.0:
      raise ValueError("Rough command proportions must be nonnegative and sum to <=1")
    return RoughVelocityCommand(self, env)
