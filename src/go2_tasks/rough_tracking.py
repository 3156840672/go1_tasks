"""Body-frame command coverage for Go2 Rough."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from mjlab.tasks.velocity.mdp.velocity_command import (
  UniformVelocityCommand,
  UniformVelocityCommandCfg,
)


@dataclass(kw_only=True)
class RoughCommandCfg(UniformVelocityCommandCfg):
  rel_backward_envs: float = 0.10
  rel_lateral_envs: float = 0.20
  rel_turning_envs: float = 0.15

  def build(self, env) -> RoughCommand:
    shares = (self.rel_standing_envs, self.rel_forward_envs, self.rel_backward_envs,
              self.rel_lateral_envs, self.rel_turning_envs)
    if min(shares) < 0 or sum(shares) > 1:
      raise ValueError("Go2 Rough command fractions must be nonnegative and sum to <= 1")
    for bounds in (self.ranges.lin_vel_x, self.ranges.lin_vel_y, self.ranges.ang_vel_z):
      if bounds[0] > -0.2 or bounds[1] < 0.2:
        raise ValueError("Single-axis sampling requires both signs up to 0.2")
    return RoughCommand(self, env)


class RoughCommand(UniformVelocityCommand):
  cfg: RoughCommandCfg

  def _resample_command(self, env_ids: torch.Tensor) -> None:
    # Draw disjoint modes. Only mixed commands may use heading feedback.
    c = self.cfg
    r = c.ranges
    u = torch.rand(len(env_ids), device=self.device)
    stop = c.rel_standing_envs
    forward = stop + c.rel_forward_envs
    backward = forward + c.rel_backward_envs
    lateral = backward + c.rel_lateral_envs
    turn = lateral + c.rel_turning_envs
    mixed = u >= turn
    self.is_standing_env[env_ids] = u < stop
    self.is_forward_env[env_ids] = (u >= stop) & (u < forward)
    self.is_world_env[env_ids] = False
    if c.heading_command:
      assert r.heading is not None
      self.heading_target[env_ids] = torch.empty_like(u).uniform_(*r.heading)
      self.is_heading_env[env_ids] = mixed & (torch.rand_like(u) < c.rel_heading_envs)

    x = torch.empty_like(u).uniform_(*r.lin_vel_x)
    y = torch.empty_like(u).uniform_(*r.lin_vel_y)
    yaw = torch.empty_like(u).uniform_(*r.ang_vel_z)
    # Robot Lab zeros small planar commands. Keep explicit single-axis
    # samples active even when the underlying uniform draw is near zero.
    planar = mixed & (x.square() + y.square() > 0.2**2)

    def signed_sample(bounds):
      # Uniform in each direction, without a spike at the minimum magnitude.
      t = torch.rand_like(u) * 2 - 1
      return torch.where(
        t >= 0, 0.2 + t * (bounds[1] - 0.2), -0.2 + t * (-bounds[0] - 0.2)
      )

    vx = torch.where(planar, x, 0.0)
    vx = torch.where(
      (u >= stop) & (u < forward), torch.empty_like(u).uniform_(0.2, r.lin_vel_x[1]), vx
    )
    vx = torch.where(
      (u >= forward) & (u < backward), torch.empty_like(u).uniform_(r.lin_vel_x[0], -0.2), vx
    )
    vy = torch.where(planar, y, 0.0)
    vy = torch.where((u >= backward) & (u < lateral), signed_sample(r.lin_vel_y), vy)
    wz = torch.where(mixed, yaw, 0.0)
    wz = torch.where((u >= lateral) & (u < turn), signed_sample(r.ang_vel_z), wz)
    command = torch.stack((vx, vy, wz), dim=1)
    self.vel_command_b[env_ids] = command
    self.vel_command_w[env_ids] = command
