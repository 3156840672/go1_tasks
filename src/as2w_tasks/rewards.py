import torch
from mjlab.tasks.velocity import mdp as velocity_mdp
from mjlab.tasks.velocity.mdp import illegal_contact
from .robot import WHEELS


def leg_mechanical_power(env, asset_cfg):
  data = env.scene[asset_cfg.name].data
  ids = asset_cfg.joint_ids
  return (data.qfrc_actuator[:, ids] * data.joint_vel[:, ids]).abs().sum(dim=1)


def four_wheel_support(env):
  # Net wheel-ground forces are expressed in world coordinates.
  vertical_load = env.scene["wheel_ground"].data.force[..., 2].abs()
  return (vertical_load > 10.0).all(dim=1).float()


def base_lin_vel_z_l2(env):
  return torch.square(env.scene["robot"].data.root_link_lin_vel_b[:, 2])


def base_height(env):
  return env.scene["robot"].data.root_link_pos_w[:, 2]


def base_tilt_deg(env):
  gravity_b = env.scene["robot"].data.projected_gravity_b
  cosine = torch.clamp(-gravity_b[:, 2], -1., 1.)
  return torch.rad2deg(torch.acos(cosine))


def wheel_contact_forces(env, sensor_name="wheel_ground", force_range=(0., 50.)):
  """Normalized wheel contact forces, the Go2W-HIM privileged contact block."""
  forces = env.scene[sensor_name].data.force
  low, high = force_range
  scale = 2.0 / (high - low)
  shift = 0.5 * (high + low)
  return torch.clamp((forces - shift) * scale, -5., 5.).flatten(1)


def track_lateral_velocity(env, command_name, std):
  data = env.scene["robot"].data
  command = env.command_manager.get_command(command_name)
  error = (command[:, 1] - data.root_link_lin_vel_b[:, 1]).square()
  upright = (-data.projected_gravity_b[:, 2] / 0.7).clamp(0.0, 1.0)
  return torch.exp(-error / std**2) * upright


def lateral_gated_illegal_contact(
  env, sensor_name, force_threshold=10.0, command_name="twist",
  lateral_threshold=0.1, lateral_scale=0.2,
):
  contact = illegal_contact(env, sensor_name, force_threshold).float()
  vy = env.command_manager.get_command(command_name)[:, 1].abs()
  factor = torch.where(
    vy > lateral_threshold,
    torch.full_like(vy, lateral_scale),
    torch.ones_like(vy),
  )
  return contact * factor


class LateralGatedPosture(velocity_mdp.variable_posture):
  """Pose reward with a reduced weight while a lateral command is active."""

  def __call__(
    self, env, std_standing, std_walking, std_running, asset_cfg, command_name,
    walking_threshold=0.5, running_threshold=1.5,
    lateral_threshold=0.1, lateral_scale=0.3,
  ):
    base = super().__call__(
      env, std_standing, std_walking, std_running, asset_cfg, command_name,
      walking_threshold, running_threshold,
    )
    vy = env.command_manager.get_command(command_name)[:, 1].abs()
    factor = torch.where(
      vy > lateral_threshold,
      torch.full_like(vy, lateral_scale),
      torch.ones_like(vy),
    )
    return base * factor


def track_planar_velocity(env, command_name, std):
  data = env.scene["robot"].data
  command = env.command_manager.get_command(command_name)
  error = (command[:, :2] - data.root_link_lin_vel_b[:, :2]).square().sum(dim=1)
  upright = (-data.projected_gravity_b[:, 2] / 0.7).clamp(0.0, 1.0)
  return torch.exp(-error / std**2) * upright


def track_yaw_velocity(env, command_name, std):
  data = env.scene["robot"].data
  command = env.command_manager.get_command(command_name)
  error = (command[:, 2] - data.root_link_ang_vel_b[:, 2]).square()
  upright = (-data.projected_gravity_b[:, 2] / 0.7).clamp(0.0, 1.0)
  return torch.exp(-error / std**2) * upright



def wheel_support_at_rest(env, command_name):
  command = env.command_manager.get_command(command_name)
  vertical_load = env.scene["wheel_ground"].data.force[..., 2].abs()
  return (vertical_load > 10.0).sum(dim=1) * (command.norm(dim=1) < 0.1)


def wheel_impact(env, force_threshold):
  forces = env.scene["wheel_ground"].data.force.norm(dim=-1)
  return (forces - force_threshold).clamp_min(0.0).sum(dim=1)


def straight_leg_symmetry(env, asset_cfg, command_name):
  data = env.scene[asset_cfg.name].data
  # The selector follows FL, FR, RL, RR, with hip/thigh/calf per leg.
  legs = data.joint_pos[:, asset_cfg.joint_ids].reshape(env.num_envs, 4, 3)
  diagonal_error = (legs[:, :2] - legs[:, [3, 2]]).square().sum(dim=(1, 2))
  command = env.command_manager.get_command(command_name)
  straight = (command[:, 1:].abs() < 0.05).all(dim=1)
  return 0.5 * diagonal_error * straight


def _upright(env):
  return (-env.scene["robot"].data.projected_gravity_b[:, 2] / 0.7).clamp(0., 1.)


def upward_normalized(env):
  """RobotLab's orientation reward, normalized to peak at one (inverted=0)."""
  gz = env.scene["robot"].data.projected_gravity_b[:, 2]
  return ((1.0 - gz.clamp(-1.0, 1.0)) * 0.5).square()


def motion_at_rest(env, command_name, asset_cfg, kind, command_threshold=0.1):
  """Penalize actual motion at zero command without demanding a fixed stance."""
  data = env.scene[asset_cfg.name].data
  command = env.command_manager.get_command(command_name)
  still = command.norm(dim=1) < command_threshold
  if kind == "planar":
    motion = data.root_link_lin_vel_b[:, :2].square().sum(1)
  elif kind == "yaw":
    motion = data.root_link_ang_vel_b[:, 2].square()
  elif kind == "wheel":
    motion = data.joint_vel[:, asset_cfg.joint_ids].square().sum(1)
  else:
    raise ValueError(f"Unknown rest motion: {kind}")
  # Deliberately not upright-gated: falling over cannot hide this penalty.
  return motion * still


def joint_pos_rel_without_wheel(env, wheel_joint_names=WHEELS):
  """16 joint-position errors with the four continuous wheel angles zeroed."""
  data = env.scene["robot"].data
  names = env.scene["robot"].joint_names
  q = data.joint_pos - data.default_joint_pos
  idx = [names.index(n) for n in wheel_joint_names if n in names]
  q = q.clone()
  q[:, idx] = 0.0
  return q


def track_lin_vel_xy_exp(env, std, command_name, std_y=None):
  data = env.scene["robot"].data
  command = env.command_manager.get_command(command_name)
  error = (command[:, :2] - data.root_link_lin_vel_b[:, :2]).square()
  lateral_std = std if std_y is None else std_y
  normalized_error = error[:, 0] / std**2 + error[:, 1] / lateral_std**2
  return torch.exp(-normalized_error) * _upright(env)


def track_ang_vel_z_exp(env, std, command_name):
  data = env.scene["robot"].data
  command = env.command_manager.get_command(command_name)
  error = (command[:, 2] - data.root_link_ang_vel_b[:, 2]).square()
  return torch.exp(-error / std**2) * _upright(env)


def lin_vel_z_l2(env):
  return env.scene["robot"].data.root_link_lin_vel_b[:, 2].square() * _upright(env)


def ang_vel_xy_l2(env):
  w = env.scene["robot"].data.root_link_ang_vel_b[:, :2]
  return w.square().sum(1) * _upright(env)


def joint_deviation_l1(env, asset_cfg):
  data = env.scene[asset_cfg.name].data
  err = data.joint_pos[:, asset_cfg.joint_ids] - data.default_joint_pos[:, asset_cfg.joint_ids]
  return err.abs().sum(1)


def stand_still(env, command_name, asset_cfg, command_threshold=0.1):
  command = env.command_manager.get_command(command_name)
  still = torch.linalg.vector_norm(command, dim=1) < command_threshold
  return joint_deviation_l1(env, asset_cfg) * still * _upright(env)


def joint_pos_penalty(
  env, command_name, asset_cfg, stand_still_scale=5.0,
  velocity_threshold=0.5, command_threshold=0.1,
  lateral_scale=1.0, lateral_threshold=0.1,
):
  data = env.scene[asset_cfg.name].data
  command = env.command_manager.get_command(command_name)
  cmd = torch.linalg.vector_norm(command, dim=1)
  body_vel = torch.linalg.vector_norm(data.root_link_lin_vel_b[:, :2], dim=1)
  err = (
    data.joint_pos[:, asset_cfg.joint_ids]
    - data.default_joint_pos[:, asset_cfg.joint_ids]
  )
  running = torch.linalg.vector_norm(err, dim=1)
  scale = torch.where(
    (cmd > command_threshold) | (body_vel > velocity_threshold),
    torch.ones_like(running), torch.full_like(running, stand_still_scale),
  )
  scale = scale * torch.where(
    command[:, 1].abs() >= lateral_threshold, lateral_scale, 1.0,
  )
  return running * scale * _upright(env)


def joint_mirror(env, asset_cfg, mirror_joints):
  asset = env.scene[asset_cfg.name]
  cache = getattr(env, "_as2w_mirror_cache", None)
  if cache is None:
    cache = [
      [asset.find_joints(pair[0])[0], asset.find_joints(pair[1])[0]]
      for pair in mirror_joints
    ]
    env._as2w_mirror_cache = cache
  reward = torch.zeros(env.num_envs, device=env.device)
  for left, right in cache:
    diff = asset.data.joint_pos[:, left] - asset.data.joint_pos[:, right]
    reward += diff.square().sum(-1)
  reward = reward / max(len(cache), 1) * _upright(env)
  return reward


def undesired_contacts(env, sensor_name, threshold=1.0):
  data = env.scene[sensor_name].data
  forces = data.force_history if data.force_history is not None else data.force.unsqueeze(2)
  contact = (torch.linalg.vector_norm(forces, dim=-1) > threshold).any(dim=-1)
  return contact.float().sum(1) * _upright(env)


def contact_forces(env, sensor_name, threshold=100.0):
  force = torch.linalg.vector_norm(env.scene[sensor_name].data.force, dim=-1)
  return torch.clamp(force - threshold, min=0.).sum(1) * _upright(env)


def feet_contact_without_cmd(env, command_name, sensor_name="wheel_ground"):
  force = env.scene[sensor_name].data.force[..., 2].abs()
  contact = (force > 10.).sum(1).float()
  command = env.command_manager.get_command(command_name)
  still = torch.linalg.vector_norm(command, dim=1) < 0.1
  return contact * still * _upright(env)


def joint_power(env, asset_cfg):
  data = env.scene[asset_cfg.name].data
  ids = asset_cfg.joint_ids
  return (data.qfrc_actuator[:, ids] * data.joint_vel[:, ids]).abs().sum(1)
