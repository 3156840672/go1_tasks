from dataclasses import replace
import torch


def set_hfield_resolution(cfg, horizontal_scale=0.15):
  """Coarsen generated heightfields for MuJoCo's per-pair contact limit.

  mujoco_warp keeps at most 50 contacts (MJ_MAXCONPAIR) for one
  heightfield-convex geometry pair, then warns and drops the rest.  The
  As2-W body hull is about 0.5 m long, so a fallen robot lying on the default
  0.10 m heightfield can touch more than 50 grid cells.  A 0.15 m grid stays
  under the limit while keeping slopes and bumps usable.  Perlin noise stores
  its grid spacing in a separate ``resolution`` field, which is coarsened too.
  """
  terrain = cfg.scene.terrain
  if terrain is None or terrain.terrain_generator is None:
    raise ValueError("This task has no terrain generator")
  subs = terrain.terrain_generator.sub_terrains
  for name, sub in subs.items():
    updates = {}
    if hasattr(sub, "horizontal_scale"):
      updates["horizontal_scale"] = horizontal_scale
    # Perlin noise uses a separate ``resolution`` field for its grid spacing.
    if hasattr(sub, "resolution"):
      updates["resolution"] = horizontal_scale
    if updates:
      subs[name] = replace(sub, **updates)


def planar_distance_step(env):
  """Body-frame planar distance travelled during one control step."""
  velocity = env.scene["robot"].data.root_link_lin_vel_b[:, :2]
  return torch.linalg.vector_norm(velocity, dim=1) * env.step_dt


def commanded_distance_step(env, command_name):
  command = env.command_manager.get_command(command_name)
  return torch.linalg.vector_norm(command[:, :2], dim=1) * env.step_dt


def lateral_tracking_step(env, command_name, quantity, command_threshold=0.1):
  """Integrate lateral-only statistics; forward/standing samples are excluded."""
  command_y = env.command_manager.get_command(command_name)[:, 1]
  active = command_y.abs() >= command_threshold
  if quantity == "duration":
    value = torch.ones_like(command_y)
  elif quantity == "command":
    value = command_y.abs()
  elif quantity == "error":
    actual_y = env.scene["robot"].data.root_link_lin_vel_b[:, 1]
    value = (actual_y - command_y).abs()
  else:
    raise ValueError(f"Unknown lateral tracking quantity: {quantity}")
  return value * active * env.step_dt


def terrain_levels_from_path_tracking(
  env, env_ids, *, reward_name="track_lin_vel_xy_exp",
  promote_threshold=0.85, demote_threshold=0.50,
  minimum_command_distance=1.0, minimum_travel_distance=4.0,
  travel_ratio=None, minimum_episode_fraction=0.0,
  require_lateral_tracking=False, minimum_lateral_duration=2.0,
  lateral_promote_error_ratio=0.35, lateral_demote_error_ratio=0.65,
  lateral_promote_error_floor=0.05, lateral_demote_error_floor=0.10,
):
  """Advance on tracked path length, including trips that reverse direction."""
  terrain = env.scene.terrain
  assert terrain is not None and terrain.cfg.terrain_generator is not None
  reward_cfg = env.reward_manager.get_term_cfg(reward_name)
  duration = (env.episode_length_buf[env_ids] * env.step_dt).clamp_min(env.step_dt)
  tracking_quality = (
    env.reward_manager._episode_sums[reward_name][env_ids]
    / (reward_cfg.weight * duration)
  ).clamp(0.0, 1.0)
  travelled = env.metrics_manager._episode_sums["planar_distance"][env_ids]
  commanded = env.metrics_manager._episode_sums["commanded_distance"][env_ids]
  eligible = commanded >= minimum_command_distance
  required_distance = torch.full_like(commanded, minimum_travel_distance)
  if travel_ratio is not None:
    required_distance = torch.maximum(required_distance, commanded * travel_ratio)
  move_up = eligible & (travelled >= required_distance) & (
    tracking_quality >= promote_threshold
  )
  move_down = eligible & (tracking_quality < demote_threshold)
  move_down |= eligible & (travelled < commanded * demote_threshold)
  if minimum_episode_fraction > 0:
    survived = env.episode_length_buf[env_ids] >= (
      env.max_episode_length * minimum_episode_fraction
    )
    failed = env.termination_manager.terminated[env_ids]
    move_up &= survived & ~failed
    # Falls should demote even before enough commanded distance accumulated.
    move_down |= failed
  lateral_metrics = {}
  if require_lateral_tracking:
    sums = env.metrics_manager._episode_sums
    lateral_time = sums["lateral_duration"][env_ids]
    denominator = lateral_time.clamp_min(env.step_dt)
    lateral_error = sums["lateral_error_integral"][env_ids] / denominator
    lateral_command = sums["lateral_command_distance"][env_ids] / denominator
    sampled = lateral_time >= minimum_lateral_duration
    promote_limit = (lateral_command * lateral_promote_error_ratio).clamp_min(
      lateral_promote_error_floor
    )
    demote_limit = (lateral_command * lateral_demote_error_ratio).clamp_min(
      lateral_demote_error_floor
    )
    lateral_pass = sampled & (lateral_error <= promote_limit)
    # Forward-only success must not promote a policy that cannot move sideways.
    # No lateral samples hold the level; they are not counted as lateral failure.
    move_up &= lateral_pass
    move_down |= sampled & (lateral_error > demote_limit)
    count = sampled.float().sum().clamp_min(1.0)
    lateral_metrics = {
      "lateral_sample_fraction": sampled.float().mean(),
      "lateral_mae": (lateral_error * sampled).sum() / count,
      "lateral_command_mean": (lateral_command * sampled).sum() / count,
      "lateral_pass_fraction": lateral_pass.float().sum() / count,
    }
  move_down &= ~move_up
  terrain.update_env_origins(env_ids, move_up, move_down)

  levels = terrain.terrain_levels.float()
  result = {
    "mean": levels.mean(), "max": levels.max(),
    "tracking_quality": tracking_quality.mean(),
    "travelled_distance": travelled.mean(),
    "commanded_distance": commanded.mean(),
    "promote_fraction": move_up.float().mean(),
    "demote_fraction": move_down.float().mean(),
    **lateral_metrics,
  }
  origins = terrain.terrain_origins
  if origins is not None:
    names = list(terrain.cfg.terrain_generator.sub_terrains)
    if origins.shape[1] == len(names):
      for index, name in enumerate(names):
        mask = terrain.terrain_types == index
        if mask.any():
          result[name] = levels[mask].mean()
  return result
