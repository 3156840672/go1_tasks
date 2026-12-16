"""Headless evaluation of a registered velocity checkpoint in its own task env.

Unlike ``sim2sim/go2_sim.py`` this uses the training environment (same MJCF,
terrain generator, observation pipeline and command distribution), so it
reports in-distribution tracking quality. Commands are sampled by the env
exactly as during training; reset steps are excluded from the averages.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict

import torch

from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls


def pin_terrain_level(env_cfg, level: int, num_levels: int) -> None:
  """Build one representative curriculum row and keep resets on that row."""
  terrain = env_cfg.scene.terrain
  if terrain is None or terrain.terrain_generator is None:
    raise ValueError("This task has no terrain generator")
  generator = terrain.terrain_generator
  if not 0 <= level < num_levels:
    raise ValueError(f"--terrain-level must be in 0..{num_levels - 1}")
  low, high = generator.difficulty_range
  difficulty = low + (high - low) * level / max(num_levels - 1, 1)
  generator.num_rows = 1
  generator.difficulty_range = (difficulty, difficulty)
  generator.curriculum = True
  terrain.max_init_terrain_level = 0
  env_cfg.events.pop("randomize_terrain", None)
  env_cfg.curriculum.pop("terrain_levels", None)


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--task", default="Go2-Velocity-HIM")
  parser.add_argument("--checkpoint", required=True)
  parser.add_argument("--num-envs", type=int, default=32)
  parser.add_argument("--steps", type=int, default=300)
  parser.add_argument("--warmup-steps", type=int, default=0)
  disturbances = parser.add_mutually_exclusive_group()
  disturbances.add_argument(
    "--no-disturbances", action="store_true",
    help="Disable pushes and external wrenches and start with zero base velocity.",
  )
  disturbances.add_argument(
    "--with-disturbances", action="store_true",
    help="Enable the training pushes and external wrenches during evaluation.",
  )
  parser.add_argument("--device", default="cuda:0")
  parser.add_argument("--seed", type=int, default=None, help="Fix terrain and reset sampling.")
  parser.add_argument(
    "--command",
    nargs=3,
    type=float,
    metavar=("VX", "VY", "WZ"),
    default=None,
    help="Hold a fixed command instead of sampling from the task distribution.",
  )
  parser.add_argument(
    "--terrain-level",
    type=int,
    default=None,
    help="Pin every env to this terrain level (disables the terrain curriculum).",
  )
  args = parser.parse_args()
  if args.warmup_steps < 0 or args.steps <= 0:
    parser.error("--warmup-steps must be nonnegative and --steps must be positive")

  env_cfg = load_env_cfg(args.task, play=True)
  env_cfg.scene.num_envs = args.num_envs
  is_as2w_rough = args.task.startswith("Mjlab-Velocity-Rough-Unitree-As2W")
  if is_as2w_rough:
    for sensor in env_cfg.scene.sensors:
      if sensor.name == "wheel_ground" and "found" not in sensor.fields:
        sensor.fields = (*sensor.fields, "found")
  if args.with_disturbances:
    training_events = load_env_cfg(args.task).events
    if is_as2w_rough and not {"push_robot", "base_wrench"}.intersection(training_events):
      # Ordinary Rough disables both disturbances during training.
      # Keep this explicit stress-test switch restoring the reference forces.
      from as2w_tasks import make_robotlab_rough_env
      training_events = make_robotlab_rough_env(baseline=False).events
    for key in ("push_robot", "base_wrench"):
      if key in training_events:
        env_cfg.events[key] = training_events[key]
  if args.no_disturbances:
    for key in ("push_robot", "base_wrench"):
      env_cfg.events.pop(key, None)
    if "reset_base" in env_cfg.events:
      env_cfg.events["reset_base"].params["velocity_range"] = {}
  if args.seed is not None:
    env_cfg.seed = args.seed
    terrain = env_cfg.scene.terrain
    if terrain is not None and terrain.terrain_generator is not None:
      terrain.terrain_generator.seed = args.seed
  # Play configs keep the training contact allocation; evaluation on a fresh
  # random terrain can exceed it.
  if getattr(env_cfg.sim, "nconmax", None) is not None:
    env_cfg.sim.nconmax = max(int(env_cfg.sim.nconmax), 256)
  if args.terrain_level is not None:
    try:
      training_terrain = load_env_cfg(args.task).scene.terrain
      if training_terrain is None or training_terrain.terrain_generator is None:
        raise ValueError("This task has no terrain generator")
      pin_terrain_level(
        env_cfg, args.terrain_level, training_terrain.terrain_generator.num_rows
      )
    except ValueError as exc:
      parser.error(str(exc))

  if args.command is not None:
    # Set the sampler before initialisation so every observed frame, including
    # the first one after an auto-reset, contains the chosen command.
    vx, vy, wz = args.command
    command_cfg = env_cfg.commands["twist"]
    if hasattr(command_cfg, "mode_sampling"):
      command_cfg.mode_sampling = False
    command_cfg.heading_command = False
    command_cfg.ranges.heading = None
    command_cfg.ranges.lin_vel_x = (vx, vx)
    command_cfg.ranges.lin_vel_y = (vy, vy)
    command_cfg.ranges.ang_vel_z = (wz, wz)
    command_cfg.rel_standing_envs = 0.0
    command_cfg.rel_forward_envs = 0.0
    command_cfg.rel_world_envs = 0.0
    if hasattr(command_cfg, "rel_turning_envs"):
      command_cfg.rel_turning_envs = 0.0
    command_cfg.resampling_time_range = (1e9, 1e9)

  agent_cfg = load_rl_cfg(args.task)
  env = RslRlVecEnvWrapper(
    ManagerBasedRlEnv(cfg=env_cfg, device=args.device),
    clip_actions=agent_cfg.clip_actions,
  )
  runner_cls = load_runner_cls(args.task) or MjlabOnPolicyRunner
  runner = runner_cls(env, asdict(agent_cfg), None, args.device)
  runner.load(args.checkpoint, map_location=args.device, load_cfg={"actor": True})
  policy = runner.get_inference_policy(device=args.device)

  obs = env.get_observations().to(args.device)
  errors_xy, errors_yaw, speeds, heights, falls, steps = [], [], [], [], 0, 0
  commands_xy, velocities_xy, absolute_errors_xy = [], [], []
  leg_action_changes, leg_joint_speeds = [], []
  previous_leg_action = None
  previous_wheel_contact = None
  wheel_touchdowns = 0
  sustained_wheel_touchdowns = None
  lifted_wheel_touchdowns = None
  last_wheel_contact_height = None
  peak_wheel_height = None
  wheel_contact_samples = 0
  wheel_contact_count = 0
  wheel_air_steps = None
  leg_joint_ids = None
  if is_as2w_rough:
    from as2w_tasks.robot import LEG_JOINTS
    robot = env.unwrapped.scene["robot"]
    wheel_sensor = env.unwrapped.scene["wheel_ground"]
    leg_joint_ids = robot.find_joints(LEG_JOINTS)[0]
    wheel_body_ids = [
      robot.body_names.index(name.split("/")[-1]) for name in wheel_sensor.primary_names
    ]
  command_levels = []
  with torch.inference_mode():
    for step in range(args.steps + args.warmup_steps):
      actions = policy(obs)
      obs, _, dones, _ = env.step(actions.to(env.device))
      obs = obs.to(args.device)
      if step < args.warmup_steps:
        continue
      if previous_leg_action is not None:
        leg_action_changes.append((actions[:, :12] - previous_leg_action).abs().mean())
      previous_leg_action = actions[:, :12].clone()
      done = dones.reshape(-1) > 0
      command = env.unwrapped.command_manager.get_command("twist")
      velocity = env.unwrapped.scene["robot"].data.root_link_lin_vel_b
      angular_velocity = env.unwrapped.scene["robot"].data.root_link_ang_vel_b
      if leg_joint_ids is not None:
        leg_joint_speeds.append(
          env.unwrapped.scene["robot"].data.joint_vel[:, leg_joint_ids].abs().mean()
        )
        wheel_data = wheel_sensor.data
        wheel_force = wheel_data.force[..., 2]
        wheel_contact = wheel_force.abs() > 10.0
        in_contact = wheel_data.found > 0
        wheel_height = robot.data.body_link_pos_w[:, wheel_body_ids, 2]
        if wheel_air_steps is None:
          wheel_air_steps = torch.zeros_like(wheel_contact, dtype=torch.int32)
          sustained_wheel_touchdowns = torch.zeros_like(wheel_air_steps)
          lifted_wheel_touchdowns = torch.zeros_like(wheel_air_steps)
          last_wheel_contact_height = torch.full_like(wheel_height, torch.inf)
          peak_wheel_height = wheel_height.clone()
        if previous_wheel_contact is not None:
          touchdown = wheel_contact & ~previous_wheel_contact
          wheel_touchdowns += int(touchdown.sum())
          air_touchdown = (
            in_contact & (wheel_air_steps * env.unwrapped.step_dt >= 0.06)
            & ~done[:, None]
          )
          sustained_wheel_touchdowns += air_touchdown.int()
          lifted_wheel_touchdowns += (
            air_touchdown & (peak_wheel_height - last_wheel_contact_height >= 0.01)
          ).int()
          wheel_contact_samples += wheel_contact.numel()
        wheel_contact_count += int(wheel_contact.sum())
        wheel_air_steps = torch.where(in_contact | done[:, None], 0, wheel_air_steps + 1)
        last_wheel_contact_height = torch.where(
          in_contact, wheel_height, last_wheel_contact_height
        ).masked_fill(done[:, None], torch.inf)
        peak_wheel_height = torch.where(
          in_contact | done[:, None], wheel_height, torch.maximum(peak_wheel_height, wheel_height)
        )
        previous_wheel_contact = wheel_contact.clone()
      levels = getattr(env.unwrapped.scene.terrain, "terrain_levels", None)
      keep = ~done
      if keep.any():
        errors_xy.append(
          torch.linalg.vector_norm(command[keep, :2] - velocity[keep, :2], dim=-1)
        )
        errors_yaw.append((command[keep, 2] - angular_velocity[keep, 2]).abs())
        speeds.append(command[keep, :2].norm(dim=-1))
        commands_xy.append(command[keep, :2])
        velocities_xy.append(velocity[keep, :2])
        absolute_errors_xy.append((command[keep, :2] - velocity[keep, :2]).abs())
        heights.append(env.unwrapped.scene["robot"].data.root_link_pos_w[keep, 2])
        if levels is not None:
          command_levels.append(levels[keep].float())
      falls += int(done.sum())
      steps += len(done)

  def mean(items) -> float:
    if not items:
      return float("nan")
    return float(torch.cat(items).mean())

  print(f"task            : {args.task}")
  print(f"checkpoint      : {args.checkpoint}")
  print(f"envs x steps    : {args.num_envs} x {args.steps}")
  print(f"command         : {'fixed ' + str(args.command) if args.command else 'sampled'}")
  print(f"mean |cmd|      : {mean(speeds):.3f} m/s")
  print(f"error_vel_xy    : {mean(errors_xy):.3f} m/s")
  if commands_xy:
    cmd_xy = torch.cat(commands_xy).mean(dim=0).tolist()
    vel_xy = torch.cat(velocities_xy).mean(dim=0).tolist()
    error_xy = torch.cat(absolute_errors_xy).mean(dim=0).tolist()
    print(f"mean cmd vx/vy  : {cmd_xy[0]:+.3f} / {cmd_xy[1]:+.3f} m/s")
    print(f"mean vel vx/vy  : {vel_xy[0]:+.3f} / {vel_xy[1]:+.3f} m/s")
    print(f"MAE vx/vy       : {error_xy[0]:.3f} / {error_xy[1]:.3f} m/s")
  print(f"error_vel_yaw   : {mean(errors_yaw):.3f} rad/s")
  if leg_action_changes:
    print(f"leg action Δ    : {torch.stack(leg_action_changes).mean().item():.3f} / step")
  if leg_joint_speeds:
    print(f"mean |leg dq|   : {torch.stack(leg_joint_speeds).mean().item():.3f} rad/s")
    dt = env.unwrapped.step_dt
    print(f"wheel loads/s   : {wheel_touchdowns / max(wheel_contact_samples * dt, 1e-9):.3f} / wheel (>10 N)")
    rates = sustained_wheel_touchdowns.float() / max((args.steps - 1) * dt, dt)
    print(f"touches/s >=60ms air: {rates.mean().item():.3f} mean / {rates.max().item():.3f} max per wheel")
    lift_rates = lifted_wheel_touchdowns.float() / max((args.steps - 1) * dt, dt)
    print(f"touches/s >=60ms air and >=1cm lift: {lift_rates.mean().item():.3f} mean / {lift_rates.max().item():.3f} max per wheel")
    print(f"wheel contact   : {wheel_contact_count / max(args.steps * args.num_envs * 4, 1):.1%}")
  print(f"mean height     : {mean(heights):.3f} m")
  if command_levels:
    level = args.terrain_level if args.terrain_level is not None else mean(command_levels)
    print(f"terrain level   : {level:.2f}")
  print(f"terminated      : {100.0 * falls / max(steps, 1):.2f} % of env-steps")


if __name__ == "__main__":
  main()
