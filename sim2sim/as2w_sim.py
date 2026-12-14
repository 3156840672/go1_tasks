"""Run an As2-W HIM checkpoint in standalone MuJoCo."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from quadruped_sim.cli import (
  add_run_args,
  add_terrain_args,
  add_view_args,
  check_command,
  check_common,
  simulate,
)
from quadruped_sim.robots.as2w import COMMAND_LIMITS, As2wSimulator
from quadruped_sim.viewer import KeyboardCommand, run_viewer

BANNER = (
  "Keys: 1 policy, 0 passive, R reset, WASD/QE velocity, Space zero",
  "Gamepad: A policy, B passive, X reset; left stick velocity, right stick X yaw",
)


def build_parser() -> argparse.ArgumentParser:
  parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
  parser.add_argument("--him", type=Path, default=Path("latest"), help="As2-W HIM model_*.pt or latest")
  add_run_args(parser)
  add_terrain_args(parser, default="flat")
  add_view_args(parser, camera="track")
  return parser


def main() -> None:
  parser = build_parser()
  args = parser.parse_args()
  check_common(parser, args)
  check_command(parser, args.command, COMMAND_LIMITS)
  torch.set_num_threads(1)
  sim = As2wSimulator(
    no_shadows=args.no_shadows,
    terrain=args.terrain,
    terrain_seed=args.terrain_seed,
    terrain_type=args.terrain_type,
    terrain_level=args.terrain_level,
    terrain_column=args.terrain_column,
    him=args.him,
  )
  keyboard = KeyboardCommand(args.command, COMMAND_LIMITS)
  sim.command[:] = keyboard.values
  if args.headless:
    sim.set_active(True)
    print(simulate(sim, args.steps).format(sim.command))
    return

  import glfw

  def telemetry() -> str:
    linear, angular = sim.base_velocity()
    cmd = sim.command
    err = (
      abs(float(linear[0]) - float(cmd[0])),
      abs(float(linear[1]) - float(cmd[1])),
      abs(float(angular[2]) - float(cmd[2])),
    )
    mode = "policy" if sim.active else "passive"
    return (
      f"[{mode}] cmd vx/vy/wz={cmd[0]:+.2f}/{cmd[1]:+.2f}/{cmd[2]:+.2f} | "
      f"act vx/vy/wz={linear[0]:+.2f}/{linear[1]:+.2f}/{angular[2]:+.2f} | "
      f"|err|={err[0]:.2f}/{err[1]:.2f}/{err[2]:.2f}"
    )

  def on_key(key: int) -> None:
    if key == glfw.KEY_1:
      sim.set_active(True)
    elif key == glfw.KEY_0:
      sim.set_active(False)
    elif key == glfw.KEY_R:
      sim.reset()

  run_viewer(
    sim,
    command=keyboard,
    on_key=on_key,
    camera=args.camera,
    follow_distance=args.follow_distance,
    lookat=(0.0, 0.0, 0.3),
    joystick_path=args.joystick,
    joystick_reset_button=args.joystick_reset_button,
    joystick_debug=args.joystick_debug,
    banner=BANNER,
    telemetry=telemetry,
  )


if __name__ == "__main__":
  main()
