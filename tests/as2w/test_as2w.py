import numpy as np
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg

from as2w_tasks import TASK_ID
from as2w_tasks.robot import LEG_JOINTS, WHEELS, get_spec


def test_as2w_model_and_action_layout():
  model = get_spec().compile()
  assert (model.nq, model.nv) == (23, 22)
  assert np.isclose(model.body_mass.sum(), 26.0)
  base = model.body("base_link")
  lidar = model.body("JT128")
  assert np.isclose(base.mass.item(), 10.08)
  assert np.isclose(lidar.mass.item(), 0.50)
  assert lidar.parentid.item() == base.id
  for name in LEG_JOINTS:
    assert model.joint(name).limited.item()
  for name in WHEELS:
    assert not model.joint(name).limited.item()
  actions = load_env_cfg(TASK_ID).actions
  assert list(actions) == ["legs", "wheels"]
  assert actions["legs"].actuator_names == LEG_JOINTS
  assert actions["wheels"].actuator_names == WHEELS
  assert all(action.preserve_order for action in actions.values())


def test_nominal_stance_has_no_self_contact():
  import mujoco

  spec = get_spec()
  assert {(pair.bodyname1, pair.bodyname2) for pair in spec.excludes} == {
    ("base_link", "FL_thigh"), ("base_link", "FR_thigh"),
  }
  model = spec.compile()
  data = mujoco.MjData(model)
  for leg in ("FL", "FR", "RL", "RR"):
    data.joint(f"{leg}_thigh").qpos[:] = 0.75
    data.joint(f"{leg}_calf").qpos[:] = -1.5
  mujoco.mj_forward(model, data)
  assert data.ncon == 0


def test_twist_samples_lateral_turning_and_mixed_commands():
  import torch
  from types import SimpleNamespace

  n = 4096
  env = SimpleNamespace(num_envs=n, device="cpu", scene={"robot": None})
  cfg = load_env_cfg(TASK_ID)
  command = cfg.commands["twist"].build(env)
  with torch.random.fork_rng(devices=[]):
    torch.manual_seed(42)
    command._resample_command(torch.arange(n))
    command._update_command()
  x, y, yaw = command.command.T
  for component, limit in ((x, 1.5), (y, 1.0), (yaw, 1.0)):
    assert component.abs().max() <= limit
    assert component.min() < -0.95 * limit and component.max() > 0.95 * limit
  lateral = y[(x == 0) & (yaw == 0)]
  rotation = yaw[(x == 0) & (y == 0)]
  assert lateral.min() < -0.95 and lateral.max() > 0.95
  assert rotation.min() < -0.9 and rotation.max() > 0.9
  mixed_y = y[(x != 0) & (yaw != 0)]
  assert mixed_y.min() < -0.95 and mixed_y.max() > 0.95


def test_wheel_support_reward_uses_load_magnitude_only_at_rest():
  from types import SimpleNamespace

  import torch
  from as2w_tasks import wheel_support_at_rest

  commands = torch.tensor([[0., 0., 0.], [0., 0.3, 0.], [0., 0., 0.5]])
  force = torch.zeros(3, 4, 3)
  force[..., 2] = torch.tensor([-50., -40., -30., -5.])
  env = SimpleNamespace(
    command_manager=SimpleNamespace(get_command=lambda name: commands),
    scene={"wheel_ground": SimpleNamespace(data=SimpleNamespace(force=force))},
  )
  assert wheel_support_at_rest(env, "twist").tolist() == [3, 0, 0]


def test_rough_curriculum_uses_travelled_path_and_tracking():
  from types import SimpleNamespace
  import torch
  from as2w_tasks import terrain_levels_from_path_tracking

  levels = torch.tensor([0, 2, 2, 2])
  changes = {}
  def update(ids, up, down):
    changes["up"], changes["down"] = up.tolist(), down.tolist()
    levels[ids] += up.long() - down.long()

  terrain = SimpleNamespace(
    cfg=SimpleNamespace(terrain_generator=SimpleNamespace(sub_terrains={})),
    terrain_levels=levels, terrain_origins=None,
    update_env_origins=update,
  )
  quality = torch.tensor([0.9, 0.9, 0.3, 0.9])
  env = SimpleNamespace(
    scene=SimpleNamespace(terrain=terrain),
    step_dt=0.02, episode_length_buf=torch.full((4,), 1000),
    reward_manager=SimpleNamespace(
      get_term_cfg=lambda name: SimpleNamespace(weight=3.0),
      _episode_sums={"track_lin_vel_xy_exp": quality * 3.0 * 20.0},
    ),
    metrics_manager=SimpleNamespace(_episode_sums={
      "planar_distance": torch.tensor([8., 1., 8., 8.]),
      "commanded_distance": torch.tensor([8., 8., 8., 0.]),
    }),
  )
  result = terrain_levels_from_path_tracking(env, torch.arange(4))
  assert changes == {
    "up": [True, False, False, False],
    "down": [False, True, True, False],
  }
  assert levels.tolist() == [1, 1, 1, 2]
  assert result["promote_fraction"].item() == 0.25


def test_baseline_curriculum_promotes_slow_tracking_but_not_falls_or_short_episodes():
  from types import SimpleNamespace
  import torch
  from as2w_tasks import terrain_levels_from_path_tracking

  changes = {}
  def update(ids, up, down):
    changes.update(up=up.tolist(), down=down.tolist())

  # 0: 3 m lateral path; 1: fell after travelling; 2: too short;
  # 3: standing only; 4: fell almost immediately; 5: fast command not tracked.
  steps = torch.tensor([1000, 950, 100, 1000, 10, 1000])
  terrain = SimpleNamespace(
    cfg=SimpleNamespace(terrain_generator=SimpleNamespace(sub_terrains={})),
    terrain_levels=torch.ones(6), terrain_origins=None, update_env_origins=update,
  )
  env = SimpleNamespace(
    scene=SimpleNamespace(terrain=terrain), step_dt=0.02,
    episode_length_buf=steps, max_episode_length=1000,
    termination_manager=SimpleNamespace(
      terminated=torch.tensor([False, True, False, False, True, False]),
    ),
    reward_manager=SimpleNamespace(
      get_term_cfg=lambda name: SimpleNamespace(weight=3.0),
      _episode_sums={"track_lin_vel_xy_exp": 0.9 * 3.0 * steps * 0.02},
    ),
    metrics_manager=SimpleNamespace(_episode_sums={
      "planar_distance": torch.tensor([3., 3., 3., 0., 0., 3.]),
      "commanded_distance": torch.tensor([3., 3., 3., 0., 0.1, 8.]),
    }),
  )
  terrain_levels_from_path_tracking(
    env, torch.arange(6), minimum_travel_distance=1., travel_ratio=0.8,
    minimum_episode_fraction=0.8,
  )
  assert changes == {
    "up": [True, False, False, False, False, False],
    "down": [False, True, False, False, True, True],
  }


def test_baseline_commands_cover_modes_and_moving_to_stop():
  from types import SimpleNamespace
  import torch
  from as2w_tasks import ROUGH_TASK_ID

  n = 10000
  velocity = torch.ones(n, 3)
  robot = SimpleNamespace(data=SimpleNamespace(root_link_lin_vel_b=velocity))
  env = SimpleNamespace(num_envs=n, device="cpu", scene={"robot": robot})
  cmd = load_env_cfg(ROUGH_TASK_ID).commands["twist"].build(env)
  with torch.random.fork_rng(devices=[]):
    torch.manual_seed(43)
    cmd._resample_command(torch.arange(n))
    cmd._update_command()
    x, y, yaw = cmd.command.T
    modes = [
      (x == 0) & (y == 0) & (yaw == 0),
      (x == 0) & (y != 0) & (yaw == 0),
      (x != 0) & (y == 0) & (yaw == 0),
      (x == 0) & (y == 0) & (yaw != 0),
      (x != 0) & (y != 0) & (yaw != 0),
    ]
    for mask, share in zip(modes, (0.1, 0.35, 0.25, 0.15, 0.15)):
      assert abs(mask.float().mean().item() - share) < 0.02
    assert (cmd.command.abs().amax(0) <= torch.tensor([1.0, 0.6, 1.0])).all()
    assert (cmd.command[~modes[0]].norm(dim=1) >= 0.1199).all()
    assert not cmd.is_heading_env.any()
    moving = ~modes[0]
    cmd._resample_command(torch.arange(n))
    cmd._update_command()
    assert (moving & (cmd.command.norm(dim=1) == 0)).sum() > 700
    assert torch.equal(velocity, torch.ones(n, 3))
    before = cmd.command[1:].clone()
    cmd._resample_command(torch.tensor([0]))
    cmd._update_command()
    assert torch.equal(before, cmd.command[1:])

  # Fixed-command evaluation must bypass both mode splitting and the minimum
  # moving magnitude, including exact zero and commands below 0.12 m/s.
  cfg = load_env_cfg(ROUGH_TASK_ID).commands["twist"]
  cfg.mode_sampling = False
  cfg.rel_standing_envs = 0.
  for vy in (0.0, 0.05, 0.3):
    cfg.ranges.lin_vel_x = (0., 0.)
    cfg.ranges.lin_vel_y = (vy, vy)
    cfg.ranges.ang_vel_z = (0., 0.)
    fixed = cfg.build(env)
    fixed._resample_command(torch.arange(n))
    fixed._update_command()
    torch.testing.assert_close(fixed.command, torch.tensor([0., vy, 0.]).expand(n, 3))


def test_lateral_reward_distinguishes_stalling_without_changing_forward_scale():
  from types import SimpleNamespace
  import torch
  from as2w_tasks import track_lin_vel_xy_exp

  command = torch.tensor([[0., 0.12, 0.], [0., 0.3, 0.], [0., -0.3, 0.],
                          [0.3, 0., 0.], [0., 0., 0.]])
  data = SimpleNamespace(
    root_link_lin_vel_b=torch.zeros_like(command),
    projected_gravity_b=torch.tensor([[0., 0., -1.]]).expand(5, 3),
  )
  env = SimpleNamespace(
    scene={"robot": SimpleNamespace(data=data)},
    command_manager=SimpleNamespace(get_command=lambda _: command),
  )
  old = track_lin_vel_xy_exp(env, 0.5, "twist")
  new = track_lin_vel_xy_exp(env, 0.5, "twist", std_y=0.2)
  assert old[0] > 0.94 and new[0] < 0.70
  assert old[1] > 0.69 and new[1] < 0.11
  assert new[1] == new[2]
  torch.testing.assert_close(old[3:], new[3:])
  data.root_link_lin_vel_b = command.clone()
  data.root_link_lin_vel_b[:, 2] = 0.
  torch.testing.assert_close(
    track_lin_vel_xy_exp(env, 0.5, "twist", std_y=0.2), torch.ones(5),
  )


def test_lateral_posture_relaxation_preserves_forward_and_standing_penalties():
  from types import SimpleNamespace
  import torch
  from as2w_tasks import joint_pos_penalty

  command = torch.tensor([[0., 0.3, 0.], [0., -0.3, 0.],
                          [0.3, 0., 0.], [0., 0., 0.]])
  data = SimpleNamespace(
    joint_pos=torch.ones(4, 1), default_joint_pos=torch.zeros(4, 1),
    root_link_lin_vel_b=torch.zeros_like(command),
    projected_gravity_b=torch.tensor([[0., 0., -1.]]).expand(4, 3),
  )
  env = SimpleNamespace(
    scene={"robot": SimpleNamespace(data=data)},
    command_manager=SimpleNamespace(get_command=lambda _: command),
  )
  asset = SimpleNamespace(name="robot", joint_ids=[0])
  torch.testing.assert_close(
    joint_pos_penalty(env, "twist", asset, lateral_scale=0.3),
    torch.tensor([0.3, 0.3, 1., 5.]),
  )
  torch.testing.assert_close(
    joint_pos_penalty(env, "twist", asset), torch.tensor([1., 1., 1., 5.]),
  )


def test_lateral_metrics_ignore_forward_steps_and_keep_error_sign_information():
  from types import SimpleNamespace
  import torch
  from as2w_tasks import lateral_tracking_step

  command = torch.tensor([[0., 0.3, 0.], [0., -0.3, 0.],
                          [0.3, 0., 0.], [0., 0., 0.]])
  velocity = torch.tensor([[0., 0.1, 0.], [0., 0.1, 0.],
                           [0., 0.5, 0.], [0., 0.5, 0.]])
  env = SimpleNamespace(
    step_dt=0.02,
    scene={"robot": SimpleNamespace(data=SimpleNamespace(root_link_lin_vel_b=velocity))},
    command_manager=SimpleNamespace(get_command=lambda _: command),
  )
  for quantity, expected in (
    ("error", [0.004, 0.008, 0., 0.]),
    ("command", [0.006, 0.006, 0., 0.]),
    ("duration", [0.02, 0.02, 0., 0.]),
  ):
    torch.testing.assert_close(
      lateral_tracking_step(env, "twist", quantity), torch.tensor(expected),
    )


def test_curriculum_cannot_hide_lateral_failure_behind_forward_success():
  from types import SimpleNamespace
  import torch
  from as2w_tasks import terrain_levels_from_path_tracking

  changes = {}
  def update(ids, up, down):
    changes.update(up=up.tolist(), down=down.tolist())

  terrain = SimpleNamespace(
    cfg=SimpleNamespace(terrain_generator=SimpleNamespace(sub_terrains={})),
    terrain_levels=torch.ones(6), terrain_origins=None, update_env_origins=update,
  )
  # All episodes appear successful in aggregate. Only the first actually
  # tracks laterally; unsampled/too-short/intermediate cases should hold.
  env = SimpleNamespace(
    scene=SimpleNamespace(terrain=terrain), step_dt=0.02,
    episode_length_buf=torch.full((6,), 1000),
    reward_manager=SimpleNamespace(
      get_term_cfg=lambda _: SimpleNamespace(weight=3.0),
      _episode_sums={"track_lin_vel_xy_exp": torch.full((6,), 0.95 * 3.0 * 20.0)},
    ),
    metrics_manager=SimpleNamespace(_episode_sums={
      "planar_distance": torch.full((6,), 8.),
      "commanded_distance": torch.full((6,), 8.),
      "lateral_duration": torch.tensor([10., 10., 0., 1., 10., 10.]),
      "lateral_command_distance": torch.tensor([3., 3., 0., 0.3, 3., 1.2]),
      "lateral_error_integral": torch.tensor([0.3, 3., 0., 0., 1.5, 1.2]),
    }),
  )
  result = terrain_levels_from_path_tracking(
    env, torch.arange(6), require_lateral_tracking=True,
  )
  assert changes == {
    "up": [True, False, False, False, False, False],
    "down": [False, True, False, False, False, True],
  }
  assert result["lateral_pass_fraction"].item() == 0.25
  torch.testing.assert_close(result["lateral_mae"], torch.tensor(0.15))


def test_orientation_reward_and_persistent_fall_reset():
  from types import SimpleNamespace
  import torch
  from as2w_tasks import SustainedBadOrientation, upward_normalized

  gravity = torch.tensor([[0., 0., -1.], [1., 0., 0.], [0., 0., 1.]])
  env = SimpleNamespace(
    num_envs=3, device="cpu", step_dt=0.02,
    scene={"robot": SimpleNamespace(data=SimpleNamespace(projected_gravity_b=gravity))},
  )
  assert upward_normalized(env).tolist() == [1., 0.25, 0.]
  term = SustainedBadOrientation(None, env)
  for _ in range(14):
    assert not term(env).any()
  assert term(env).tolist() == [False, True, True]
  term.reset(torch.tensor([2]))
  assert term(env).tolist() == [False, True, False]
  gravity[1, 2] = -1.
  assert not term(env).any()
  gravity[1, 2] = 0.
  assert not term(env).any()
  term.reset()
  assert not term.steps.any()


def test_rest_motion_penalties_are_command_gated_and_detect_spinning_wheels():
  from types import SimpleNamespace
  import torch
  from as2w_tasks import motion_at_rest

  commands = torch.tensor([[0., 0., 0.], [0., 0.3, 0.], [0., 0., 0.]])
  data = SimpleNamespace(
    root_link_lin_vel_b=torch.tensor([[0.2, 0., 0.], [0.2, 0., 0.], [0., 0., 0.]]),
    root_link_ang_vel_b=torch.tensor([[0., 0., 0.1], [0., 0., 0.1], [0., 0., 0.]]),
    joint_vel=torch.tensor([[50., 2.], [50., 2.], [50., 0.]]),
  )
  env = SimpleNamespace(
    scene={"robot": SimpleNamespace(data=data)},
    command_manager=SimpleNamespace(get_command=lambda _: commands),
  )
  asset = SimpleNamespace(name="robot", joint_ids=[1])
  for kind, expected in (("planar", 0.04), ("yaw", 0.01), ("wheel", 4.)):
    actual = motion_at_rest(env, "twist", asset, kind)
    torch.testing.assert_close(actual, torch.tensor([expected, 0., 0.]))


def test_rough_task_keeps_flat_policy_interface():
  from as2w_tasks import ROUGH_TASK_ID, joint_pos_rel_without_wheel

  flat_cfg = load_env_cfg(TASK_ID)
  rough = load_env_cfg(ROUGH_TASK_ID)
  play = load_env_cfg(ROUGH_TASK_ID, play=True)

  # RobotLab uses effectively unbounded action targets; the old narrow clips
  # remain available only for checkpoints trained with them.
  legs = rough.actions["legs"]
  assert legs.scale == {".*_hip": 0.125, ".*_thigh": 0.25, ".*_calf": 0.25}
  assert legs.clip is None
  assert rough.actions["wheels"].scale == 8.0
  assert rough.actions["wheels"].clip is None
  assert play.actions == rough.actions
  from as2w_tasks import LEGACY_ROUGH_TASK_ID, LEGACY_ROUGH_LEG_CLIP
  legacy = load_env_cfg(LEGACY_ROUGH_TASK_ID, play=True)
  assert legacy.actions["legs"].clip == LEGACY_ROUGH_LEG_CLIP
  assert legacy.actions["wheels"].clip == {".*": (-30.0, 30.0)}

  # RobotLab blind actor: 57-D; rough critic: 247-D with height scan.
  assert list(rough.observations["actor"].terms) == [
    "base_ang_vel", "projected_gravity", "command",
    "joint_pos", "joint_vel", "actions",
  ]
  assert list(rough.observations["critic"].terms) == [
    "base_lin_vel", "base_ang_vel", "projected_gravity", "command",
    "joint_pos", "joint_vel", "actions", "height_scan",
  ]
  assert "base_lin_vel" not in rough.observations["actor"].terms
  assert rough.observations["actor"].terms["base_ang_vel"].scale == 0.25
  assert rough.observations["actor"].terms["joint_vel"].scale == 0.05
  assert rough.observations["actor"].terms["joint_pos"].func is (
    joint_pos_rel_without_wheel
  )

  twist = rough.commands["twist"]
  assert twist.resampling_time_range == (10.0, 10.0)
  assert not twist.heading_command and twist.rel_heading_envs == 0.0
  assert twist.rel_standing_envs == 0.10
  assert twist.rel_forward_envs == 0.0
  assert twist.rel_lateral_envs == 0.35
  assert twist.ranges.lin_vel_x == twist.ranges.ang_vel_z == (-1.0, 1.0)
  assert twist.ranges.lin_vel_y == (-0.6, 0.6)
  assert play.commands["twist"].ranges == twist.ranges

  expected_rewards = {
    "track_lin_vel_xy_exp", "track_ang_vel_z_exp", "upward", "lin_vel_z_l2",
    "ang_vel_xy_l2", "joint_torques_l2", "joint_acc_l2", "wheel_acc_l2",
    "joint_pos_limits", "joint_power", "stand_still", "joint_pos_penalty",
    "joint_mirror", "action_rate_l2", "leg_action_smoothness_l2", "undesired_contacts", "contact_forces",
    "feet_contact_without_cmd",
    "still_lin_vel", "still_yaw_rate", "still_wheel_vel",
  }
  assert set(rough.rewards) == expected_rewards
  assert rough.rewards["track_lin_vel_xy_exp"].weight == 4.0
  assert rough.rewards["track_lin_vel_xy_exp"].params["std"] == 0.5
  assert rough.rewards["track_lin_vel_xy_exp"].params["std_y"] == 0.3
  assert rough.rewards["joint_pos_penalty"].params["lateral_scale"] == 0.3
  assert rough.rewards["track_ang_vel_z_exp"].weight == 2.0
  assert rough.rewards["action_rate_l2"].weight == -0.01
  assert "track_lateral_velocity" not in rough.rewards

  assert set(rough.events) == {
    "reset_base", "reset_robot_joints", "base_com",
    "base_mass", "limb_mass", "actuator_gains",
    "wheel_friction",
  }

  generator = rough.scene.terrain.terrain_generator
  assert generator.curriculum and generator.num_rows == 10
  assert len(generator.sub_terrains) == 14
  for sub in generator.sub_terrains.values():
    if hasattr(sub, "horizontal_scale"):
      assert sub.horizontal_scale == 0.15
    if hasattr(sub, "resolution"):
      assert sub.resolution == 0.15
  assert rough.scene.terrain.max_init_terrain_level == 1
  assert list(rough.curriculum) == ["terrain_levels"]
  from as2w_tasks import terrain_levels_from_path_tracking
  assert rough.curriculum["terrain_levels"].func is terrain_levels_from_path_tracking
  assert rough.curriculum["terrain_levels"].params["require_lateral_tracking"]
  for name in ("lateral_duration", "lateral_command_distance", "lateral_error_integral"):
    assert rough.metrics[name].reduce == "sum"
  assert rough.metrics["planar_distance"].reduce == "sum"
  assert rough.metrics["commanded_distance"].reduce == "sum"
  assert "time_out" in rough.terminations
  assert "fell_over" in rough.terminations
  assert "out_of_terrain_bounds" in rough.terminations

  assert not play.scene.terrain.terrain_generator.curriculum
  assert (play.scene.terrain.terrain_generator.num_rows,
          play.scene.terrain.terrain_generator.num_cols) == (5, 5)
  assert play.scene.terrain.max_init_terrain_level is None
  assert not play.curriculum
  assert play.episode_length_s >= 1e8
  assert "out_of_terrain_bounds" not in play.terminations
  assert "fell_over" in play.terminations
  assert play.commands["twist"].debug_vis
  assert {"push_robot", "base_wrench"}.isdisjoint(play.events)

  agent = load_rl_cfg(ROUGH_TASK_ID)
  assert agent.max_iterations == 20_000
  assert agent.save_interval == 100
  assert agent.clip_actions == 100.0
  assert load_rl_cfg(TASK_ID).clip_actions == 100.0
  assert flat_cfg.commands["twist"].heading_command is False


def test_as2w_trainer_profile_matches_reference():
  from as2w_tasks import ROUGH_TASK_ID, TASK_ID
  from as2w_tasks.robot import AS2W_COLLISION, get_robot_cfg

  robot = get_robot_cfg()
  drives = {cfg.target_names_expr[0]: cfg for cfg in robot.articulation.actuators}
  assert (drives[".*_(hip|thigh)"].stiffness, drives[".*_(hip|thigh)"].damping) == (40., 2.)
  assert (drives[".*_calf"].stiffness, drives[".*_calf"].damping) == (60., 3.)
  assert (drives[".*_foot"].stiffness, drives[".*_foot"].damping) == (0., 1.)
  assert [d.armature for d in drives.values()] == [0.026, 0.038, 0.005]
  assert robot.articulation.soft_joint_pos_limit_factor == 0.9
  assert AS2W_COLLISION.condim[".*_foot_collision"] == 6
  assert AS2W_COLLISION.friction[".*_foot_collision"] == (0.8, 0.05, 0.01)
  assert AS2W_COLLISION.geom_names_expr == (".*_collision",)
  assert robot.init_state.pos == (0., 0., 0.42)

  flat = load_env_cfg(TASK_ID)
  assert flat.actions["legs"].scale[".*_hip"] == 0.125
  assert flat.actions["wheels"].scale == 8.0
  assert flat.actions["legs"].clip is None
  assert flat.actions["wheels"].clip is None
  from as2w_tasks.actions import (
    JointPositionDelayedLowPassActionCfg, JointVelocityDelayedLowPassActionCfg,
  )
  assert isinstance(flat.actions["legs"], JointPositionDelayedLowPassActionCfg)
  assert isinstance(flat.actions["wheels"], JointVelocityDelayedLowPassActionCfg)
  assert flat.actions["legs"].cut_off_frequency == 5.0
  assert flat.actions["wheels"].cut_off_frequency == 15.0
  assert flat.actions["legs"].max_delay == 2
  assert flat.actions["wheels"].max_delay == 2
  assert flat.actions["legs"].control_frequency == 50.0
  for name in ("upright", "pose", "body_ang_vel", "base_lin_vel_z", "stand_still",
               "wheel_support_at_rest", "wheel_impact", "straight_leg_symmetry"):
    assert name in flat.rewards
  for name in ("push_robot", "encoder_bias", "base_com", "wheel_friction_slide"):
    assert name in flat.events
  for name in ("wheel_friction_spin", "wheel_friction_roll", "restitution"):
    assert name not in flat.events
  assert "base_lin_vel" in flat.observations["critic"].terms
  assert "base_lin_vel" not in flat.observations["actor"].terms
  for group in ("actor", "critic"):
    assert flat.observations[group].terms["base_ang_vel"].scale == 0.25
    assert flat.observations[group].terms["joint_vel"].scale == 0.05
  assert flat.events["wheel_friction_slide"].params["ranges"] == (0.3, 1.0)
  for name in ("base_height_m", "base_tilt_deg", "four_wheel_support_fraction"):
    assert name in flat.metrics
  stages = flat.curriculum["command_vel"].params["velocity_stages"]
  assert stages[0]["lin_vel_y"] == (-0.3, 0.3)
  assert stages[-1]["lin_vel_y"] == (-1.0, 1.0)
  assert flat.events["push_robot"].interval_range_s == (10.0, 15.0)
  assert set(flat.events["push_robot"].params["velocity_range"]) == {"x", "y"}
  play = load_env_cfg(TASK_ID, play=True)
  for name in ("push_robot", "base_mass", "limb_mass", "actuator_gains", "base_wrench"):
    assert name in flat.events and name not in play.events
  assert list(flat.events).index("base_mass") < list(flat.events).index("base_com")

  rough = load_env_cfg(ROUGH_TASK_ID)
  assert rough.observations["critic"].terms["height_scan"].scale is not None
  assert not rough.commands["twist"].heading_command


def test_as2w_him_task_layout():
  from go1_tasks.rl_cfg import HimModelCfg, HimPpoAlgorithmCfg
  from mjlab.tasks.registry import load_rl_cfg

  from as2w_tasks import (
    HIM_HISTORY_STEPS, HIM_PRIVILEGED_DIM, HIM_PROPRIO_DIM, HIM_PROPRIO_TERMS,
    HIM_TASK_ID, HIM_TERM_DIMS,
    joint_pos_rel_without_wheel,
  )

  assert HIM_TERM_DIMS == (3, 3, 3, 16, 16, 16)
  assert HIM_PROPRIO_DIM == 57
  assert HIM_PRIVILEGED_DIM == 262
  assert HIM_PROPRIO_DIM * HIM_HISTORY_STEPS == 342

  cfg = load_env_cfg(HIM_TASK_ID)
  assert cfg.actions["legs"].clip is None
  assert cfg.actions["wheels"].clip is None
  assert not cfg.commands["twist"].heading_command
  assert cfg.commands["twist"].resampling_time_range == (10.0, 10.0)
  assert cfg.scene.terrain.max_init_terrain_level == 1
  assert len(cfg.scene.terrain.terrain_generator.sub_terrains) == 14
  assert "fell_over" in cfg.terminations
  for sub in cfg.scene.terrain.terrain_generator.sub_terrains.values():
    if hasattr(sub, "horizontal_scale"):
      assert sub.horizontal_scale == 0.15
  actor = cfg.observations["actor"]
  assert tuple(actor.terms) == HIM_PROPRIO_TERMS
  assert actor.history_length == HIM_HISTORY_STEPS
  assert actor.flatten_history_dim and actor.concatenate_terms
  assert actor.terms["command"].scale is None
  assert actor.terms["base_ang_vel"].scale == 0.25
  assert actor.terms["joint_vel"].scale == 0.05
  assert actor.terms["joint_pos"].func is joint_pos_rel_without_wheel
  critic = cfg.observations["critic"]
  assert list(critic.terms)[-4:] == [
    "base_lin_vel", "base_lin_acc", "height_scan", "wheel_contact_forces",
  ]
  assert critic.terms["base_lin_vel"].scale == 2.0
  assert "linear_velocity_error_l2" not in cfg.rewards
  assert "track_lateral_velocity" not in cfg.rewards

  him_play = load_env_cfg(HIM_TASK_ID, play=True)
  assert him_play.episode_length_s >= 1e8
  assert "out_of_terrain_bounds" not in him_play.terminations
  assert "fell_over" in him_play.terminations
  assert {"push_robot", "base_wrench"}.isdisjoint(him_play.events)

  agent = load_rl_cfg(HIM_TASK_ID)
  assert isinstance(agent.actor, HimModelCfg)
  assert agent.actor.class_name == "go2_tasks.him.HIMActor"
  assert agent.actor.num_one_step_obs == 57
  assert agent.actor.term_dims == (3, 3, 3, 16, 16, 16)
  assert isinstance(agent.algorithm, HimPpoAlgorithmCfg)
  assert agent.algorithm.class_name == "go2_tasks.him.HIMPPO"
  assert agent.obs_groups == {"actor": ("actor",), "critic": ("critic",)}
  assert agent.clip_actions == 100.0
  assert agent.save_interval == 100
  assert agent.max_iterations == 20_000

  model = get_spec().compile()
  import mujoco
  sensor_names = {
    mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_SENSOR, i)
    for i in range(model.nsensor)
  }
  assert "imu_lin_acc" in sensor_names


def test_him_tuning_is_local_to_its_factory(monkeypatch):
  from as2w_tasks import him_env_cfg, make_robotlab_rough_env

  configure = him_env_cfg.configure_him_baseline

  def tune_him(cfg, *, play):
    configure(cfg, play=play)
    cfg.rewards["track_lin_vel_xy_exp"].params["std_y"] = 0.17
    cfg.commands["twist"].ranges.lin_vel_y = (-0.42, 0.42)
    cfg.events["actuator_gains"].params["kp_range"] = (0.95, 1.05)
    if not play:
      cfg.curriculum["terrain_levels"].params["travel_ratio"] = 0.73

  def settings(cfg):
    return (
      cfg.rewards["track_lin_vel_xy_exp"].params["std_y"],
      cfg.commands["twist"].ranges.lin_vel_y,
      cfg.events["actuator_gains"].params["kp_range"],
      cfg.curriculum["terrain_levels"].params["travel_ratio"] if cfg.curriculum else None,
    )

  monkeypatch.setattr(him_env_cfg, "configure_him_baseline", tune_him)
  for play in (False, True):
    rough = make_robotlab_rough_env(play)
    original = settings(rough)
    him = him_env_cfg.make_him_env(play)
    assert settings(him) == (0.17, (-0.42, 0.42), (0.95, 1.05), None if play else 0.73)
    assert settings(rough) == original
    assert settings(make_robotlab_rough_env(play)) == original



def test_him_command_envelope_and_training_disturbances():
  from as2w_tasks import HIM_TASK_ID

  train = load_env_cfg(HIM_TASK_ID)
  play = load_env_cfg(HIM_TASK_ID, play=True)
  for cfg in (train, play):
    ranges = cfg.commands["twist"].ranges
    assert ranges.lin_vel_x == ranges.ang_vel_z == (-1.0, 1.0)
    assert ranges.lin_vel_y == (-0.6, 0.6)
  push = train.events["push_robot"]
  assert push.mode == "interval" and push.interval_range_s == (10.0, 15.0)
  assert push.params["velocity_range"] == {"x": (-0.5, 0.5), "y": (-0.5, 0.5)}
  wrench = train.events["base_wrench"]
  assert wrench.mode == "reset"
  assert wrench.params["force_range"] == wrench.params["torque_range"] == (-10.0, 10.0)
  for gain in ("kp_range", "kd_range"):
    assert train.events["actuator_gains"].params[gain] == (0.5, 2.0)
    assert play.events["actuator_gains"].params[gain] == (0.8, 1.2)
  assert train.events["reset_base"].params["pose_range"]["roll"] == (-0.3, 0.3)
  assert play.events["reset_base"].params["pose_range"]["roll"] == (-0.15, 0.15)

def test_rough_leg_smoothness_excludes_wheels_and_constant_rate():
  from types import SimpleNamespace
  import torch
  from as2w_tasks import ROUGH_TASK_ID, HIM_TASK_ID, LEGACY_ROUGH_TASK_ID

  cfg = load_env_cfg(ROUGH_TASK_ID)
  assert list(cfg.actions) == ["legs", "wheels"]
  assert cfg.actions["legs"].actuator_names == LEG_JOINTS
  term = cfg.rewards["leg_action_smoothness_l2"]
  assert term.weight == -0.005
  for task in (TASK_ID, HIM_TASK_ID, LEGACY_ROUGH_TASK_ID):
    assert "leg_action_smoothness_l2" not in load_env_cfg(task).rewards
  actions = SimpleNamespace(
    action=torch.full((2, 16), 2.0), prev_action=torch.ones(2, 16),
    prev_prev_action=torch.zeros(2, 16),
  )
  actions.action[:, 12:] = -10.0
  actions.action[1, 11] = 0.0
  penalty = term.func(SimpleNamespace(action_manager=actions))
  torch.testing.assert_close(penalty, torch.tensor([0.0, 4.0]))
