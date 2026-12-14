"""Unitree As2-W floating-base model and simulated drives."""

from pathlib import Path

import mujoco
from mjlab.actuator import DcMotorActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.utils.spec_config import CollisionCfg

ASSETS = Path(__file__).parent / "assets"
LEGS = ("FL", "FR", "RL", "RR")
LEG_JOINTS = tuple(f"{leg}_{joint}" for leg in LEGS for joint in ("hip", "thigh", "calf"))
WHEELS = tuple(f"{leg}_foot" for leg in LEGS)
WHEEL_GEOMS = tuple(f"{leg}_foot_collision" for leg in LEGS)


def get_spec() -> mujoco.MjSpec:
  spec = mujoco.MjSpec.from_file(str(ASSETS / "as2w.xml"))
  # Training-only accelerometer for HIM's privileged disturbance proxy. It does
  # not change the dynamics, geometry, or the deployable observation.
  spec.body("base_link").add_site(name="imu", pos=(0., 0., 0.), size=(0.005, 0.005, 0.005), group=5)
  spec.add_sensor(
    name="imu_lin_acc",
    type=mujoco.mjtSensor.mjSENS_ACCELEROMETER,
    objtype=mujoco.mjtObj.mjOBJ_SITE,
    objname="imu",
  )
  return spec


# Wheels get six-dimensional contacts (slide/spin/roll). Body and leg geoms
# keep normal-only contacts.
AS2W_COLLISION = CollisionCfg(
  geom_names_expr=(".*_collision",),
  contype=1,
  conaffinity=1,
  condim={".*_foot_collision": 6, ".*_collision": 1},
  priority={".*_foot_collision": 1, ".*_collision": 0},
  friction={
    ".*_foot_collision": (0.8, 0.05, 0.01),
    ".*_collision": (1.0, 5e-3, 5e-4),
  },
  solimp={".*_collision": (0.9, 0.95, 0.023)},
  solref=(0.01, 1.0),
)


def get_robot_cfg():
  # Gains and reflected rotor inertia are simulation settings. Torque and
  # speed limits come from the source URDF.
  drives = tuple(
    DcMotorActuatorCfg(
      target_names_expr=(pattern,), stiffness=kp, damping=kd,
      effort_limit=torque, saturation_effort=torque, velocity_limit=speed,
      armature=armature,
    )
    for pattern, kp, kd, torque, speed, armature in (
      (".*_(hip|thigh)", 40., 2., 60., 25., 0.026),
      (".*_calf", 60., 3., 90., 16.67, 0.038),
      (".*_foot", 0., 1., 15., 98.47, 0.005),
    )
  )
  return EntityCfg(
    spec_fn=get_spec,
    collisions=(AS2W_COLLISION,),
    init_state=EntityCfg.InitialStateCfg(
      pos=(0., 0., 0.42),
      joint_pos={".*_hip": 0., ".*_thigh": 0.75, ".*_calf": -1.5, ".*_foot": 0.},
      joint_vel={".*": 0.},
    ),
    articulation=EntityArticulationInfoCfg(
      actuators=drives, soft_joint_pos_limit_factor=0.9,
    ),
  )
