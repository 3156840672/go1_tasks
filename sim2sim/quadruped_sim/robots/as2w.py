"""Standalone MuJoCo control for the As2-W 6 × 57 HIM actor."""

from pathlib import Path
import tempfile
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
import torch

from ..policies.him import LOG_ROOT, load_him_actor
from ..scene import (
  EXPORTED_TERRAIN, VISUAL_MEANSIZE, finish_exported_scene, fit_view_range,
  follow_shadow_light, shadow_light_mocap, spawn_position,
)
from ..terrain import add_terrain

XML = Path(__file__).resolve().parents[3] / "src/as2w_tasks/assets/as2w.xml"
COMMAND_LIMITS = np.ones(3, dtype=np.float32)
LEGS = ("FL", "FR", "RL", "RR")
# Actions group wheels last. Sensors follow the interleaved MJCF joint order.
JOINTS = tuple(f"{leg}_{part}" for leg in LEGS for part in ("hip", "thigh", "calf"))
JOINTS += tuple(f"{leg}_foot" for leg in LEGS)
DEFAULT = np.array([0., .75, -1.5] * 4 + [0.] * 4)
SCALE = np.array([.125, .25, .25] * 4 + [8.] * 4)
KP = np.array([40., 40., 60.] * 4 + [0.] * 4)
KD = np.array([2., 2., 3.] * 4 + [1.] * 4)
LIMIT = np.array([60., 60., 90.] * 4 + [15.] * 4)
SPEED = np.array([25., 25., 16.67] * 4 + [98.47] * 4)
ARMATURE = [.026, .026, .038] * 4 + [.005] * 4


def make_model(terrain, seed, terrain_type, level):
  root = ET.parse(XML).getroot()
  root.find("compiler").set("meshdir", str(XML.parent))
  ET.SubElement(root, "option", timestep="0.005", integrator="implicitfast",
                iterations="10", ls_iterations="20", ccd_iterations="50", cone="pyramidal")
  motors = ET.SubElement(root, "actuator")
  for name, armature in zip(JOINTS, ARMATURE):
    root.find(f".//joint[@name='{name}']").set("armature", str(armature))
    ET.SubElement(motors, "motor", name=name, joint=name)
  for geom in root.iter("geom"):
    wheel = geom.get("name", "").endswith("_foot_collision")
    geom.attrib.update(condim="6" if wheel else "1", priority="1" if wheel else "0",
                       friction="0.8 0.05 0.01" if wheel else "1 0.005 0.0005",
                       solimp="0.9 0.95 0.023", solref="0.01 1")
  with tempfile.TemporaryDirectory() as tmp:
    add_terrain(root, Path(tmp), terrain, seed, terrain_type, level)
    model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
  model.stat.meansize = VISUAL_MEANSIZE
  if terrain == EXPORTED_TERRAIN:
    finish_exported_scene(model)
  else:
    fit_view_range(model)
  return model


class As2wSimulator:
  def __init__(self, him="latest", terrain="flat", terrain_seed=42, terrain_type=None,
               terrain_level=0, terrain_column=None, no_shadows=False):
    path = Path(him).expanduser()
    if str(path) == "latest":
      folder = LOG_ROOT / "as2w_rough_him"
      path = max(folder.glob("*/model_*.pt"), key=lambda p: p.stat().st_mtime_ns, default=None)
      if path is None:
        raise FileNotFoundError(f"No As2-W HIM checkpoints in {folder}")
    self.policy = load_him_actor(path, 57, 16, backfill=True)
    if self.policy.history_steps != 6:
      raise ValueError("As2-W HIM requires six 57-D frames")
    print(f"As2-W HIM: {path}")
    self.model = make_model(terrain, terrain_seed, terrain_type, terrain_level)
    self.shadows_enabled = not no_shadows
    if no_shadows:
      self.model.vis.quality.shadowsize = 0
    self.spawn = spawn_position(self.model, terrain, terrain_type, terrain_level, terrain_column)
    self.light = shadow_light_mocap(self.model)
    self.data = mujoco.MjData(self.model)
    self.qadr = np.array([self.model.joint(j).qposadr[0] for j in JOINTS])
    self.vadr = np.array([self.model.joint(j).dofadr[0] for j in JOINTS])
    self.sensor_order = np.argsort(self.qadr)
    self.command = np.zeros(3, dtype=np.float32)
    self.last_action = np.zeros(16, dtype=np.float32)
    self.active = False
    self.reset()

  def reset(self):
    mujoco.mj_resetData(self.model, self.data)
    self.data.qpos[:3] = self.spawn + [0., 0., .42]
    self.data.qpos[self.qadr] = DEFAULT
    self.set_active(self.active)
    follow_shadow_light(self.data, self.light)
    mujoco.mj_forward(self.model, self.data)

  def set_active(self, active):
    self.active = active
    self.policy.reset()
    self.last_action.fill(0)
    self.target = DEFAULT.copy()

  def rotation(self):
    matrix = np.empty(9)
    mujoco.mju_quat2Mat(matrix, self.data.qpos[3:7])
    return matrix.reshape(3, 3)

  def base_velocity(self):
    return self.rotation().T @ self.data.qvel[:3], self.data.qvel[3:6].copy()

  def observation(self):
    delta = self.data.qpos[self.qadr] - DEFAULT
    delta[12:] = 0
    return np.concatenate((
      self.command, self.data.qvel[3:6] * .25, -self.rotation()[2],
      delta[self.sensor_order], self.data.qvel[self.vadr][self.sensor_order] * .05,
      self.last_action,
    )).astype(np.float32)

  @torch.inference_mode()
  def policy_step(self):
    if not self.active:
      return
    action = self.policy(torch.from_numpy(self.observation()[None]))[0].numpy()
    if not np.isfinite(action).all():
      raise FloatingPointError("Non-finite As2-W action")
    self.last_action[:] = np.clip(action, -100., 100.)
    self.target = DEFAULT + SCALE * self.last_action

  def physics_step(self):
    vel = self.data.qvel[self.vadr]
    effort = KP * (self.target - self.data.qpos[self.qadr]) - KD * vel
    effort[12:] = KD[12:] * (self.target[12:] - vel[12:])
    ratio = np.clip(vel / SPEED, -2., 2.)
    self.data.ctrl[:] = np.clip(effort, LIMIT * np.maximum(-1., -1. - ratio),
                                LIMIT * np.minimum(1., 1. - ratio))
    follow_shadow_light(self.data, self.light)
    mujoco.mj_step(self.model, self.data)
