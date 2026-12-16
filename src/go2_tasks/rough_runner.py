"""Keep Go2 Rough observation units with the policy across play and resume."""

import torch
from mjlab.tasks.velocity.rl import VelocityOnPolicyRunner


class Go2RoughRunner(VelocityOnPolicyRunner):
  def save(self, path: str, infos=None) -> None:
    manager = self.env.unwrapped.observation_manager
    scales = {}
    for group in ("actor", "critic"):
      scales[group] = {}
      for name in ("base_ang_vel", "joint_vel"):
        scale = manager.get_term_cfg(group, name).scale
        scales[group][name] = float(scale) if scale is not None else 1.0
    super().save(path, {**(infos or {}), "go2_rough_scales": scales})

  def load(self, path: str, *args, **kwargs) -> dict:
    infos = super().load(path, *args, **kwargs)
    # Old checkpoints predate scaling. Restore both groups for training resumes.
    scales = (infos or {}).get("go2_rough_scales", {})
    manager = self.env.unwrapped.observation_manager
    for group in ("actor", "critic"):
      for name in ("base_ang_vel", "joint_vel"):
        value = scales.get(group, {}).get(name, 1.0)
        manager.get_term_cfg(group, name).scale = torch.tensor(
          value, dtype=torch.float32, device=self.env.unwrapped.device
        )
    # The wrapper already cached a frame at construction, before load().
    manager.compute(update_history=True)
    return infos
