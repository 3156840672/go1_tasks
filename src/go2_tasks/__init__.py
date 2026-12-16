"""Unitree Go2 locomotion tasks for mjlab."""

from __future__ import annotations

from functools import partial

from mjlab.tasks.registry import list_tasks, register_mjlab_task
from mjlab.tasks.velocity.rl import VelocityOnPolicyRunner

from go1_tasks.mob_runner import MobOnPolicyRunner

from .dreamwaq import DreamWaQRunner
from .env_cfgs import (
  unitree_go2_amp_env_cfg,
  unitree_go2_cts_env_cfg,
  unitree_go2_dreamwaq_env_cfg,
  unitree_go2_flat_env_cfg,
  unitree_go2_him_env_cfg,
  unitree_go2_mob_env_cfg,
  unitree_go2_paper_amp_baseline_env_cfg,
  unitree_go2_paper_amp_env_cfg,
  unitree_go2_rough_amp_env_cfg,
  unitree_go2_rough_env_cfg,
)
from .rl_cfg import unitree_go2_paper_amp_runner_cfg, unitree_go2_ppo_runner_cfg
from .rough_runner import Go2RoughRunner

_SPECS = {
  "rough": (unitree_go2_rough_env_cfg, Go2RoughRunner),
  "flat": (unitree_go2_flat_env_cfg, VelocityOnPolicyRunner),
  "mob": (unitree_go2_mob_env_cfg, MobOnPolicyRunner),
  "amp": (unitree_go2_amp_env_cfg, VelocityOnPolicyRunner),
  "rough_amp": (unitree_go2_rough_amp_env_cfg, VelocityOnPolicyRunner),
  "paper_amp_teacher": (unitree_go2_paper_amp_baseline_env_cfg, VelocityOnPolicyRunner),
  "cts": (unitree_go2_cts_env_cfg, VelocityOnPolicyRunner),
  "him": (unitree_go2_him_env_cfg, VelocityOnPolicyRunner),
  "dreamwaq": (unitree_go2_dreamwaq_env_cfg, DreamWaQRunner),
  "dreamwaq_foot_obs": (
    partial(unitree_go2_dreamwaq_env_cfg, critic_foot_obs=True),
    DreamWaQRunner,
  ),
}

TASK_IDS = {
  "rough": "Go2-Velocity-Rough",
  "flat": "Go2-Velocity-Flat",
  "mob": "Go2-Velocity-MoB",
  "amp": "Go2-Velocity-AMP",
  "rough_amp": "Go2-Velocity-Rough-AMP",
  "paper_amp_teacher": "Go2-Velocity-Rough-AMP-Teacher",
  "cts": "Go2-Velocity-CTS",
  "him": "Go2-Velocity-HIM",
  "dreamwaq": "Go2-Velocity-DreamWaQ",
  "dreamwaq_foot_obs": "Go2-Velocity-DreamWaQ-FootObs",
}


def register_tasks() -> list[str]:
  """Register every Go2 task not already present and return new task IDs."""
  taken = set(list_tasks())
  registered: list[str] = []
  for key, (env_cfg, runner_cls) in _SPECS.items():
    task_id = TASK_IDS[key]
    if task_id in taken:
      continue
    register_mjlab_task(
      task_id=task_id,
      env_cfg=env_cfg(),
      play_env_cfg=env_cfg(play=True),
      rl_cfg=unitree_go2_ppo_runner_cfg(key),
      runner_cls=runner_cls,
    )
    registered.append(task_id)
    taken.add(task_id)
  return registered


def task_id(task: str) -> str:
  try:
    return TASK_IDS[task.lower()]
  except KeyError as exc:
    raise KeyError(f"Unknown Go2 task: {task}") from exc


register_tasks()

__all__ = [
  "TASK_IDS",
  "register_tasks",
  "task_id",
  "unitree_go2_paper_amp_env_cfg",
  "unitree_go2_paper_amp_runner_cfg",
]
