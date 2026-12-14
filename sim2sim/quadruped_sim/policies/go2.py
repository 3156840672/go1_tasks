"""Go2 paper AMP student and Go2-specific HIM checkpoint selection."""

from __future__ import annotations

from pathlib import Path

import torch
from torch import nn

from .actor import ACTION_DIM
from .him import (
  HIM_CONTRACT_VERSION,
  HIM_HISTORY_STEPS,
  HIM_OBS_DIM,
  HIM_VELOCITY_DIM,
  LOG_ROOT,
  HimActor,
  load_him_actor,
)

# Keep the original Go2 imports available to standalone deployment scripts.
__all__ = [
  "AMP_OBS_DIM",
  "HIM_CONTRACT_VERSION",
  "HIM_HISTORY_STEPS",
  "HIM_OBS_DIM",
  "HIM_VELOCITY_DIM",
  "LOG_ROOT",
  "HimActor",
  "PaperAmpStudentActor",
  "load_him_actor",
  "load_him_policy",
  "load_paper_amp_student",
  "resolve_checkpoint",
]

#: AMP and the LSTM student drop the privileged base linear velocity.
AMP_OBS_DIM = 45


class PaperAmpStudentActor(nn.Module):
  """Stateful inference copy of the paper AMP LSTM student."""

  def __init__(self) -> None:
    super().__init__()
    self.obs_dim = AMP_OBS_DIM
    self.lstm = nn.LSTM(self.obs_dim, 256, batch_first=True)
    self.memory_encoder = nn.Sequential(
      nn.Linear(256, 256),
      nn.ELU(),
      nn.Linear(256, 128),
      nn.ELU(),
      nn.Linear(128, 24),
    )
    self.low_level = nn.Sequential(
      nn.Linear(self.obs_dim + 24, 256),
      nn.ELU(),
      nn.Linear(256, 128),
      nn.ELU(),
      nn.Linear(128, 64),
      nn.ELU(),
      nn.Linear(64, ACTION_DIM),
      nn.Tanh(),
    )
    self.hidden: tuple[torch.Tensor, torch.Tensor] | None = None

  def reset(self, batch_size: int = 1) -> None:
    self.hidden = (
      torch.zeros(1, batch_size, 256),
      torch.zeros(1, batch_size, 256),
    )

  def forward(self, obs: torch.Tensor) -> torch.Tensor:
    if self.hidden is None or self.hidden[0].shape[1] != obs.shape[0]:
      self.reset(obs.shape[0])
    output, self.hidden = self.lstm(obs.unsqueeze(1), self.hidden)
    latent = self.memory_encoder(output[:, 0])
    return self.low_level(torch.cat((obs, latent), dim=-1))


def load_paper_amp_student(checkpoint_path: Path) -> PaperAmpStudentActor:
  checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
  required = {
    "student_state_dict",
    "proprio_dim",
    "latent_dim",
    "lstm_hidden_dim",
  }
  if not required <= checkpoint.keys():
    raise ValueError("Checkpoint is not a paper AMP student")
  if (
    checkpoint["proprio_dim"] != AMP_OBS_DIM
    or checkpoint["latent_dim"] != 24
    or checkpoint["lstm_hidden_dim"] != 256
  ):
    raise ValueError("Paper AMP student dimensions do not match deployment contract")
  actor = PaperAmpStudentActor()
  if not checkpoint.get("bound_action_mean", True):
    actor.low_level[-1] = nn.Identity()
  actor.load_state_dict(checkpoint["student_state_dict"])
  actor.reset()
  return actor.eval()


def resolve_checkpoint(path: str | Path) -> Path:
  """Accept ``latest`` or a missing path and point at a real checkpoint."""
  text = str(path)
  checkpoints = sorted(
    LOG_ROOT.glob("*/*/model_*.pt"),
    key=lambda item: item.stat().st_mtime,
    reverse=True,
  )
  if text in {"latest", "last"}:
    # Other tasks (rough, AMP, ...) also write model_*.pt; only HIM loads here.
    him = [item for item in checkpoints if item.parts[-3] == "go2_him"]
    if not him:
      raise ValueError(f"No checkpoints under {LOG_ROOT}")
    return him[0]
  candidate = Path(text).expanduser()
  if candidate.exists():
    return candidate
  pool = [item for item in checkpoints if item.parts[-3] == "go2_him"]
  recent = "\n".join(f"  {item}" for item in (pool or checkpoints)[:3]) or "  (none)"
  raise ValueError(
    f"Checkpoint not found: {candidate}\n"
    f"Newest checkpoints under {LOG_ROOT}:\n{recent}\n"
    "Pass a real path, or use --him latest."
  )


def load_him_policy(checkpoint_path: str | Path) -> HimActor:
  """Load a HIM checkpoint produced by ``Go2-Velocity-HIM``."""
  return load_him_actor(resolve_checkpoint(checkpoint_path), HIM_OBS_DIM, ACTION_DIM)
