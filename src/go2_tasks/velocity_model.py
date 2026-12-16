"""Standard RSL-RL MLP with backwards-compatible observation units."""

import torch
from rsl_rl.models import MLPModel
from rsl_rl.modules import EmpiricalNormalization


class Go2VelocityModel(MLPModel):
  """Restore the checkpoint's normalization mode, including during Play reloads."""

  @torch.inference_mode(False)
  def load_state_dict(self, state_dict, strict=True, assign=False):
    # Identity has no buffers. Keep strict loading for incomplete statistics.
    normalized = any(key.startswith("obs_normalizer.") for key in state_dict)
    # Rollouts can leave _std as an inference tensor. Rebuild the buffer
    # before loading so a live runner can also restore a training checkpoint.
    normalizer = (
      EmpiricalNormalization(self.obs_dim) if normalized else torch.nn.Identity()
    )
    self.obs_normalizer = normalizer.to(next(self.parameters()).device)
    self.obs_normalizer.train(self.training)
    self.obs_normalization = normalized
    return super().load_state_dict(state_dict, strict=strict, assign=assign)
