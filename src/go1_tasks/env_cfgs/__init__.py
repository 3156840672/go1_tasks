"""Public Go1 environment factories and observation contracts."""

from typing import Literal

from .amp import unitree_go1_amp_env_cfg
from .base import (
  unitree_go1_flat_env_cfg,
  unitree_go1_rough_env_cfg,
)
from .cts import unitree_go1_cts_env_cfg
from .mob import unitree_go1_mob_env_cfg

TerrainType = Literal["rough", "obstacles"]

__all__ = [
  "TerrainType",
  "unitree_go1_amp_env_cfg",
  "unitree_go1_cts_env_cfg",
  "unitree_go1_flat_env_cfg",
  "unitree_go1_mob_env_cfg",
  "unitree_go1_rough_env_cfg",
]
