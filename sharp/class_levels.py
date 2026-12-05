"""Thin loader that exposes class-level constants from the YAML config.

The canonical source of truth lives in ``configs/class_levels/default.yaml``.
This module reads it once at import time and re-exposes the values as
module-level constants so consumers can keep importing them directly:

    from sharp.class_levels import GLOBAL_MAP_BASE_RES_CM, LEVEL_SHIFTS, ...

See the YAML file for documentation of each field. The env var
``GLOBAL_MAP_BASE_RES_CM`` overrides the L0 voxel size (read at import, so it
cannot be a Hydra override).
"""

import os
from pathlib import Path

from omegaconf import OmegaConf

_CFG_PATH = Path(__file__).resolve().parents[1] / "configs" / "class_levels" / "default.yaml"
_cfg = OmegaConf.load(_CFG_PATH)

GLOBAL_MAP_BASE_RES_CM: float = float(
    os.environ.get('GLOBAL_MAP_BASE_RES_CM', _cfg.GLOBAL_MAP_BASE_RES_CM))
LEVEL_SHIFTS: list = list(_cfg.LEVEL_SHIFTS)
NUM_LEVELS: int = int(_cfg.NUM_LEVELS)
CLASS_LEVELS: dict = {int(k): int(v) for k, v in OmegaConf.to_container(_cfg.CLASS_LEVELS).items()}
DEFAULT_CLASS_LEVEL: int = int(_cfg.DEFAULT_CLASS_LEVEL)
OBSTACLE_LEVEL: int = int(_cfg.OBSTACLE_LEVEL)
