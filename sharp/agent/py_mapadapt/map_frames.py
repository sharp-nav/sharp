"""Per-step dump of a GlobalSparseGrid with the robot pose, for replaying how
the semantic 3D map grows (``scripts/map_frames.py`` rebuilds it). The
format is documented for readers in ``MAPFRAMES.md`` at the repo root.

One directory per episode::

    meta.json        frame conventions, voxel size, class names/colours
    step_0000.npz    keyframe: every voxel of the map right after reset()
    step_0001.npz    delta: voxels added/changed, voxels removed, this step
    ...

Each ``step_NNNN.npz`` holds:

* ``level`` (N,) uint8, ``key`` (N, 3) int32 — voxels that exist after this
  step and were added or changed by it (in a keyframe: all voxels);
* ``cls`` (N,) int8 — dominant semantic class, -1 = no confident class
  (same rule as ``ply_export``'s ``by_class``, so a replay matches the PLY);
* ``rgb`` (N, 3) uint8 — mean observed colour;
* ``del_level`` (M,) uint8, ``del_key`` (M, 3) int32 — voxels removed;
* ``pose`` (4,) float32 — robot camera x, y, z (m) and heading (rad), in the
  grid frame, after this step's action and map update.

Applying the frames in order (keyframe, then each delta: drop ``del_*``, then
upsert ``key``) reproduces the map exactly at every step.
"""

from __future__ import annotations

import json
import os

import numpy as np

from sharp.class_levels import GLOBAL_MAP_BASE_RES_CM, LEVEL_SHIFTS
from sharp.constants import coco_categories
from .ply_export import _CLASS_COLORS
from .voxel_map import GlobalSparseGrid


def write_meta(ep_dir: str, extra: dict) -> None:
    os.makedirs(ep_dir, exist_ok=True)
    meta = {
        'base_res_cm': GLOBAL_MAP_BASE_RES_CM,
        'level_shifts': list(LEVEL_SHIFTS),
        'voxel_centre_m': '(key + 0.5) * 2**level_shifts[level] * base_res_cm / 100',
        'frame': 'x, y horizontal, z up (cm/100); heading theta faces (cos theta, sin theta)',
        'class_names': sorted(coco_categories, key=coco_categories.get),
        'class_colors': [list(c) for c in _CLASS_COLORS],
        **extra,
    }
    with open(os.path.join(ep_dir, 'meta.json'), 'w') as fh:
        json.dump(meta, fh, indent=1)


def _voxel_state(gm: GlobalSparseGrid, items: list,
                 confidence_threshold: float = 0.01) -> dict:
    n = len(items)
    level = np.array([lv for lv, _ in items], dtype=np.uint8)
    key = np.array([k for _, k in items], dtype=np.int32).reshape(n, 3)
    vecs = np.array([gm.levels[lv][k] for lv, k in items], dtype=np.float32).reshape(n, gm.F)
    rgb_sum = np.array([gm.rgb_sum_levels[lv].get(k, (0.5, 0.5, 0.5)) for lv, k in items],
                       dtype=np.float32).reshape(n, 3)
    sem = vecs[:, 1:]
    cls = np.full(n, -1, dtype=np.int8)
    if sem.shape[1] > 0 and n:
        mx = sem.max(axis=1)
        ok = (mx > 1e-3) & ((mx - sem.mean(axis=1)) >= confidence_threshold)
        cls[ok] = np.argmax(sem[ok], axis=1)
    hits = np.maximum(vecs[:, :1], 1.0)
    rgb = np.clip(rgb_sum / hits * 255.0, 0, 255).astype(np.uint8)
    return {'level': level, 'key': key, 'cls': cls, 'rgb': rgb}


def write_frame(gm: GlobalSparseGrid, ep_dir: str, step: int, pose) -> None:
    """Write step ``step``: a keyframe when ``gm.changed_keys`` is None (then
    start logging changes), else the changes since the previous frame."""
    if gm.changed_keys is None:
        live = [(lv, k) for lv in range(gm.num_levels) for k in gm.levels[lv]]
        gone = []
    else:
        live = [(lv, k) for lv, k in gm.changed_keys if k in gm.levels[lv]]
        gone = [(lv, k) for lv, k in gm.changed_keys if k not in gm.levels[lv]]
    gm.changed_keys = set()
    np.savez_compressed(
        os.path.join(ep_dir, f'step_{step:04d}.npz'),
        **_voxel_state(gm, live),
        del_level=np.array([lv for lv, _ in gone], dtype=np.uint8),
        del_key=np.array([k for _, k in gone], dtype=np.int32).reshape(len(gone), 3),
        pose=np.asarray(pose, dtype=np.float32))
