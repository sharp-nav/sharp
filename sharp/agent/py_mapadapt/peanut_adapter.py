"""Per-frame mapping update.

Takes the current frame's per-pixel features and world-frame XYZ, inserts
the valid points into the persistent ``GlobalSparseGrid`` at the coarsest
level (L2), and records every L2 cell touched by the insertion into the
``MapDeltaBuffer`` for deferred projection onto ``global_map_2D``.

Path A — the per-frame local 3D grid + ``grid_sample`` projection — has
been removed.  ``GlobalSparseGrid`` is the single 3D source of truth and
``global_map_2D`` is the single 2D source of truth; the per-step RL block
policy mutates ``GlobalSparseGrid`` between map update and planner, and
its moves are projected onto ``global_map_2D`` from ``rl_train.py`` via the
same buffer.
"""

from __future__ import annotations

import numpy as np
import torch

import time


from .memory_tracker import get_active_tracker

# Cumulative timing accumulators (seconds) — reset each episode via reset_timers().
_t_insert: float = 0.0
_t_free_sample: float = 0.0
_t_encode: float = 0.0
_t_free_count: float = 0.0
_t_record: float = 0.0
_t_prune: float = 0.0
_t_erase: float = 0.0
_t_project: float = 0.0
_n_calls: int = 0


def reset_timers() -> None:
    global _t_insert, _t_free_sample, _t_encode, _t_free_count, _t_record, _t_prune, _t_erase, _t_project, _n_calls
    _t_insert = _t_free_sample = _t_encode = _t_free_count = _t_record = _t_prune = _t_erase = _t_project = 0.0
    _n_calls = 0


def get_timers() -> dict:
    """Snapshot of the cumulative map-op timers (seconds) since reset_timers().
    Used by the profiler to attribute the map-update phase per step.

    'free_sample' is the time of _free_sample_keys, which on its fused path
    samples the rays and encodes the keys in one go; 'encode' then only counts
    the separate encoding pass of the sample array path."""
    return {
        'insert':      _t_insert,
        'free_sample': _t_free_sample,
        'encode':      _t_encode,
        'free_count':  _t_free_count,
        'record':      _t_record,
        'prune':       _t_prune,
        'erase':       _t_erase,
        'project':     _t_project,
        'n_calls':     _n_calls,
    }


def print_timers() -> None:
    total = (_t_insert + _t_free_sample + _t_encode + _t_free_count + _t_record
             + _t_prune + _t_erase + _t_project)
    print(
        '[peanut_adapter timing] %d calls | total=%.3fs '
        'insert=%.3fs free_sample=%.3fs encode=%.3fs free_count=%.3fs '
        'record=%.3fs prune=%.3fs erase=%.3fs project=%.3fs' % (
            _n_calls, total,
            _t_insert, _t_free_sample, _t_encode, _t_free_count,
            _t_record, _t_prune, _t_erase, _t_project,
        )
    )


# Free-space ray sampling: one sample every 4 cm along each ray, rays capped
# at 5 m. Shared by the sample array path and the fused ray kernel.
_FREE_STEP_CM: float = 4.0
_FREE_MAX_DEPTH_CM: float = 500.0


def _sample_free_space(
    hit_xyz_cm: np.ndarray,
    camera_xyz_cm: np.ndarray,
    step_cm: float = _FREE_STEP_CM,
    max_depth_cm: float = _FREE_MAX_DEPTH_CM,
) -> np.ndarray:
    """Sample positions along rays from camera to each hit point.

    Returns world-frame positions (in cm) that lie between the camera and
    each depth hit — i.e. confirmed free space.  The hit point itself and
    the camera origin are excluded.

    Args:
        hit_xyz_cm:    ``(M, 3)`` world-frame hit positions in cm.
        camera_xyz_cm: ``(3,)``  camera position in cm.
        step_cm:       sampling step along each ray in cm.
        max_depth_cm:  rays longer than this are capped.

    Returns:
        ``(K, 3)`` float32 array of free-space sample positions.
    """
    rays = hit_xyz_cm - camera_xyz_cm[None, :]          # (M, 3)
    dists = np.linalg.norm(rays, axis=1)                # (M,)

    # Cap very long rays and skip points closer than one step.
    dists = np.minimum(dists, max_depth_cm)
    valid = dists >= step_cm
    if not np.any(valid):
        return np.empty((0, 3), dtype=np.float32)

    rays = rays[valid]
    dists = dists[valid]
    dirs = rays / dists[:, None]                        # (M', 3) unit vectors

    # Build a fixed grid of t values: [step_cm, 2*step_cm, ..., max_steps*step_cm].
    max_steps = int(max_depth_cm / step_cm)
    t = np.arange(1, max_steps + 1, dtype=np.float32) * step_cm   # (max_steps,)

    # Keep only samples strictly before the hit point. t is increasing, so a
    # ray keeps the first n of its steps, n = #{t < dist - step/2}; only those
    # samples are built, ray by ray in step order.
    n_keep = np.searchsorted(t, dists - step_cm * 0.5, side='left')   # (M',)
    ray = np.repeat(np.arange(n_keep.shape[0]), n_keep)
    step = np.arange(ray.shape[0]) - np.repeat(np.cumsum(n_keep) - n_keep, n_keep)
    samples = camera_xyz_cm + dirs[ray] * t[step][:, None]
    return samples.astype(np.float32)


def _free_sample_keys(
    hit_xyz_cm: np.ndarray,
    camera_xyz_cm: np.ndarray,
    grid,
    resolution: float,
    step_cm: float = _FREE_STEP_CM,
    max_depth_cm: float = _FREE_MAX_DEPTH_CM,
) -> tuple:
    """Unique encoded voxel keys per level of a frame's free-space samples and
    the number of those samples, as ``(keys, n_samples)``.

    Takes the grid's fused ray kernel (``encode_free_ray_keys``) when it
    applies, which never builds the ``(N, 3)`` sample array, and otherwise
    samples the rays with ``_sample_free_space`` and encodes the array with
    ``encode_free_sample_keys``. Both give the same keys and count. With no
    sample, ``keys`` is ``None`` and ``n_samples`` is 0.
    """
    fused = grid.encode_free_ray_keys(hit_xyz_cm, camera_xyz_cm, resolution,
                                      step_cm, max_depth_cm)
    if fused is not None:
        return fused
    free_samples = _sample_free_space(hit_xyz_cm, camera_xyz_cm, step_cm, max_depth_cm)
    n_samples = int(free_samples.shape[0])
    if n_samples == 0:
        return None, 0
    return grid.encode_free_sample_keys(free_samples, resolution), n_samples


def update_global_map(
    feat: torch.Tensor,
    coords: torch.Tensor,
    global_map_3D,
    world_xyz_cm: torch.Tensor,
    resolution: float = 1.0,
    rgb_xyz: torch.Tensor | None = None,
    camera_xyz_cm: np.ndarray | None = None,
    default_level: int = 0,
) -> None:
    """Insert valid points into ``global_map_3D`` and auto-record all touched
    cells to the wired delta buffer for deferred projection onto ``global_map_2D``.

    Side-effects only — returns ``None``.

    Parameters
    ----------
    feat:           ``(B, F, N)`` per-point feature vectors.  Channel 0 is
                    the hit indicator, channels 1+ are class scores.
    coords:         ``(B, 3, N)`` local-frame normalised coords in [-1, 1].
                    Used only to drop out-of-frustum points.
    global_map_3D:  ``GlobalSparseGrid`` to insert into (must have delta buffer
                    wired via ``set_delta_buffer``).
    world_xyz_cm:   ``(B, 3, N)`` world-frame XYZ in cm, aligned with ``feat``.
    resolution:     base voxel size in cm (== ``GLOBAL_MAP_BASE_RES_CM``).
    rgb_xyz:        optional ``(B, 3, N)`` RGB in [0, 1] for PLY export.
    camera_xyz_cm:  optional ``(3,)`` world-frame camera position in cm.
                    When provided, free-space rays are cast from the camera
                    to each hit point, free_count is incremented, and pruned
                    voxels are erased via ``erase()`` (column check + buffer).
    """
    if feat.dim() != 3 or coords.dim() != 3 or coords.shape[1] != 3:
        raise ValueError(
            f"bad shapes: feat={feat.shape}, coords={coords.shape}"
        )
    B, F, N = feat.shape
    if world_xyz_cm.shape != (B, 3, N):
        raise ValueError(
            f"world_xyz_cm shape {world_xyz_cm.shape} != ({B}, 3, {N})"
        )

    coords_np = coords.detach().cpu().numpy()              # (B, 3, N)
    feat_np = feat.detach().cpu().float().numpy()           # (B, F, N)
    world_np = world_xyz_cm.detach().cpu().numpy()          # (B, 3, N)
    rgb_np = rgb_xyz.detach().cpu().float().numpy() if rgb_xyz is not None else None

    finest = int(default_level)

    for b in range(B):
        # Drop points outside the local frustum (same gate as splat_feat_nd:
        # accepts coords in (-1, 1) per dim).
        c = coords_np[b]                                    # (3, N)
        in_bounds = (
            (c[0] > -1) & (c[0] < 1)
            & (c[1] > -1) & (c[1] < 1)
            & (c[2] > -1) & (c[2] < 1)
        )
        if not np.any(in_bounds):
            continue

        feats_b = feat_np[b].T[in_bounds]                   # (M, F)
        world_b = world_np[b].T[in_bounds]                  # (M, 3) cm
        rgb_b = rgb_np[b].T[in_bounds] if rgb_np is not None else None

        global _t_insert, _t_free_sample, _t_encode, _t_free_count, _t_record, _t_prune, _t_erase, _t_project, _n_calls
        _n_calls += 1

        ix_world = np.floor(world_b / resolution).astype(np.int64)   # (M, 3)
        levels = np.full(ix_world.shape[0], finest, dtype=np.int64)
        _t0 = time.perf_counter()
        global_map_3D.insert(ix_world, feats_b, levels, rgb=rgb_b)
        _t_insert += time.perf_counter() - _t0

        # Cast free-space rays from camera through the scene and increment
        # free_count for every existing voxel pierced before the hit point.
        # Then prune voxels where free_count > hit_count (boundary artifacts).
        # prune_by_free_count() calls erase() internally, which handles both
        # the 3D deletion and the 2D delta-buffer recording (column check included).
        if camera_xyz_cm is not None:
            # The frame's free-space samples as their unique per-level encoded
            # keys and their count. Both consumers below need exactly the same
            # keys at the same resolution, so they are computed once here.
            _t0 = time.perf_counter()
            keys, n_samples = _free_sample_keys(world_b, camera_xyz_cm,
                                                global_map_3D, resolution)
            _t_free_sample += time.perf_counter() - _t0

            if n_samples > 0:
                _t0 = time.perf_counter()
                global_map_3D.increment_free_count(n_samples, resolution,
                                                   keys=keys)
                _t_free_count += time.perf_counter() - _t0
                # Cache this frame's per-level encoded keys (at the SAME
                # resolution used here) so SPLIT can replay accumulated viewing
                # history against newly-created children (the pruning cache).
                _t0 = time.perf_counter()
                global_map_3D.record_free_samples(n_samples, resolution,
                                                  keys=keys)
                _t_record += time.perf_counter() - _t0

            _t0 = time.perf_counter()
            global_map_3D.prune_by_free_count(resolution)
            _t_prune += time.perf_counter() - _t0

        tracker = get_active_tracker()
        if tracker is not None:
            tracker.record(global_map_3D)
