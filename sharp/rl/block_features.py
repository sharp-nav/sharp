"""Per-block task-relevant feature computation for the PPO resolution policy.

A "block" here is a *super-block*: a 2^shift cube of L2 voxels (1 L2 voxel
when shift=0). Each super-block gets a 6-dim feature vector:
    [shortcut_score, free_neigh_frac, obstacle_density, level_frac,
     dist_to_goal_norm, dist_to_robot_norm]

shortcut_score    — FMM-based shortcut potential (high = on path to goal).
free_neigh_frac   — fraction of empty horizontal neighbours (door geometry).
obstacle_density  — normalised hit count summed across the super-block.
level_frac        — fraction of L0 voxels present out of super-block capacity.
dist_to_goal_norm — L2 pixel distance to goal pixel, normalised by map size.
dist_to_robot_norm— L2 pixel distance to robot pixel, normalised by map size.

The combined score shortcut_score * free_neigh_frac is used to rank ALL
occupied super-blocks and select top-N/2 (SPLIT candidates) and bottom-N/2
(MERGE candidates) before passing them to the policy.

Membership dicts (l0_by_super, l1_by_super, l2_by_super, occupied_super) are
super-block-indexed and come from obs_builders.super_block_membership.
"""
from __future__ import annotations

import math
import numpy as np

from sharp.class_levels import LEVEL_SHIFTS, GLOBAL_MAP_BASE_RES_CM

_L2_STRIDE     = 1 << LEVEL_SHIFTS[2]   # = 4 (fine indices per L2 step)
_MAX_HIT_COUNT = 100.0                  # rough per-L2-cell hit-count cap

# Canonical names for the columns of compute_block_features' output.
# Order MUST match the assignment to `out[i] = [...]` below.  CSV logging
# uses this list to label history_blocks.csv columns, so any change to the
# feature set should be reflected here in the same commit.
FEATURE_NAMES: list[str] = [
    'shortcut',
    'free_neigh',
    'density',
    'level_frac',
    'dist_goal',
    'dist_robot',
]

# Feature names for the multilevel obs (same 6 dims; level_frac → level_norm).
MULTILEVEL_FEATURE_NAMES: list[str] = [
    'shortcut',
    'free_neigh',
    'density',
    'level_norm',
    'dist_goal',
    'dist_robot',
]

# Per-block resolution composition: of the occupied voxels in the super-block,
# the fraction stored at L0 (fine), L1 (medium), L2 (coarse). The three sum to
# 1 for an occupied block (all-zero for an empty/padded slot). High frac_fine
# means the block is already expensive and a prime MERGE candidate; high
# frac_coarse means it still has SPLIT headroom. Computed by
# compute_level_composition and appended by the 'nearest_levels' obs builder.
LEVEL_COMPOSITION_NAMES: list[str] = [
    'frac_fine',
    'frac_medium',
    'frac_coarse',
]

# Feature set for the 'nearest_levels' obs: the 6 'nearest' features plus the
# 3-way resolution composition above (9 dims total).
NEAREST_LEVELS_FEATURE_NAMES: list[str] = FEATURE_NAMES + LEVEL_COMPOSITION_NAMES


# ---------------------------------------------------------------------------
# Score for top / bottom-N selection  (cheap — called on ALL super-blocks)
# ---------------------------------------------------------------------------

def compute_block_scores(
    global_map_3D,
    all_block_ixs: np.ndarray,    # (K, 3) int64 — all occupied super-blocks
    agent_helper,
    delta_buffer_3D,
    base_res_cm: float = GLOBAL_MAP_BASE_RES_CM,
    _membership: tuple | None = None,  # super_block_membership(...) output
    block_group_shift: int = 0,
) -> np.ndarray:                   # (K,) float32
    """Return shortcut_score * free_neigh_frac for every super-block.

    High → on goal path + door-like geometry → SPLIT candidate.
    Low  → off path OR solid wall            → MERGE candidate.
    """
    K = len(all_block_ixs)
    if K == 0:
        return np.empty(0, dtype=np.float32)

    if _membership is not None:
        _, _, _, _, occupied_super = _membership
    else:
        from sharp.rl.obs_builders import super_block_membership
        _, _, _, _, occupied_super = super_block_membership(
            global_map_3D, block_group_shift)

    fmm_dist   = agent_helper.last_fmm_dist
    fmm_window = agent_helper.last_fmm_window
    fmm_start  = agent_helper.last_fmm_start

    scores = np.zeros(K, dtype=np.float32)
    for i in range(K):
        sb = (int(all_block_ixs[i, 0]),
              int(all_block_ixs[i, 1]),
              int(all_block_ixs[i, 2]))
        sc = _shortcut_score(sb, fmm_dist, fmm_window, fmm_start,
                             delta_buffer_3D, base_res_cm, block_group_shift)
        fn = _free_neigh_frac(sb, occupied_super)
        scores[i] = sc * fn
    return scores


# ---------------------------------------------------------------------------
# Full feature computation  (called only on selected N super-blocks)
# ---------------------------------------------------------------------------

def compute_block_features(
    global_map_3D,
    block_ixs: np.ndarray,         # (N, 3) int64 — selected super-blocks
    valid_mask: np.ndarray,         # (N,)  bool
    robot_xyz_cm: tuple,            # (x, y, z) world cm
    agent_helper,
    delta_buffer_3D,
    cam_height_cm: float,
    goal_row: int = -1,             # goal pixel row in global_map_2D (-1 = unknown)
    goal_col: int = -1,             # goal pixel col in global_map_2D (-1 = unknown)
    base_res_cm: float = GLOBAL_MAP_BASE_RES_CM,
    _membership: tuple | None = None,
    block_group_shift: int = 0,
) -> np.ndarray:                    # (N, 6) float32
    """Compute [shortcut, free_neigh, density, level_frac,
                dist_to_goal_norm, dist_to_robot_norm] for each super-block."""
    N = block_ixs.shape[0]
    out = np.zeros((N, 6), dtype=np.float32)

    if _membership is not None:
        l0_by_super, l1_by_super, l2_by_super, _, occupied_super = _membership
    else:
        from sharp.rl.obs_builders import super_block_membership
        l0_by_super, l1_by_super, l2_by_super, _, occupied_super = (
            super_block_membership(global_map_3D, block_group_shift))

    fmm_dist   = agent_helper.last_fmm_dist
    fmm_window = agent_helper.last_fmm_window
    fmm_start  = agent_helper.last_fmm_start

    # Robot pixel in global_map_2D
    r_xyz = np.array([[robot_xyz_cm[0], robot_xyz_cm[1], robot_xyz_cm[2]]],
                     dtype=np.float32)
    rr, rc = delta_buffer_3D.world_cm_to_full_map_pixel(r_xyz)
    robot_r, robot_c = float(rr[0]), float(rc[0])

    # Map size for normalisation (pixels per side)
    map_size_px = float(
        delta_buffer_3D._offset_x_cm * 2 / delta_buffer_3D._map_resolution
    )

    # Per-super-block normalizers — scale with the L2-child capacity.
    children_per_super = 1 << (3 * block_group_shift)   # 1, 8, 64, ...
    density_norm       = _MAX_HIT_COUNT * children_per_super
    level_frac_norm    = 64.0 * children_per_super       # 64 L0 voxels per L2 cell

    for i in range(N):
        if not valid_mask[i]:
            continue
        sb = (int(block_ixs[i, 0]), int(block_ixs[i, 1]), int(block_ixs[i, 2]))

        shortcut   = _shortcut_score(sb, fmm_dist, fmm_window, fmm_start,
                                     delta_buffer_3D, base_res_cm,
                                     block_group_shift)
        free_neigh = _free_neigh_frac(sb, occupied_super)
        density    = _obstacle_density(sb, global_map_3D,
                                       l0_by_super, l1_by_super, l2_by_super,
                                       density_norm)
        level_f    = _level_frac(sb, l0_by_super, level_frac_norm)

        # Super-block centre → global_map_2D pixel
        cx, cy, cz = _block_center_world_cm(sb, base_res_cm, block_group_shift)
        bxyz = np.array([[cx, cy, cz]], dtype=np.float32)
        br_, bc_ = delta_buffer_3D.world_cm_to_full_map_pixel(bxyz)
        br, bc = float(br_[0]), float(bc_[0])

        dist_robot = min(1.0, math.sqrt((br - robot_r)**2 + (bc - robot_c)**2)
                         / max(map_size_px, 1.0))
        if goal_row >= 0 and goal_col >= 0:
            dist_goal = min(1.0, math.sqrt((br - goal_row)**2 + (bc - goal_col)**2)
                            / max(map_size_px, 1.0))
        else:
            dist_goal = 0.5  # neutral when goal unknown

        out[i] = [shortcut, free_neigh, density, level_f, dist_goal, dist_robot]

    return out


def compute_level_counts(
    block_ixs: np.ndarray,          # (N, 3) int64 — selected super-blocks
    valid_mask: np.ndarray,         # (N,)  bool
    _membership: tuple,             # super_block_membership(...) output
) -> np.ndarray:                    # (N, 3) float32
    """Return [n_l0, n_l1, n_l2] occupied voxel counts per super-block.

    All 0 for an empty or padded slot. Uses the same membership dicts as
    compute_block_features so no extra map traversal is needed. These are the
    absolute counts the SPLIT/MERGE cost model needs (a fraction cannot say how
    many voxels a level change adds); compute_level_composition normalises them.
    """
    N = block_ixs.shape[0]
    out = np.zeros((N, 3), dtype=np.float32)
    l0_by_super, l1_by_super, l2_by_super, _, _ = _membership

    for i in range(N):
        if not valid_mask[i]:
            continue
        sb = (int(block_ixs[i, 0]), int(block_ixs[i, 1]), int(block_ixs[i, 2]))
        out[i] = (len(l0_by_super.get(sb, ())),
                  len(l1_by_super.get(sb, ())),
                  len(l2_by_super.get(sb, ())))

    return out


def level_composition_from_counts(counts: np.ndarray) -> np.ndarray:
    """(N,3) voxel counts -> [frac_fine, frac_medium, frac_coarse] per block."""
    total = counts.sum(axis=1, keepdims=True)
    return np.divide(counts, total, out=np.zeros_like(counts),
                     where=total > 0).astype(np.float32)


def compute_level_composition(
    block_ixs: np.ndarray,          # (N, 3) int64 — selected super-blocks
    valid_mask: np.ndarray,         # (N,)  bool
    _membership: tuple,             # super_block_membership(...) output
) -> np.ndarray:                    # (N, 3) float32
    """Return [frac_fine, frac_medium, frac_coarse] per super-block.

    Each entry is the fraction of the super-block's *occupied* voxels stored at
    L0 / L1 / L2 respectively; the three sum to 1 for an occupied block and are
    all 0 for an empty or padded slot.
    """
    return level_composition_from_counts(
        compute_level_counts(block_ixs, valid_mask, _membership))


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _block_center_world_cm(
    block_ix: tuple,
    base_res_cm: float = GLOBAL_MAP_BASE_RES_CM,
    block_group_shift: int = 0,
) -> tuple:
    stride = _L2_STRIDE * (1 << block_group_shift) * base_res_cm
    return ((block_ix[0] + 0.5) * stride,
            (block_ix[1] + 0.5) * stride,
            (block_ix[2] + 0.5) * stride)


def _shortcut_score(
    block_ix: tuple,
    fmm_dist,
    fmm_window,
    fmm_start,
    delta_buffer_3D,
    base_res_cm: float = GLOBAL_MAP_BASE_RES_CM,
    block_group_shift: int = 0,
) -> float:
    """max(0, 1 - (dist_robot_to_block + min_fmm_neighbor) / fmm_robot)."""
    if fmm_dist is None or fmm_window is None or fmm_start is None:
        return 0.0

    cx, cy, cz = _block_center_world_cm(block_ix, base_res_cm, block_group_shift)
    rows, cols = delta_buffer_3D.world_cm_to_full_map_pixel(
        np.array([[cx, cy, cz]], dtype=np.float32))
    full_row, full_col = int(rows[0]), int(cols[0])

    gx1, _gx2, gy1, _gy2 = fmm_window
    fmm_r = (full_row - gx1) + 1
    fmm_c = (full_col - gy1) + 1
    H, W  = fmm_dist.shape
    if not (0 <= fmm_r < H and 0 <= fmm_c < W):
        return 0.0

    sr = int(round(fmm_start[0]))
    sc = int(round(fmm_start[1]))
    if not (0 <= sr < H and 0 <= sc < W):
        return 0.0

    fill_val  = float(fmm_dist.max())
    fmm_robot = float(fmm_dist[sr, sc])
    if fmm_robot >= fill_val - 0.5 or fmm_robot < 1e-6:
        return 0.0

    min_neighbor = None
    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        nr, nc = fmm_r + dr, fmm_c + dc
        if 0 <= nr < H and 0 <= nc < W:
            val = float(fmm_dist[nr, nc])
            if val < fill_val - 0.5:
                if min_neighbor is None or val < min_neighbor:
                    min_neighbor = val

    if min_neighbor is None:
        return 0.0

    dist_rb = math.sqrt((fmm_r - sr) ** 2 + (fmm_c - sc) ** 2)
    return float(max(0.0, 1.0 - (dist_rb + min_neighbor) / fmm_robot))


def _free_neigh_frac(block_ix: tuple, occupied_super: set) -> float:
    """Fraction of the 4 horizontal super-block neighbours that are empty."""
    bx, by, bz = block_ix
    n_empty = 0
    for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        if (bx + dx, by + dy, bz) not in occupied_super:
            n_empty += 1
    return n_empty / 4.0


def _obstacle_density(
    block_ix: tuple,
    global_map_3D,
    l0_by_super: dict,
    l1_by_super: dict,
    l2_by_super: dict,
    density_norm: float,
) -> float:
    total = 0.0
    for key in l0_by_super.get(block_ix, []):
        f = global_map_3D.levels[0].get(key)
        if f is not None:
            total += float(f[0])
    for key in l1_by_super.get(block_ix, []):
        f = global_map_3D.levels[1].get(key)
        if f is not None:
            total += float(f[0])
    for key in l2_by_super.get(block_ix, []):
        f = global_map_3D.levels[2].get(key)
        if f is not None:
            total += float(f[0])
    return min(1.0, total / density_norm)


def _level_frac(block_ix: tuple, l0_by_super: dict, level_frac_norm: float) -> float:
    return len(l0_by_super.get(block_ix, [])) / level_frac_norm


# ---------------------------------------------------------------------------
# Per-voxel features for the multilevel obs (L0/L1/L2 mixed selection)
# ---------------------------------------------------------------------------

def _shortcut_score_from_pixel(
    row: float,
    col: float,
    fmm_dist,
    fmm_window,
    fmm_start,
) -> float:
    """FMM shortcut score given an already-computed 2D pixel position."""
    if fmm_dist is None or fmm_window is None or fmm_start is None:
        return 0.0
    gx1, _gx2, gy1, _gy2 = fmm_window
    fmm_r = int(row - gx1) + 1
    fmm_c = int(col - gy1) + 1
    H, W = fmm_dist.shape
    if not (0 <= fmm_r < H and 0 <= fmm_c < W):
        return 0.0
    sr, sc = int(round(fmm_start[0])), int(round(fmm_start[1]))
    if not (0 <= sr < H and 0 <= sc < W):
        return 0.0
    fill_val = float(fmm_dist.max())
    fmm_robot = float(fmm_dist[sr, sc])
    if fmm_robot >= fill_val - 0.5 or fmm_robot < 1e-6:
        return 0.0
    min_neighbor = None
    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        nr, nc = fmm_r + dr, fmm_c + dc
        if 0 <= nr < H and 0 <= nc < W:
            val = float(fmm_dist[nr, nc])
            if val < fill_val - 0.5:
                if min_neighbor is None or val < min_neighbor:
                    min_neighbor = val
    if min_neighbor is None:
        return 0.0
    dist_rb = math.sqrt((fmm_r - sr) ** 2 + (fmm_c - sc) ** 2)
    return float(max(0.0, 1.0 - (dist_rb + min_neighbor) / fmm_robot))


def compute_multilevel_features(
    global_map_3D,
    block_ixs: np.ndarray,      # (N, 3) int64 — voxel keys at their own level
    block_levels: np.ndarray,   # (N,) int8 — 0=L0(fine), 1=L1(medium), 2=L2(coarse)
    valid_mask: np.ndarray,     # (N,) bool
    robot_xyz_cm: tuple,
    agent_helper,
    delta_buffer_3D,
    cam_height_cm: float,
    goal_row: int = -1,
    goal_col: int = -1,
    base_res_cm: float = GLOBAL_MAP_BASE_RES_CM,
) -> np.ndarray:                # (N, 6) float32
    """Compute [shortcut, free_neigh, density, level_norm, dist_goal, dist_robot]
    for voxels at mixed levels.

    level_norm encodes resolution: 0.0=L0(fine), 0.5=L1(medium), 1.0=L2(coarse).
    All other features keep the same semantics as compute_block_features but are
    computed per individual voxel rather than per super-block.
    """
    N = block_ixs.shape[0]
    out = np.zeros((N, 6), dtype=np.float32)

    fmm_dist   = agent_helper.last_fmm_dist
    fmm_window = agent_helper.last_fmm_window
    fmm_start  = agent_helper.last_fmm_start

    r_xyz = np.array([[robot_xyz_cm[0], robot_xyz_cm[1], robot_xyz_cm[2]]],
                     dtype=np.float32)
    rr, rc = delta_buffer_3D.world_cm_to_full_map_pixel(r_xyz)
    robot_r, robot_c = float(rr[0]), float(rc[0])

    map_size_px = float(
        delta_buffer_3D._offset_x_cm * 2 / delta_buffer_3D._map_resolution
    )

    for i in range(N):
        if not valid_mask[i]:
            continue
        lvl = int(block_levels[i])
        key = (int(block_ixs[i, 0]), int(block_ixs[i, 1]), int(block_ixs[i, 2]))
        stride_fine = 1 << LEVEL_SHIFTS[lvl]   # 1/2/4 fine-grid steps per voxel edge

        cx = (key[0] + 0.5) * stride_fine * base_res_cm
        cy = (key[1] + 0.5) * stride_fine * base_res_cm
        cz = (key[2] + 0.5) * stride_fine * base_res_cm

        bxyz = np.array([[cx, cy, cz]], dtype=np.float32)
        br_, bc_ = delta_buffer_3D.world_cm_to_full_map_pixel(bxyz)
        br, bc = float(br_[0]), float(bc_[0])

        shortcut = _shortcut_score_from_pixel(br, bc, fmm_dist, fmm_window, fmm_start)

        # Horizontal neighbors at the same level.
        store = global_map_3D.levels[lvl]
        bx, by, bz = key
        n_empty = sum(
            1 for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1))
            if (bx + dx, by + dy, bz) not in store
        )
        free_neigh = n_empty / 4.0

        feat = store.get(key)
        density = min(1.0, float(feat[0]) / _MAX_HIT_COUNT) if feat is not None else 0.0

        level_norm = lvl / 2.0

        dist_robot = min(1.0, math.sqrt((br - robot_r) ** 2 + (bc - robot_c) ** 2)
                         / max(map_size_px, 1.0))
        if goal_row >= 0 and goal_col >= 0:
            dist_goal = min(1.0, math.sqrt((br - goal_row) ** 2 + (bc - goal_col) ** 2)
                            / max(map_size_px, 1.0))
        else:
            dist_goal = 0.5

        out[i] = [shortcut, free_neigh, density, level_norm, dist_goal, dist_robot]

    return out
