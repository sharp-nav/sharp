"""Threshold action space for the GOAR resolution policy (learned v2).

The validated deterministic controller ranked super-blocks by a task-aware score
and SPLIT the top / MERGE the bottom. This module turns that into a *learned*
global action for SB3 PPO:

    policy emits 3 reals → softmax → (w_merge, w_keep, w_split) band widths
    cut points on the score axis [0,1]:  c1 = w_merge,  c2 = w_merge + w_keep
    score < c1 → MERGE   ·   c1 ≤ score < c2 → KEEP   ·   score ≥ c2 → SPLIT

Per-super-block score (monotone, task dominates so a fine ON-path block never
lands in the MERGE band — the bug we hit with a pure product):

    score = 0.9 * clip(shortcut, 0, 1) + 0.1 * coarseness
    coarseness = 0.5 * frac_medium + 1.0 * frac_coarse

The observation is a fixed-size global summary (budget fill + score histogram +
global level composition), so the policy sees the score *distribution* and the
budget and picks thresholds — exactly the state the deterministic controller used.
Applied to ALL occupied super-blocks (split/merge are no-ops where there is no
headroom, so no explicit headroom mask is needed).
"""
from __future__ import annotations

from itertools import chain

import numpy as np

from sharp.class_levels import GLOBAL_MAP_BASE_RES_CM
from sharp.rl.block_features import (
    compute_block_features,
    compute_level_counts,
    level_composition_from_counts,
)
from sharp.rl.obs_builders import super_block_membership, _group_rows, _njit

# Action codes — must match voxel_map.SparseHierarchicalGrid / rl_policy_ppo.
SPLIT, KEEP, MERGE = 0, 1, 2

N_HIST_BINS = 16
# Obs layout: [f, budget_norm, hist(N_HIST_BINS), frac_fine, frac_med, frac_coarse]
OBS_DIM = 2 + N_HIST_BINS + 3


def _softmax3(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)[:3]
    x = x - x.max()
    e = np.exp(x)
    return e / e.sum()


def thresholds_from_action(action) -> tuple[float, float]:
    """3 reals → (c1, c2) cut points on the score axis, with 0 ≤ c1 ≤ c2 ≤ 1."""
    w = _softmax3(np.asarray(action, dtype=np.float64))
    c1 = float(w[0])
    c2 = float(w[0] + w[1])
    return c1, c2


def actions_from_scores(
    scores: np.ndarray, c1: float, c2: float,
    shortcut: np.ndarray | None = None, onpath_tau: float = 0.0,
    protect_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Carve the score axis into MERGE / KEEP / SPLIT bands, then apply MERGE vetoes.

    Two structural protections turn a MERGE into KEEP (resolution held) regardless
    of where c1 falls; SPLIT decisions from the c2 band are untouched, so a
    protected block can still be refined:

    - On-path merge floor (onpath_tau > 0): protect blocks whose TASK value
      shortcut ≥ onpath_tau. NOTE the `shortcut` feature scores shortcut-POTENTIAL,
      which is ~0 on a straight doorway, so this does NOT protect chokepoints.
    - Route-corridor protect_mask (bool per block): protect blocks the planned
      route actually passes through (computed on a pessimistic FMM upstream). This
      DOES catch the doorway and is the preventive guard against the irreversible
      door-closing trap; prefer it over onpath_tau.
    """
    a = np.full(len(scores), KEEP, dtype=np.int64)
    a[scores >= c2] = SPLIT
    a[scores < c1] = MERGE
    protected = np.zeros(len(scores), dtype=bool)
    if shortcut is not None and onpath_tau > 0.0:
        protected |= np.asarray(shortcut) >= onpath_tau
    if protect_mask is not None:
        protected |= np.asarray(protect_mask, dtype=bool)
    a[(a == MERGE) & protected] = KEEP
    return a


def block_scores(scores_shortcut: np.ndarray, comp: np.ndarray) -> np.ndarray:
    """score = 0.9*shortcut + 0.1*coarseness (task dominates, coarseness breaks ties)."""
    shortcut   = np.clip(scores_shortcut, 0.0, 1.0)
    coarseness = 0.5 * comp[:, 1] + 1.0 * comp[:, 2]   # frac_medium, frac_coarse
    return (0.9 * shortcut + 0.1 * coarseness).astype(np.float32)


def block_scores_route(onpath: np.ndarray, comp: np.ndarray,
                       w_route: float = 0.8) -> np.ndarray:
    """Route-aware score for route_in_score mode:

        score = w_route * on_path + (1 - w_route) * coarseness   (clipped to [0,1])

    Unlike block_scores (which cuts on `shortcut`, ≈0 on the route → the score is
    anti-correlated with the corridor), this puts planned-route membership ON the
    score axis: on-path blocks land in [w_route, 1] and off-path in
    [0, 1-w_route], so a single cut point c1 between them KEEPS the corridor and
    MERGEs off-path — a behaviour the policy can now LEARN (and adapt with the
    budget) instead of getting it from the hard veto. coarseness breaks ties among
    off-path blocks (prefer to merge the already-fine ones, split the coarse)."""
    coarseness = 0.5 * comp[:, 1] + 1.0 * comp[:, 2]
    onp = np.asarray(onpath, dtype=np.float32)
    return np.clip(w_route * onp + (1.0 - w_route) * coarseness,
                   0.0, 1.0).astype(np.float32)


def score_per_byte(scores: np.ndarray, counts: np.ndarray) -> np.ndarray:
    """Re-rank the score axis by value-per-byte: s_i / (bytes a SPLIT of i costs).

    Why this is the *right* axis (sharp/rl/README.md §3, §8): the
    per-step allocation is a knapsack, whose Lagrangian optimum is a single
    threshold on s_i/a_i, not on s_i. Cutting on s_i alone cannot skip a
    high-scoring expensive block — any superlevel set containing a cheap block
    also contains every dearer one above it — so one 1 MB block at s=0.9 wins
    over nine 0.1 MB blocks at s=0.8. On this axis the largest affordable
    prefix IS the water-filling solution.

    Cost is counted in voxels, not bytes: beta (bytes/voxel) is one scalar for
    the whole map, so it cancels out of the ordering.

    The map to [0,1] is by RANK. A threshold rule only ever selects a superlevel
    set, so any monotone map is action-equivalent — and the rank map is the one
    that (a) stays inside the [0,1] the softmax cuts live in whatever the raw
    density range is, (b) leaves NO ties, so every prefix is a legal cut and the
    tie-boundary snapping in budget_cut.py becomes a no-op, and (c) puts no
    block at exactly 0.0 or 1.0, which removes the two score-axis endpoints the
    softmax cannot express. Ties in the raw density go to the cheaper block
    (finer-grained budget use, same value per byte).

    Note the histogram in the threshold obs becomes ~uniform by construction, so
    a policy on this axis reads the fraction of blocks off the cut directly and
    no longer needs the distribution to invert.
    """
    K = len(scores)
    if K == 0:
        return np.zeros(0, dtype=np.float32)
    cost = 7.0 * (counts[:, 1] + counts[:, 2])        # voxels a SPLIT adds
    density = np.asarray(scores, dtype=np.float64) / np.maximum(cost, 1e-9)
    order = np.lexsort((cost, density))               # density asc, cheaper first
    out = np.empty(K, dtype=np.float32)
    out[order] = (np.arange(1, K + 1) / (K + 1)).astype(np.float32)
    return out


def score_histogram(scores: np.ndarray, nbins: int = N_HIST_BINS) -> np.ndarray:
    if len(scores) == 0:
        return np.zeros(nbins, dtype=np.float32)
    h, _ = np.histogram(np.clip(scores, 0.0, 1.0), bins=nbins, range=(0.0, 1.0))
    s = h.sum()
    return (h / s).astype(np.float32) if s > 0 else np.zeros(nbins, dtype=np.float32)


def compute_all_block_scores(
    gm, robot_xyz_cm, agent_helper, delta_buffer_3D, cam_height_cm,
    goal_row, goal_col, block_group_shift, legacy_features: bool = True,
    membership=None,
):
    """Per-occupied-super-block (block_ixs, scores, shortcut, comp, counts, membership).

    Returns block_ixs (K,3) int64, scores (K,) float32, shortcut (K,) float32
    (the raw task value, feats[:,0] — exposed so the caller can apply an on-path
    merge floor and log it without the lossy score→shortcut recovery), comp (K,3)
    level composition, counts (K,3) the absolute per-level voxel counts it was
    normalised from (the SPLIT/MERGE cost model needs them), and the membership
    tuple (reused to apply actions). Without legacy_features the per-block
    features are not computed and scores and shortcut are zeros.
    ``membership`` is a super_block_membership(gm, block_group_shift) result
    the caller already has; it is computed here when not given.
    """
    if membership is None:
        membership = super_block_membership(gm, block_group_shift)
    _, _, _, _super_to_l2, occupied = membership
    blks = list(occupied)
    if not blks:
        empty = np.zeros((0, 3), dtype=np.int64)
        z = np.zeros(0, dtype=np.float32)
        z3 = np.zeros((0, 3), dtype=np.float32)
        return empty, z, z, z3, z3, membership
    ixs = np.array(blks, dtype=np.int64)
    valid = np.ones(len(ixs), dtype=bool)
    if not legacy_features:
        counts = compute_level_counts(ixs, valid, membership)
        comp = level_composition_from_counts(counts)
        z = np.zeros(len(ixs), dtype=np.float32)
        return ixs, z, z.copy(), comp, counts, membership
    feats = compute_block_features(
        global_map_3D=gm, block_ixs=ixs, valid_mask=valid,
        robot_xyz_cm=robot_xyz_cm, agent_helper=agent_helper,
        delta_buffer_3D=delta_buffer_3D, cam_height_cm=cam_height_cm,
        goal_row=goal_row, goal_col=goal_col, base_res_cm=GLOBAL_MAP_BASE_RES_CM,
        _membership=membership, block_group_shift=block_group_shift,
    )
    counts = compute_level_counts(ixs, valid, membership)
    comp = level_composition_from_counts(counts)
    shortcut = np.clip(feats[:, 0], 0.0, 1.0).astype(np.float32)
    scores = block_scores(feats[:, 0], comp)
    return ixs, scores, shortcut, comp, counts, membership


def build_threshold_obs(used_bytes, budget_bytes, scores, comp) -> np.ndarray:
    """Global summary: [f, budget_norm, score_hist(N_HIST_BINS), global fracs(3)]."""
    from sharp.rl.rl_policy_ppo import normalize_budget
    f = float(min(2.0, used_bytes / budget_bytes)) if budget_bytes > 0 else 0.0
    bnorm = normalize_budget(budget_bytes)
    hist = score_histogram(scores)
    if len(comp) > 0:
        gfrac = comp.mean(axis=0).astype(np.float32)   # mean frac_fine/med/coarse
    else:
        gfrac = np.zeros(3, dtype=np.float32)
    return np.concatenate(
        [np.array([f, bnorm], dtype=np.float32), hist, gfrac]).astype(np.float32)


# ── Two-axis action space ─────────────────────────────────────────────────────
#
# One ordering cannot serve both decisions. "Which column is the best to spend
# bytes on" is value per byte spent (value / split_cost), "which column is the
# cheapest to take bytes from" is value lost per byte freed (value /
# merge_gain), and the ends of one axis are useless for the other: an all-fine
# column has zero split cost and can never be merged from the top, an
# all-coarse column has zero merge gain and sits at the bottom with nothing to
# free. So the policy emits two fractions, one per list:
#
#     q_m   fraction of the merge list to MERGE, from the cheap end
#     q_s   fraction of the split list to SPLIT, from the best end
#
# and a column picked by both is KEEP. Value is per footprint (the planner
# reads a 2D cell), cost is per voxel, which is why the ratio is the axis.

from collections import Counter

AXES_OBS_NAMES = [
    'f', 'budget_norm', 'refuse_ema', 'admit_rate_norm', 'splits_refused',
    'k_norm', 'frac_on_path',
    'value_p5', 'value_p10', 'value_p25', 'value_p50',
    'value_p75', 'value_p90', 'value_p95',
    'frac_fine', 'frac_med', 'frac_coarse',
    'merge_gain_q10', 'merge_gain_q25', 'merge_gain_q50', 'merge_gain_q100',
    'split_cost_q10', 'split_cost_q25', 'split_cost_q50',
]
AXES_OBS_DIM = len(AXES_OBS_NAMES)
# Object goal (obs_goal_feats): appended after AXES_OBS_NAMES.
AXES_OBS_GOAL_NAMES = ['found_goal', 'goal_col_frac', 'goal_refused_frac']
MERGE_GAIN_QS = (0.10, 0.25, 0.50, 1.0)
SPLIT_COST_QS = (0.10, 0.25, 0.50)
VALUE_QS = (5, 10, 25, 50, 75, 90, 95)
K_MIN, K_MAX = 1.0, 1e5


def axes_obs_dim(with_goal: bool) -> int:
    return AXES_OBS_DIM + (len(AXES_OBS_GOAL_NAMES) if with_goal else 0)


def fractions_from_action(action) -> tuple[float, float]:
    """2 reals -> (q_m, q_s) through a sigmoid, each in (0, 1)."""
    a = np.clip(np.asarray(action, dtype=np.float64)[:2], -30.0, 30.0)
    q = 1.0 / (1.0 + np.exp(-a))
    return float(q[0]), float(q[1])


LEVEL_SHIFTS_L0_TO_L2 = 2
LEVEL_SHIFTS_L1_TO_L2 = 1
_ENC_B = 1 << 14          # cell coordinates live in (-16384, 16384)


def _enc_cells(col: np.ndarray, cell: np.ndarray) -> np.ndarray:
    """(column id, L2 cell index) -> one int64 per row, for grouping."""
    c = cell.astype(np.int64) + _ENC_B
    return (col.astype(np.int64) << 45) | (c[:, 0] << 30) | (c[:, 1] << 15) | c[:, 2]


def _enc_keys(keys: np.ndarray) -> np.ndarray:
    k = keys.astype(np.int64) + _ENC_B
    return (k[:, 0] << 30) | (k[:, 1] << 15) | k[:, 2]


def compute_axis_costs_ref(ixs: np.ndarray, membership) -> tuple[np.ndarray, np.ndarray]:
    """Reference implementation of compute_axis_costs (Python gather over the
    membership dicts, np.unique on encoded pairs). Kept for the tests."""
    l0_by, l1_by, l2_by = membership[0], membership[1], membership[2]
    K = len(ixs)
    split_cost = np.zeros(K, dtype=np.float64)
    merge_gain = np.zeros(K, dtype=np.float64)
    if K == 0:
        return split_cost, merge_gain
    col_index = {(int(ixs[i, 0]), int(ixs[i, 1]), int(ixs[i, 2])): i for i in range(K)}

    def gather(by):
        cols, keys = [], []
        for sb, ks in by.items():
            i = col_index.get(sb)
            if i is None or not ks:
                continue
            cols.append(np.full(len(ks), i, dtype=np.int64))
            keys.append(np.asarray(ks, dtype=np.int64).reshape(-1, 3))
        if not cols:
            return np.zeros(0, dtype=np.int64), np.zeros((0, 3), dtype=np.int64)
        return np.concatenate(cols), np.concatenate(keys)

    c0, k0 = gather(l0_by)
    c1, k1 = gather(l1_by)
    c2, k2 = gather(l2_by)
    s0 = LEVEL_SHIFTS_L0_TO_L2
    s1 = LEVEL_SHIFTS_L1_TO_L2
    g0 = _enc_cells(c0, k0 >> s0)          # one entry per L0 voxel
    g1 = _enc_cells(c1, k1 >> s1)          # one entry per L1 voxel
    g2 = _enc_cells(c2, k2)                # one entry per L2 voxel

    # Union of every (column, cell) that holds anything.
    cells, inv = np.unique(np.concatenate([g0, g1, g2]), return_inverse=True)
    inv = np.asarray(inv).reshape(-1)
    n = len(cells)
    n0 = np.bincount(inv[:len(g0)], minlength=n).astype(np.float64)
    n1 = np.bincount(inv[len(g0):len(g0) + len(g1)], minlength=n).astype(np.float64)
    has2 = np.bincount(inv[len(g0) + len(g1):], minlength=n) > 0
    col_of = cells >> 45

    # L1 parents the L0 voxels would merge into, and how many do not exist.
    new_par = np.zeros(n, dtype=np.float64)
    if len(g0):
        par = k0 >> 1
        pairs = np.unique(np.column_stack([g0, _enc_keys(par)]), axis=0)
        exists = np.isin(pairs[:, 1], _enc_keys(k1)) if len(k1) else np.zeros(len(pairs), bool)
        cell_ix = np.searchsorted(cells, pairs[:, 0])
        np.add.at(new_par, cell_ix[~exists], 1.0)

    sc = np.where(n1 > 0, 7.0 * n1, np.where(n0 == 0, 7.0 * has2, 0.0))
    mg = np.where(n0 > 0, n0 - new_par, np.where(n1 > 0, n1 - 1.0, 0.0))
    split_cost = np.bincount(col_of, weights=sc, minlength=K)[:K]
    merge_gain = np.bincount(col_of, weights=mg, minlength=K)[:K]
    return split_cost, merge_gain


_COORD_LIMIT = 1 << 20     # |coordinate| bound of the 21-bit row encoding


def _enc_rows(rows: np.ndarray) -> np.ndarray:
    """(n, 3) int64 rows with |coordinate| < 2**20 -> one distinct int64 each."""
    k = rows + _COORD_LIMIT
    return (k[:, 0] << 42) | (k[:, 1] << 21) | k[:, 2]


def _flatten_level(by: dict, sorted_codes: np.ndarray, order: np.ndarray):
    """Every key listed under a super-block that is one of the columns, as
    (keys (n, 3) int64, column index (n,) int64), in dict order."""
    nsb = len(by)
    if nsb == 0:
        return np.zeros((0, 3), np.int64), np.zeros(0, np.int64)
    sb = np.fromiter(chain.from_iterable(by), dtype=np.int64, count=3 * nsb).reshape(nsb, 3)
    lens = np.fromiter(map(len, by.values()), dtype=np.int64, count=nsb)
    n = int(lens.sum())
    keys = np.fromiter(chain.from_iterable(chain.from_iterable(by.values())),
                       dtype=np.int64, count=3 * n).reshape(n, 3)
    if np.abs(sb).max() >= _COORD_LIMIT or (n and np.abs(keys).max() >= _COORD_LIMIT):
        raise ValueError('coordinates exceed the row encoding range')
    # The last column with this index wins, as a dict built from ixs would.
    pos = np.searchsorted(sorted_codes, _enc_rows(sb), side='right') - 1
    found = sorted_codes[np.maximum(pos, 0)] == _enc_rows(sb)
    found &= pos >= 0
    col = np.repeat(order[np.maximum(pos, 0)], lens)
    keep = np.repeat(found, lens)
    if not keep.all():
        keys, col = keys[keep], col[keep]
    return keys, col


if _njit is not None:
    @_njit(cache=True)
    def _axis_costs_nb(cell_gid, ng, lvl, col, par_gid, l1_gid, npg, K):
        # cell_gid: compact L2-cell id per voxel (L0 voxels first, then L1,
        # then L2); lvl, col: level and column per voxel; par_gid: compact
        # id in L1 space of each L0 voxel's parent; l1_gid: the same ids of
        # the L1 voxels. Counts are exact integers accumulated in float64.
        n = cell_gid.shape[0]
        n0 = np.zeros(ng, np.int64)
        n1 = np.zeros(ng, np.int64)
        has2 = np.zeros(ng, np.bool_)
        colg = np.zeros(ng, np.int64)
        for i in range(n):
            g = cell_gid[i]
            colg[g] = col[i]
            if lvl[i] == 0:
                n0[g] += 1
            elif lvl[i] == 1:
                n1[g] += 1
            else:
                has2[g] = True
        present = np.zeros(npg, np.uint8)
        for i in range(l1_gid.shape[0]):
            present[l1_gid[i]] = 1
        new_par = np.zeros(ng, np.int64)
        for i in range(par_gid.shape[0]):
            p = par_gid[i]
            if present[p] == 0:
                present[p] = 2
                new_par[cell_gid[i]] += 1
        split_cost = np.zeros(K, np.float64)
        merge_gain = np.zeros(K, np.float64)
        for g in range(ng):
            if n1[g] > 0:
                sc = 7 * n1[g]
            elif n0[g] == 0 and has2[g]:
                sc = 7
            else:
                sc = 0
            if n0[g] > 0:
                mg = n0[g] - new_par[g]
            elif n1[g] > 0:
                mg = n1[g] - 1
            else:
                mg = 0
            split_cost[colg[g]] += sc
            merge_gain[colg[g]] += mg
        return split_cost, merge_gain


def compute_axis_costs(ixs: np.ndarray, membership) -> tuple[np.ndarray, np.ndarray]:
    """Per column, in voxels: what one SPLIT adds and what one MERGE frees.

    Both act on the finest level present in each L2 cell, one step:
      SPLIT  every L1 -> 8 L0 (+7 each) if the cell holds L1, else the L2
             voxel -> 8 L1 (+7); an all-L0 cell has nothing to split.
      MERGE  every L0 -> its L1 parent if the cell holds L0 (n0 minus the
             parents it creates), else all L1 -> the L2 voxel (n1 - 1).
    Summed over the column's in-band cells. Bytes per voxel is one constant
    for the whole map, so voxel counts are enough to rank on.

    The keys of each level are read into one array per level, the L2 cells
    are grouped by a counting pass, and the per-cell counts are summed per
    column in one compiled loop. Every output is an integer count held in
    float64, so the order of summation does not matter and the values equal
    those of compute_axis_costs_ref. A cell belongs to one column, so grouping
    by cell alone is the same as grouping by (column, cell).
    """
    l0_by, l1_by, l2_by = membership[0], membership[1], membership[2]
    K = len(ixs)
    split_cost = np.zeros(K, dtype=np.float64)
    merge_gain = np.zeros(K, dtype=np.float64)
    if K == 0:
        return split_cost, merge_gain
    if _njit is None:
        return compute_axis_costs_ref(ixs, membership)
    ixs = np.asarray(ixs, dtype=np.int64).reshape(K, 3)
    if np.abs(ixs).max() >= _COORD_LIMIT:
        raise ValueError('coordinates exceed the row encoding range')
    codes = _enc_rows(ixs)
    order = np.argsort(codes, kind='stable')
    sorted_codes = codes[order]

    k0, c0 = _flatten_level(l0_by, sorted_codes, order)
    k1, c1 = _flatten_level(l1_by, sorted_codes, order)
    k2, c2 = _flatten_level(l2_by, sorted_codes, order)
    cells = np.concatenate([k0 >> LEVEL_SHIFTS_L0_TO_L2, k1 >> LEVEL_SHIFTS_L1_TO_L2, k2])
    if cells.shape[0] == 0:
        return split_cost, merge_gain
    col = np.concatenate([c0, c1, c2])
    lvl = np.concatenate([np.zeros(len(k0), np.int64), np.ones(len(k1), np.int64),
                          np.full(len(k2), 2, np.int64)])
    _, cstarts, cell_gid = _group_rows(cells)
    l1space = np.concatenate([k0 >> 1, k1])
    _, pstarts, l1_gid = _group_rows(l1space)
    return _axis_costs_nb(cell_gid, len(cstarts) - 1, lvl, col,
                          l1_gid[:len(k0)], l1_gid[len(k0):], len(pstarts) - 1, K)


def build_axes(value: np.ndarray, split_cost: np.ndarray, merge_gain: np.ndarray):
    """The two ordered candidate lists and each column's position on them.

    Returns (order_s, order_m, split_pos, merge_pos):
      order_s   column indices, best value/split_cost first (ties cheaper first)
      order_m   column indices, lowest value/merge_gain first (ties larger gain first)
      split_pos position on the split list in (0,1), 0 = best; nan if not a candidate
      merge_pos position on the merge list in (0,1), 0 = cheapest; nan if not a candidate
    """
    K = len(value)
    value = np.asarray(value, dtype=np.float64)
    split_pos = np.full(K, np.nan, dtype=np.float32)
    merge_pos = np.full(K, np.nan, dtype=np.float32)

    cand_s = np.flatnonzero(split_cost > 0)
    if len(cand_s):
        dens = value[cand_s] / split_cost[cand_s]
        order_s = cand_s[np.lexsort((split_cost[cand_s], -dens))]
        split_pos[order_s] = np.arange(1, len(order_s) + 1) / (len(order_s) + 1)
    else:
        order_s = np.zeros(0, dtype=np.int64)

    cand_m = np.flatnonzero(merge_gain > 0)
    if len(cand_m):
        dens = value[cand_m] / merge_gain[cand_m]
        order_m = cand_m[np.lexsort((-merge_gain[cand_m], dens))]
        merge_pos[order_m] = np.arange(1, len(order_m) + 1) / (len(order_m) + 1)
    else:
        order_m = np.zeros(0, dtype=np.int64)
    return order_s, order_m, split_pos, merge_pos


def actions_from_axes(K: int, order_s: np.ndarray, order_m: np.ndarray,
                      q_m: float, q_s: float):
    """Cut both lists and resolve conflicts.

    Returns (actions (K,), apply_order (K,), n_merge, n_split, n_both):
    every MERGE comes first in apply_order, then the SPLITs in split-list
    order (so a guard that stops at the first SPLIT that does not fit keeps the
    best prefix), then the KEEPs. A column on both cut prefixes is KEEP.
    """
    n_m = int(round(float(q_m) * len(order_m)))
    n_s = int(round(float(q_s) * len(order_s)))
    merge_set = order_m[:n_m]
    split_set = order_s[:n_s]
    both = np.intersect1d(merge_set, split_set)
    a = np.full(K, KEEP, dtype=np.int64)
    a[merge_set] = MERGE
    a[split_set] = SPLIT
    a[both] = KEEP
    both_s = set(int(b) for b in both)
    m_ord = [int(i) for i in merge_set if int(i) not in both_s]
    s_ord = [int(i) for i in split_set if int(i) not in both_s]
    used = set(m_ord) | set(s_ord)
    rest = [i for i in range(K) if i not in used]
    apply_order = np.asarray(m_ord + s_ord + rest, dtype=np.int64)
    return a, apply_order, n_m, n_s, int(len(both))


def axis_prices(order: np.ndarray, cost_vox: np.ndarray, qs, beta: float,
                budget_bytes: float) -> np.ndarray:
    """Bytes over budget for the first q of the list, at each q in qs."""
    if len(order) == 0 or budget_bytes <= 0:
        return np.zeros(len(qs), dtype=np.float32)
    cum = np.cumsum(cost_vox[order]) * beta
    out = []
    for q in qs:
        j = int(round(q * len(order)))
        out.append(cum[j - 1] / budget_bytes if j > 0 else 0.0)
    return np.asarray(out, dtype=np.float32)


def value_rank(value: np.ndarray) -> np.ndarray:
    """rank(value) / (K + 1), ascending, stable on ties. The axis
    r_score_alloc reads: value alone, no cost."""
    K = len(value)
    if K == 0:
        return np.zeros(0, dtype=np.float32)
    order = np.argsort(np.asarray(value, dtype=np.float64), kind='stable')
    out = np.empty(K, dtype=np.float32)
    out[order] = (np.arange(1, K + 1) / (K + 1)).astype(np.float32)
    return out


def build_axes_obs(used_bytes, budget_bytes, refuse_ema, admit_rate_norm,
                   splits_refused, n_columns, frac_on_path, value, comp,
                   merge_prices, split_prices, goal_feats=None) -> np.ndarray:
    """The two-axis observation, in AXES_OBS_NAMES order, then
    AXES_OBS_GOAL_NAMES when goal_feats is given."""
    from sharp.rl.rl_policy_ppo import normalize_budget
    f = float(min(2.0, used_bytes / budget_bytes)) if budget_bytes > 0 else 0.0
    bnorm = normalize_budget(budget_bytes)
    k = float(np.clip(n_columns, K_MIN, K_MAX))
    k_norm = (np.log(k) - np.log(K_MIN)) / (np.log(K_MAX) - np.log(K_MIN))
    if len(value) > 0:
        vq = np.percentile(np.asarray(value, dtype=np.float64), VALUE_QS)
        gfrac = np.asarray(comp, dtype=np.float32).mean(axis=0)
    else:
        vq = np.zeros(len(VALUE_QS))
        gfrac = np.zeros(3, dtype=np.float32)
    head = np.array([f, bnorm, refuse_ema, admit_rate_norm, splits_refused,
                     k_norm, frac_on_path], dtype=np.float32)
    parts = [
        head, vq.astype(np.float32), gfrac.astype(np.float32),
        np.asarray(merge_prices, dtype=np.float32),
        np.asarray(split_prices, dtype=np.float32),
    ]
    if goal_feats is not None:
        parts.append(np.asarray(goal_feats, dtype=np.float32))
    return np.concatenate(parts).astype(np.float32)
