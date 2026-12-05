"""Pure observation-building functions for GOAR envs.

Each function takes explicit state (no self) and returns:
    (obs_dict, block_ixs, valid_mask)

where block_ixs (N, 3) int64 and valid_mask (N,) bool are the env's
step-persistent side-outputs that _apply_actions() needs.
"""
from __future__ import annotations

import gc
import os
from itertools import chain

import numpy as np

from sharp.class_levels import GLOBAL_MAP_BASE_RES_CM, LEVEL_SHIFTS
from sharp.rl.block_features import (
    FEATURE_NAMES as _BF_FEATURE_NAMES,
    MULTILEVEL_FEATURE_NAMES as _ML_FEATURE_NAMES,
    NEAREST_LEVELS_FEATURE_NAMES as _NL_FEATURE_NAMES,
    compute_block_features,
    compute_block_scores,
    compute_level_composition,
    compute_multilevel_features,
)
from sharp.rl.rl_policy_ppo import build_budget_channel


# ── Column-block mode (module state, set once by the env) ─────────────────────
# When enabled, super-blocks are 2D (x, y) COLUMNS: the super-block z-index is
# forced to 0, so one block is the whole vertical extent of an (x, y) footprint.
#
# The z-band [_Z_LO_CM, _Z_HI_CM] — the influential BEV obstacle band
# [25, cam+1], the only heights the planner's obstacle projection reads —
# decides what a column is SCORED on, so refinement is steered by what can
# actually change navigation. It does NOT decide what the column owns: the
# action applies to the column's full height, floor and ceiling included, and a
# column with nothing in the band simply scores 0 (which puts it in the MERGE
# band). A voxel's height is tested by extent overlap, not by its centre.
_COLUMN_BLOCKS = False
_Z_LO_CM = 25.0
_Z_HI_CM = 200.0
# Per-level count of voxels outside the height band on the last
# super_block_membership() call (column mode only; zeros otherwise).
LAST_OOB_COUNTS = [0, 0, 0]


def set_column_mode(enabled: bool, z_lo_cm: float, z_hi_cm: float) -> None:
    """Configure column-block mode + the influential z-band (cm). Call once at
    env init before any super_block_membership() call."""
    global _COLUMN_BLOCKS, _Z_LO_CM, _Z_HI_CM
    _COLUMN_BLOCKS = bool(enabled)
    _Z_LO_CM = float(z_lo_cm)
    _Z_HI_CM = float(z_hi_cm)


# ── Super-block membership ────────────────────────────────────────────────────
#
# A "super-block" groups a 2^shift cube of L2 voxels (1 cube when shift=0).
# Its index is the L2 index right-shifted by `shift`. The membership helper
# builds super-block-indexed dicts of voxel keys at each level, plus a
# super -> sorted list of occupied L2 children map used to expand a single
# super-block action into per-L2 calls to gm.apply_block_actions.

# Per-obs-builder feature schema.  Keys MUST match the obs.kind values in
# configs/obs/*.yaml (and the keys of _OBS_BUILDERS in goar_env.py).
# When you add a new obs builder with a different feature set, register its
# feature names here so the CSV logger picks up the new schema automatically.
OBS_FEATURE_NAMES: dict[str, list[str]] = {
    'full':          list(_BF_FEATURE_NAMES),
    'nearest':       list(_BF_FEATURE_NAMES),
    'nearest_levels': list(_NL_FEATURE_NAMES),
    'memory_scalar': [],  # scalar obs has no per-block features
    'multilevel':    list(_ML_FEATURE_NAMES),
}


def get_obs_feature_names(obs_kind: str) -> list[str]:
    """Return the per-block feature names produced by the obs builder for `kind`.

    Raises KeyError when the kind isn't registered so misconfigurations surface
    at startup, not silently in the CSV header.
    """
    if obs_kind not in OBS_FEATURE_NAMES:
        raise KeyError(
            f'obs.kind={obs_kind!r} has no entry in OBS_FEATURE_NAMES; add one '
            f'to sharp/rl/obs_builders.py so history_blocks.csv can label its '
            f'feature columns.')
    return list(OBS_FEATURE_NAMES[obs_kind])


def super_block_membership_ref(gm, shift: int):
    """Reference implementation of super_block_membership: one Python loop
    over every voxel key. Kept for the tests and for the runtime check mode
    (environment variable GOAR_CHECK_MEMBERSHIP=1), which runs it next to the
    vectorised version on every call and compares every structure.

    Returns:
        l0_by_super, l1_by_super, l2_by_super: dicts mapping a super-block
            index to a list of voxel keys at that level (at that level's
            grid, not fine-grid).
        super_to_l2_children: dict mapping a super-block index to the
            sorted list of L2 cell indices inside it that contain any voxel.
        occupied_super: set of super-block indices with any occupancy.
    """
    # Right-shift to map a key at each level up to a super-block index.
    s0 = (LEVEL_SHIFTS[2] - LEVEL_SHIFTS[0]) + shift
    s1 = (LEVEL_SHIFTS[2] - LEVEL_SHIFTS[1]) + shift
    s2 = shift
    # Shifts mapping a key at each level up to its L2-cell index.
    l2_shift_l0 = LEVEL_SHIFTS[2] - LEVEL_SHIFTS[0]
    l2_shift_l1 = LEVEL_SHIFTS[2] - LEVEL_SHIFTS[1]

    # Column mode: keep only voxels whose vertical extent overlaps the band,
    # and force the super-block z-index to 0 so blocks are (x, y) columns.
    # The L2 children keep their real 3D index, so apply_block_actions
    # refines exactly the in-band L2 cells of the column.
    col = _COLUMN_BLOCKS
    base = GLOBAL_MAP_BASE_RES_CM
    zlo, zhi = _Z_LO_CM, _Z_HI_CM

    # In-band or out-of-band is decided once per L2 CELL: the cell's vertical
    # extent [z*h2, (z+1)*h2) overlaps [zlo, zhi] exactly when its index lies
    # in the contiguous range from the cell containing zlo to the cell
    # containing zhi. Every finer voxel inherits its L2 cell's verdict, so a
    # SPLIT can never push a child out of the controlled set and a MERGE on
    # the column takes all of the cell's children with it. The grid's
    # height-band pin (GlobalSparseGrid.set_pin_band) uses the same rule.
    h2 = (1 << LEVEL_SHIFTS[2]) * base
    z_lo2, z_hi2 = int(zlo // h2), int(zhi // h2)

    def _in_band(key, lvl):
        z2 = key[2] >> (LEVEL_SHIFTS[2] - LEVEL_SHIFTS[lvl])
        return z_lo2 <= z2 <= z_hi2

    l0_by_super: dict[tuple, list] = {}
    l1_by_super: dict[tuple, list] = {}
    l2_by_super: dict[tuple, list] = {}
    children:    dict[tuple, set]  = {}
    oob = [0, 0, 0]

    # In column mode a column OWNS only its in-band L2 cells: out-of-band
    # cells are pinned at L2 by the grid and no action reaches them. In-band
    # is per L2 cell, so ownership and scoring agree on every voxel.
    for key in gm.levels[0]:
        if col and not _in_band(key, 0):
            oob[0] += 1
            continue
        sb  = (key[0] >> s0, key[1] >> s0, 0 if col else key[2] >> s0)
        l2c = (key[0] >> l2_shift_l0, key[1] >> l2_shift_l0, key[2] >> l2_shift_l0)
        children.setdefault(sb, set()).add(l2c)
        l0_by_super.setdefault(sb, []).append(key)
    for key in gm.levels[1]:
        if col and not _in_band(key, 1):
            oob[1] += 1
            continue
        sb  = (key[0] >> s1, key[1] >> s1, 0 if col else key[2] >> s1)
        l2c = (key[0] >> l2_shift_l1, key[1] >> l2_shift_l1, key[2] >> l2_shift_l1)
        children.setdefault(sb, set()).add(l2c)
        l1_by_super.setdefault(sb, []).append(key)
    for key in gm.levels[2]:
        if col and not _in_band(key, 2):
            oob[2] += 1
            continue
        sb = (key[0] >> s2, key[1] >> s2, 0 if col else key[2] >> s2)
        children.setdefault(sb, set()).add(key)
        l2_by_super.setdefault(sb, []).append(key)

    global LAST_OOB_COUNTS
    LAST_OOB_COUNTS = oob
    super_to_l2_children = {sb: sorted(v) for sb, v in children.items()}
    return l0_by_super, l1_by_super, l2_by_super, super_to_l2_children, set(children)


# ── Vectorised membership ─────────────────────────────────────────────────────
#
# The reference above walks every key in Python. The version below reads each
# level's keys into one (n, 3) int64 array, groups rows by their super-block
# (or L2 block) with a counting pass, and assembles the dicts from slices of
# the key list. Every order is reproduced: a dict's keys follow the first
# appearance of the group while walking the level in dict order, each list
# keeps the level's dict order, the children lists are sorted, and the
# occupied set is built from a dict with the same key sequence, so it iterates
# the same way as set(children) in the reference. The per-column sums in
# merge_block and the tie-breaks of the ranked lists depend on these orders.

try:
    from numba import njit as _njit
except Exception:          # numba missing: the numpy sort path below
    _njit = None

# Largest group box (cells) marked in the counting array; above it, the
# rows are grouped by a stable sort instead.
_DENSE_MAX_CELLS = 1 << 21
_CHECK_MEMBERSHIP = os.environ.get('GOAR_CHECK_MEMBERSHIP', '') not in ('', '0')

if _njit is not None:
    @_njit(cache=True)
    def _box_nb(rows):
        lo = rows[0].copy()
        hi = rows[0].copy()
        for i in range(rows.shape[0]):
            for c in range(3):
                v = rows[i, c]
                if v < lo[c]:
                    lo[c] = v
                if v > hi[c]:
                    hi[c] = v
        return lo, hi

    @_njit(cache=True)
    def _dense_codes_nb(rows, lo, sy, sz):
        # Row-major cell index inside the box: monotone in the lexicographic
        # order of the (x, y, z) rows.
        n = rows.shape[0]
        out = np.empty(n, np.int64)
        for i in range(n):
            out[i] = ((rows[i, 0] - lo[0]) * sy + (rows[i, 1] - lo[1])) * sz + (rows[i, 2] - lo[2])
        return out

    @_njit(cache=True)
    def _group_dense_nb(codes, slot):
        # Groups in first-appearance order; within a group, index order.
        # slot is a workspace of -1 that is left as it was found.
        n = codes.shape[0]
        gid = np.empty(n, np.int64)
        ng = 0
        for i in range(n):
            c = codes[i]
            s = slot[c]
            if s < 0:
                s = ng
                slot[c] = s
                ng += 1
            gid[i] = s
        starts = np.zeros(ng + 1, np.int64)
        for i in range(n):
            starts[gid[i] + 1] += 1
        for g in range(ng):
            starts[g + 1] += starts[g]
        pos = starts[:-1].copy()
        perm = np.empty(n, np.int64)
        for i in range(n):
            g = gid[i]
            perm[pos[g]] = i
            pos[g] += 1
        for i in range(n):
            slot[codes[i]] = -1
        return perm, starts, gid

    @_njit(cache=True)
    def _sorted_unique_in_groups_nb(codes, perm, starts):
        # For each group of perm, the indices of its distinct codes in
        # ascending code order, kept sorted by insertion while the group is
        # read (a group holds few distinct codes). Returns the selected
        # indices and the group offsets into them.
        ng = starts.shape[0] - 1
        sel = np.empty(perm.shape[0], np.int64)
        val = np.empty(perm.shape[0], np.int64)
        offs = np.zeros(ng + 1, np.int64)
        m = 0
        for g in range(ng):
            base = m
            for k in range(starts[g], starts[g + 1]):
                j = perm[k]
                v = codes[j]
                lo = base
                hi = m
                while lo < hi:
                    mid = (lo + hi) >> 1
                    if val[mid] < v:
                        lo = mid + 1
                    else:
                        hi = mid
                if lo < m and val[lo] == v:
                    continue
                for q in range(m, lo, -1):
                    val[q] = val[q - 1]
                    sel[q] = sel[q - 1]
                val[lo] = v
                sel[lo] = j
                m += 1
            offs[g + 1] = m
        return sel[:m], offs

_SLOT = [np.full(1 << 16, -1, np.int32)]


def _box(rows: np.ndarray):
    """Per-axis minimum and maximum of (n, 3) int64 rows, n > 0."""
    if _njit is not None:
        return _box_nb(rows)
    return rows.min(axis=0), rows.max(axis=0)


def _lex_codes(rows: np.ndarray) -> np.ndarray:
    """One int64 per row, equal for equal rows and increasing in the
    lexicographic order of (x, y, z); None when the box does not fit."""
    n = rows.shape[0]
    if n == 0:
        return np.zeros(0, np.int64)
    lo, hi = _box(rows)
    sx, sy, sz = (int(h - l) + 1 for h, l in zip(hi, lo))
    if sx * sy * sz >= (1 << 62):
        return None
    if _njit is not None:
        return _dense_codes_nb(rows, lo, sy, sz)
    return ((rows[:, 0] - lo[0]) * sy + (rows[:, 1] - lo[1])) * sz + (rows[:, 2] - lo[2])


def _group_sort(rows: np.ndarray):
    """_group_rows by a stable lexicographic sort (no numba, or a huge box)."""
    n = rows.shape[0]
    order = np.lexsort((rows[:, 2], rows[:, 1], rows[:, 0]))
    sr = rows[order]
    brk = np.flatnonzero(np.any(sr[1:] != sr[:-1], axis=1)) + 1
    st = np.concatenate(([0], brk, [n]))
    first = order[st[:-1]]                       # first index of each group
    grp = np.argsort(first)                      # groups by first appearance
    sizes = np.diff(st)[grp]
    starts = np.concatenate(([0], np.cumsum(sizes)))
    rep = np.repeat(np.arange(len(grp)), sizes)
    src = st[:-1][grp][rep] + (np.arange(n) - starts[:-1][rep])
    perm = order[src]
    gid = np.empty(n, np.int64)
    gid[perm] = rep
    return perm, starts, gid


def _group_rows(rows: np.ndarray):
    """Group equal rows of an (n, 3) int64 array.

    Returns (perm, starts, gid): perm lists the row indices grouped, the
    groups in order of their first row and each group in row order;
    starts (ng + 1,) bounds the groups inside perm; gid (n,) is each row's
    group number in that order.
    """
    n = rows.shape[0]
    if n == 0:
        return np.zeros(0, np.int64), np.zeros(1, np.int64), np.zeros(0, np.int64)
    if _njit is None:
        return _group_sort(rows)
    lo, hi = _box(rows)
    sx, sy, sz = (int(h - l) + 1 for h, l in zip(hi, lo))
    ncell = sx * sy * sz
    if ncell > _DENSE_MAX_CELLS:
        return _group_sort(rows)
    slot = _SLOT[0]
    if slot.shape[0] < ncell:
        slot = np.full(max(ncell, 2 * slot.shape[0]), -1, np.int32)
        _SLOT[0] = slot
    codes = _dense_codes_nb(rows, lo, sy, sz)
    return _group_dense_nb(codes, slot)


def _row_tuples(rows: np.ndarray) -> list:
    """(m, 3) int64 rows as a list of tuples of Python ints."""
    return list(zip(*rows.T.tolist()))


def _slot(n: int) -> np.ndarray:
    """A workspace of at least n entries, all -1."""
    slot = _SLOT[0]
    if slot.shape[0] < n:
        slot = np.full(max(n, 2 * slot.shape[0]), -1, np.int32)
        _SLOT[0] = slot
    return slot


def _dict_by_ids(ids: np.ndarray, n_ids: int, items: np.ndarray, table: list) -> dict:
    """{table[id]: [items with that id]} for compact ids in [0, n_ids): the
    dict in order of first appearance, each list in item order."""
    if ids.shape[0] == 0:
        return {}
    perm, starts, _ = _group_dense_nb(ids, _slot(n_ids))
    grouped = items[perm].tolist()
    st = starts.tolist()
    keys = list(map(table.__getitem__, ids[perm[st[:-1]]].tolist()))
    vals = list(map(grouped.__getitem__, map(slice, st[:-1], st[1:])))
    return dict(zip(keys, vals))


def _level_keys(gm, lvl: int):
    """The keys of one level as (the (n, 3) int64 array, an object array of
    the same tuple objects)."""
    keys = list(gm.levels[lvl])
    n = len(keys)
    if n == 0:
        return np.zeros((0, 3), np.int64), np.zeros(0, dtype=object)
    rows = np.fromiter(chain.from_iterable(keys), dtype=np.int64, count=3 * n).reshape(n, 3)
    return rows, np.fromiter(keys, dtype=object, count=n)


def super_block_membership_full(gm, shift: int):
    """Vectorised membership, with the L2-block reverse maps as well.

    Returns the five structures of super_block_membership_ref, identical in
    content and order, followed by (l0_by_blk, l1_by_blk): the L2-block
    keyed lists of L0 and L1 keys over every voxel (no height band), identical
    to GlobalSparseGrid._block_membership(). Sets LAST_OOB_COUNTS.

    Each distinct L2 cell and each distinct super-block becomes one tuple,
    shared by every dict that names it. Without numba the reference loops
    run instead.
    """
    if _njit is None:
        ref = super_block_membership_ref(gm, shift)
        return ref + gm._block_membership()
    # The structures are tens of thousands of new lists and tuples, and the
    # cyclic garbage collector would otherwise walk the whole heap several
    # times while they are built. None of them can form a cycle, so the
    # collector is paused and restored, which leaves every result unchanged.
    was_enabled = gc.isenabled()
    gc.disable()
    try:
        return _membership_full(gm, shift)
    finally:
        if was_enabled:
            gc.enable()


def _membership_full(gm, shift: int):
    sb_shift = [(LEVEL_SHIFTS[2] - LEVEL_SHIFTS[0]) + shift,
                (LEVEL_SHIFTS[2] - LEVEL_SHIFTS[1]) + shift, shift]
    l2_shift = [LEVEL_SHIFTS[2] - LEVEL_SHIFTS[0], LEVEL_SHIFTS[2] - LEVEL_SHIFTS[1], 0]
    col = _COLUMN_BLOCKS
    h2 = (1 << LEVEL_SHIFTS[2]) * GLOBAL_MAP_BASE_RES_CM
    z_lo2, z_hi2 = int(_Z_LO_CM // h2), int(_Z_HI_CM // h2)

    rows_l, items_l, cells_l = [], [], []
    for lvl in range(3):
        rows, items = _level_keys(gm, lvl)
        rows_l.append(rows)
        items_l.append(items)
        cells_l.append(rows >> l2_shift[lvl] if l2_shift[lvl] else rows)
    n_l = [r.shape[0] for r in rows_l]
    off = [0, n_l[0], n_l[0] + n_l[1]]

    # One id and one tuple per distinct L2 cell, over every voxel.
    cells_all = np.concatenate(cells_l)
    cperm, cstarts, cell_gid = _group_rows(cells_all)
    cell_tab = _row_tuples(cells_all[cperm[cstarts[:-1]]])
    n_cells = len(cell_tab)
    l0_by_blk = _dict_by_ids(cell_gid[:n_l[0]], n_cells, items_l[0], cell_tab)
    l1_by_blk = _dict_by_ids(cell_gid[off[1]:off[2]], n_cells, items_l[1], cell_tab)

    # Height band per L2 cell, then the super-block of every kept voxel.
    oob = [0, 0, 0]
    idx_l, sb_l = [], []
    for lvl in range(3):
        n = n_l[lvl]
        idx = np.arange(off[lvl], off[lvl] + n)
        rows = rows_l[lvl]
        if col and n:
            cz = cells_l[lvl][:, 2]
            keep = (cz >= z_lo2) & (cz <= z_hi2)
            nk = int(np.count_nonzero(keep))
            oob[lvl] = n - nk
            if nk != n:
                sel = np.flatnonzero(keep)
                idx, rows = idx[sel], rows[sel]
        sb = rows >> sb_shift[lvl]
        if col:
            sb[:, 2] = 0
        idx_l.append(idx)
        sb_l.append(sb)
    idx_in = np.concatenate(idx_l)              # kept voxels, level by level
    sb_in = np.concatenate(sb_l)

    # Super-blocks in first-appearance order: the children dict order.
    sperm, sstarts, sb_gid = _group_rows(sb_in)
    sb_tab = _row_tuples(sb_in[sperm[sstarts[:-1]]])
    n_sb = len(sb_tab)
    by_super = []
    pos = 0
    for lvl in range(3):
        m = idx_l[lvl].shape[0]
        items = items_l[lvl][idx_l[lvl] - off[lvl]] if m != n_l[lvl] else items_l[lvl]
        by_super.append(_dict_by_ids(sb_gid[pos:pos + m], n_sb, items, sb_tab))
        pos += m

    # Sorted distinct L2 cells per super-block.
    children = {}
    if n_sb:
        codes = _lex_codes(cells_all)
        if codes is not None:
            sel, offs = _sorted_unique_in_groups_nb(codes[idx_in], sperm, sstarts)
            picked = list(map(cell_tab.__getitem__, cell_gid[idx_in[sel]].tolist()))
            of = offs.tolist()
            vals = list(map(picked.__getitem__, map(slice, of[:-1], of[1:])))
        else:
            grouped = list(map(cell_tab.__getitem__, cell_gid[idx_in[sperm]].tolist()))
            st = sstarts.tolist()
            vals = [sorted(set(grouped[a:b])) for a, b in zip(st[:-1], st[1:])]
        children = dict(zip(sb_tab, vals))
    global LAST_OOB_COUNTS
    LAST_OOB_COUNTS = oob
    return (by_super[0], by_super[1], by_super[2], children, set(children),
            l0_by_blk, l1_by_blk)


def same_membership(a, b) -> bool:
    """True when two membership tuples agree in every key, list and order,
    including the iteration order of the occupied set."""
    if len(a) != len(b):
        return False
    for x, y in zip(a, b):
        if isinstance(x, set):
            if not isinstance(y, set) or list(x) != list(y):
                return False
        elif list(x.items()) != list(y.items()):
            return False
    return True


def super_block_membership(gm, shift: int):
    """Build super-block-indexed reverse maps and occupied-children map.

    Returns:
        l0_by_super, l1_by_super, l2_by_super: dicts mapping a super-block
            index to a list of voxel keys at that level (at that level's
            grid, not fine-grid).
        super_to_l2_children: dict mapping a super-block index to the
            sorted list of L2 cell indices inside it that contain any voxel.
        occupied_super: set of super-block indices with any occupancy.

    The structures come from super_block_membership_full and match
    super_block_membership_ref in content and order. With
    GOAR_CHECK_MEMBERSHIP=1 in the environment both run and any difference
    raises.
    """
    out = super_block_membership_full(gm, shift)[:5]
    if _CHECK_MEMBERSHIP:
        oob = LAST_OOB_COUNTS
        ref = super_block_membership_ref(gm, shift)
        if not same_membership(out, ref) or oob != LAST_OOB_COUNTS:
            raise AssertionError('vectorised membership differs from the reference')
    return out


def build_block_obs(
    gm,
    n_blocks: int,
    robot_xyz_cm: tuple,
    agent_helper,
    delta_buffer_3D,
    cam_height_cm: float,
    budget_bytes: float,
    goal_row: int = -1,
    goal_col: int = -1,
    block_group_shift: int = 0,
) -> tuple:
    """Super-block-feature observation.

    Returns:
        obs        : dict with keys block_feats (N,6), budget_chan (2,),
                     valid_mask (N,) int8.
        block_ixs  : (N, 3) int64 — super-block indices.
        valid_mask : (N,)   bool  — False for padding slots.
        super_to_l2_children : dict mapping each super-block index to its
                     occupied L2 child indices (used by goar_env._apply_actions
                     to expand a single super-block action into per-L2 calls).
    """
    N    = n_blocks
    half = N // 2

    _zeros_ixs  = np.zeros((N, 3), dtype=np.int64)
    _zeros_mask = np.zeros(N, dtype=bool)
    _zero_obs   = {
        'block_feats': np.zeros((N, 6), dtype=np.float32),
        'budget_chan':  np.zeros(2,      dtype=np.float32),
        'valid_mask':  np.zeros(N,       dtype=np.int8),
    }

    if gm is None:
        return _zero_obs, _zeros_ixs, _zeros_mask, {}

    membership = super_block_membership(gm, block_group_shift)
    _, _, _, super_to_l2_children, occupied_super = membership
    all_blks = list(occupied_super)

    budget_chan = build_budget_channel(gm.byte_size(), budget_bytes).numpy()

    if not all_blks:
        _zero_obs['budget_chan'] = budget_chan
        return _zero_obs, _zeros_ixs, _zeros_mask, {}

    all_ixs = np.array(all_blks, dtype=np.int64)

    if len(all_ixs) <= N:
        n_real   = len(all_ixs)
        pad      = N - n_real
        valid_np = np.concatenate([
            np.ones(n_real, dtype=np.int8), np.zeros(pad, dtype=np.int8)])
        block_ixs = (
            np.concatenate([all_ixs, np.zeros((pad, 3), dtype=np.int64)])
            if pad else all_ixs
        )
    else:
        scores    = compute_block_scores(
            gm, all_ixs, agent_helper, delta_buffer_3D,
            GLOBAL_MAP_BASE_RES_CM, _membership=membership,
            block_group_shift=block_group_shift,
        )
        sorted_ix = np.argsort(scores)
        block_ixs = all_ixs[np.concatenate([sorted_ix[-half:], sorted_ix[:half]])]
        valid_np  = np.ones(N, dtype=np.int8)

    block_feats = compute_block_features(
        global_map_3D=gm,
        block_ixs=block_ixs,
        valid_mask=valid_np.astype(bool),
        robot_xyz_cm=robot_xyz_cm,
        agent_helper=agent_helper,
        delta_buffer_3D=delta_buffer_3D,
        cam_height_cm=cam_height_cm,
        goal_row=goal_row,
        goal_col=goal_col,
        base_res_cm=GLOBAL_MAP_BASE_RES_CM,
        _membership=membership,
        block_group_shift=block_group_shift,
    )

    obs = {
        'block_feats': block_feats,
        'budget_chan':  budget_chan,
        'valid_mask':  valid_np,
    }
    return obs, block_ixs, valid_np.astype(bool), super_to_l2_children  # build_block_obs


def _select_nearest_superblocks(
    all_ixs: np.ndarray,        # (K, 3) int64 — all occupied super-blocks
    n_blocks: int,
    robot_xyz_cm: tuple,
    block_group_shift: int,
) -> tuple:
    """Pick the N super-blocks nearest the robot (2-D), padding to N if fewer.

    Returns (block_ixs (N,3) int64, valid_np (N,) int8). Shared by the
    'nearest' and 'nearest_levels' obs builders so the selection stays in one
    place when the feature set differs.
    """
    N = n_blocks
    stride = (1 << LEVEL_SHIFTS[2]) * (1 << block_group_shift) * GLOBAL_MAP_BASE_RES_CM
    cx = (all_ixs[:, 0] + 0.5) * stride - robot_xyz_cm[0]
    cy = (all_ixs[:, 1] + 0.5) * stride - robot_xyz_cm[1]
    dists = cx ** 2 + cy ** 2

    if len(all_ixs) <= N:
        n_real   = len(all_ixs)
        pad      = N - n_real
        sorted_near = np.argsort(dists)
        valid_np = np.concatenate([
            np.ones(n_real, dtype=np.int8), np.zeros(pad, dtype=np.int8)])
        block_ixs = (
            np.concatenate([all_ixs[sorted_near], np.zeros((pad, 3), dtype=np.int64)])
            if pad else all_ixs[sorted_near]
        )
    else:
        nearest   = np.argsort(dists)[:N]
        block_ixs = all_ixs[nearest]
        valid_np  = np.ones(N, dtype=np.int8)
    return block_ixs, valid_np


def build_block_obs_nearest(
    gm,
    n_blocks: int,
    robot_xyz_cm: tuple,
    agent_helper,
    delta_buffer_3D,
    cam_height_cm: float,
    budget_bytes: float,
    goal_row: int = -1,
    goal_col: int = -1,
    block_group_shift: int = 0,
) -> tuple:
    """Like build_block_obs but selects the N super-blocks nearest to the robot.

    Used for sanity checks where block selection should be simple and
    deterministic, independent of FMM or door geometry.
    """
    N = n_blocks
    n_feats = len(_BF_FEATURE_NAMES)

    _zeros_ixs  = np.zeros((N, 3), dtype=np.int64)
    _zeros_mask = np.zeros(N, dtype=bool)
    _zero_obs   = {
        'block_feats': np.zeros((N, n_feats), dtype=np.float32),
        'budget_chan':  np.zeros(2,      dtype=np.float32),
        'valid_mask':  np.zeros(N,       dtype=np.int8),
    }

    if gm is None:
        return _zero_obs, _zeros_ixs, _zeros_mask, {}

    membership = super_block_membership(gm, block_group_shift)
    _, _, _, super_to_l2_children, occupied_super = membership
    all_blks = list(occupied_super)

    budget_chan = build_budget_channel(gm.byte_size(), budget_bytes).numpy()

    if not all_blks:
        _zero_obs['budget_chan'] = budget_chan
        return _zero_obs, _zeros_ixs, _zeros_mask, {}

    all_ixs = np.array(all_blks, dtype=np.int64)
    block_ixs, valid_np = _select_nearest_superblocks(
        all_ixs, N, robot_xyz_cm, block_group_shift)

    block_feats = compute_block_features(
        global_map_3D=gm,
        block_ixs=block_ixs,
        valid_mask=valid_np.astype(bool),
        robot_xyz_cm=robot_xyz_cm,
        agent_helper=agent_helper,
        delta_buffer_3D=delta_buffer_3D,
        cam_height_cm=cam_height_cm,
        goal_row=goal_row,
        goal_col=goal_col,
        base_res_cm=GLOBAL_MAP_BASE_RES_CM,
        _membership=membership,
        block_group_shift=block_group_shift,
    )

    obs = {
        'block_feats': block_feats,
        'budget_chan':  budget_chan,
        'valid_mask':  valid_np,
    }
    return obs, block_ixs, valid_np.astype(bool), super_to_l2_children  # build_block_obs_nearest


def build_block_obs_nearest_levels(
    gm,
    n_blocks: int,
    robot_xyz_cm: tuple,
    agent_helper,
    delta_buffer_3D,
    cam_height_cm: float,
    budget_bytes: float,
    goal_row: int = -1,
    goal_col: int = -1,
    block_group_shift: int = 0,
) -> tuple:
    """Like build_block_obs_nearest but appends the 3-way resolution
    composition [frac_fine, frac_medium, frac_coarse] to each block's feature
    vector (9 dims total). Gives the policy a per-block view of how much memory
    each block already costs and how much SPLIT/MERGE headroom it has.
    """
    N = n_blocks
    n_feats = len(_NL_FEATURE_NAMES)

    _zeros_ixs  = np.zeros((N, 3), dtype=np.int64)
    _zeros_mask = np.zeros(N, dtype=bool)
    _zero_obs   = {
        'block_feats': np.zeros((N, n_feats), dtype=np.float32),
        'budget_chan':  np.zeros(2,      dtype=np.float32),
        'valid_mask':  np.zeros(N,       dtype=np.int8),
    }

    if gm is None:
        return _zero_obs, _zeros_ixs, _zeros_mask, {}

    membership = super_block_membership(gm, block_group_shift)
    _, _, _, super_to_l2_children, occupied_super = membership
    all_blks = list(occupied_super)

    budget_chan = build_budget_channel(gm.byte_size(), budget_bytes).numpy()

    if not all_blks:
        _zero_obs['budget_chan'] = budget_chan
        return _zero_obs, _zeros_ixs, _zeros_mask, {}

    all_ixs = np.array(all_blks, dtype=np.int64)
    block_ixs, valid_np = _select_nearest_superblocks(
        all_ixs, N, robot_xyz_cm, block_group_shift)
    valid_bool = valid_np.astype(bool)

    base_feats = compute_block_features(
        global_map_3D=gm,
        block_ixs=block_ixs,
        valid_mask=valid_bool,
        robot_xyz_cm=robot_xyz_cm,
        agent_helper=agent_helper,
        delta_buffer_3D=delta_buffer_3D,
        cam_height_cm=cam_height_cm,
        goal_row=goal_row,
        goal_col=goal_col,
        base_res_cm=GLOBAL_MAP_BASE_RES_CM,
        _membership=membership,
        block_group_shift=block_group_shift,
    )
    level_feats = compute_level_composition(block_ixs, valid_bool, membership)
    block_feats = np.concatenate([base_feats, level_feats], axis=1)

    obs = {
        'block_feats': block_feats,
        'budget_chan':  budget_chan,
        'valid_mask':  valid_np,
    }
    return obs, block_ixs, valid_bool, super_to_l2_children  # build_block_obs_nearest_levels


def _select_nearest(keys_list: list, n: int, robot_xyz_cm: tuple, level: int) -> np.ndarray:
    """Return the indices (into keys_list) of the n nearest keys to the robot.

    Distance is 2-D (XY). Returns an index array of length min(n, len(keys_list)).
    """
    if not keys_list:
        return np.empty(0, dtype=np.int64)
    ixs = np.array(keys_list, dtype=np.int64)  # (K, 3)
    stride_cm = (1 << LEVEL_SHIFTS[level]) * GLOBAL_MAP_BASE_RES_CM
    cx = (ixs[:, 0] + 0.5) * stride_cm - robot_xyz_cm[0]
    cy = (ixs[:, 1] + 0.5) * stride_cm - robot_xyz_cm[1]
    dists = cx ** 2 + cy ** 2
    k = min(n, len(keys_list))
    return np.argsort(dists)[:k]


def build_block_obs_multilevel(
    gm,
    n_fine: int,
    n_medium: int,
    n_coarse: int,
    robot_xyz_cm: tuple,
    agent_helper,
    delta_buffer_3D,
    cam_height_cm: float,
    budget_bytes: float,
    goal_row: int = -1,
    goal_col: int = -1,
    **_kwargs,          # absorbs unused keyword args (block_group_shift etc.)
) -> tuple:
    """Select up to n_fine L0 + n_medium L1 + n_coarse L2 voxels nearest to robot.

    Returns:
        obs            : dict with keys block_feats (N,6), budget_chan (2,),
                         valid_mask (N,) int8.
        block_ixs      : (N, 3) int64 — voxel keys at their own level.
        block_levels   : (N,)   int8  — 0/1/2 per slot.
        valid_mask     : (N,)   bool  — False for padding slots.
        {}             : empty dict (no super_to_l2 map; _apply_actions does
                         its own level-to-L2 translation for multilevel obs).

    N = n_fine + n_medium + n_coarse (fixed; missing voxels → valid_mask=False).
    """
    N = n_fine + n_medium + n_coarse
    budget_chan = build_budget_channel(
        gm.byte_size() if gm is not None else 0.0, budget_bytes
    ).numpy()

    _zero_obs = {
        'block_feats': np.zeros((N, 6), dtype=np.float32),
        'budget_chan':  budget_chan,
        'valid_mask':  np.zeros(N, dtype=np.int8),
    }

    if gm is None:
        return (_zero_obs,
                np.zeros((N, 3), dtype=np.int64),
                np.zeros(N, dtype=np.int8),
                np.zeros(N, dtype=bool), {})

    # Select nearest voxels per level.
    caps = [n_fine, n_medium, n_coarse]
    block_ixs_parts   = []
    block_levels_parts = []
    valid_parts        = []

    for lvl, cap in enumerate(caps):
        keys = list(gm.levels[lvl].keys())
        near_idx = _select_nearest(keys, cap, robot_xyz_cm, lvl)
        k = len(near_idx)
        pad = cap - k

        if k > 0:
            all_ixs = np.array(keys, dtype=np.int64)
            block_ixs_parts.append(all_ixs[near_idx])
            block_levels_parts.append(np.full(k, lvl, dtype=np.int8))
            valid_parts.append(np.ones(k, dtype=np.int8))
        if pad > 0:
            block_ixs_parts.append(np.zeros((pad, 3), dtype=np.int64))
            block_levels_parts.append(np.full(pad, lvl, dtype=np.int8))
            valid_parts.append(np.zeros(pad, dtype=np.int8))

    block_ixs    = np.concatenate(block_ixs_parts,    axis=0)
    block_levels = np.concatenate(block_levels_parts, axis=0)
    valid_np     = np.concatenate(valid_parts,        axis=0)

    block_feats = compute_multilevel_features(
        global_map_3D=gm,
        block_ixs=block_ixs,
        block_levels=block_levels,
        valid_mask=valid_np.astype(bool),
        robot_xyz_cm=robot_xyz_cm,
        agent_helper=agent_helper,
        delta_buffer_3D=delta_buffer_3D,
        cam_height_cm=cam_height_cm,
        goal_row=goal_row,
        goal_col=goal_col,
        base_res_cm=GLOBAL_MAP_BASE_RES_CM,
    )

    obs = {
        'block_feats': block_feats,
        'budget_chan':  budget_chan,
        'valid_mask':  valid_np,
    }
    return obs, block_ixs, block_levels, valid_np.astype(bool), {}
