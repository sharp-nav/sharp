"""SparseHierarchicalGrid: a multi-level dict-based sparse voxel container.

Milestone 1 design (see plan):
- Each level is a Python dict ``{(lx, ly, lz): np.ndarray(F,)}``.
- Level ``k`` indexes voxels at stride ``2 ** k`` of the finest grid.
- Insertions are vectorized per level via ``np.unique`` reduction.
- ``to_dense`` rasterizes every level back onto the finest dense grid by
  painting each level-k voxel onto its ``stride^3`` block.

The grid is *not* persistent across calls in milestone 1: a fresh
``SparseHierarchicalGrid`` is built per frame inside the adapter.
"""

from __future__ import annotations

import atexit
import os
import sys
from collections import Counter, deque
from typing import Sequence

import numpy as np

from sharp.class_levels import LEVEL_SHIFTS

from . import column_index as _cidx
from . import free_frames as _ff

# The structures kept next to the voxel stores, the pixel -> voxel index and
# the free-space frames, are held packed in arrays (column_index.py,
# free_frames.py) when numba is there and the packed index reproduces Python's
# set order on this interpreter. Otherwise, or with MAP_SIDE_LEGACY=1, the map
# keeps a dict of sets and one key array per frame and level.
# MAP_SIDE_CHECK=1 keeps both forms and compares them at every operation.
# SIDE_CHECK then counts the comparisons (<name>_n) and the mismatches
# (<name>_bad), and the counts are printed when the process ends.
_SIDE_PACKED = (_cidx.njit is not None and _ff.njit is not None and _cidx.SELFTEST_OK
                and os.environ.get('MAP_SIDE_LEGACY', '') in ('', '0'))
_SIDE_CHECK = _SIDE_PACKED and os.environ.get('MAP_SIDE_CHECK', '') not in ('', '0')
SIDE_CHECK: Counter = Counter()
if os.environ.get('MAP_SIDE_LEGACY', '') in ('', '0') and not _SIDE_PACKED:
    print('[voxel_map] packed side structures not available, keeping the set index',
          flush=True)


def side_check(name: str, ok: bool, detail: str = '') -> None:
    """Count one comparison of the check mode."""
    SIDE_CHECK[name + '_n'] += 1
    if not ok:
        SIDE_CHECK[name + '_bad'] += 1
        if SIDE_CHECK[name + '_bad'] <= 20:
            print(f'[side check] MISMATCH {name} {detail}', flush=True)


def _side_check_report() -> None:
    print('[side check] ' + ' '.join(f'{k}={v}' for k, v in sorted(SIDE_CHECK.items())),
          flush=True)


if _SIDE_CHECK:
    atexit.register(_side_check_report)

# Key encoding: pack (x, y, z) into a single int64.
# Each axis gets 20 bits with a +2^19 offset, covering ±524288 cm — enough
# for any indoor scene at 1 cm resolution.
_KEY_OFF = np.int64(524288)
_KEY_SHIFT_X = np.int64(40)
_KEY_SHIFT_Y = np.int64(20)
_KEY_MASK = np.int64(0xFFFFF)


def _encode_keys_np(ix: np.ndarray) -> np.ndarray:
    """Encode ``(N, 3)`` int64 voxel indices to ``(N,)`` int64 hash keys."""
    return (
        ((ix[:, 0] + _KEY_OFF) << _KEY_SHIFT_X)
        | ((ix[:, 1] + _KEY_OFF) << _KEY_SHIFT_Y)
        | (ix[:, 2] + _KEY_OFF)
    )


def _encode_key(key: tuple) -> int:
    off = 524288
    return int(
        ((key[0] + off) << 40) | ((key[1] + off) << 20) | (key[2] + off)
    )


def _decode_key(enc: int) -> tuple:
    off = 524288
    z = (enc & 0xFFFFF) - off
    y = ((enc >> 20) & 0xFFFFF) - off
    x = ((enc >> 40) & 0xFFFFF) - off
    return (int(x), int(y), int(z))


# Largest bounding box (cells) that _unique_rows marks in a dense array before
# falling back to a sort.
_DENSE_MAX_CELLS = 1 << 26


def _unique_rows(ix: np.ndarray, return_inverse: bool = False):
    """Distinct rows of an ``(N, 3)`` int64 array in lexicographic order.

    Returns ``(rows, inverse)``: the same rows and inverse as
    ``np.unique(ix, axis=0, return_inverse=True)``, and, for rows inside the
    key range, in the same order as ``np.unique`` of their encoded keys. The
    rows are marked in a dense boolean array over their bounding box and read
    back in order, which needs no sort. A box larger than ``_DENSE_MAX_CELLS``
    or rows outside the key range take ``np.unique`` instead.
    """
    if ix.shape[0] == 0:
        return ix.reshape(0, 3).astype(np.int64), (np.zeros(0, np.int64) if return_inverse else None)
    use_nb = _njit is not None and not return_inverse and ix.dtype == np.int64
    if use_nb:
        ix = np.ascontiguousarray(ix)
        lo, hi = _box_nb(ix)
    else:
        lo = ix.min(axis=0)
        hi = ix.max(axis=0)
    sx, sy, sz = (int(v) for v in (hi - lo + 1))
    if (sx * sy * sz > _DENSE_MAX_CELLS or int(lo.min()) < -int(_KEY_OFF)
            or int(hi.max()) >= int(_KEY_OFF)):
        if return_inverse:
            rows, inv = np.unique(ix, axis=0, return_inverse=True)
            return rows, np.asarray(inv).reshape(-1)
        return np.unique(ix, axis=0), None
    if use_nb:
        return _dense_rows_nb(ix, lo, sy, sz, sx * sy * sz), None
    cell = ((ix[:, 0] - lo[0]) * sy + (ix[:, 1] - lo[1])) * sz + (ix[:, 2] - lo[2])
    flags = np.zeros(sx * sy * sz, dtype=bool)
    flags[cell] = True
    cells = np.flatnonzero(flags)
    rows = np.empty((cells.size, 3), dtype=np.int64)
    q, rows[:, 2] = np.divmod(cells, sz)
    rows[:, 0], rows[:, 1] = np.divmod(q, sy)
    rows += lo
    inv = np.searchsorted(cells, cell) if return_inverse else None
    return rows, inv


try:
    from numba import njit as _njit
except Exception:          # numba missing: np.add.at below
    _njit = None

if _njit is not None:
    @_njit(cache=True)
    def _box_nb(ix):
        lo = ix[0].copy()
        hi = ix[0].copy()
        for i in range(ix.shape[0]):
            for c in range(3):
                v = ix[i, c]
                if v < lo[c]:
                    lo[c] = v
                if v > hi[c]:
                    hi[c] = v
        return lo, hi

    @_njit(cache=True)
    def _dense_rows_nb(ix, lo, sy, sz, ncell):
        # Same rows, in the same order, as the numpy path of _unique_rows.
        flags = np.zeros(ncell, np.uint8)
        cnt = 0
        for i in range(ix.shape[0]):
            cell = ((ix[i, 0] - lo[0]) * sy + (ix[i, 1] - lo[1])) * sz + (ix[i, 2] - lo[2])
            if flags[cell] == 0:
                flags[cell] = 1
                cnt += 1
        rows = np.empty((cnt, 3), np.int64)
        j = 0
        for cell in range(ncell):
            if flags[cell]:
                q = cell // sz
                rows[j, 2] = cell - q * sz + lo[2]
                rows[j, 0] = q // sy + lo[0]
                rows[j, 1] = q - (q // sy) * sy + lo[1]
                j += 1
        return rows

    @_njit(cache=True)
    def _add_rows_seq_nb(acc, inverse, vals):
        for i in range(inverse.shape[0]):
            r = inverse[i]
            for c in range(vals.shape[1]):
                acc[r, c] += vals[i, c]

    @_njit(cache=True)
    def _ray_bounds_nb(hit, cam, t, step, max_depth, half, res, key_lim):
        # First pass of the fused ray kernel: per ray, the unit direction and
        # the number of samples kept, with the same float32 arithmetic as the
        # sample array path (difference, norm as sqrt((x*x + y*y) + z*z), cap
        # at max_depth, division by the distance, t < dist - half). The
        # bounding box of the fine indices of all samples comes from the first
        # and last sample of every ray: along a ray, cam + dir * t rounded to
        # float32, then divided by res and floored, is monotone in t in each
        # coordinate, so a ray's extreme indices sit at its two ends. ok is
        # False when a sample index leaves the key range (then the caller
        # takes the sample array path, which handles that case itself).
        M = hit.shape[0]
        max_steps = t.shape[0]
        n_keep = np.zeros(M, np.int64)
        dirs = np.empty((M, 3), np.float32)
        lo = np.empty(3, np.int64)
        hi = np.empty(3, np.int64)
        have = False
        total = 0
        for i in range(M):
            r0 = hit[i, 0] - cam[0]
            r1 = hit[i, 1] - cam[1]
            r2 = hit[i, 2] - cam[2]
            d = np.sqrt((r0 * r0 + r1 * r1) + r2 * r2)
            if d > max_depth:
                d = max_depth
            if not (d >= step):
                continue
            v = d - half
            # Number of t values below v: a guess from the division, then
            # moved to the exact boundary by comparing against t itself.
            k = np.int64(v / step)
            if k > max_steps:
                k = max_steps
            if k < 0:
                k = 0
            while k > 0 and t[k - 1] >= v:
                k -= 1
            while k < max_steps and t[k] < v:
                k += 1
            n = k
            if n == 0:
                continue
            d0 = r0 / d
            d1 = r1 / d
            d2 = r2 / d
            dirs[i, 0] = d0
            dirs[i, 1] = d1
            dirs[i, 2] = d2
            n_keep[i] = n
            total += n
            for e in range(2):
                tk = t[0] if e == 0 else t[n - 1]
                for c in range(3):
                    q = (cam[c] + dirs[i, c] * tk) / res
                    if not (q >= -key_lim and q < key_lim):
                        return n_keep, dirs, lo, hi, total, False
                    ix = np.int64(np.floor(q))
                    if not have:
                        lo[c] = ix
                        hi[c] = ix
                    else:
                        if ix < lo[c]:
                            lo[c] = ix
                        if ix > hi[c]:
                            hi[c] = ix
                have = True
        return n_keep, dirs, lo, hi, total, True

    @_njit(cache=True)
    def _ray_cells_nb(cam, t, dirs, n_keep, lo, sx, sy, sz, res, key_off):
        # Second pass of the fused ray kernel: every sample of every kept ray
        # is recomputed with the same arithmetic as _ray_bounds_nb and its
        # fine index marked in a bit set over the bounding box, in the cell
        # order (x, y, z) that _unique_rows uses. The marked cells are then
        # read back in ascending order, which is the encoded key order, as
        # rows and as encoded keys. ok is False when a sample falls outside
        # the box, which the monotonicity argument of _ray_bounds_nb rules
        # out; it is checked all the same so a wrong box can never produce
        # wrong keys.
        ncell = sx * sy * sz
        nwords = (ncell + 63) >> 6
        bits = np.zeros(nwords, np.int64)
        cnt = 0
        one = np.int64(1)
        for i in range(n_keep.shape[0]):
            n = n_keep[i]
            if n == 0:
                continue
            d0 = dirs[i, 0]
            d1 = dirs[i, 1]
            d2 = dirs[i, 2]
            for k in range(n):
                tk = t[k]
                x = np.int64(np.floor((cam[0] + d0 * tk) / res)) - lo[0]
                y = np.int64(np.floor((cam[1] + d1 * tk) / res)) - lo[1]
                z = np.int64(np.floor((cam[2] + d2 * tk) / res)) - lo[2]
                if x < 0 or x >= sx or y < 0 or y >= sy or z < 0 or z >= sz:
                    return np.empty((0, 3), np.int64), np.empty(0, np.int64), False
                cell = (x * sy + y) * sz + z
                w = cell >> 6
                b = one << (cell & 63)
                if (bits[w] & b) == 0:
                    bits[w] |= b
                    cnt += 1
        rows = np.empty((cnt, 3), np.int64)
        keys = np.empty(cnt, np.int64)
        j = 0
        for w in range(nwords):
            word = bits[w]
            while word != 0:
                low = word & (-word)          # lowest set bit, kept as int64
                word ^= low
                # Position of that bit: six halving steps. The arithmetic
                # shift fills the top with copies of the sign, which only
                # touches bits above the isolated one, never the ones tested.
                b = 0
                if (low & 0xFFFFFFFF) == 0:
                    b += 32
                    low >>= 32
                if (low & 0xFFFF) == 0:
                    b += 16
                    low >>= 16
                if (low & 0xFF) == 0:
                    b += 8
                    low >>= 8
                if (low & 0xF) == 0:
                    b += 4
                    low >>= 4
                if (low & 0x3) == 0:
                    b += 2
                    low >>= 2
                if (low & 0x1) == 0:
                    b += 1
                cell = (w << 6) + b
                q = cell // sz
                z = cell - q * sz + lo[2]
                x = q // sy + lo[0]
                y = q - (q // sy) * sy + lo[1]
                rows[j, 0] = x
                rows[j, 1] = y
                rows[j, 2] = z
                keys[j] = ((x + key_off) << 40) | ((y + key_off) << 20) | (z + key_off)
                j += 1
        return rows, keys, True

    @_njit(cache=True)
    def _ray_keys_nb(cam, t, dirs, n_keep, total, res, key_off):
        # Second pass of the fused ray kernel for a bounding box too large to
        # mark: the encoded fine key of every sample, ray by ray in step
        # order, with the same arithmetic as _ray_bounds_nb. The caller sorts
        # and deduplicates them.
        keys = np.empty(total, np.int64)
        j = 0
        for i in range(n_keep.shape[0]):
            n = n_keep[i]
            if n == 0:
                continue
            d0 = dirs[i, 0]
            d1 = dirs[i, 1]
            d2 = dirs[i, 2]
            for k in range(n):
                tk = t[k]
                x = np.int64(np.floor((cam[0] + d0 * tk) / res))
                y = np.int64(np.floor((cam[1] + d1 * tk) / res))
                z = np.int64(np.floor((cam[2] + d2 * tk) / res))
                keys[j] = ((x + key_off) << 40) | ((y + key_off) << 20) | (z + key_off)
                j += 1
        return keys


def _add_rows_seq(acc: np.ndarray, inverse: np.ndarray, vals: np.ndarray) -> None:
    """``np.add.at(acc, inverse, vals)`` for float32 rows: each row of ``acc``
    gets its values added one at a time in point order, as ``np.add.at``
    does, so the float32 sums are the same."""
    if (_njit is None or acc.dtype != np.float32 or vals.dtype != np.float32
            or acc.ndim != 2 or vals.ndim != 2):
        np.add.at(acc, inverse, vals)
        return
    _add_rows_seq_nb(acc, np.ascontiguousarray(inverse, dtype=np.int64),
                     np.ascontiguousarray(vals))


class _FrameKeys(list):
    """One recorded free-space frame: a list with, per level, the sorted int64
    array of the unique encoded voxel keys the frame's samples fall in.

    ``as_set(level)`` gives the same keys as a set, built from the array on
    first use and kept, for the replay branch that walks a frame's keys in
    set order.
    """

    def __init__(self, arrays):
        super().__init__(arrays)
        self._sets = [None] * len(arrays)

    def as_set(self, level: int) -> set:
        s = self._sets[level]
        if s is None:
            s = set(self[level].tolist())
            self._sets[level] = s
        return s


def _sample_count(sample_xyz_cm) -> int:
    """Number of free-space samples in a frame given either as the ``(N, 3)``
    sample array or directly as the count."""
    if sample_xyz_cm is None:
        return 0
    if isinstance(sample_xyz_cm, (int, np.integer)):
        return int(sample_xyz_cm)
    return int(sample_xyz_cm.shape[0])


class SparseHierarchicalGrid:
    def __init__(
        self,
        dims: Sequence[int],
        num_features: int,
        num_levels: int = 3,
    ) -> None:
        """
        Args:
            dims: ``(W, H, D)`` size of the finest grid in fine-voxel units.
            num_features: feature vector length per voxel (== ``1 + C`` for PEANUT).
            num_levels: number of resolution levels. Level k has stride ``2 ** k``.
        """
        if len(dims) != 3:
            raise ValueError(f"dims must be length-3, got {dims}")
        self.dims = tuple(int(d) for d in dims)
        self.F = int(num_features)
        self.num_levels = int(num_levels)
        self.levels: list[dict[tuple[int, int, int], np.ndarray]] = [
            {} for _ in range(self.num_levels)
        ]

    # ------------------------------------------------------------------
    # Insertion
    # ------------------------------------------------------------------
    def insert(
        self,
        fine_ix: np.ndarray,
        feats: np.ndarray,
        point_levels: np.ndarray,
    ) -> None:
        """Insert a batch of points.

        Args:
            fine_ix: ``(N, 3)`` int array of voxel indices in the finest grid.
                Indices must already be in-bounds (caller filters out-of-frustum).
            feats: ``(N, F)`` float feature vector per point.
            point_levels: ``(N,)`` int array, level in ``[0, num_levels)`` for each point.
        """
        if fine_ix.shape[0] == 0:
            return
        if fine_ix.shape[1] != 3:
            raise ValueError(f"fine_ix must be (N,3), got {fine_ix.shape}")
        if feats.shape != (fine_ix.shape[0], self.F):
            raise ValueError(
                f"feats shape {feats.shape} does not match (N={fine_ix.shape[0]}, F={self.F})"
            )
        if point_levels.shape != (fine_ix.shape[0],):
            raise ValueError(
                f"point_levels shape {point_levels.shape} does not match (N={fine_ix.shape[0]},)"
            )

        for k in range(self.num_levels):
            mask = point_levels == k
            if not np.any(mask):
                continue
            # Snap to level-k stride by integer right-shift.
            ix_k = fine_ix[mask] >> k                  # (M, 3)
            f_k = feats[mask].astype(np.float32, copy=False)

            # Reduce duplicates within this batch.
            keys, inverse = np.unique(ix_k, axis=0, return_inverse=True)
            acc = np.zeros((len(keys), self.F), dtype=np.float32)
            np.add.at(acc, inverse, f_k)    # acc[inverse[i]] += f_k[i]

            store = self.levels[k]
            for key, vec in zip(keys, acc):
                t = (int(key[0]), int(key[1]), int(key[2]))
                if t in store:
                    store[t] += vec
                else:
                    store[t] = vec.copy()

    # ------------------------------------------------------------------
    # Rasterization
    # ------------------------------------------------------------------
    def to_dense(self) -> np.ndarray:
        """Render the multi-level grid to a dense ``(F, W, H, D)`` array."""
        W, H, D = self.dims
        out = np.zeros((self.F, W, H, D), dtype=np.float32)
        for k, store in enumerate(self.levels):
            if not store:
                continue
            stride = 1 << k
            for (lx, ly, lz), vec in store.items():
                fx0 = lx * stride
                fy0 = ly * stride
                fz0 = lz * stride
                fx1 = min(fx0 + stride, W)
                fy1 = min(fy0 + stride, H)
                fz1 = min(fz0 + stride, D)
                if fx0 >= W or fy0 >= H or fz0 >= D:
                    continue
                out[:, fx0:fx1, fy0:fy1, fz0:fz1] += vec[:, None, None, None]
        return out

    # ------------------------------------------------------------------
    # Diagnostics
    # ------------------------------------------------------------------
    def occupancy(self) -> list[int]:
        """Return number of occupied voxels per level (handy for tests/logging)."""
        return [len(store) for store in self.levels]


class GlobalSparseGrid:
    """Persistent, unbounded sparse voxel grid in world-frame coordinates.

    Accumulates observations across an entire episode.  Unlike
    ``SparseHierarchicalGrid`` there are no fixed spatial bounds — dict keys
    are signed integer tuples and can take any value.  The voxel size is the
    same finest resolution as the local grid (e.g. 5 cm), but each point is
    stored at the level assigned by the RL policy for its semantic class.
    """

    def __init__(self, num_features: int, num_levels: int = 3) -> None:
        self.F = int(num_features)
        self.num_levels = int(num_levels)
        self.levels: list[dict[tuple[int, int, int], np.ndarray]] = [
            {} for _ in range(self.num_levels)
        ]
        # Per-voxel RGB sum (float32, shape (3,)).  Divide by feat[0] when
        # exporting to obtain the mean observed colour.
        self.rgb_sum_levels: list[dict[tuple[int, int, int], np.ndarray]] = [
            {} for _ in range(self.num_levels)
        ]
        # Per-voxel free-space ray count: number of times a ray from the
        # camera passed through this voxel without hitting anything.
        # Confidence of occupancy = feat[0] / (feat[0] + free_count).
        self.free_count_levels: list[dict[tuple[int, int, int], int]] = [
            {} for _ in range(self.num_levels)
        ]
        # Encoded key sets for O(1) membership test — kept in sync with
        # ``levels`` so that ``increment_free_count`` can use C-level set
        # intersection instead of a Python dict-lookup loop.
        self._keys_encoded: list[set[int]] = [
            set() for _ in range(self.num_levels)
        ]
        # Cumulative count of voxels pruned in the current episode.
        self.ep_pruned: int = 0
        # (level, key) of every voxel added, changed or removed since the last
        # drain, when not None. Filled by the three index hooks below, which
        # every mutation goes through; drained by map_frames.write_frame.
        self.changed_keys: set | None = None
        # Rolling buffer with the sample count of each recent free-space frame;
        # its length says how many frames _free_sample_keys holds. Those frames
        # are replayed against newly-created SPLIT children so the accumulated
        # viewing history prunes them on the same step. maxlen=0 disables it.
        self._free_sample_buffer: deque = deque(maxlen=0)
        # Which form the structures next to the voxel stores take (see the
        # module switches): packed arrays, the dict of sets and key arrays, or
        # both with a comparison at every operation.
        self._packed: bool = _SIDE_PACKED
        self._check: bool = _SIDE_CHECK
        self._keep_ref: bool = (not _SIDE_PACKED) or _SIDE_CHECK
        # Parallel buffer with, per recorded frame, the unique encoded voxel
        # keys at each level as sorted arrays (_FrameKeys). Filled when the
        # packed form is off or checked.
        self._free_sample_keys: deque = deque(maxlen=0)
        # The same frames packed (free_frames.PackedLevel per level).
        self._free_frames: deque = deque(maxlen=0)
        # What the packed frames keep (see set_free_sample_scope). With the
        # scope off, every key of every level. With it on, only what a SPLIT
        # child can match, which leaves out the coarsest level and, when
        # _free_scope_l2 = (lo, hi) is set, the keys whose L2 cell has its z
        # index outside that range.
        self._free_scope_on: bool = False
        self._free_scope_l2: tuple[int, int] | None = None
        # True while every insert() of the episode came with colour. SPLIT and
        # MERGE hand the colour entries on, so every voxel then has one.
        self._colour_always: bool = True
        # Destination voxels produced by the last SPLIT (apply_block_actions),
        # {level: set(encoded_keys)}. Read by the caller to replay+prune.
        self._last_split_whitelist: dict[int, set[int]] = {}
        # Voxels whose free_count changed since the last prune_by_free_count()
        # call, per level. prune_by_free_count only needs to re-check THESE —
        # a voxel's hit count (feat[0]) only ever grows (via insert, which
        # never decreases it), so the prune ratio free_count > hit*ratio can
        # only newly become true when free_count increases. Scanning only the
        # dirty set is therefore exactly equivalent to rescanning every tracked
        # voxel every step, just without the O(all tracked voxels) cost.
        self._free_count_dirty: list[set[tuple[int, int, int]]] = [
            set() for _ in range(self.num_levels)
        ]
        # World-space centres (cm) of every voxel pruned this episode — for
        # PLY visualisation.  Shape: (K, 3) float32 after episode ends.
        self.pruned_xyz_log: list[np.ndarray] = []
        # Set to False to disable free-count pruning entirely.
        self.pruning_enabled: bool = True
        # Never prune a voxel carrying semantic-class evidence (feat[1:] > 0):
        # the free-count rule was written for geometry artefacts and is blind
        # to detections (configs/rl/default.yaml prune_keep_semantic).
        self.prune_keep_semantic: bool = False
        # SPLIT keeps the parent's hit count (/8, floor 1) on its children
        # instead of resetting it to 1 (configs/rl/default.yaml split_keep_hits).
        self.split_keep_hits: bool = False
        # Bytes apply_block_actions leaves untouched for the frame that
        # follows it in the same step (GOAREnv sets it; 0 = none).
        self.reserve_bytes: float = 0.0
        # Prune a voxel when conf < this threshold. conf = hit/(hit+free), so
        # pruning fires when free > hit·(1-τ)/τ. τ=0.5 → free>hit;
        # lower τ removes only clearly-spurious voxels.
        self.prune_conf_threshold: float = 0.5
        # Post-SPLIT grace period: {level: {key: calls_remaining}}. split_block
        # hard-resets each new child's hit_count to 1.0 regardless of the
        # parent's real confidence — the single most fragile state
        # prune_by_free_count's ratio test can act on (one opposing-angle
        # frame is enough to erase it: free_count=2 > hit_count=1 at the
        # default τ=0.5). Exempting freshly-split voxels from pruning for a
        # few calls gives them a chance to accumulate corroborating hits from
        # more than one viewing angle first (oscillating_planner.md Solution 2
        # — this is what causes the LEFT/RIGHT spin and the "stops just short
        # of the goal" false_pos_stop cases at higher SPLIT activity).
        self._split_grace_levels: list[dict[tuple[int, int, int], int]] = [
            {} for _ in range(self.num_levels)
        ]
        self.split_grace_calls: int = 3
        # Wired by ``set_delta_buffer``: every mutation marks affected 2D
        # pixels dirty in this buffer so global_map_2D stays in sync.
        self._delta_buffer = None
        self._base_resolution: float = 1.0
        # Reverse index: 2D pixel (row, col) -> the live voxels covering that
        # pixel, in lock-step with ``self.levels``; lets ``MapDeltaBuffer``
        # repaint a dirty pixel from the voxels currently in the column.
        # Packed form: _cindex (column_index.ColumnIndex), created when the
        # delta buffer is wired. Set form: _col_index, pixel -> set of
        # (level, lx, ly, lz), with the footprint pixels per (level, lx, ly)
        # cached in _fp_cache for the map frame in _fp_sig.
        self._cindex = None
        self._col_index: dict[tuple[int, int], set[tuple[int, int, int, int]]] = {}
        self._fp_cache: dict = {}
        self._fp_sig = None
        # Where the set form records dirty pixels: the buffer's dirty set, or
        # its reference set when the packed form is the one in use.
        self._mark_pixels = None
        # ── Memory model ──────────────────────────────────────────────────
        # The unit byte_size() reports and the budget is measured in. Fixed
        # per-entry constants (the key tuple and its 3 ints, the value, one
        # amortised hash-table slot) rather than sys.getsizeof over the live
        # containers, so the map's size is a linear count of entries. That is
        # what lets a single voxel be priced before it is created, and it stops
        # byte_size() from jumping whenever a dict happens to resize.
        n = 4096
        key_b  = sys.getsizeof((0, 0, 0)) + 3 * sys.getsizeof(0)
        dict_b = sys.getsizeof({i: None for i in range(n)}) // n
        set_b  = sys.getsizeof(set(range(n))) // n
        self._bytes_feat = key_b + sys.getsizeof(np.zeros(self.F, np.float32)) + dict_b
        self._bytes_rgb  = key_b + sys.getsizeof(np.zeros(3, np.float32)) + dict_b
        self._bytes_fc   = key_b + sys.getsizeof(0) + dict_b
        self._bytes_enc  = sys.getsizeof(_encode_key((0, 0, 0))) + set_b
        # ── Admission guard ───────────────────────────────────────────────
        # Armed by the owner (GOAREnv.reset) with the episode's byte budget; 0
        # leaves the grid unbounded, which is the default everywhere else in the
        # codebase. While armed, every allocating path (insert,
        # increment_free_count, the SPLITs in apply_block_actions) prices what it
        # is about to create against bytes_free() and refuses what does not fit,
        # so byte_size() <= budget_bytes holds at all times.
        self.budget_bytes: float = 0.0
        # What the guard refused since the last reset_admission_stats(), for
        # the per-step telemetry: new voxels, free-count entries, and SPLITs.
        self.admission: dict = {}
        self.reset_admission_stats()
        # Height-band pin: (lo, hi) index range of the L2 cells that overlap
        # the band. A fresh voxel whose L2 cell lies outside it is inserted at
        # the coarsest level whatever the caller's default. None = no pin.
        self._pin_l2_z: tuple[int, int] | None = None
        # Optional hook: fine_ix (N,3) -> priority (N,) for insert() calls that
        # pass no priority of their own (the frame splat in peanut_adapter).
        self.priority_fn = None

    # ------------------------------------------------------------------
    # Height-band pin
    # ------------------------------------------------------------------
    def set_pin_band(self, z_lo_cm: float, z_hi_cm: float,
                     base_res_cm: float) -> None:
        """Pin every voxel outside [z_lo_cm, z_hi_cm] at the coarsest level.

        In-band or out-of-band is decided once per L2 cell, by whether the
        cell's vertical extent overlaps the band. The same rule drives the
        block membership on the RL side, so the two never disagree about which
        cells the actions own.
        """
        h = (1 << LEVEL_SHIFTS[self.num_levels - 1]) * float(base_res_cm)
        self._pin_l2_z = (int(z_lo_cm // h), int(z_hi_cm // h))

    def clear_pin_band(self) -> None:
        self._pin_l2_z = None

    def l2_in_band(self, l2_z: np.ndarray) -> np.ndarray:
        """Bool mask over L2 z-indices: does the cell overlap the pin band?
        All True when no band is set."""
        if self._pin_l2_z is None:
            return np.ones(np.shape(l2_z), dtype=bool)
        lo, hi = self._pin_l2_z
        return (l2_z >= lo) & (l2_z <= hi)

    def compact_outside_band(self, z_lo_cm: float, z_hi_cm: float,
                             base_res_cm: float) -> int:
        """Lift every fine voxel whose L2 cell lies outside [z_lo_cm, z_hi_cm]
        to the coarsest level, with the same cell rule as the pin band. Used
        when the band moves: the detail of the old band is given back.
        Returns the number of destination voxels touched."""
        coarsest = self.num_levels - 1
        h = (1 << LEVEL_SHIFTS[coarsest]) * float(base_res_cm)
        lo, hi = int(z_lo_cm // h), int(z_hi_cm // h)
        touched = 0
        for _ in range(coarsest):          # one lift per finer level
            l0_by_blk, l1_by_blk = self._block_membership()
            blocks = [b for b in set(l0_by_blk) | set(l1_by_blk) if not (lo <= b[2] <= hi)]
            if not blocks:
                break
            for b in blocks:
                touched += len(self.merge_block(b, l0_keys=l0_by_blk.get(b, []),
                                                l1_keys=l1_by_blk.get(b, [])))
        return touched

    # ------------------------------------------------------------------
    # Admission guard
    # ------------------------------------------------------------------
    def reset_admission_stats(self) -> None:
        """Zero the per-step refusal counters (called once per env step)."""
        self.admission = {
            'voxels_admitted': 0,   # new voxels created by insert()
            'voxels_refused':  0,   # new voxels insert() dropped for lack of room
            'frames_cut':      0,   # frames that hit the budget part-way through
            'fc_refused':      0,   # free-count entries dropped for lack of room
            'splits_applied':  0,
            'splits_refused':  0,   # SPLITs skipped because their children did not fit
            'merges_applied':  0,
            # Bytes the step's actions moved: freed by MERGE, added by SPLIT.
            'bytes_merged':    0,
            'bytes_split':     0,
            # The new voxels insert() created and dropped since the last reset,
            # as (level, key) pairs, so the owner can price a refusal by where
            # it landed rather than only count it.
            'new_keys':        [],
            'refused_keys':    [],
            # Per semantic channel (feat[1:]): how many refused / pruned voxels
            # carried that class, so an object goal's losses can be read off.
            'refused_class':   np.zeros(max(self.F - 1, 0), dtype=np.int64),
            'pruned_class':    np.zeros(max(self.F - 1, 0), dtype=np.int64),
            'voxels_pruned':   0,
        }

    @property
    def armed(self) -> bool:
        """True when a budget is set and the admission guard is enforcing it."""
        return self.budget_bytes > 0

    def bytes_free(self) -> float:
        """Bytes still available under the budget (inf when not armed).

        Read once at the top of an allocating loop, then decremented locally as
        that loop admits entries. Nothing else mutates the map while one of
        those loops runs, and every entry's cost is an exact constant, so local
        accounting stays exact without a global counter to keep in sync.
        """
        if not self.armed:
            return float('inf')
        return self.budget_bytes - self.byte_size()

    def new_voxel_bytes(self, with_rgb: bool) -> int:
        """Bytes one newly created voxel costs, at any level.

        A new voxel adds a feature entry and its encoded key, plus an RGB entry
        when colour is being accumulated. The free-count entry is not included:
        it is charged separately, when and if a free-space ray creates it.
        """
        return (self._bytes_feat + self._bytes_enc
                + (self._bytes_rgb if with_rgb else 0))

    def set_delta_buffer(self, buffer, resolution: float) -> None:
        """Wire up a MapDeltaBuffer so every mutation marks 2D pixels dirty.

        Must be called on an empty grid (before any insert).  After this call
        the buffer holds a back-pointer to ``self`` so ``apply_to_global_map_2D``
        can read live voxels from ``_col_index`` and ``levels``.
        """
        assert all(not s for s in self.levels), (
            "set_delta_buffer must be called before any voxel is inserted"
        )
        self._delta_buffer = buffer
        self._base_resolution = resolution
        buffer._grid = self
        if self._packed:
            self._cindex = _cidx.ColumnIndex(LEVEL_SHIFTS[:self.num_levels])
            self._cindex.bind(buffer, resolution)
            if self._check:
                self._cindex.queue_max = 1      # applied at once, compared at once
        self._mark_pixels = buffer._ref_dirty.update if self._check else buffer.mark_dirty

    # ------------------------------------------------------------------
    # Reverse index maintenance
    # ------------------------------------------------------------------

    def _footprint_pixels(
        self, level: int, lx: int, ly: int
    ) -> list[tuple[int, int]]:
        """Return the in-bounds 2D pixels covered by a level-k voxel at (lx, ly).

        Footprint is ``stride × stride`` fine cells in (x, y), each mapped to
        a (row, col) via the buffer's coordinate transform.  When several
        fine cells fall in the same pixel (e.g. ``map_resolution`` greater
        than ``base_resolution``) the duplicates are removed.
        """
        buf = self._delta_buffer
        if buf is None:
            return []
        # The footprint depends only on (level, lx, ly) and the map frame, so
        # it is computed once per frame setting and kept. Callers only read
        # the returned list.
        sig = (buf._offset_x_cm, buf._offset_y_cm, buf._map_resolution,
               buf._full_h, buf._full_w, self._base_resolution)
        if sig != self._fp_sig:
            self._fp_cache = {}
            self._fp_sig = sig
        ck = (level, lx, ly)
        cached = self._fp_cache.get(ck)
        if cached is not None:
            return cached
        stride = 1 << LEVEL_SHIFTS[level]
        res = self._base_resolution
        base_x = lx * stride
        base_y = ly * stride
        n = stride * stride
        xyz = np.empty((n, 3), dtype=np.float32)
        idx = 0
        for dx in range(stride):
            for dy in range(stride):
                xyz[idx, 0] = (base_x + dx + 0.5) * res
                xyz[idx, 1] = (base_y + dy + 0.5) * res
                xyz[idx, 2] = 0.0
                idx += 1
        rows, cols = self._delta_buffer.world_cm_to_full_map_pixel(xyz)
        H = self._delta_buffer._full_h
        W = self._delta_buffer._full_w
        pixels: set[tuple[int, int]] = set()
        for r, c in zip(rows.tolist(), cols.tolist()):
            if 0 <= r < H and 0 <= c < W:
                pixels.add((int(r), int(c)))
        out = list(pixels)
        self._fp_cache[ck] = out
        return out

    def _index_add(self, level: int, key: tuple[int, int, int]) -> None:
        """Register a newly-inserted voxel in the pixel index and mark its
        pixels dirty."""
        if self.changed_keys is not None:
            self.changed_keys.add((level, key))
        if self._delta_buffer is None:
            return
        if self._cindex is not None:
            self._cindex.add(level, key)
            if not self._keep_ref:
                return
        lx, ly, lz = key
        pixels = self._footprint_pixels(level, lx, ly)
        if pixels:
            entry = (int(level), int(lx), int(ly), int(lz))
            for p in pixels:
                s = self._col_index.get(p)
                if s is None:
                    self._col_index[p] = {entry}
                else:
                    s.add(entry)
            self._mark_pixels(pixels)
        if self._check:
            self._check_index(pixels)

    def _index_remove(self, level: int, key: tuple[int, int, int]) -> None:
        """Remove an erased voxel from the pixel index and mark its pixels
        dirty."""
        if self.changed_keys is not None:
            self.changed_keys.add((level, key))
        if self._delta_buffer is None:
            return
        if self._cindex is not None:
            self._cindex.remove(level, key)
            if not self._keep_ref:
                return
        lx, ly, lz = key
        pixels = self._footprint_pixels(level, lx, ly)
        if pixels:
            entry = (int(level), int(lx), int(ly), int(lz))
            for p in pixels:
                s = self._col_index.get(p)
                if s is not None:
                    s.discard(entry)
                    if not s:
                        del self._col_index[p]
            self._mark_pixels(pixels)
        if self._check:
            self._check_index(pixels)

    def _mark_value_changed(self, level: int, key: tuple[int, int, int]) -> None:
        """Voxel already in the index; only its value changed — mark dirty."""
        if self.changed_keys is not None:
            self.changed_keys.add((level, key))
        if self._delta_buffer is None:
            return
        if self._cindex is not None:
            self._cindex.touch(level, key)
            if not self._keep_ref:
                return
        self._mark_ref(level, key)

    def _mark_ref(self, level: int, key: tuple[int, int, int]) -> None:
        """Set form of _mark_value_changed."""
        pixels = self._footprint_pixels(level, key[0], key[1])
        if pixels:
            self._mark_pixels(pixels)

    def _check_index(self, pixels) -> None:
        """Check mode: after one creation or removal, every pixel of the
        voxel's footprint lists the same voxels in the same order in the
        packed index and in the set index, and both hold as many pixels."""
        ci = self._cindex
        for p in pixels:
            want = list(self._col_index.get(p, ()))
            got = ci.entries(p[0], p[1])
            side_check('index_pixel', got == want, f'pixel={p} packed={got} sets={want}')
        side_check('index_count', ci.n_pixels() == len(self._col_index),
                   f'packed={ci.n_pixels()} sets={len(self._col_index)}')

    def column_pixel_count(self) -> int:
        """Number of 2D pixels with at least one voxel above them."""
        if self._cindex is None:
            return len(self._col_index)
        n = self._cindex.n_pixels()
        if self._check:
            side_check('index_count', n == len(self._col_index),
                       f'packed={n} sets={len(self._col_index)}')
        return n

    def column_index_items(self) -> list:
        """``[((row, col), [(level, lx, ly, lz), ...]), ...]`` sorted by pixel,
        each pixel's voxels in the order its set iterates."""
        if self._cindex is not None:
            return self._cindex.items()
        return sorted(((p, list(vs)) for p, vs in self._col_index.items()),
                      key=lambda it: it[0])

    def confidence_map_2D(self, h: int, w: int,
                          z_lo_cm: float | None = None,
                          z_hi_cm: float | None = None,
                          base_res_cm: float | None = None,
                          min_evidence: float = 0.0,
                          pixels=None) -> np.ndarray:
        """Dense (h, w) float32 occupancy-confidence map (NaN where no voxel).

        Confidence = feat[0] / (feat[0] + free_count) for the coarsest live voxel
        painting each pixel (high → solid, low → likely spurious). z_lo/hi/base_res
        band-filter to a height window; min_evidence gates barely-seen voxels.
        Needs the pixel index (delta buffer wired).

        ``pixels``, when given as ``(rows, cols)`` int arrays, limits the work to
        those pixels: each one gets the value the full map has there (a pixel
        with no column in the index, or out of range, stays NaN) and every
        other pixel is NaN. Each pixel's value depends only on its own column,
        so the order the pixels are visited in does not matter.
        """
        if self._cindex is None:
            return self._confidence_map_sets(h, w, z_lo_cm, z_hi_cm, base_res_cm,
                                             min_evidence, pixels)
        conf = self._confidence_map_packed(h, w, z_lo_cm, z_hi_cm, base_res_cm,
                                           min_evidence, pixels)
        if self._check:
            ref = self._confidence_map_sets(h, w, z_lo_cm, z_hi_cm, base_res_cm,
                                            min_evidence, pixels)
            side_check('conf_map', ref.shape == conf.shape and ref.dtype == conf.dtype
                       and np.array_equal(ref, conf, equal_nan=True),
                       f'differing pixels={int((~((ref == conf) | (np.isnan(ref) & np.isnan(conf)))).sum())}')
        return conf

    def _confidence_map_packed(self, h, w, z_lo_cm, z_hi_cm, base_res_cm,
                               min_evidence, pixels) -> np.ndarray:
        """confidence_map_2D on the packed index. Pixels that share a table
        have the same voxels in the same order, so the painting voxel is
        found once per table."""
        band = (z_lo_cm is not None and z_hi_cm is not None and base_res_cm is not None)
        conf = np.full((h, w), np.nan, dtype=np.float32)
        ci = self._cindex
        if pixels is None:
            rows, cols = ci.pixels()
        else:
            rows = np.asarray(pixels[0], dtype=np.int64).reshape(-1)
            cols = np.asarray(pixels[1], dtype=np.int64).reshape(-1)
        local, offs, codes = ci.gather(rows, cols)
        n = codes.size
        if n == 0:
            return conf
        lvl = codes >> 60
        if band:
            # Same arithmetic as the scalar test of the set form, in float64.
            lz = (codes & _KEY_MASK) - _KEY_OFF
            stride = (1 << np.asarray(LEVEL_SHIFTS, dtype=np.int64))[lvl]
            z_cm = (lz + 0.5) * stride * base_res_cm
            eff = np.where((z_lo_cm <= z_cm) & (z_cm <= z_hi_cm), lvl, -1)
        else:
            eff = lvl
        # Painting voxel of a table: the coarsest level, the first one in slot
        # order on a tie.
        starts = offs[:-1]
        top = np.maximum.reduceat(eff, starts)
        cand = np.where(eff == np.repeat(top, np.diff(offs)), np.arange(n), n)
        chosen = codes[np.minimum(np.minimum.reduceat(cand, starts), n - 1)]
        n_tab = top.size
        val = np.zeros(n_tab, dtype=np.float64)
        has = np.zeros(n_tab, dtype=bool)
        store, free_store = self.levels, self.free_count_levels
        seen: dict = {}
        for k, t, code, lv, x, y, z in zip(
                range(n_tab), top.tolist(), chosen.tolist(), (chosen >> 60).tolist(),
                (((chosen >> _KEY_SHIFT_X) & _KEY_MASK) - _KEY_OFF).tolist(),
                (((chosen >> _KEY_SHIFT_Y) & _KEY_MASK) - _KEY_OFF).tolist(),
                ((chosen & _KEY_MASK) - _KEY_OFF).tolist()):
            if t < 0:
                continue
            v = seen.get(code)
            if v is None:
                key = (x, y, z)
                vec = store[lv].get(key)
                if vec is None:
                    v = False
                else:
                    hit = float(vec[0])
                    fc = float(free_store[lv].get(key, 0))
                    denom = hit + fc
                    if denom < min_evidence:
                        v = False
                    else:
                        v = (hit / denom) if denom > 0 else 1.0
                seen[code] = v
            if v is not False:
                val[k] = v
                has[k] = True
        sel = (local >= 0) & (rows >= 0) & (rows < h) & (cols >= 0) & (cols < w)
        sel[sel] = has[local[sel]]
        conf[rows[sel], cols[sel]] = val[local[sel]]
        return conf

    def _confidence_map_sets(self, h, w, z_lo_cm, z_hi_cm, base_res_cm,
                             min_evidence, pixels) -> np.ndarray:
        """confidence_map_2D on the set index."""
        band = (z_lo_cm is not None and z_hi_cm is not None and base_res_cm is not None)
        conf = np.full((h, w), np.nan, dtype=np.float32)
        if pixels is None:
            items = self._col_index.items()
        else:
            col_index = self._col_index
            rows, cols = pixels
            items = (((r, c), col_index.get((r, c)))
                     for r, c in zip(np.asarray(rows).tolist(), np.asarray(cols).tolist()))
        for (r, c), voxels in items:
            if not voxels or not (0 <= r < h and 0 <= c < w):
                continue
            # Painting voxel = coarsest level among the (band-filtered)
            # voxels, the first one in iteration order on a tie, as max() picks.
            v = None
            for e in voxels:
                if band and not (z_lo_cm <= (e[3] + 0.5) * (1 << LEVEL_SHIFTS[e[0]])
                                 * base_res_cm <= z_hi_cm):
                    continue
                if v is None or e[0] > v[0]:
                    v = e
            if v is None:
                continue
            lvl, key = v[0], (v[1], v[2], v[3])
            vec = self.levels[lvl].get(key)
            if vec is None:
                continue
            hit = float(vec[0])
            fc = float(self.free_count_levels[lvl].get(key, 0))
            denom = hit + fc
            if denom < min_evidence:
                continue
            conf[r, c] = (hit / denom) if denom > 0 else 1.0
        return conf

    def reset(self) -> None:
        """Clear all stored voxels (call at the start of each episode)."""
        self.levels = [{} for _ in range(self.num_levels)]
        self.rgb_sum_levels = [{} for _ in range(self.num_levels)]
        self.free_count_levels = [{} for _ in range(self.num_levels)]
        self._keys_encoded = [set() for _ in range(self.num_levels)]
        self.ep_pruned = 0
        self.pruned_xyz_log = []
        self._col_index = {}
        self._fp_cache = {}
        self._fp_sig = None
        if self._cindex is not None:
            self._cindex.reset_tables()
        self._free_sample_buffer.clear()
        self._free_sample_keys.clear()
        self._free_frames.clear()
        self._colour_always = True
        self._last_split_whitelist = {}
        self._free_count_dirty = [set() for _ in range(self.num_levels)]
        self._split_grace_levels = [{} for _ in range(self.num_levels)]
        self.reset_admission_stats()

    def set_free_sample_buffer_size(self, size: int) -> None:
        """Resize the rolling free-sample buffer. 0 disables recording/replay."""
        size = int(max(0, size))
        ml = size if size > 0 else 0
        items = list(self._free_sample_buffer)[-size:] if size > 0 else []
        keys  = list(self._free_sample_keys)[-size:]   if size > 0 else []
        frames = list(self._free_frames)[-size:]       if size > 0 else []
        self._free_sample_buffer = deque(items, maxlen=ml)
        self._free_sample_keys   = deque(keys,  maxlen=ml)
        self._free_frames        = deque(frames, maxlen=ml)

    def set_free_sample_scope(self, z_lo_cm: float | None = None,
                              z_hi_cm: float | None = None,
                              base_res_cm: float | None = None) -> None:
        """Keep in the recorded frames only what a SPLIT child can match.

        The replay after a SPLIT asks about the new children only, and a child
        is never at the coarsest level, so frames recorded from here on hold
        no key of that level. With a band, the caller also states that every
        SPLIT of the episode happens in an L2 cell that overlaps
        [z_lo_cm, z_hi_cm] (same cell rule as set_pin_band), and a level is
        then cut down to the keys of those cells whenever the frame is too
        large at that level to ever be walked key by key (see
        record_free_samples). A replay that asks for something a frame no
        longer holds raises instead of answering.
        """
        self._free_scope_on = True
        if z_lo_cm is None or z_hi_cm is None or base_res_cm is None:
            self._free_scope_l2 = None
        else:
            h = (1 << LEVEL_SHIFTS[self.num_levels - 1]) * float(base_res_cm)
            self._free_scope_l2 = (int(z_lo_cm // h), int(z_hi_cm // h))

    def encode_free_sample_keys(self, sample_xyz_cm: np.ndarray,
                                resolution: float = 1.0) -> list:
        """Unique encoded voxel keys of a free-sample frame, one sorted int64
        array per level.

        Both consumers of a free-sample frame — increment_free_count and
        record_free_samples — need exactly this, at the same resolution, on the
        same array. Computing it here once and passing it to both removes a full
        duplicate of the snap/shift/encode/unique pass over what is typically a
        ~10^6-row array (measured 384ms -> 220ms per frame).

        The coarse levels are then derived from the DEDUPLICATED level-0 rows
        rather than the full array: encode(ix >> s) is a pure function of ix, so
        the distinct level-s keys of the samples equal the distinct level-s keys
        of their unique rows. Level-0 keys are a bijection of those rows (each
        axis is packed into its own 20 bits), so np.unique(..., return_index=True)
        recovers them for free and levels 1.. sort K rows instead of N, with
        K = distinct base voxels << N (measured 220ms -> 128ms per frame).

        Falls back to the plain per-level pass if level 0 is not the finest
        level, which is what makes the cascade valid.

        The distinct rows come from _unique_rows, which marks them in a dense
        array over the frame's bounding box: in the key range its rows are in
        encoded-key order, so their keys are exactly the sorted unique keys.
        """
        samp = np.ascontiguousarray(sample_xyz_cm, dtype=np.float32)
        fine_ix = np.floor(samp / resolution).astype(np.int64)
        in_range = (fine_ix.shape[0] == 0
                    or (int(fine_ix.min()) >= -int(_KEY_OFF)
                        and int(fine_ix.max()) < int(_KEY_OFF)))
        if LEVEL_SHIFTS[0] != 0 or not in_range:
            if LEVEL_SHIFTS[0] != 0:
                return [np.unique(_encode_keys_np(fine_ix >> LEVEL_SHIFTS[level]))
                        for level in range(self.num_levels)]
            u0, first_ix = np.unique(_encode_keys_np(fine_ix), return_index=True)
            fine_u = fine_ix[first_ix]
            out = [u0]
            for level in range(1, self.num_levels):
                out.append(np.unique(_encode_keys_np(fine_u >> LEVEL_SHIFTS[level])))
            return out
        fine_u, _ = _unique_rows(fine_ix)              # (K, 3) unique rows
        out = [_encode_keys_np(fine_u)]
        for level in range(1, self.num_levels):
            rows_k, _ = _unique_rows(fine_u >> LEVEL_SHIFTS[level])
            out.append(_encode_keys_np(rows_k))
        return out

    def encode_free_ray_keys(self, hit_xyz_cm: np.ndarray,
                             camera_xyz_cm: np.ndarray,
                             resolution: float = 1.0,
                             step_cm: float = 4.0,
                             max_depth_cm: float = 500.0):
        """Unique encoded keys per level of the free-space samples along the
        rays from the camera to each hit, and the number of those samples,
        without building the sample array.

        Gives the same ``(keys, n)`` as ``encode_free_sample_keys`` applied to
        the output of ``peanut_adapter._sample_free_space`` with the same
        arguments, ``n`` being that array's row count: the two numba passes
        repeat the sampler's float32 arithmetic sample by sample and mark the
        fine indices in a bit set over their bounding box, which reads back in
        encoded key order like ``_unique_rows``. The coarse levels follow from
        the unique level-0 rows as in ``encode_free_sample_keys``.

        A bounding box above ``_DENSE_MAX_CELLS`` (a capped ray keeps its full
        length, as ``rays / dists`` uses the capped distance, so long rays
        spread their samples far) takes the encoded key of every sample and
        ``np.unique`` instead, which is where the sample array path ends up for
        such a box too.

        Returns ``None`` when this path does not apply and the caller has to
        take the sample array path: numba missing, inputs not float32, a level-0
        shift other than 0, or a sample index outside the key range.
        """
        if _njit is None or LEVEL_SHIFTS[0] != 0:
            return None
        hit, cam = hit_xyz_cm, camera_xyz_cm
        if (not isinstance(hit, np.ndarray) or not isinstance(cam, np.ndarray)
                or hit.dtype != np.float32 or cam.dtype != np.float32
                or hit.ndim != 2 or hit.shape[1] != 3 or cam.shape != (3,)):
            return None
        # The t grid exactly as the sampler builds it (float32 products).
        max_steps = int(max_depth_cm / step_cm)
        t = np.arange(1, max_steps + 1, dtype=np.float32) * step_cm
        res = np.float32(resolution)
        n_keep, dirs, lo, hi, total, ok = _ray_bounds_nb(
            np.ascontiguousarray(hit), np.ascontiguousarray(cam), t,
            np.float32(step_cm), np.float32(max_depth_cm),
            np.float32(step_cm * 0.5), res, np.float32(_KEY_OFF))
        if not ok:
            return None
        total = int(total)
        if total == 0:
            return [np.zeros(0, np.int64) for _ in range(self.num_levels)], 0
        cam = np.ascontiguousarray(cam)
        sx, sy, sz = (int(v) for v in (hi - lo + 1))
        if sx * sy * sz > _DENSE_MAX_CELLS:
            keys0 = np.unique(_ray_keys_nb(cam, t, dirs, n_keep, total, res, _KEY_OFF))
            rows = np.empty((keys0.size, 3), dtype=np.int64)
            rows[:, 0] = ((keys0 >> _KEY_SHIFT_X) & _KEY_MASK) - _KEY_OFF
            rows[:, 1] = ((keys0 >> _KEY_SHIFT_Y) & _KEY_MASK) - _KEY_OFF
            rows[:, 2] = (keys0 & _KEY_MASK) - _KEY_OFF
            # Every row is in the key range, so the sorted unique keys of the
            # shifted rows are the keys of their sorted unique rows.
            out = [keys0]
            for level in range(1, self.num_levels):
                out.append(np.unique(_encode_keys_np(rows >> LEVEL_SHIFTS[level])))
            return out, total
        rows, keys0, ok = _ray_cells_nb(cam, t, dirs, n_keep, lo, sx, sy, sz,
                                        res, _KEY_OFF)
        if not ok:
            return None
        out = [keys0]
        for level in range(1, self.num_levels):
            rows_k, _ = _unique_rows(rows >> LEVEL_SHIFTS[level])
            out.append(_encode_keys_np(rows_k))
        return out, total

    def record_free_samples(self, sample_xyz_cm,
                            resolution: float = 1.0,
                            keys: list | None = None) -> None:
        """Append a frame of free-space samples to the rolling buffer, caching
        its unique encoded voxel keys per level so replay needs no re-encoding.

        ``sample_xyz_cm`` is the ``(N, 3)`` sample array or just its row count
        ``N`` (an int); with a count, ``keys`` is required.

        ``resolution`` must match the value later passed to replay_free_samples
        (== GLOBAL_MAP_BASE_RES_CM); the keys are snapped to each level's stride
        from it, exactly as increment_free_count did per replay before.

        ``keys`` is the output of encode_free_sample_keys (or
        encode_free_ray_keys) for this same frame and resolution; pass it when
        the caller has already computed it for increment_free_count, otherwise
        it is computed here from the sample array.

        The frame is stored packed (free_frames.py), one record per level
        with the number of keys the level had. Without a scope
        (set_free_sample_scope) every level keeps all its keys. With one, the
        coarsest level keeps none, and a finer level keeps only the keys of
        the scope band when its number of keys reaches the largest whitelist
        the budget allows at one level. Against such a frame the replay
        always walks the whitelist, never the frame's keys, so the keys
        outside the band are never read. A level below that size, or any
        level while no budget is armed, keeps all its keys, since the replay
        may walk them in the order of the full set. The largest whitelist is
        the number of voxels the budget can hold at one level, counted with
        the colour entry of a voxel while every voxel has one.

        With the packed form off, the record keeps the sorted int64 key arrays
        themselves (see ``_FrameKeys``).
        """
        if self._free_sample_buffer.maxlen == 0:
            return
        n = _sample_count(sample_xyz_cm)
        if n == 0:
            return
        if keys is None:
            if not isinstance(sample_xyz_cm, np.ndarray):
                raise ValueError('record_free_samples needs keys when given a sample count')
            samp = np.ascontiguousarray(sample_xyz_cm, dtype=np.float32)
            keys = self.encode_free_sample_keys(samp, resolution)
        # Replay reads only the cached keys; the buffer keeps the sample count
        # of each recorded frame, and its length is what replay checks.
        self._free_sample_buffer.append(n)
        if self._keep_ref:
            self._free_sample_keys.append(_FrameKeys(keys))
        if self._packed:
            self._free_frames.append(self._pack_frame(keys))

    def _pack_frame(self, keys: list) -> list:
        """The packed record of one frame (see record_free_samples)."""
        coarsest = self.num_levels - 1
        scope, band = self._free_scope_on, self._free_scope_l2
        # No more voxels than this exist at one level under the budget, so no
        # whitelist of still-existing voxels is larger. A voxel costs its
        # feature entry and its key, and its colour entry too while every
        # voxel has one.
        bound = None
        if self.armed:
            colour = self._colour_always and all(
                len(self.rgb_sum_levels[k]) == len(self.levels[k]) for k in range(self.num_levels))
            bound = int(self.budget_bytes // self.new_voxel_bytes(colour))
        frame = []
        for level, arr in enumerate(keys):
            n = int(arr.shape[0])
            if scope and level == coarsest:
                rec = _ff.PackedLevel(n, _ff.NONE)
            elif scope and band is not None and bound is not None and n >= bound:
                up = LEVEL_SHIFTS[coarsest] - LEVEL_SHIFTS[level]
                rec = _ff.pack_level(arr, (band[0] << up, ((band[1] + 1) << up) - 1))
            else:
                rec = _ff.pack_level(arr)
            if self._check:
                if rec.mode == _ff.FULL:
                    want = arr
                elif rec.mode == _ff.BAND:
                    z2 = ((arr & _KEY_MASK) - _KEY_OFF) >> up
                    want = arr[(z2 >= band[0]) & (z2 <= band[1])]
                else:
                    want = arr[:0]
                side_check('frame_pack', rec.n_keys == n and np.array_equal(rec.keys(), want),
                           f'level={level} mode={rec.mode} n={n}')
                SIDE_CHECK[f'frame_mode{rec.mode}_n'] += 1
            frame.append(rec)
        return frame

    def replay_free_samples(self, resolution: float, whitelist) -> int:
        """Replay every cached free-sample frame against a whitelist of voxels.

        Used after SPLIT to attribute the parent's accumulated viewing history
        to its newly-created children (only voxels in ``whitelist`` increment),
        so the BEV thinning happens on the same step as the action.

        Hot path (profiled ~2s/step before this): the per-frame snap → encode →
        unique over the (large) free-sample arrays dominated, and it was redone
        on every SPLIT even though a frame's contents never change. We therefore
        cache, per recorded frame, the UNIQUE encoded keys at every level (see
        record_free_samples); replay just intersects those cached key-sets with
        the (tiny) whitelist and counts per-frame hits — no re-encoding. Result
        is identical to the old increment_free_count loop: free_count gains one
        per (voxel, frame-it-appears-in).
        """
        if not whitelist or not self._free_sample_buffer:
            return 0
        total = 0
        # Admission guard: replaying history onto a fresh SPLIT child gives that
        # child its first free-count entry, which allocates exactly as the ray
        # pass in increment_free_count does. SPLIT is the one action that creates
        # children with no entry yet, so this is where an unguarded replay would
        # walk the map past its budget right after the SPLITs were admitted.
        free = self.bytes_free()
        cost = self._bytes_fc
        for level, allowed in whitelist.items():
            if not allowed:
                continue
            allowed_present = allowed & self._keys_encoded[level]  # still-existing
            if not allowed_present:
                continue
            # The hits as (encoded key, number of frames it appears in), in
            # the order the keys are first met while walking the frames from
            # the oldest. The guard below refuses new entries in that order,
            # and the stores get their entries in that order.
            if self._packed:
                hits = self._replay_hits_packed(level, allowed_present)
                if self._check:
                    ref = self._replay_hits_arrays(level, allowed_present)
                    side_check('replay_hits', hits == ref,
                               f'level={level} packed={len(hits)} arrays={len(ref)}')
                    self._check_replay_apply(level, hits, ref, free, cost)
            else:
                hits = self._replay_hits_arrays(level, allowed_present)
            free_store = self.free_count_levels[level]
            dirty = self._free_count_dirty[level]
            for enc, cnt in hits:
                key = _decode_key(enc)
                prev = free_store.get(key)
                if prev is None:
                    if cost > free:
                        self.admission['fc_refused'] += 1
                        continue
                    free -= cost
                    prev = 0
                free_store[key] = prev + cnt
                dirty.add(key)
                total += cnt
        return total

    def _replay_hits_arrays(self, level: int, allowed_present: set) -> list:
        """Replay hits of one level from the per-frame key arrays."""
        hit_frames: dict[int, int] = {}
        # The whitelist in its own iteration order, as a list and as an
        # array, built on first use.
        allowed_list = allowed_arr = None
        for per_level_keys in self._free_sample_keys:
            frame_keys = per_level_keys[level]    # sorted unique encoded keys
            n_frame = frame_keys.size
            if n_frame == 0:
                continue
            # Walk the SMALLER of (frame keys, whitelist) for the intersect.
            if len(allowed_present) <= n_frame:
                if allowed_list is None:
                    allowed_list = list(allowed_present)
                    allowed_arr = np.array(allowed_list, dtype=np.int64)
                # Membership of every whitelisted key in the sorted frame
                # array at once, then the hits in whitelist order.
                pos = np.searchsorted(frame_keys, allowed_arr)
                found = frame_keys[np.minimum(pos, n_frame - 1)] == allowed_arr
                for e, f in zip(allowed_list, found.tolist()):
                    if f:
                        hit_frames[e] = hit_frames.get(e, 0) + 1
            else:
                for e in per_level_keys.as_set(level):
                    if e in allowed_present:
                        hit_frames[e] = hit_frames.get(e, 0) + 1
        return list(hit_frames.items())

    def _replay_hits_packed(self, level: int, allowed_present: set) -> list:
        """Replay hits of one level from the packed frames.

        A frame with at least as many keys as the whitelist is tested against
        the whitelist, whose hits come in whitelist order. A smaller frame is
        unpacked and walked in the order of the set of its keys. Every key
        gets the index of the first frame that holds it and its rank inside
        that frame; sorting by the two gives the order of first appearance.
        """
        n_wl = len(allowed_present)
        allowed_list = list(allowed_present)
        arr = np.array(allowed_list, dtype=np.int64)
        wx = arr >> _KEY_SHIFT_X
        wy = (arr >> _KEY_SHIFT_Y) & _KEY_MASK
        wz = arr & _KEY_MASK
        z_min, z_max = int(wz.min()), int(wz.max())
        x_min, x_max = int(wx.min()), int(wx.max())
        y_min, y_max = int(wy.min()), int(wy.max())
        counts = np.zeros(n_wl, dtype=np.int64)
        first = np.full(n_wl, -1, dtype=np.int64)
        rank = index_of = None
        hits_nb = _ff._hits_nb
        for fi, frame in enumerate(self._free_frames):
            rec = frame[level]
            if rec.n_keys == 0:
                continue
            if n_wl <= rec.n_keys:
                if rec.mode != _ff.FULL and (rec.mode == _ff.NONE
                                             or z_min < rec.zlo or z_max > rec.zhi):
                    raise RuntimeError(
                        'replay_free_samples: a whitelisted voxel lies outside what the '
                        'recorded frames keep (set_free_sample_scope)')
                # A frame whose keys lie beside the whitelist holds none of it.
                if (rec.x1 >= x_min and rec.x0 <= x_max
                        and rec.y1 >= y_min and rec.y0 <= y_max):
                    hits_nb(rec.ids, rec.masks, rec.meta, wx, wy, wz, counts, first, fi)
            else:
                if rec.mode != _ff.FULL:
                    raise RuntimeError(
                        'replay_free_samples: whitelist larger than a frame that was '
                        'recorded under a smaller budget or while every voxel had colour')
                if index_of is None:
                    index_of = {e: i for i, e in enumerate(allowed_list)}
                    rank = np.arange(n_wl)
                pos = 0
                for e in set(rec.keys().tolist()):
                    i = index_of.get(e)
                    if i is not None:
                        counts[i] += 1
                        if first[i] < 0:
                            first[i] = fi
                            rank[i] = pos
                        pos += 1
        hit = np.flatnonzero(counts)
        if hit.size == 0:
            return []
        if rank is None:
            order = hit[np.argsort(first[hit], kind='stable')]
        else:
            order = hit[np.lexsort((rank[hit], first[hit]))]
        cnt = counts.tolist()
        return [(allowed_list[i], cnt[i]) for i in order.tolist()]

    def _check_replay_apply(self, level: int, hits: list, ref: list,
                            free: float, cost: int) -> None:
        """Check mode: what the two hit lists do to the free counts, without
        writing: the entries written in order, the entries the guard refuses,
        the keys that become dirty and the total."""
        free_store = self.free_count_levels[level]

        def outcome(seq):
            room, writes, refused, total = free, [], [], 0
            for enc, cnt in seq:
                key = _decode_key(enc)
                prev = free_store.get(key)
                if prev is None:
                    if cost > room:
                        refused.append(key)
                        continue
                    room -= cost
                    prev = 0
                writes.append((key, prev + cnt))
                total += cnt
            return writes, refused, total, room

        got, want = outcome(hits), outcome(ref)
        side_check('replay_apply', got == want and
                   all(type(c) is int for _, c in hits),
                   f'level={level} writes={len(got[0])}/{len(want[0])} '
                   f'refused={len(got[1])}/{len(want[1])}')
        SIDE_CHECK['replay_fc_refused'] += len(want[1])
        SIDE_CHECK['replay_with_refusal_n'] += bool(want[1])
        SIDE_CHECK['replay_hit_keys'] += len(ref)

    def insert(
        self,
        fine_ix: np.ndarray,
        feats: np.ndarray,
        point_levels: np.ndarray,
        rgb: np.ndarray | None = None,
        priority: np.ndarray | None = None,
    ) -> None:
        """Insert a batch of world-frame points.

        Each point is routed to the level that already owns its 3-D position,
        so that at most one voxel across all levels covers any given point.
        Two checks are applied before falling back to the caller's default:

          Direction 1 (coarser exists): if an existing voxel at any level
          already contains this point, accumulate into that voxel instead of
          creating a new one at the default level.

          Direction 2 (finer exists): if the point is new (no containing voxel
          found) and the default level is coarser than L0, check whether finer
          voxels already exist within the same default-level block.  If so,
          insert at the finest level already present to avoid a coarse voxel
          overlapping existing fine ones.

        Args:
            fine_ix: ``(N, 3)`` int array of world-frame voxel indices at the
                finest resolution.  Signed integers are allowed.
            feats: ``(N, F)`` float feature vectors.
            point_levels: ``(N,)`` int default level assignments in ``[0, num_levels)``.
            rgb: optional ``(N, 3)`` float32 array of RGB values in [0, 1].
                When provided, the per-voxel colour sum is accumulated so the
                mean colour can be recovered as ``rgb_sum / feat[0]``.
            priority: optional ``(N,)`` float. New voxels are written in
                descending priority (a voxel takes the max over its points),
                so when the admission guard cuts the frame it drops the
                lowest-priority voxels first. None keeps the level-then-key
                order.
        """
        if fine_ix.shape[0] == 0:
            return
        N = fine_ix.shape[0]
        if rgb is None:
            self._colour_always = False
        if priority is None and self.priority_fn is not None:
            priority = self.priority_fn(fine_ix, feats)

        # Start from the caller's default level per point. Points whose L2
        # cell lies outside the pin band go to the coarsest level instead.
        assigned = point_levels.copy()
        if self._pin_l2_z is not None:
            l2z = fine_ix[:, 2] >> LEVEL_SHIFTS[self.num_levels - 1]
            assigned[~self.l2_in_band(l2z)] = self.num_levels - 1

        # Direction 1: redirect to the level of any existing voxel that already
        # contains this point.  Iterate coarsest-to-finest so that if the
        # invariant is somehow broken the finest (most specific) match wins.
        redirected = np.zeros(N, dtype=bool)
        for k in range(self.num_levels - 1, -1, -1):
            if not self._keys_encoded[k]:
                continue
            ix_k = fine_ix >> LEVEL_SHIFTS[k]                      # (N, 3)
            encoded = _encode_keys_np(ix_k)                         # (N,)
            existing = self._keys_encoded[k]
            # Membership is a function of the key: test each distinct key once.
            enc_u, enc_inv = np.unique(encoded, return_inverse=True)
            hits_u = np.fromiter((e in existing for e in enc_u.tolist()),
                                 dtype=bool, count=enc_u.shape[0])
            hits = hits_u[np.asarray(enc_inv).reshape(-1)]
            assigned[hits] = k
            redirected |= hits

        # Direction 2: for points not redirected by direction 1 (truly new,
        # no existing voxel at any level contains them), check whether finer
        # voxels exist inside the same default-level block.  If so, insert at
        # the finest level already present to prevent a new coarse voxel from
        # overlapping existing fine ones.
        # The level found depends only on (d, block), so each distinct block
        # is checked once and the result written to all its points.
        needs_check = ~redirected
        if np.any(needs_check):
            check_ix = np.where(needs_check)[0]
            d_all = point_levels[check_ix]
            for d in np.unique(d_all).tolist():
                d = int(d)
                if d == 0:
                    continue            # already finest, nothing finer to conflict
                pts = check_ix[d_all == d]
                blks, blk_inv = _unique_rows(fine_ix[pts] >> LEVEL_SHIFTS[d],
                                             return_inverse=True)
                finest_u = np.empty(blks.shape[0], dtype=assigned.dtype)
                for u, (bx, by, bz) in enumerate(blks.tolist()):
                    finest = d
                    for k in range(d):     # check from L0 upward; break at first match
                        shift = LEVEL_SHIFTS[d] - LEVEL_SHIFTS[k]
                        n_side = 1 << shift
                        children_enc = {
                            _encode_key((bx * n_side + dx, by * n_side + dy, bz * n_side + dz))
                            for dx in range(n_side) for dy in range(n_side) for dz in range(n_side)
                        }
                        if children_enc & self._keys_encoded[k]:
                            finest = k
                            break
                    finest_u[u] = finest
                assigned[pts] = finest_u[blk_inv]

        # Admission guard: the frame is written one voxel at a time and each new
        # voxel is charged against what is left of the budget. The first one
        # that does not fit is dropped along with every new voxel after it, in
        # this level and the ones still to come — the frame is cut where the
        # memory ran out, exactly as a robot that stops writing when its map is
        # full would be. Points landing in voxels that already exist keep
        # accumulating either way: that costs nothing and refusing it would
        # throw away free information.
        free = self.bytes_free()
        cost = self.new_voxel_bytes(rgb is not None)
        full = False

        # Group the points of each level into voxel boxes first, then write
        # the boxes in one pass ordered by priority (level, then key order when
        # no priority is given, which is the historical order).
        groups: list = []          # (k, keys (K,3), acc (K,F), rgb_acc or None, prio (K,))
        for k in range(self.num_levels):
            mask = assigned == k
            if not np.any(mask):
                continue
            ix_k = fine_ix[mask] >> LEVEL_SHIFTS[k]     # snap to level-k stride
            f_k = feats[mask].astype(np.float32, copy=False)
            # keys: distinct voxel boxes hit this frame, shape (K, 3).
            # inverse: for each point, which box it landed in, shape (M,).
            keys, inverse = _unique_rows(ix_k, return_inverse=True)
            # acc: sum of features for all points that share the same box.
            acc = np.zeros((len(keys), self.F), dtype=np.float32)
            _add_rows_seq(acc, inverse, f_k)
            rgb_acc = None
            if rgb is not None:
                rgb_k = rgb[mask].astype(np.float32, copy=False)   # (M, 3)
                rgb_acc = np.zeros((len(keys), 3), dtype=np.float32)
                _add_rows_seq(rgb_acc, inverse, rgb_k)
            if priority is not None:
                pr = np.full(len(keys), -np.inf, dtype=np.float64)
                np.maximum.at(pr, inverse, np.asarray(priority, dtype=np.float64)[mask])
            else:
                pr = np.zeros(len(keys), dtype=np.float64)
            groups.append((k, keys, acc, rgb_acc, pr))

        # Write order: priority descending, stable, so equal priorities keep
        # the level-then-key order.
        if priority is not None and groups:
            lvl_all = np.concatenate([np.full(len(g[1]), gi) for gi, g in enumerate(groups)])
            idx_all = np.concatenate([np.arange(len(g[1])) for g in groups])
            pr_all  = np.concatenate([g[4] for g in groups])
            order = np.argsort(-pr_all, kind='stable')
            entries = zip(lvl_all[order], idx_all[order])
        else:
            entries = ((gi, j) for gi, g in enumerate(groups) for j in range(len(g[1])))

        new_keys = self.admission['new_keys']
        refused_keys = self.admission['refused_keys']
        # With the packed index the pixels under the frame are marked dirty
        # in one pass after the loop: every voxel of the frame that is
        # written, new or already there, has its footprint repainted, and a
        # refused one has not (`skipped` lists those).
        ci = self._cindex if self._delta_buffer is not None else None
        mark_ref = self._keep_ref and ci is not None
        skipped: list = []
        for gi, j in entries:
            k, keys, acc, rgb_acc, _ = groups[gi]
            store = self.levels[k]
            enc_set = self._keys_encoded[k]
            key = keys[j]
            t = (int(key[0]), int(key[1]), int(key[2]))
            vec = acc[j]
            if t in store:
                store[t] += vec
                if ci is None:
                    self._mark_value_changed(k, t)
                elif mark_ref:
                    self._mark_ref(k, t)
            elif full or cost > free:
                full = True
                refused_keys.append((k, t))
                self.admission['voxels_refused'] += 1
                if ci is not None:
                    skipped.append((int(gi), int(j)))
                self.admission['refused_class'] += (vec[1:] > 0)
                # A refused voxel has no feature entry, so it must not get a
                # colour entry either: its cost was never charged.
                continue
            else:
                free -= cost
                store[t] = vec.copy()
                enc_set.add(_encode_key(t))
                self._index_add(k, t)
                new_keys.append((k, t))
                self.admission['voxels_admitted'] += 1
            # Accumulate the RGB sum alongside the features.
            if rgb_acc is not None:
                rgb_store = self.rgb_sum_levels[k]
                if t in rgb_store:
                    rgb_store[t] += rgb_acc[j]
                else:
                    rgb_store[t] = rgb_acc[j].copy()

        if full:
            self.admission['frames_cut'] += 1

        if ci is not None:
            drop: dict = {}
            for gi, j in skipped:
                drop.setdefault(gi, []).append(j)
            for gi, g in enumerate(groups):
                rows = g[1]
                if gi in drop:
                    keep = np.ones(len(rows), dtype=bool)
                    keep[drop[gi]] = False
                    rows = rows[keep]
                ci.touch_rows(g[0], rows)

    def increment_free_count(
        self,
        sample_xyz_cm,
        resolution: float = 1.0,
        whitelist=None,
        keys: list | None = None,
    ) -> int:
        """Increment free_count for occupied voxels pierced by free-space rays.

        For each sample position in ``sample_xyz_cm``, checks every level for
        an existing voxel that contains that position.  Only voxels already
        present in ``self.levels`` are updated — no new voxels are created.

        Args:
            sample_xyz_cm: ``(N, 3)`` float array of world-frame sample
                positions in cm, collected along rays between the camera and
                each depth hit point, or just the count ``N`` (an int) when
                ``keys`` is given.
            resolution: base voxel size in cm (== GLOBAL_MAP_BASE_RES_CM).
            keys: optional output of encode_free_sample_keys (or
                encode_free_ray_keys) for this same frame and resolution,
                shared with record_free_samples to avoid encoding the sample
                array twice.

        Returns:
            Total number of (level, voxel) pairs incremented.
        """
        if _sample_count(sample_xyz_cm) == 0:
            return 0
        if keys is None:
            if not isinstance(sample_xyz_cm, np.ndarray):
                raise ValueError('increment_free_count needs keys when given a sample count')
            keys = self.encode_free_sample_keys(sample_xyz_cm, resolution)
        total = 0
        # Admission guard: a voxel this ray passes through for the FIRST time
        # needs a new free-count entry, which costs bytes like any other. Charge
        # them one at a time and stop creating once the budget is reached;
        # voxels that already have an entry keep counting for free. Without
        # this, a frame could be admitted voxel by voxel and then blow the
        # budget on the ray pass that follows it.
        free = self.bytes_free()
        cost = self._bytes_fc
        for level in range(self.num_levels):
            existing = self._keys_encoded[level]
            if not existing:
                continue
            if whitelist is not None:
                allowed = whitelist.get(level)
                if not allowed:
                    continue
                existing = existing & allowed
                if not existing:
                    continue
            # Keys are already snapped to this level's stride, deduplicated and
            # sorted (encode_free_sample_keys); intersect at C level rather than
            # with a Python dict-lookup loop.
            hits = existing.intersection(keys[level].tolist())
            if not hits:
                continue
            free_store = self.free_count_levels[level]
            dirty = self._free_count_dirty[level]
            for enc in hits:
                key = _decode_key(enc)
                prev = free_store.get(key)
                if prev is None:
                    if cost > free:
                        self.admission['fc_refused'] += 1
                        continue
                    free -= cost
                    prev = 0
                free_store[key] = prev + 1
                dirty.add(key)
                total += 1
        return total

    def prune_by_free_count(self, resolution: float = 1.0) -> int:
        """Remove voxels where free_count exceeds hit count (feat[0]).

        A voxel with more free-space ray traversals than actual hits is
        likely a boundary artifact.  It is removed from all level dicts via
        ``erase()``, which also handles the 2D delta-buffer recording.

        Args:
            resolution: base voxel size in cm (== GLOBAL_MAP_BASE_RES_CM).

        Returns:
            total number of voxels pruned this call (0 if pruning disabled),
            so callers can log per-step pruning activity.
        """
        if not self.pruning_enabled:
            return 0
        n_pruned = 0
        for level in range(self.num_levels):
            shift = LEVEL_SHIFTS[level]
            stride = 1 << shift
            half = stride * 0.5
            store = self.levels[level]
            free_store = self.free_count_levels[level]
            dirty = self._free_count_dirty[level]
            tau = self.prune_conf_threshold
            ratio = (1.0 - tau) / max(tau, 1e-6)   # prune when free > hit·ratio
            # Age the post-SPLIT grace period (see __init__) by one call and
            # drop entries once they expire, regardless of whether the voxel
            # is in `dirty` this call — grace counts down in calls-since-split,
            # not in free_count changes.
            grace = self._split_grace_levels[level]
            if grace:
                for key in list(grace.keys()):
                    grace[key] -= 1
                    if grace[key] <= 0:
                        del grace[key]
            # Only voxels whose free_count changed since the last call can have
            # newly crossed the prune ratio (see _free_count_dirty docstring in
            # __init__) — scan just those instead of every tracked voxel.
            # Voxels still within their post-SPLIT grace period are exempt:
            # split_block hard-resets hit_count to 1.0 regardless of the
            # parent's real confidence, making a freshly-split voxel the most
            # fragile state this ratio test can act on — one opposing-angle
            # frame is enough to erase it otherwise (oscillating_planner.md
            # Solution 2).
            to_delete = [
                key for key in dirty
                if key in store and key in free_store
                and free_store[key] > store[key][0] * ratio
                and key not in grace
                and not (self.prune_keep_semantic and store[key][1:].max() > 0)
            ]
            dirty.clear()
            if self.admission and to_delete:
                self.admission['voxels_pruned'] += len(to_delete)
                for key in to_delete:
                    self.admission['pruned_class'] += (store[key][1:] > 0)
            for key in to_delete:
                xyz_cm = np.array([
                    (key[0] * stride + half) * resolution,
                    (key[1] * stride + half) * resolution,
                    (key[2] * stride + half) * resolution,
                ], dtype=np.float32)
                self.erase(xyz_cm)
            n_pruned += len(to_delete)
        return n_pruned

    def erase(self, world_xyz_cm: np.ndarray) -> None:
        """Remove the voxel containing ``world_xyz_cm`` from every level.

        For each level, deletes the voxel that contains the given world
        position, drops it from the reverse index, and marks the affected
        2D pixels dirty so ``apply_to_global_map_2D`` repaints them from the
        other live voxels (if any) sharing the same column.

        Args:
            world_xyz_cm: ``(3,)`` float array — world-frame position in cm of
                the voxel to remove (e.g. the centre of the voxel).
        """
        x_cm = float(world_xyz_cm[0])
        y_cm = float(world_xyz_cm[1])
        z_cm = float(world_xyz_cm[2])
        any_erased = False
        for level in range(self.num_levels):
            stride = 1 << LEVEL_SHIFTS[level]
            res_k = self._base_resolution * stride
            t = (
                int(np.floor(x_cm / res_k)),
                int(np.floor(y_cm / res_k)),
                int(np.floor(z_cm / res_k)),
            )
            if t in self.levels[level]:
                del self.levels[level][t]
                self._keys_encoded[level].discard(_encode_key(t))
                self.rgb_sum_levels[level].pop(t, None)
                self.free_count_levels[level].pop(t, None)
                self.ep_pruned += 1
                self._index_remove(level, t)
                any_erased = True
        if any_erased:
            self.pruned_xyz_log.append(world_xyz_cm[None].astype(np.float32))

    def reproject_level_to_delta(self, level: int) -> None:
        """Mark every pixel covered by voxels at ``level`` as dirty.

        Intended for visualization helpers that clear the 2D map and then
        re-project a single level (e.g. force-coarse demo).  The caller is
        still responsible for calling ``buf.apply_to_global_map_2D()`` afterwards.
        Note: the repaint reads from ``_col_index``, so any live voxels at
        other levels in the same pixel will also contribute.
        """
        if self._delta_buffer is None:
            return
        store = self.levels[level]
        if not store:
            return
        if self._cindex is not None:
            self._cindex.touch_rows(level, np.array(list(store.keys()), dtype=np.int64))
            if not self._keep_ref:
                return
        all_pixels: set[tuple[int, int]] = set()
        for lx, ly, _lz in store.keys():
            all_pixels.update(self._footprint_pixels(level, lx, ly))
        if all_pixels:
            self._mark_pixels(all_pixels)

    def byte_size(self) -> int:
        """Memory consumption in bytes: entry counts times the per-entry
        constants fixed in ``__init__``.

        Accounts for the feature dicts, the per-voxel RGB sums, the free-space
        ray counts and the encoded-key sets. Being a linear count rather than a
        walk over the live containers is what makes it predictable: the cost of
        an entry that does not exist yet is known exactly, which is what the
        admission guard prices every allocation against.
        """
        return sum(
            len(self.levels[level])            * self._bytes_feat
            + len(self.rgb_sum_levels[level])  * self._bytes_rgb
            + len(self.free_count_levels[level]) * self._bytes_fc
            + len(self._keys_encoded[level])   * self._bytes_enc
            for level in range(self.num_levels)
        )

    def occupancy(self) -> list[int]:
        """Return number of occupied voxels per level."""
        return [len(store) for store in self.levels]

    # ------------------------------------------------------------------
    # Per-block operations (per-step RL policy interface)
    # ------------------------------------------------------------------
    #
    # A "block" is one L2 (coarsest-level) cell.  Block index is the L2
    # tuple ``(bx, by, bz)``.  A block can hold one L2 voxel, up to 8 L1
    # voxels, up to 64 L0 voxels, or a mix.
    #
    # The bit-shift hierarchy with LEVEL_SHIFTS = [0, 1, 2]:
    #   L0 index (x,y,z) -> L1 cell (x>>1, y>>1, z>>1) -> L2 cell (x>>2, ...)
    #   L1 index (a,b,c) -> L2 cell (a>>1, b>>1, c>>1)
    #
    # Conversely, an L2 block (bx,by,bz) contains:
    #   L1 cells (2*bx + dx, ...) for dx,dy,dz in {0,1}    -> 8 cells
    #   L0 cells (4*bx + dx, ...) for dx,dy,dz in {0,1,2,3} -> 64 cells

    def _block_membership(self) -> tuple[dict, dict]:
        """Build reverse maps: L2-block -> list of L0/L1 keys living in it.

        Returns (l0_by_block, l1_by_block) where each value is a list of
        index tuples at that level.  Built fresh on each call (callers
        usually need this once per step).
        """
        # Shifts to map an L0/L1 index up to the L2 (block) index.
        shift_l0 = LEVEL_SHIFTS[2] - LEVEL_SHIFTS[0]   # = 2
        shift_l1 = LEVEL_SHIFTS[2] - LEVEL_SHIFTS[1]   # = 1
        l0_by_block: dict[tuple, list] = {}
        for key in self.levels[0]:
            blk = (key[0] >> shift_l0, key[1] >> shift_l0, key[2] >> shift_l0)
            l0_by_block.setdefault(blk, []).append(key)
        l1_by_block: dict[tuple, list] = {}
        for key in self.levels[1]:
            blk = (key[0] >> shift_l1, key[1] >> shift_l1, key[2] >> shift_l1)
            l1_by_block.setdefault(blk, []).append(key)
        return l0_by_block, l1_by_block

    def merge_block(self, block_ix: tuple, l0_keys=None, l1_keys=None) -> list:
        """One-step lift on the finest level present in this block.

        Conservative MERGE strategy (per RL plan):
          * If any L0 voxel exists in the block -> lift every L0 voxel to L1
            (8 L0 children sum into one L1 voxel at parent index; existing
            L1 voxels accumulate).  L2 voxels are left alone.
          * Else if any L1 voxel exists (no L0) -> all L1 voxels in the
            block sum into a single L2 voxel at the block index.
          * Else (block already all-L2 or empty) -> no-op.

        ``l0_keys`` / ``l1_keys`` may be supplied by ``apply_block_actions``
        to avoid rebuilding the per-block reverse map for every block.

        Returns a list of ``(new_level, dst_key, post_feat, old_level)`` tuples,
        one per *destination* voxel touched.  ``post_feat`` is the accumulated
        feature vector after the merge (a copy, safe for the caller to retain).
        """
        # Fall back to a one-shot membership lookup if not provided.
        if l0_keys is None or l1_keys is None:
            l0_by_blk, l1_by_blk = self._block_membership()
            l0_keys = l0_by_blk.get(block_ix, [])
            l1_keys = l1_by_blk.get(block_ix, [])

        moved: list = []

        if l0_keys:
            # L0 -> L1: bit-shift each L0 index right by 1 to get the L1 cell.
            shift = LEVEL_SHIFTS[1] - LEVEL_SHIFTS[0]    # = 1
            store_src = self.levels[0]
            store_dst = self.levels[1]
            rgb_src = self.rgb_sum_levels[0]
            rgb_dst = self.rgb_sum_levels[1]
            free_src = self.free_count_levels[0]
            free_dst = self.free_count_levels[1]
            enc_src = self._keys_encoded[0]
            enc_dst = self._keys_encoded[1]
            pre_existing_dsts = set(store_dst.keys())
            touched_dsts: set = set()
            for key in l0_keys:
                dst_key = (key[0] >> shift, key[1] >> shift, key[2] >> shift)
                vec = store_src.pop(key)
                enc_src.discard(_encode_key(key))
                self._index_remove(0, key)
                if dst_key in store_dst:
                    store_dst[dst_key] += vec
                else:
                    store_dst[dst_key] = vec.copy()
                    enc_dst.add(_encode_key(dst_key))
                if key in rgb_src:
                    rgb_vec = rgb_src.pop(key)
                    if dst_key in rgb_dst:
                        rgb_dst[dst_key] += rgb_vec
                    else:
                        rgb_dst[dst_key] = rgb_vec.copy()
                if key in free_src:
                    fc = free_src.pop(key)
                    free_dst[dst_key] = free_dst.get(dst_key, 0) + fc
                touched_dsts.add(dst_key)
            for dst_key in touched_dsts:
                moved.append((1, dst_key, store_dst[dst_key].copy(), 0))
                if dst_key in pre_existing_dsts:
                    self._mark_value_changed(1, dst_key)
                else:
                    self._index_add(1, dst_key)
            return moved

        if l1_keys:
            # L1 -> L2: collapse all L1 voxels in this block into one L2 voxel.
            shift = LEVEL_SHIFTS[2] - LEVEL_SHIFTS[1]    # = 1
            store_src = self.levels[1]
            store_dst = self.levels[2]
            rgb_src = self.rgb_sum_levels[1]
            rgb_dst = self.rgb_sum_levels[2]
            free_src = self.free_count_levels[1]
            free_dst = self.free_count_levels[2]
            enc_src = self._keys_encoded[1]
            enc_dst = self._keys_encoded[2]
            pre_existing_dsts = set(store_dst.keys())
            touched_dsts: set = set()
            for key in l1_keys:
                dst_key = (key[0] >> shift, key[1] >> shift, key[2] >> shift)
                vec = store_src.pop(key)
                enc_src.discard(_encode_key(key))
                self._index_remove(1, key)
                if dst_key in store_dst:
                    store_dst[dst_key] += vec
                else:
                    store_dst[dst_key] = vec.copy()
                    enc_dst.add(_encode_key(dst_key))
                if key in rgb_src:
                    rgb_vec = rgb_src.pop(key)
                    if dst_key in rgb_dst:
                        rgb_dst[dst_key] += rgb_vec
                    else:
                        rgb_dst[dst_key] = rgb_vec.copy()
                if key in free_src:
                    fc = free_src.pop(key)
                    free_dst[dst_key] = free_dst.get(dst_key, 0) + fc
                touched_dsts.add(dst_key)
            for dst_key in touched_dsts:
                moved.append((2, dst_key, store_dst[dst_key].copy(), 1))
                if dst_key in pre_existing_dsts:
                    self._mark_value_changed(2, dst_key)
                else:
                    self._index_add(2, dst_key)
            return moved
        # else: block is all-L2 or empty -> no-op.
        return moved

    def merge_gain_bytes(self, block_ix: tuple, l0_keys=None, l1_keys=None) -> int:
        """Net bytes ``merge_block(block_ix)`` would free, computed exactly.

        A MERGE retires every voxel of the finest level present and hands
        their mass to the parent cells one level up. Parents that already
        exist are reused, so the saving is the retired entries minus the
        parents that have to be created, for the feature, RGB and free-count
        stores alike. Mirrors ``merge_block`` step for step.
        """
        if l0_keys is None or l1_keys is None:
            l0_by_blk, l1_by_blk = self._block_membership()
            l0_keys = l0_by_blk.get(block_ix, [])
            l1_keys = l1_by_blk.get(block_ix, [])
        if l0_keys:
            src, dst, keys = 0, 1, l0_keys
        elif l1_keys:
            src, dst, keys = 1, 2, l1_keys
        else:
            return 0
        shift = LEVEL_SHIFTS[dst] - LEVEL_SHIFTS[src]
        store_dst = self.levels[dst]
        rgb_src, rgb_dst = self.rgb_sum_levels[src], self.rgb_sum_levels[dst]
        fc_src,  fc_dst  = self.free_count_levels[src], self.free_count_levels[dst]
        n_src = len(keys)
        n_src_rgb = n_src_fc = 0
        new_feat: set = set()
        new_rgb:  set = set()
        new_fc:   set = set()
        for key in keys:
            d = (key[0] >> shift, key[1] >> shift, key[2] >> shift)
            if d not in store_dst:
                new_feat.add(d)
            if key in rgb_src:
                n_src_rgb += 1
                if d not in rgb_dst:
                    new_rgb.add(d)
            if key in fc_src:
                n_src_fc += 1
                if d not in fc_dst:
                    new_fc.add(d)
        return (
            (n_src - len(new_feat)) * (self._bytes_feat + self._bytes_enc)
            + (n_src_rgb - len(new_rgb)) * self._bytes_rgb
            + (n_src_fc - len(new_fc)) * self._bytes_fc
        )

    def split_cost_bytes(self, block_ix: tuple, l1_keys=None) -> int:
        """Net bytes ``split_block(block_ix)`` would add, computed exactly.

        A SPLIT retires the parent voxels of the finest level present and hands
        their mass to up to 8 children each. Children that already exist are
        reused, the parents' entries go away, and the free-count entries of both
        parents and children are dropped, so the true cost is the new children
        minus everything the move retires. Mirrors ``split_block`` step for
        step; the two must be read together.
        """
        if l1_keys is None:
            _, l1_by_blk = self._block_membership()
            l1_keys = l1_by_blk.get(block_ix, [])

        if l1_keys:                                   # L1 -> L0
            src, dst, parents = 1, 0, list(l1_keys)
        elif block_ix in self.levels[2]:              # L2 -> L1
            src, dst, parents = 2, 1, [block_ix]
        else:
            return 0                                  # no-op

        store_dst = self.levels[dst]
        rgb_src, rgb_dst = self.rgb_sum_levels[src], self.rgb_sum_levels[dst]
        fc_src,  fc_dst  = self.free_count_levels[src], self.free_count_levels[dst]

        new_feat = new_rgb = freed_rgb = freed_fc = 0
        for parent in parents:
            base = (parent[0] << 1, parent[1] << 1, parent[2] << 1)
            has_rgb = parent in rgb_src
            freed_rgb += int(has_rgb)
            freed_fc  += int(parent in fc_src)
            for dx in range(2):
                for dy in range(2):
                    for dz in range(2):
                        child = (base[0] + dx, base[1] + dy, base[2] + dz)
                        new_feat += int(child not in store_dst)
                        new_rgb  += int(has_rgb and child not in rgb_dst)
                        freed_fc += int(child in fc_dst)

        # Parents always go away; children are the only thing added. Each
        # feature entry carries its encoded key with it.
        return (
            (new_feat - len(parents)) * (self._bytes_feat + self._bytes_enc)
            + (new_rgb - freed_rgb) * self._bytes_rgb
            - freed_fc * self._bytes_fc
        )

    def split_block(self, block_ix: tuple, l1_keys=None) -> list:
        """Subdivide the highest-resolution level currently present in the block.

        SPLIT semantics (per RL plan):
          * If the block contains any L1 voxel -> subdivide every L1 voxel
            into its 8 L0 children (parent_value / 8 each, RGB likewise).
            Pre-existing L0 voxels accumulate.  L2 voxels in the block
            (if any) are left alone.
          * Else if the block contains the L2 voxel only -> subdivide it
            into 8 L1 children at parent_value / 8.
          * Else (already all-L0 or empty) -> no-op.

        Sum-conservation: a SPLIT immediately followed by a MERGE on the
        same block returns the original feature mass.

        Returns a list of ``(new_level, child_key, post_feat, old_level)``
        tuples, one per *destination* child voxel touched.
        """
        if l1_keys is None:
            _, l1_by_blk = self._block_membership()
            l1_keys = l1_by_blk.get(block_ix, [])

        moved: list = []

        # Step 1: L1 -> L0 (highest-res present is L1).
        if l1_keys:
            store_src = self.levels[1]
            store_dst = self.levels[0]
            rgb_src = self.rgb_sum_levels[1]
            rgb_dst = self.rgb_sum_levels[0]
            free_src = self.free_count_levels[1]
            free_dst = self.free_count_levels[0]
            enc_src = self._keys_encoded[1]
            enc_dst = self._keys_encoded[0]
            child_offsets = [(dx, dy, dz)
                             for dx in range(2) for dy in range(2) for dz in range(2)]
            pre_existing_dsts = set(store_dst.keys())
            touched_dsts: set = set()
            for l1_key in l1_keys:
                vec = store_src.pop(l1_key)
                share = vec / 8.0
                share[0] = max(1.0, vec[0] / 8.0) if self.split_keep_hits else 1.0
                base = (l1_key[0] << 1, l1_key[1] << 1, l1_key[2] << 1)
                rgb_vec = rgb_src.pop(l1_key, None)
                rgb_share = (rgb_vec / 8.0) if rgb_vec is not None else None
                free_src.pop(l1_key, None)  # discard parent free_count
                enc_src.discard(_encode_key(l1_key))
                self._index_remove(1, l1_key)
                for dx, dy, dz in child_offsets:
                    child = (base[0] + dx, base[1] + dy, base[2] + dz)
                    if child in store_dst:
                        if not self.split_keep_hits:
                            store_dst[child][0] = 1.0  # reset hit_count on pre-existing child
                    else:
                        store_dst[child] = share.copy()
                        enc_dst.add(_encode_key(child))
                    if rgb_share is not None:
                        if child in rgb_dst:
                            rgb_dst[child] += rgb_share
                        else:
                            rgb_dst[child] = rgb_share.copy()
                    free_dst.pop(child, None)  # reset free_count to 0
                    touched_dsts.add(child)
            for child in touched_dsts:
                moved.append((0, child, store_dst[child].copy(), 1))
                if child in pre_existing_dsts:
                    self._mark_value_changed(0, child)
                else:
                    self._index_add(0, child)
                self._split_grace_levels[0][child] = self.split_grace_calls
            return moved

        # Step 2: L2 -> L1 (highest-res present is L2 only).
        store_src_l2 = self.levels[2]
        if block_ix in store_src_l2:
            vec = store_src_l2.pop(block_ix)
            share = vec / 8.0
            store_dst = self.levels[1]
            rgb_src = self.rgb_sum_levels[2]
            rgb_dst = self.rgb_sum_levels[1]
            free_src = self.free_count_levels[2]
            free_dst = self.free_count_levels[1]
            enc_src = self._keys_encoded[2]
            enc_dst = self._keys_encoded[1]
            rgb_vec = rgb_src.pop(block_ix, None)
            rgb_share = (rgb_vec / 8.0) if rgb_vec is not None else None
            share[0] = max(1.0, vec[0] / 8.0) if self.split_keep_hits else 1.0
            free_src.pop(block_ix, None)  # discard parent free_count
            enc_src.discard(_encode_key(block_ix))
            self._index_remove(2, block_ix)
            base = (block_ix[0] << 1, block_ix[1] << 1, block_ix[2] << 1)
            pre_existing_dsts = set(store_dst.keys())
            touched_dsts = set()
            for dx in range(2):
                for dy in range(2):
                    for dz in range(2):
                        child = (base[0] + dx, base[1] + dy, base[2] + dz)
                        if child in store_dst:
                            if not self.split_keep_hits:
                                store_dst[child][0] = 1.0  # reset hit_count on pre-existing child
                        else:
                            store_dst[child] = share.copy()
                            enc_dst.add(_encode_key(child))
                        if rgb_share is not None:
                            if child in rgb_dst:
                                rgb_dst[child] += rgb_share
                            else:
                                rgb_dst[child] = rgb_share.copy()
                        free_dst.pop(child, None)  # reset free_count to 0
                        touched_dsts.add(child)
            for child in touched_dsts:
                moved.append((1, child, store_dst[child].copy(), 2))
                if child in pre_existing_dsts:
                    self._mark_value_changed(1, child)
                else:
                    self._index_add(1, child)
                self._split_grace_levels[1][child] = self.split_grace_calls
            return moved
        # else: block is already all-L0 or empty -> no-op.
        return moved

    # Action codes for apply_block_actions.  Mirrored in BlockPolicy.
    SPLIT_ACTION = 0
    KEEP_ACTION = 1
    MERGE_ACTION = 2

    def apply_block_actions(
        self,
        block_ixs: Sequence[tuple],
        actions,
        base_res_cm: float = 1.0,
        _membership: tuple | None = None,
    ) -> tuple:
        """Apply a batch of per-block actions in one pass.

        Builds the L0/L1 reverse map once and dispatches per block.
        ``actions[i]`` is interpreted as SPLIT(0) / KEEP(1) / MERGE(2).
        Blocks with KEEP are skipped entirely.

        ``_membership``: optional pre-computed ``(l0_by_blk, l1_by_blk)``
        from ``_block_membership()`` — pass this to avoid rebuilding the map
        when the caller already has it (e.g. budget enforcement).

        Returns
        -------
        moved_world_xyz_cm: ``(M, 3)`` float32 — world-frame cm centre of each
            destination voxel touched by a SPLIT or MERGE.
        moved_feats:        ``(M, F)`` float32 — accumulated feature vector at
            the destination voxel after the action.
        moved_old_levels:   ``(M,)``  int64
        moved_new_levels:   ``(M,)``  int64

        Empty arrays are returned when no actions move any voxels.  ``M`` may
        differ from ``len(block_ixs)`` because MERGE collapses many sources
        into one destination and SPLIT subdivides one source into many.
        """
        # SPLIT destination voxels of THIS call (read by the caller to replay
        # cached free-samples + prune the new children). Reset every call.
        self._last_split_whitelist = {}
        if len(block_ixs) == 0:
            return (
                np.empty((0, 3), dtype=np.float32),
                np.empty((0, self.F), dtype=np.float32),
                np.empty(0, dtype=np.int64),
                np.empty(0, dtype=np.int64),
            )
        if _membership is not None:
            l0_by_blk, l1_by_blk = _membership
        else:
            l0_by_blk, l1_by_blk = self._block_membership()
        # Admission guard: MERGE only ever frees memory and SPLIT only ever
        # spends it, so run every MERGE first and let the SPLITs spend what they
        # release. Then each SPLIT is priced before it is applied, and the first
        # one that does not fit ends the step's refinement — the same rule the
        # frame insertion follows, on the same budget. Left in the caller's
        # order when the guard is off, so an unguarded run is untouched.
        order = range(len(block_ixs))
        if self.armed:
            _rank = {self.MERGE_ACTION: 0, self.SPLIT_ACTION: 1, self.KEEP_ACTION: 2}
            order = sorted(order, key=lambda i: _rank.get(int(actions[i]), 2))
        # reserve_bytes stays free for the frame inserted after the actions.
        free = self.bytes_free() - self.reserve_bytes
        full = False

        all_moves: list = []
        for i in order:
            ix, a = block_ixs[i], actions[i]
            ai = int(a)
            if ai == self.KEEP_ACTION:
                continue
            ix_t = (int(ix[0]), int(ix[1]), int(ix[2]))
            l0_keys = l0_by_blk.get(ix_t, [])
            l1_keys = l1_by_blk.get(ix_t, [])
            if ai == self.MERGE_ACTION:
                before = self.byte_size()
                moves = self.merge_block(ix_t, l0_keys=l0_keys, l1_keys=l1_keys)
                if moves:
                    self.admission['merges_applied'] += 1
                    self.admission['bytes_merged'] += before - self.byte_size()
                if self.armed and moves:
                    free = self.bytes_free() - self.reserve_bytes   # a MERGE hands back headroom
                all_moves.extend(moves)
            elif ai == self.SPLIT_ACTION:
                if self.armed:
                    if full:
                        self.admission['splits_refused'] += 1
                        continue
                    cost = self.split_cost_bytes(ix_t, l1_keys=l1_keys)
                    if cost > free:
                        full = True
                        self.admission['splits_refused'] += 1
                        continue
                    free -= cost
                    self.admission['splits_applied'] += 1
                elif l1_keys or ix_t in self.levels[2]:
                    self.admission['splits_applied'] += 1
                before = self.byte_size()
                all_moves.extend(self.split_block(ix_t, l1_keys=l1_keys))
                self.admission['bytes_split'] += self.byte_size() - before
            # any other code: ignore (shouldn't happen)

        if not all_moves:
            return (
                np.empty((0, 3), dtype=np.float32),
                np.empty((0, self.F), dtype=np.float32),
                np.empty(0, dtype=np.int64),
                np.empty(0, dtype=np.int64),
            )

        M = len(all_moves)
        xyz = np.empty((M, 3), dtype=np.float32)
        feats = np.empty((M, self.F), dtype=np.float32)
        old_lvls = np.empty(M, dtype=np.int64)
        new_lvls = np.empty(M, dtype=np.int64)
        split_wl: dict[int, set[int]] = {}
        for i, (new_level, key, feat, old_level) in enumerate(all_moves):
            stride = 1 << LEVEL_SHIFTS[new_level]
            half = stride * 0.5
            xyz[i, 0] = (key[0] * stride + half) * base_res_cm
            xyz[i, 1] = (key[1] * stride + half) * base_res_cm
            xyz[i, 2] = (key[2] * stride + half) * base_res_cm
            feats[i] = feat
            old_lvls[i] = old_level
            new_lvls[i] = new_level
            if new_level < old_level:                  # SPLIT destination child
                split_wl.setdefault(int(new_level), set()).add(_encode_key(key))
        self._last_split_whitelist = split_wl
        return xyz, feats, old_lvls, new_lvls

    def nearest_blocks(
        self,
        robot_xyz_cm,
        n: int,
        base_res_cm: float = 1.0,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return the N nearest occupied L2 blocks and their per-block features.

        Args:
            robot_xyz_cm: 3-vector (x, y, z) of the robot in world cm.
            n: number of blocks to return (padded with zero-feature, masked
               entries if fewer occupied blocks exist).
            base_res_cm: size of one fine voxel in cm (== GLOBAL_MAP_BASE_RES_CM).

        Returns:
            block_ixs: int64 array (n, 3) of L2 indices.  Padded entries
                       use (0, 0, 0).
            features:  float32 array (n, 4) — columns are
                       [dist_norm, n_L0_norm, n_L1_norm, n_L2_norm].
                       Padded entries are all zeros except dist_norm = 1.0.
            valid:     bool array (n,) — True for real blocks, False for pads.
        """
        l0_by_blk, l1_by_blk = self._block_membership()
        l2_set = set(self.levels[2].keys())
        all_blocks = set(l0_by_blk) | set(l1_by_blk) | l2_set

        block_stride_cm = (1 << LEVEL_SHIFTS[2]) * base_res_cm    # 4 cm
        rx, ry, rz = (
            float(robot_xyz_cm[0]),
            float(robot_xyz_cm[1]),
            float(robot_xyz_cm[2]),
        )

        # Compute distance and tie-break key for each candidate block.
        scored = []
        for blk in all_blocks:
            cx = (blk[0] + 0.5) * block_stride_cm
            cy = (blk[1] + 0.5) * block_stride_cm
            cz = (blk[2] + 0.5) * block_stride_cm
            d = ((cx - rx) ** 2 + (cy - ry) ** 2 + (cz - rz) ** 2) ** 0.5
            scored.append((d, blk))
        # Stable sort by (distance, lex(blk)) — the secondary key keeps the
        # ordering deterministic for ties so the policy sees a consistent
        # input across calls with the same map.
        scored.sort(key=lambda t: (t[0], t[1]))
        chosen = scored[:n]

        # Distance normalization: divide by the n-th block's distance so the
        # closest block is ~0 and the farthest selected block is exactly 1.0.
        # If we have fewer than n occupied blocks, normalize by the farthest
        # actual block (distance > 0).  If there are zero blocks, dist_norm
        # is irrelevant (all entries are pads).
        max_d = chosen[-1][0] if chosen else 1.0
        if max_d <= 0:
            max_d = 1.0

        block_ixs = np.zeros((n, 3), dtype=np.int64)
        features  = np.zeros((n, 4), dtype=np.float32)
        valid     = np.zeros(n, dtype=bool)
        # Padded entries get dist_norm = 1.0 (treated as "far away").
        features[:, 0] = 1.0

        for i, (d, blk) in enumerate(chosen):
            block_ixs[i] = blk
            n_l0 = len(l0_by_blk.get(blk, ()))
            n_l1 = len(l1_by_blk.get(blk, ()))
            n_l2 = 1 if blk in l2_set else 0
            features[i, 0] = d / max_d
            features[i, 1] = n_l0 / 64.0      # L0 capacity per L2 block = 4^3
            features[i, 2] = n_l1 / 8.0       # L1 capacity per L2 block = 2^3
            features[i, 3] = float(n_l2)       # L2 capacity per L2 block = 1
            valid[i] = True

        return block_ixs, features, valid
