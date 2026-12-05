"""Dirty-pixel buffer for projecting GlobalSparseGrid onto global_map_2D.

Coordinate systems
------------------
GlobalSparseGrid stores voxels as signed integer indices in world-frame cm,
at the finest resolution (GLOBAL_MAP_BASE_RES_CM = 5 cm).  The 2D global_map_2D
uses pixel coordinates where 1 pixel = map_resolution cm, with the agent's
GPS start position mapped to the map centre (full_w/2, full_h/2).

global_map_2D is indexed as ``global_map_2D[ch, row, col]`` with row corresponding
to world Y and col to world X (matches ``agent_state.init_map_and_pose``
where ``r = locs[1]``, ``c = locs[0]``).  The transform from world-frame
cm to global_map_2D pixel is therefore:

    offset_x_cm = map_size_cm / 2  -  abs_pose_start_x_m * 100
    offset_y_cm = map_size_cm / 2  -  abs_pose_start_y_m * 100

    full_r = (world_y_cm + offset_y_cm) / map_resolution   # Y → row
    full_c = (world_x_cm + offset_x_cm) / map_resolution   # X → col

Usage
-----
At episode start::

    buffer = MapDeltaBuffer(args.map_size_cm, args.map_resolution)
    grid.set_delta_buffer(buffer, GLOBAL_MAP_BASE_RES_CM)   # wires back-pointer
    buffer.reset(abs_pose_start=(x_m, y_m))

Every mutation on ``GlobalSparseGrid`` (insert/erase/split/merge) marks the
affected 2D pixels as dirty via ``mark_dirty``.  To project the dirty pixels
onto global_map_2D::

    buffer.apply_to_global_map_2D(global_map_2D)   # global_map_2D: (nc, H, W) torch tensor

The apply step zeros each dirty pixel and re-paints it as the max over all
live voxels the grid's pixel index lists for it — so the 2D map is always a
faithful projection of the live 3D voxels.

The grid keeps its pixel index either packed in arrays, in which case the
dirty pixels are kept there too (a bit per pixel, fed by the voxels the grid
touches), or as a dict of sets, in which case the dirty pixels are the set of
this buffer. Pixels marked through ``mark_dirty`` are repainted in both cases.

Z-band gating: ch 0 (obstacle) and the non-allow-listed semantic channels
only receive contributions from voxels whose *coarsest-level (L2) ancestor
cell* has its z-centre in the waist band [z_lo, z_hi].  Band membership is
tested at the shared L2 ancestor rather than each voxel's own level so
that SPLIT/MERGE (which only change resolution, not which L2 block a
voxel belongs to) can never flip a pixel in/out of the band on their own.
Ch 1 (explored) and the classes in ``_all_z_classes`` receive
contributions from every live voxel in the pixel.

Channels 2 (agent pos) and 3 (trajectory) are owned by
``agent_state.update_global_map_3D`` and are never touched.
"""

from __future__ import annotations

import numpy as np
import torch


class MapDeltaBuffer:
    """Tracks which 2D pixels need re-painting from the underlying 3D grid.

    Parameters
    ----------
    map_size_cm:    total side length of global_map_2D in cm (e.g. 4800)
    map_resolution: cm per pixel (e.g. 5)
    """

    def __init__(self, map_size_cm: int, map_resolution: int) -> None:
        self._map_size_cm = map_size_cm
        self._map_resolution = map_resolution
        self._full_h = int(map_size_cm // map_resolution)
        self._full_w = int(map_size_cm // map_resolution)
        self._dirty: set[tuple[int, int]] = set()
        # Dirty pixels of the grid's set index while its check mode compares
        # that index with the packed one.
        self._ref_dirty: set[tuple[int, int]] = set()
        self._offset_x_cm: float = 0.0
        self._offset_y_cm: float = 0.0
        self._z_lo_cm: float = -float('inf')
        self._z_hi_cm: float = float('inf')
        self._all_z_classes: frozenset[int] = frozenset()
        # Back-pointer to the GlobalSparseGrid that owns this buffer.
        # Set by ``GlobalSparseGrid.set_delta_buffer``.
        self._grid = None

    def set_z_bands(
        self,
        obstacle_z_cm: tuple[float, float],
        all_z_classes: set[int] | frozenset[int] | None = None,
    ) -> None:
        self._z_lo_cm = float(obstacle_z_cm[0])
        self._z_hi_cm = float(obstacle_z_cm[1])
        self._all_z_classes = frozenset(all_z_classes) if all_z_classes else frozenset()

    # ------------------------------------------------------------------
    # Episode lifecycle
    # ------------------------------------------------------------------

    def reset(self, abs_pose_start: tuple[float, float] | None = None) -> None:
        """Clear all dirty pixels and set episode origin from initial GPS position."""
        self.clear()
        half_cm = self._map_size_cm / 2.0
        if abs_pose_start is not None:
            self._offset_x_cm = half_cm - abs_pose_start[0] * 100.0
            self._offset_y_cm = half_cm - abs_pose_start[1] * 100.0
        else:
            self._offset_x_cm = half_cm
            self._offset_y_cm = half_cm

    def _packed_index(self):
        """The grid's packed pixel index, or None when it keeps sets."""
        return getattr(self._grid, '_cindex', None) if self._grid is not None else None

    def __len__(self) -> int:
        ci = self._packed_index()
        if ci is None:
            return len(self._dirty)
        return ci.dirty_count(self._dirty)

    def clear(self) -> None:
        self._dirty.clear()
        self._ref_dirty.clear()
        ci = self._packed_index()
        if ci is not None:
            # Voxels the grid has queued for its index reach it under the map
            # frame they were created in, before that frame can change.
            ci.clear_dirty()

    # ------------------------------------------------------------------
    # Coordinate transform
    # ------------------------------------------------------------------

    def world_cm_to_full_map_pixel(
        self, world_xyz_cm: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        rows = ((world_xyz_cm[:, 1] + self._offset_y_cm) / self._map_resolution).astype(int)
        cols = ((world_xyz_cm[:, 0] + self._offset_x_cm) / self._map_resolution).astype(int)
        return rows, cols

    # ------------------------------------------------------------------
    # Dirty tracking
    # ------------------------------------------------------------------

    def mark_dirty(self, pixels) -> None:
        """Add an iterable of (row, col) pixels to the dirty set.

        Pixels are assumed to be already filtered against the map bounds by
        the caller (``GlobalSparseGrid._footprint_pixels`` does the bounds
        check before returning).
        """
        self._dirty.update(pixels)

    # ------------------------------------------------------------------
    # Application
    # ------------------------------------------------------------------

    def apply_to_global_map_2D(self, global_map_2D: torch.Tensor) -> int:
        """Repaint every dirty pixel from the current voxels in the wired grid.

        Each dirty pixel is reset to zero (on the channels this buffer owns:
        0, 1, and the semantic channels) and then filled with the max over
        all live voxels the grid's pixel index lists for it.  Channels
        2 and 3 (agent pos, trajectory) are untouched.

        Returns the number of pixels repainted.
        """
        ci = self._packed_index()
        if ci is None:
            if not self._dirty:
                return 0
            if self._grid is None:
                self._dirty.clear()
                return 0
            rows, cols, ch0_vals, ch1_vals, sem_vals = self._repaint_values_sets(
                global_map_2D, self._dirty)
            self._dirty.clear()
        else:
            check = self._grid._check
            ref_dirty = (self._ref_dirty | self._dirty) if check else None
            pid = ci.take_dirty(self._dirty)
            self._dirty.clear()
            if check:
                self._ref_dirty.clear()
            if pid.size == 0:
                if check:
                    from .voxel_map import side_check
                    side_check('repaint', not ref_dirty, f'packed=0 sets={len(ref_dirty)}')
                return 0
            rows, cols, ch0_vals, ch1_vals, sem_vals = self._repaint_values_packed(
                global_map_2D, ci, pid)
            if check:
                self._check_repaint(global_map_2D, ref_dirty,
                                    (rows, cols, ch0_vals, ch1_vals, sem_vals))

        D = rows.shape[0]
        device = global_map_2D.device
        dtype = global_map_2D.dtype
        rows_t = torch.from_numpy(rows).to(device=device)
        cols_t = torch.from_numpy(cols).to(device=device)

        global_map_2D[0, rows_t, cols_t] = torch.from_numpy(ch0_vals).to(device=device, dtype=dtype)
        global_map_2D[1, rows_t, cols_t] = torch.from_numpy(ch1_vals).to(device=device, dtype=dtype)
        if sem_vals is not None:
            sem_t = torch.from_numpy(sem_vals).to(device=device, dtype=dtype)
            for cls in range(sem_vals.shape[1]):
                global_map_2D[4 + cls, rows_t, cols_t] = sem_t[:, cls]

        return D

    def _voxel_scores(self, feats: list, lvl, lz, n_sem_chan: int):
        """Per-voxel scores behind the pixel values, as float64 arrays over the
        voxels: channel 1, channel 0 (zero outside the obstacle band) and the
        semantic channels (zero outside the band unless the class is read at
        every height). NaN is replaced by zero."""
        from sharp.class_levels import LEVEL_SHIFTS

        # Z-band membership is decided at the coarsest (L2) ancestor cell,
        # not at the voxel's own level: a parent's centroid sits at the
        # midpoint of its children's centroids, so testing per-level would
        # let SPLIT/MERGE flip a pixel in/out of the obstacle band with no
        # new sensor evidence. Snapping to the shared L2 ancestor makes
        # in/out-of-band status invariant to resolution changes.
        coarsest_shift = LEVEL_SHIFTS[len(LEVEL_SHIFTS) - 1]
        coarsest_stride = 1 << coarsest_shift
        fv = np.stack(feats).astype(np.float64)                     # (V, F)
        lvl = np.asarray(lvl, dtype=np.int64)
        lz = np.asarray(lz, dtype=np.int64)
        shifts = np.asarray(LEVEL_SHIFTS, dtype=np.int64)
        lz_coarse = lz >> (coarsest_shift - shifts[lvl])
        z_cm = (lz_coarse * coarsest_stride + coarsest_stride * 0.5) * self._grid._base_resolution
        in_band = (z_cm >= self._z_lo_cm) & (z_cm <= self._z_hi_cm)
        f0 = fv[:, 0]
        hits = np.where(f0 < 1.0, 1.0, f0)
        score0 = f0 / hits
        score0 = np.where(np.isnan(score0), 0.0, score0)
        sc = None
        if n_sem_chan > 0:
            sc = fv[:, 1:1 + n_sem_chan] / hits[:, None]
            sc = np.where(np.isnan(sc), 0.0, sc)
            allz = np.array([cls in self._all_z_classes for cls in range(n_sem_chan)], dtype=bool)
            sc = np.where(in_band[:, None] | allz[None, :], sc, 0.0)
        return score0, np.where(in_band, score0, 0.0), sc

    def _n_sem_chan(self, global_map_2D) -> int:
        usable = max(0, global_map_2D.shape[0] - 4)   # semantic channels start at 4
        return min(usable, max(0, self._grid.F - 1))  # writeable ones the voxels carry

    def _repaint_values_sets(self, global_map_2D, dirty_set):
        """Values of the dirty pixels from the grid's dict-of-sets index:
        (rows, cols, channel 0, channel 1, semantic channels or None)."""
        grid = self._grid
        n_sem_chan = self._n_sem_chan(global_map_2D)
        col_index = grid._col_index
        levels = grid.levels

        D = len(dirty_set)
        dirty = list(dirty_set)
        rows = np.fromiter((p[0] for p in dirty), dtype=np.int64, count=D)
        cols = np.fromiter((p[1] for p in dirty), dtype=np.int64, count=D)
        ch0_vals = np.zeros(D, dtype=np.float32)
        ch1_vals = np.zeros(D, dtype=np.float32)
        sem_vals = np.zeros((D, n_sem_chan), dtype=np.float32) if n_sem_chan > 0 else None

        # Each pixel value is the max over its live voxels of a per-voxel
        # score, floored at zero, so the voxels are gathered once (a voxel
        # covers several pixels) and the scores are computed as arrays.
        # Scores are float64 like the Python floats they replace; NaN never
        # wins and a pixel with no positive score is +0.0.
        vox_row: dict = {}
        feats: list = []
        vox_lvl: list = []
        vox_lz: list = []
        pix_of: list = []
        row_of: list = []
        for i, p in enumerate(dirty):
            voxels = col_index.get(p)
            if not voxels:
                continue
            for e in voxels:
                j = vox_row.get(e)
                if j is None:
                    feat = levels[e[0]].get((e[1], e[2], e[3]))
                    if feat is None:
                        j = -1
                    else:
                        j = len(feats)
                        feats.append(feat)
                        vox_lvl.append(e[0])
                        vox_lz.append(e[3])
                    vox_row[e] = j
                if j >= 0:
                    pix_of.append(i)
                    row_of.append(j)

        if feats:
            score1, score0, sc = self._voxel_scores(feats, vox_lvl, vox_lz, n_sem_chan)
            pix = np.asarray(pix_of, dtype=np.int64)       # non-decreasing
            vrow = np.asarray(row_of, dtype=np.int64)
            starts = np.flatnonzero(np.r_[True, pix[1:] != pix[:-1]])
            upix = pix[starts]

            def _pixel_max(vals):
                m = np.maximum.reduceat(vals[vrow], starts, axis=0)
                return np.where(m > 0.0, m, 0.0)

            ch1_vals[upix] = _pixel_max(score1)
            ch0_vals[upix] = _pixel_max(score0)
            if sem_vals is not None:
                sem_vals[upix] = _pixel_max(sc)
        return rows, cols, ch0_vals, ch1_vals, sem_vals

    def _repaint_values_packed(self, global_map_2D, ci, pid):
        """Values of the dirty pixels ``pid`` (ids row * W + col) from the
        grid's packed index, same return as _repaint_values_sets. Pixels that
        share a table have the same voxels, so the maximum is taken once per
        table."""
        grid = self._grid
        n_sem_chan = self._n_sem_chan(global_map_2D)
        D = pid.shape[0]
        rows = pid // self._full_w
        cols = pid - rows * self._full_w
        ch0_vals = np.zeros(D, dtype=np.float32)
        ch1_vals = np.zeros(D, dtype=np.float32)
        sem_vals = np.zeros((D, n_sem_chan), dtype=np.float32) if n_sem_chan > 0 else None

        local, offs, codes = ci.gather(rows, cols)
        if codes.size:
            # Features once per distinct voxel; a voxel the stores no longer
            # hold scores zero, which never wins the floored maximum.
            ucodes, inv = np.unique(codes, return_inverse=True)
            lvl = ucodes >> 60
            lx = ((ucodes >> 40) & 0xFFFFF) - 524288
            ly = ((ucodes >> 20) & 0xFFFFF) - 524288
            lz = (ucodes & 0xFFFFF) - 524288
            levels = grid.levels
            feats = [levels[l].get(k) for l, k in
                     zip(lvl.tolist(), zip(lx.tolist(), ly.tolist(), lz.tolist()))]
            have = np.fromiter((f is not None for f in feats), dtype=bool, count=len(feats))
            if have.any():
                if not have.all():
                    feats = [f for f in feats if f is not None]
                score1, score0, sc = self._voxel_scores(feats, lvl[have], lz[have], n_sem_chan)
                # Row of each code among the voxels that have features; the
                # ones without get a row of zeros appended at the end.
                vrow = np.where(have, np.cumsum(have) - 1, len(feats))[inv]
                starts = offs[:-1]
                on = local >= 0
                tab = local[on]

                def _pixel_max(vals):
                    pad = np.zeros((1,) + vals.shape[1:], dtype=vals.dtype)
                    m = np.maximum.reduceat(np.concatenate([vals, pad])[vrow], starts, axis=0)
                    return np.where(m > 0.0, m, 0.0)[tab]

                ch1_vals[on] = _pixel_max(score1)
                ch0_vals[on] = _pixel_max(score0)
                if sem_vals is not None:
                    sem_vals[on] = _pixel_max(sc)
        return rows, cols, ch0_vals, ch1_vals, sem_vals

    def _check_repaint(self, global_map_2D, ref_dirty: set, got) -> None:
        """Check mode: the packed index repaints the same pixels with the same
        values as the set index."""
        from .voxel_map import side_check, SIDE_CHECK
        want = self._repaint_values_sets(global_map_2D, ref_dirty)
        W = self._full_w

        def by_pixel(vals):
            order = np.argsort(vals[0] * W + vals[1], kind='stable')
            return [None if a is None else a[order] for a in vals]

        a, b = by_pixel(got), by_pixel(want)
        ok = all((x is None and y is None) or
                 (x is not None and y is not None and x.shape == y.shape
                  and x.dtype == y.dtype and np.array_equal(x, y))
                 for x, y in zip(a, b))
        side_check('repaint', ok, f'packed={got[0].shape[0]} sets={want[0].shape[0]} pixels')
        SIDE_CHECK['repaint_pixels'] += int(want[0].shape[0])
