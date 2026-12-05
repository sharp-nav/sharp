"""Exact Euclidean distance transform and footprint maximum on 2D maps.

Both functions give the same bits as the scipy.ndimage call they stand in
for, and get their speed from doing only the work the caller reads.

distance_transform_edt_exact
    scipy.ndimage.distance_transform_edt on a 2D bool array. The caller can
    pass the window that holds every False pixel, so the per-row lower
    envelope is built from those columns only while the distance is still
    written for every pixel of the full map.

footprint_max_at
    scipy.ndimage.maximum_filter(field, size, mode='nearest') read at a few
    points, computed at those points only.

Without numba both fall back to scipy.
"""
from __future__ import annotations

import numpy as np

try:
    from numba import njit as _njit
except Exception:          # numba missing: scipy below
    _njit = None


# ── exact Euclidean distance transform ───────────────────────────────────────
#
# scipy computes the feature transform (the row and column of the nearest
# False pixel), then dt = ft - indices as int32, casts to float64, squares in
# place, sums the two axes with add.reduce and takes np.sqrt. Every squared
# offset is an exact integer below 2**53, so the result at a pixel is
# sqrt(float64(dr*dr + dc*dc)) with the exact integer squared distance, and
# any exact nearest-feature algorithm gives the same bits. The kernel below
# is Meijster's two-pass transform in integer arithmetic: a vertical pass per
# column, then per row the lower envelope of the parabolas (c - i)**2 + g_i**2
# over the feature columns i, built and queried with integer comparisons
# only. The square root is the IEEE correctly rounded sqrt in both numpy and
# LLVM, so taking it inside the kernel gives the same float64 as np.sqrt.

if _njit is not None:
    @_njit(cache=True)
    def _edt_kernel(inp, cand, out):
        # cand: the columns that hold at least one False pixel, ascending.
        H, W = inp.shape
        nc = cand.shape[0]
        # Vertical pass over the candidate columns, as row sweeps so the
        # memory access stays row-major: g[r, a] is the distance from row r
        # to the nearest False pixel in column cand[a].
        g = np.empty((H, nc), np.int32)
        for a in range(nc):
            g[0, a] = 0 if not inp[0, cand[a]] else H + 1
        for r in range(1, H):
            for a in range(nc):
                if inp[r, cand[a]]:
                    g[r, a] = g[r - 1, a] + 1
                else:
                    g[r, a] = 0
        for r in range(H - 2, -1, -1):
            for a in range(nc):
                v = g[r + 1, a] + 1
                if v < g[r, a]:
                    g[r, a] = v
        # Horizontal pass per row. s holds the column of each parabola on the
        # envelope, hs its height g**2, t the first integer column where it is
        # the strict minimum of the parabolas pushed so far; t[q + 1] closes
        # the last segment at W.
        s = np.empty(nc, np.int64)
        hs = np.empty(nc, np.int64)
        t = np.empty(nc + 1, np.int64)
        for r in range(H):
            gv = np.int64(g[r, 0])
            q = 0
            s[0] = cand[0]
            hs[0] = gv * gv
            t[0] = 0
            for a in range(1, nc):
                u = cand[a]
                gv = np.int64(g[r, a])
                hu = gv * gv
                while q >= 0:
                    x = t[q]
                    sq = s[q]
                    fs = (x - sq) * (x - sq) + hs[q]
                    fu = (x - u) * (x - u) + hu
                    if fs > fu:
                        q -= 1
                    else:
                        break
                if q < 0:
                    q = 0
                    s[0] = u
                    hs[0] = hu
                    t[0] = 0
                else:
                    sq = s[q]
                    # First integer column where parabola u is strictly below
                    # parabola sq: floor of their crossing plus one. The
                    # numerator is non-negative here because sq is still at
                    # most u at column t[q].
                    num = u * u - sq * sq + hu - hs[q]
                    den = 2 * (u - sq)
                    w = num // den + 1
                    if w < W:
                        q += 1
                        s[q] = u
                        hs[q] = hu
                        t[q] = w
            t[q + 1] = W
            for k in range(q + 1):
                sq = s[k]
                h = hs[k]
                for x in range(t[k], t[k + 1]):
                    d = x - sq
                    out[r, x] = np.sqrt(np.float64(d * d + h))

    @_njit(cache=True)
    def _footprint_max_kernel(field, rows, cols, half, out):
        H, W = field.shape
        for k in range(rows.shape[0]):
            r = rows[k]
            c = cols[k]
            ra = r - half
            if ra < 0:
                ra = 0
            rb = r + half
            if rb > H - 1:
                rb = H - 1
            ca = c - half
            if ca < 0:
                ca = 0
            cb = c + half
            if cb > W - 1:
                cb = W - 1
            m = field[ra, ca]
            for i in range(ra, rb + 1):
                for j in range(ca, cb + 1):
                    v = field[i, j]
                    if v > m:
                        m = v
            out[k] = m


def distance_transform_edt_exact(input_bool, feature_box=None):
    """``scipy.ndimage.distance_transform_edt(input_bool)`` for a 2D bool
    array, bit for bit, as float64.

    Each True pixel gets the Euclidean distance to the nearest False pixel,
    each False pixel gets 0. ``feature_box=(r0, r1, c0, c1)`` names a
    half-open window that holds every False pixel; the kernel then builds
    each row's envelope from the columns ``c0:c1`` only, which is exact for
    every pixel of the full array because the other columns hold no feature.
    The window is checked and a False pixel outside it raises ValueError.

    With no False pixel at all scipy's feature transform points every pixel
    at (-1, 0), so it returns ``sqrt((r + 1)**2 + c**2)``; that value is
    reproduced here. Without numba the call goes to scipy.
    """
    inp = np.asarray(input_bool)
    if inp.ndim != 2 or inp.dtype != np.bool_ or _njit is None:
        from scipy.ndimage import distance_transform_edt
        return distance_transform_edt(inp)
    H, W = inp.shape
    if feature_box is None:
        r0, r1, c0, c1 = 0, H, 0, W
    else:
        r0, r1, c0, c1 = (int(v) for v in feature_box)
        r0, r1 = max(0, r0), min(H, r1)
        c0, c1 = max(0, c0), min(W, c1)
        if r1 < r0:
            r1 = r0
        if c1 < c0:
            c1 = c0
        if not (inp[:r0].all() and inp[r1:].all()
                and inp[r0:r1, :c0].all() and inp[r0:r1, c1:].all()):
            raise ValueError('feature_box does not hold every False pixel')
    out = np.empty((H, W), dtype=np.float64)
    if H == 0 or W == 0:
        return out
    inp = np.ascontiguousarray(inp)
    cand = c0 + np.flatnonzero(~inp[:, c0:c1].all(axis=0)).astype(np.int64)
    if cand.shape[0] == 0:
        rr = (np.arange(H, dtype=np.int64) + 1) ** 2
        cc = np.arange(W, dtype=np.int64) ** 2
        return np.sqrt((rr[:, None] + cc[None, :]).astype(np.float64))
    _edt_kernel(inp, cand, out)
    return out


# ── footprint maximum at a few points ────────────────────────────────────────

def footprint_max_at(field, rows, cols, half):
    """``maximum_filter(field, size=2 * half + 1, mode='nearest')[rows, cols]``
    without the full-map filter.

    The max filter with 'nearest' padding takes, at each pixel, the maximum
    over the window of radius ``half`` clipped to the array, because every
    padded position repeats a border value that is already inside the
    clipped window. The maximum of finite values does not depend on the
    order they are compared in, so reading the clipped window at the K
    requested points gives the same values and the same dtype. Indices
    follow numpy rules (negative values count from the end, out of range
    raises IndexError). NaN values in ``field`` are not supported. Without
    numba, or for a dtype other than float32 or float64, the call goes to
    scipy.
    """
    field = np.asarray(field)
    rows = np.asarray(rows, dtype=np.int64).reshape(-1)
    cols = np.asarray(cols, dtype=np.int64).reshape(-1)
    half = int(half)
    if (_njit is None or field.ndim != 2 or half < 0
            or field.dtype not in (np.float32, np.float64)):
        from scipy.ndimage import maximum_filter
        return maximum_filter(field, size=2 * half + 1, mode='nearest')[rows, cols]
    H, W = field.shape
    if rows.shape != cols.shape:
        raise IndexError('rows and cols must have the same length')
    rows = np.where(rows < 0, rows + H, rows)
    cols = np.where(cols < 0, cols + W, cols)
    if rows.size and (rows.min() < 0 or rows.max() >= H
                      or cols.min() < 0 or cols.max() >= W):
        raise IndexError('point index out of range')
    out = np.empty(rows.shape[0], dtype=field.dtype)
    if rows.size:
        _footprint_max_kernel(np.ascontiguousarray(field), rows, cols, half, out)
    return out
