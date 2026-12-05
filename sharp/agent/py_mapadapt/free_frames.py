"""Packed records of the free-space frames kept for replay after a SPLIT.

A frame is, per level, the sorted unique encoded keys of the voxels its
free-space samples fall in. Along a ray the samples fill whole runs of z, so
the keys of one (x, y) column are stored as one bit mask. A packed level is a
sorted array of column ids and, next to it, one mask per id with a bit for
every z of that column the frame holds. Ids are taken inside the bounding box
of the kept keys, so they fit in 32 bits, and a mask has 16 or 32 bits when
the z values held span no more.

A level is packed in one of three ways:

    FULL  every key, so the sorted key array can be rebuilt exactly
    BAND  only the keys whose z lies in a given range
    NONE  no key, only their number

Each record carries the number of keys the frame had at that level before
any restriction, which is what the replay compares the whitelist size with.
"""
from __future__ import annotations

import numpy as np

try:
    from numba import njit
except Exception:          # numba missing: the map keeps the key arrays instead
    njit = None

NONE, BAND, FULL = 0, 1, 2
_OFF = 524288
_MASK20 = 0xFFFFF

if njit is not None:
    _U1 = np.uint64(1)
    _U63 = np.uint64(63)

    # The three kernels below make one pass over the sorted unique keys of a
    # level and write its columns to the work arrays ck, cm: ck[j] is
    # (x << 34) | (y << 14) | z block with the raw 20-bit fields of the keys,
    # cm[j] the mask of the z values held in that block. Keys come sorted by
    # x, then y, then z, so a column is a run of keys. They return the number
    # of columns, or -1 when the work arrays are too short.

    @njit(cache=True)
    def _cols_full_nb(keys, ck, cm):
        # Every key; blocks of 64 raw z values, bit = raw z & 63.
        cap = ck.shape[0]
        j = -1
        prev = np.int64(-1)
        acc = np.uint64(0)
        for i in range(keys.shape[0]):
            k = keys[i]
            col = k >> 6
            if col != prev:
                if j >= 0:
                    cm[j] = acc
                j += 1
                if j >= cap:
                    return -1
                ck[j] = col
                prev = col
                acc = np.uint64(0)
            acc |= _U1 << np.uint64(k & 63)
        if j >= 0:
            cm[j] = acc
        return j + 1

    @njit(cache=True)
    def _cols_band_aligned_nb(keys, zlo, zhi, ck, cm):
        # Keys with raw z in [zlo, zhi], both in the same block of 64 raw z
        # values: the masks are gathered per block as in _cols_full_nb and cut
        # to the range when a column ends; bit = z - zlo. A column with no
        # key in the range is not written.
        cap = ck.shape[0]
        blk = zlo >> 6
        shift = np.uint64(zlo & 63)
        keep = ((_U1 << np.uint64(zhi - zlo)) | ((_U1 << np.uint64(zhi - zlo)) - _U1)) << shift
        j = 0
        prev = keys[0] >> 6
        acc = np.uint64(0)
        for i in range(keys.shape[0]):
            k = keys[i]
            col = k >> 6
            if col != prev:
                if (prev & 0x3FFF) == blk and (acc & keep) != 0:
                    if j >= cap:
                        return -1
                    ck[j] = (prev >> 14) << 14
                    cm[j] = (acc & keep) >> shift
                    j += 1
                prev = col
                acc = np.uint64(0)
            acc |= _U1 << np.uint64(k & 63)
        if (prev & 0x3FFF) == blk and (acc & keep) != 0:
            if j >= cap:
                return -1
            ck[j] = (prev >> 14) << 14
            cm[j] = (acc & keep) >> shift
            j += 1
        return j

    @njit(cache=True)
    def _cols_band_nb(keys, zlo, ext, ck, cm):
        # Keys with raw z in [zlo, zlo + ext), ext <= 64: one block per (x, y),
        # bit = z - zlo. A column with no such key is not written.
        cap = ck.shape[0]
        uext = np.uint64(ext)
        j = 0
        prev = keys[0] >> 20
        acc = np.uint64(0)
        for i in range(keys.shape[0]):
            k = keys[i]
            col = k >> 20
            if col != prev:
                if acc != 0:
                    if j >= cap:
                        return -1
                    ck[j] = prev << 14
                    cm[j] = acc
                    j += 1
                    acc = np.uint64(0)
                prev = col
            zr = np.uint64((k & _MASK20) - zlo)      # below zlo wraps to a huge value
            acc |= (_U1 << (zr & _U63)) * np.uint64(zr < uext)
        if acc != 0:
            if j >= cap:
                return -1
            ck[j] = prev << 14
            cm[j] = acc
            j += 1
        return j

    @njit(cache=True)
    def _cols_band_wide_nb(keys, zlo, zhi, ck, cm):
        # Keys with raw z in [zlo, zhi], any extent: blocks of 64 from zlo.
        cap = ck.shape[0]
        j = -1
        prev = np.int64(-1)
        for i in range(keys.shape[0]):
            k = keys[i]
            z = k & _MASK20
            if z < zlo or z > zhi:
                continue
            zr = z - zlo
            col = ((k >> 20) << 14) | (zr >> 6)
            if col != prev:
                j += 1
                if j >= cap:
                    return -1
                ck[j] = col
                cm[j] = _U1 << np.uint64(zr & 63)
                prev = col
            else:
                cm[j] |= _U1 << np.uint64(zr & 63)
        return j + 1

    @njit(cache=True)
    def _ids_nb(ck, cm, ncol, zorigin):
        """Column ids and masks from the work arrays, meta = (x0, x1, y0, y1,
        ny, zbase, nzb) and the number of mask bits in use: id = ((x - x0) *
        ny + (y - y0)) * nzb + (z block - first z block), over the bounding
        box of the columns. zorigin is the raw z of bit 0 of block 0; zbase
        that of bit 0 of the masks returned."""
        y0 = np.int64(1) << 62
        y1 = np.int64(-1)
        b0 = np.int64(1) << 62
        b1 = np.int64(-1)
        for c in range(ncol):
            col = ck[c]
            y = (col >> 14) & _MASK20
            if y < y0:
                y0 = y
            if y > y1:
                y1 = y
            b = col & 0x3FFF
            if b < b0:
                b0 = b
            if b > b1:
                b1 = b
        x0 = ck[0] >> 34
        ny = y1 - y0 + 1
        nzb = b1 - b0 + 1
        # With a single z block the masks are shifted down to the lowest z
        # held, so a level that spans few z values fits a narrow mask.
        low = np.uint64(0)
        span = 64
        if nzb == 1:
            allbits = np.uint64(0)
            for c in range(ncol):
                allbits |= cm[c]
            while ((allbits >> low) & _U1) == 0:
                low += _U1
            span = 0
            rest = allbits >> low
            while rest != 0:
                rest >>= _U1
                span += 1
        ids = np.empty(ncol, np.int64)
        masks = np.empty(ncol, np.uint64)
        for c in range(ncol):
            col = ck[c]
            ids[c] = (((col >> 34) - x0) * ny + (((col >> 14) & _MASK20) - y0)) * nzb \
                + ((col & 0x3FFF) - b0)
            masks[c] = cm[c] >> low
        meta = np.empty(7, np.int64)
        meta[0] = x0
        meta[1] = ck[ncol - 1] >> 34
        meta[2] = y0
        meta[3] = y1
        meta[4] = ny
        meta[5] = zorigin + (b0 << 6) + np.int64(low)
        meta[6] = nzb
        return ids, masks, meta, span

    @njit(cache=True)
    def _hits_nb(ids, masks, meta, wx, wy, wz, counts, first, fi):
        """For every whitelist key (raw fields wx, wy, wz) held by the packed
        level: one more frame in counts, and fi as its first frame if it has
        none yet."""
        x0 = meta[0]
        x1 = meta[1]
        y0 = meta[2]
        y1 = meta[3]
        ny = meta[4]
        zbase = meta[5]
        nzb = meta[6]
        n = ids.shape[0]
        zspan = nzb << 6
        for i in range(wx.shape[0]):
            x = wx[i]
            if x < x0 or x > x1:
                continue
            y = wy[i]
            if y < y0 or y > y1:
                continue
            zr = wz[i] - zbase
            if zr < 0 or zr >= zspan:
                continue
            key = ((x - x0) * ny + (y - y0)) * nzb + (zr >> 6)
            lo = 0
            hi = n
            while lo < hi:
                mid = (lo + hi) >> 1
                if ids[mid] < key:
                    lo = mid + 1
                else:
                    hi = mid
            if lo < n and ids[lo] == key and ((np.uint64(masks[lo]) >> np.uint64(zr & 63)) & _U1) != 0:
                counts[i] += 1
                if first[i] < 0:
                    first[i] = fi

    @njit(cache=True)
    def _unpack_nb(ids, masks, meta):
        """The sorted encoded keys a packed level holds."""
        x0 = meta[0]
        y0 = meta[2]
        ny = meta[4]
        zbase = meta[5]
        nzb = meta[6]
        total = 0
        for j in range(ids.shape[0]):
            m = np.uint64(masks[j])
            while m != 0:
                m &= m - _U1
                total += 1
        out = np.empty(total, np.int64)
        k = 0
        for j in range(ids.shape[0]):
            v = np.int64(ids[j])
            zblk = v % nzb
            v //= nzb
            y = v % ny + y0
            x = v // ny + x0
            m = np.uint64(masks[j])
            base = (x << 40) | (y << 20)
            zb = zbase + (zblk << 6)
            for b in range(64):
                if (m >> np.uint64(b)) & _U1:
                    out[k] = base | (zb + b)
                    k += 1
        return out


class PackedLevel:
    """One level of one recorded frame."""
    __slots__ = ('n_keys', 'mode', 'zlo', 'zhi', 'ids', 'masks', 'meta',
                 'x0', 'x1', 'y0', 'y1')

    def __init__(self, n_keys: int, mode: int) -> None:
        self.n_keys = int(n_keys)      # keys of the frame at this level, unrestricted
        self.mode = mode
        self.zlo = self.zhi = 0        # raw z range kept (BAND)
        self.ids = self.masks = self.meta = None
        self.x0 = self.y0 = 0          # raw x and y range of the keys held
        self.x1 = self.y1 = -1

    def nbytes(self) -> int:
        return 0 if self.ids is None else int(self.ids.nbytes + self.masks.nbytes
                                              + self.meta.nbytes)

    def keys(self) -> np.ndarray:
        """Sorted encoded keys held: all of the frame's for FULL, the ones in
        the kept z range for BAND."""
        if self.ids is None:
            return np.zeros(0, np.int64)
        return _unpack_nb(self.ids, self.masks, self.meta)


# Work arrays of the packing kernels, one entry per column of the level being packed.
_WORK = [np.empty(1 << 14, np.int64), np.empty(1 << 14, np.uint64)]


def pack_level(keys: np.ndarray, z_range=None) -> PackedLevel:
    """Pack the sorted unique encoded keys of one level. ``z_range`` =
    ``(lo, hi)`` in voxel units of that level keeps only the keys with
    lo <= z <= hi (BAND); None keeps them all (FULL)."""
    n = int(keys.shape[0])
    rec = PackedLevel(n, FULL if z_range is None else BAND)
    if z_range is None:
        use_band, zlo, zhi = False, 0, 0
    else:
        use_band, zlo, zhi = True, int(z_range[0]) + _OFF, int(z_range[1]) + _OFF
        rec.zlo, rec.zhi = zlo, zhi
    if n == 0:
        return rec
    keys = np.ascontiguousarray(keys, dtype=np.int64)
    while True:
        ck, cm = _WORK
        if not use_band:
            ncol, zorigin = _cols_full_nb(keys, ck, cm), 0
        elif (zlo >> 6) == (zhi >> 6):
            ncol, zorigin = _cols_band_aligned_nb(keys, zlo, zhi, ck, cm), zlo
        elif zhi - zlo < 64:
            ncol, zorigin = _cols_band_nb(keys, zlo, zhi - zlo + 1, ck, cm), zlo
        else:
            ncol, zorigin = _cols_band_wide_nb(keys, zlo, zhi, ck, cm), zlo
        if ncol >= 0:
            break
        size = ck.shape[0] * 2                # more columns than the work arrays hold
        _WORK[0], _WORK[1] = np.empty(size, np.int64), np.empty(size, np.uint64)
    if ncol == 0:
        return rec
    ids, masks, meta, span = _ids_nb(ck, cm, ncol, zorigin)
    if int(ids[-1]) < (1 << 31):
        ids = ids.astype(np.int32)
    if span <= 16:
        masks = masks.astype(np.uint16)
    elif span <= 32:
        masks = masks.astype(np.uint32)
    rec.ids, rec.masks, rec.meta = ids, masks, meta
    rec.x0, rec.x1, rec.y0, rec.y1 = (int(v) for v in meta[:4])
    return rec


def _warm() -> None:
    """Compile or load every kernel at import, so no step waits for one."""
    keys = np.array([(5 << 40) | (7 << 20) | 3, (5 << 40) | (7 << 20) | 70,
                     (6 << 40) | (2 << 20) | 9], dtype=np.int64)
    for z_range in (None, (3 - _OFF, 9 - _OFF), (60 - _OFF, 70 - _OFF), (0 - _OFF, 200 - _OFF)):
        rec = pack_level(keys, z_range)
        rec.keys()
        _hits_nb(rec.ids, rec.masks, rec.meta, keys >> 40, (keys >> 20) & _MASK20,
                 keys & _MASK20, np.zeros(3, np.int64), np.full(3, -1, np.int64), 0)
    rec = pack_level(keys, (3 - _OFF, 9 - _OFF))
    assert rec.masks.dtype == np.uint16 and np.array_equal(rec.keys(), keys[[0, 2]])
    assert pack_level(keys[[0, 2]]).masks.dtype == np.uint16


if njit is not None:
    _warm()
