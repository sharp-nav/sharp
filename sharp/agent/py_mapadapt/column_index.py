"""Pixel -> voxel index of the 3D map, held in a few integer arrays.

For every 2D map pixel the index gives the voxels whose footprint covers it.
The 2D repaint takes the maximum over them. The confidence map picks one of
them, the coarsest in the height band and, among several of that level, the
first one in the order a Python ``set`` of ``(level, lx, ly, lz)`` tuples
iterates, where the set got its entries in the order the voxels were created
and removed. That order is therefore part of the map's behaviour, and this
index reproduces it without the sets.

Each pixel has a hash table that follows CPython's set step by step (same
hash, same probe sequence, same reuse of deleted slots, same resizes), so
reading its slots in order gives the set's iteration order. A table holds one
int64 code per voxel and lives in a shared slab. Pixels that received exactly
the same sequence of voxels point to the same table. The 16 pixels under a
coarse voxel share one as long as no finer voxel separates them, and a pixel
gets its own copy of the table, slot for slot, the first time its sequence
departs from the others.

Footprints come from two lookup arrays (fine x index -> column, fine y index
-> row) filled with the buffer's own coordinate transform, so no footprint is
stored per voxel. Dirty pixels are kept as a bit per pixel and a list.

``SELFTEST_OK`` says whether the tables matched real sets on this interpreter
(checked once at import). When it is False, or numba is missing, the map
keeps its dict-of-sets index instead.
"""
from __future__ import annotations

import numpy as np

try:
    from numba import njit
except Exception:          # numba missing: the map keeps the dict-of-sets index
    njit = None

EMPTY = -1
DUMMY = -2
_OFF = 524288              # same offset as the map's encoded keys (20 bits per axis)

# hdr fields
H_TOP, H_NTAB, H_FREE_TAB, H_NBLK, H_NPIX, H_ROWS, H_COLS, H_W4 = range(8)
H_XLO, H_NX, H_YLO, H_NY, H_STAMP, H_NLIVE, H_NDIRTY = range(8, 15)
H_FREE0 = 16               # free slab blocks per size class 8 << k: hdr[H_FREE0 + k]
HDR_SIZE = 64
# tabs columns
T_OFF, T_MASK, T_FILL, T_USED, T_REF, T_STAMP, T_AUX = range(7)
T_COLS = 8
# status codes of the kernels
ST_OK, ST_SLOTS, ST_TABS, ST_BLOCKS, ST_DIRTY = range(5)
MAX_SHIFT = 3              # footprints of up to 8 x 8 fine cells

_P1 = np.uint64(11400714785074694791)
_P2 = np.uint64(14029467366897019727)
_P5 = np.uint64(2870177450012600261)
_TAIL = np.uint64(4 ^ (2870177450012600261 ^ 3527539))
_ALL1 = np.uint64(0xFFFFFFFFFFFFFFFF)
_U5 = np.uint64(5)
_U1 = np.uint64(1)
_U31 = np.uint64(31)
_U33 = np.uint64(33)
_U63 = np.uint64(63)


def encode(level: int, key) -> int:
    """Code of the voxel ``key`` of ``level``: the level above the map's
    encoded key."""
    return ((level << 60) | ((key[0] + _OFF) << 40) | ((key[1] + _OFF) << 20)
            | (key[2] + _OFF))


def decode(code: int) -> tuple:
    """``(level, lx, ly, lz)`` of a code."""
    return (code >> 60, ((code >> 40) & 0xFFFFF) - _OFF,
            ((code >> 20) & 0xFFFFF) - _OFF, (code & 0xFFFFF) - _OFF)


if njit is not None:
    @njit(cache=True)
    def _mix(acc, v):
        # One element of CPython's tuple hash; the hash of a small int is the
        # int itself, except -1 which hashes to -2.
        if v == -1:
            v = -2
        acc += np.uint64(v) * _P2
        acc = (acc << _U31) | (acc >> _U33)
        acc *= _P1
        return acc

    @njit(cache=True)
    def _code_hash(code):
        # hash((level, lx, ly, lz)) as an unsigned 64-bit value.
        acc = _P5
        acc = _mix(acc, code >> 60)
        acc = _mix(acc, ((code >> 40) & 0xFFFFF) - 524288)
        acc = _mix(acc, ((code >> 20) & 0xFFFFF) - 524288)
        acc = _mix(acc, (code & 0xFFFFF) - 524288)
        acc += _TAIL
        if acc == _ALL1:
            acc = np.uint64(1546275796)
        return acc

    @njit(cache=True)
    def _next_probe(i, perturb, mask):
        return np.int64((np.uint64(i) * _U5 + _U1 + perturb) & np.uint64(mask))

    @njit(cache=True)
    def _t_lookup(slots, off, mask, code, h):
        # set_lookkey: slot of the code, or -1.
        i = np.int64(h & np.uint64(mask))
        e = slots[off + i]
        if e == EMPTY:
            return -1
        perturb = h
        while True:
            if e == code:
                return i
            if i + 9 <= mask:
                for j in range(1, 10):
                    e2 = slots[off + i + j]
                    if e2 == EMPTY:
                        return -1
                    if e2 == code:
                        return i + j
            perturb >>= _U5
            i = _next_probe(i, perturb, mask)
            e = slots[off + i]
            if e == EMPTY:
                return -1

    @njit(cache=True)
    def _t_insert_clean(slots, off, mask, code, h):
        # set_insert_clean: the code is absent and the table has no deleted slot.
        perturb = h
        i = np.int64(h & np.uint64(mask))
        while True:
            if slots[off + i] == EMPTY:
                slots[off + i] = code
                return
            if i + 9 <= mask:
                for j in range(1, 10):
                    if slots[off + i + j] == EMPTY:
                        slots[off + i + j] = code
                        return
            perturb >>= _U5
            i = _next_probe(i, perturb, mask)

    @njit(cache=True)
    def _size_class(size):
        k = 0
        s = 8
        while s < size:
            s <<= 1
            k += 1
        return k

    @njit(cache=True)
    def _alloc_block(slots, hdr, size):
        k = _size_class(size)
        off = hdr[H_FREE0 + k]
        if off >= 0:
            hdr[H_FREE0 + k] = slots[off]
        else:
            off = hdr[H_TOP]
            hdr[H_TOP] = off + size
        for i in range(size):
            slots[off + i] = EMPTY
        return off

    @njit(cache=True)
    def _free_block(slots, hdr, off, size):
        k = _size_class(size)
        slots[off] = hdr[H_FREE0 + k]
        hdr[H_FREE0 + k] = off

    @njit(cache=True)
    def _alloc_tab(tabs, hdr):
        t = hdr[H_FREE_TAB]
        if t >= 0:
            hdr[H_FREE_TAB] = tabs[t, T_OFF]
        else:
            t = hdr[H_NTAB]
            hdr[H_NTAB] = t + 1
        hdr[H_NLIVE] += 1
        return t

    @njit(cache=True)
    def _free_tab(slots, tabs, hdr, t):
        _free_block(slots, hdr, tabs[t, T_OFF], tabs[t, T_MASK] + 1)
        tabs[t, T_REF] = 0
        tabs[t, T_OFF] = hdr[H_FREE_TAB]
        hdr[H_FREE_TAB] = t
        hdr[H_NLIVE] -= 1

    @njit(cache=True)
    def _room(slots, tabs, hdr, need_slots, need_tabs):
        # Space for the next table operation, counted without the free lists.
        if hdr[H_TOP] + need_slots > slots.shape[0]:
            return ST_SLOTS
        if need_tabs > 0 and hdr[H_FREE_TAB] < 0 and hdr[H_NTAB] + need_tabs > tabs.shape[0]:
            return ST_TABS
        return ST_OK

    @njit(cache=True)
    def _t_resize(slots, tabs, hdr, t, minused):
        # set_table_resize: the smallest table above minused, refilled from the
        # old slots in order, deleted slots dropped.
        newsize = 8
        while newsize <= minused:
            newsize <<= 1
        off = tabs[t, T_OFF]
        oldsize = tabs[t, T_MASK] + 1
        if newsize == 8 and oldsize == 8 and tabs[t, T_FILL] == tabs[t, T_USED]:
            return
        noff = _alloc_block(slots, hdr, newsize)
        nmask = newsize - 1
        for i in range(oldsize):
            e = slots[off + i]
            if e >= 0:
                _t_insert_clean(slots, noff, nmask, e, _code_hash(e))
        _free_block(slots, hdr, off, oldsize)
        tabs[t, T_OFF] = noff
        tabs[t, T_MASK] = nmask
        tabs[t, T_FILL] = tabs[t, T_USED]

    @njit(cache=True)
    def _t_add(slots, tabs, hdr, t, code, h):
        # set_add_entry. The caller has made room for a resize.
        off = tabs[t, T_OFF]
        mask = tabs[t, T_MASK]
        i = np.int64(h & np.uint64(mask))
        e = slots[off + i]
        slot = i
        if e != EMPTY:
            freeslot = -1
            perturb = h
            while True:
                if e == code:
                    return
                elif e == DUMMY:
                    freeslot = i
                found = False
                if i + 9 <= mask:
                    for j in range(1, 10):
                        e2 = slots[off + i + j]
                        if e2 == EMPTY:
                            slot = i + j
                            found = True
                            break
                        if e2 == code:
                            return
                        elif e2 == DUMMY:
                            freeslot = i + j
                if found:
                    break
                perturb >>= _U5
                i = _next_probe(i, perturb, mask)
                e = slots[off + i]
                if e == EMPTY:
                    slot = i
                    break
            if freeslot >= 0:
                slots[off + freeslot] = code
                tabs[t, T_USED] += 1
                return
        slots[off + slot] = code
        tabs[t, T_FILL] += 1
        tabs[t, T_USED] += 1
        if tabs[t, T_FILL] * 5 < mask * 3:
            return
        used = tabs[t, T_USED]
        _t_resize(slots, tabs, hdr, t, used * 2 if used > 50000 else used * 4)

    @njit(cache=True)
    def _clone(slots, tabs, hdr, t, ref):
        # A copy of table t, slot for slot, owned by `ref` pixels.
        size = tabs[t, T_MASK] + 1
        nt = _alloc_tab(tabs, hdr)
        noff = _alloc_block(slots, hdr, size)
        off = tabs[t, T_OFF]
        for i in range(size):
            slots[noff + i] = slots[off + i]
        tabs[nt, T_OFF] = noff
        tabs[nt, T_MASK] = tabs[t, T_MASK]
        tabs[nt, T_FILL] = tabs[t, T_FILL]
        tabs[nt, T_USED] = tabs[t, T_USED]
        tabs[nt, T_REF] = ref
        tabs[nt, T_STAMP] = 0
        tabs[t, T_REF] -= ref
        return nt

    @njit(cache=True)
    def _footprint(lut, hdr, shift, x, y, rr, cc):
        # Distinct in-range rows and columns of the fine cells under a voxel.
        s = 1 << shift
        nx = hdr[H_NX]
        ny = hdr[H_NY]
        nr = 0
        base = (y << shift) - hdr[H_YLO]
        for d in range(s):
            iy = base + d
            if iy < 0 or iy >= ny:
                continue
            r = lut[nx + iy]
            if r < 0:
                continue
            dup = False
            for k in range(nr):
                if rr[k] == r:
                    dup = True
                    break
            if not dup:
                rr[nr] = r
                nr += 1
        if nr == 0:
            return 0, 0
        nc = 0
        base = (x << shift) - hdr[H_XLO]
        for d in range(s):
            ix = base + d
            if ix < 0 or ix >= nx:
                continue
            c = lut[ix]
            if c < 0:
                continue
            dup = False
            for k in range(nc):
                if cc[k] == c:
                    dup = True
                    break
            if not dup:
                cc[nc] = c
                nc += 1
        return nr, nc

    @njit(cache=True)
    def _mark(hdr, bits, dirty, rr, nr, cc, nc):
        W = hdr[H_COLS]
        nd = hdr[H_NDIRTY]
        for a in range(nr):
            for b in range(nc):
                p = rr[a] * W + cc[b]
                w = p >> 6
                m = _U1 << np.uint64(p & 63)
                if (bits[w] & m) == 0:
                    bits[w] |= m
                    dirty[nd] = p
                    nd += 1
        hdr[H_NDIRTY] = nd

    @njit(cache=True)
    def _ci_apply(slots, tabs, dir0, dir1, lut, hdr, bits, dirty, ops, start):
        """Apply the queued voxel creations (kind 1) and removals (kind 0) from
        row `start` on. Returns (status, row): ST_OK when all rows are done,
        or the array that is full and the row to resume from. A row that
        stopped half way can be applied again: adding a present voxel and
        removing an absent one change nothing."""
        W4 = hdr[H_W4]
        rr = np.empty(8, np.int64)
        cc = np.empty(8, np.int64)
        pslot = np.empty(64, np.int64)
        ptid = np.empty(64, np.int64)
        grp = np.empty(64, np.int64)
        for q in range(start, ops.shape[0]):
            kind = ops[q, 0]
            shift = ops[q, 1]
            nr, nc = _footprint(lut, hdr, shift, ops[q, 3], ops[q, 4], rr, cc)
            n = nr * nc
            if n == 0:
                continue
            if hdr[H_NDIRTY] + n > dirty.shape[0]:
                return ST_DIRTY, q
            if kind == 1 and (hdr[H_NBLK] + n) * 16 > dir1.shape[0]:
                return ST_BLOCKS, q
            _mark(hdr, bits, dirty, rr, nr, cc, nc)
            code = ((ops[q, 2] << 60) | ((ops[q, 3] + 524288) << 40)
                    | ((ops[q, 4] + 524288) << 20) | (ops[q, 5] + 524288))
            h = _code_hash(code)
            k = 0
            for a in range(nr):
                for b in range(nc):
                    r = rr[a]
                    c = cc[b]
                    d0 = (r >> 2) * W4 + (c >> 2)
                    blk = dir0[d0]
                    if blk < 0:
                        if kind == 0:
                            pslot[k] = -1
                            ptid[k] = -1
                            k += 1
                            continue
                        blk = hdr[H_NBLK]
                        hdr[H_NBLK] = blk + 1
                        dir0[d0] = blk
                        for u in range(16):
                            dir1[blk * 16 + u] = -1
                    ps = blk * 16 + (((r & 3) << 2) | (c & 3))
                    pslot[k] = ps
                    ptid[k] = dir1[ps]
                    k += 1
            for i in range(n):
                if pslot[i] == -2:
                    continue
                t = ptid[i]
                g = 0
                for j in range(i, n):
                    if pslot[j] != -2 and ptid[j] == t:
                        grp[g] = pslot[j]
                        g += 1
                        if j > i:
                            pslot[j] = -2
                first = pslot[i]
                pslot[i] = -2
                if first == -1:
                    continue                      # removal on a pixel with no directory block
                if kind == 1:
                    if t < 0:
                        st = _room(slots, tabs, hdr, 8, 1)
                        if st != ST_OK:
                            return st, q
                        nt = _alloc_tab(tabs, hdr)
                        off = _alloc_block(slots, hdr, 8)
                        tabs[nt, T_OFF] = off
                        tabs[nt, T_MASK] = 7
                        tabs[nt, T_FILL] = 1
                        tabs[nt, T_USED] = 1
                        tabs[nt, T_REF] = g
                        tabs[nt, T_STAMP] = 0
                        slots[off + np.int64(h & np.uint64(7))] = code
                        for u in range(g):
                            dir1[grp[u]] = nt
                        hdr[H_NPIX] += g
                        continue
                    if _t_lookup(slots, tabs[t, T_OFF], tabs[t, T_MASK], code, h) >= 0:
                        continue
                    size = tabs[t, T_MASK] + 1
                    if tabs[t, T_REF] != g:
                        st = _room(slots, tabs, hdr, 5 * size, 1)
                        if st != ST_OK:
                            return st, q
                        t = _clone(slots, tabs, hdr, t, g)
                        for u in range(g):
                            dir1[grp[u]] = t
                    else:
                        st = _room(slots, tabs, hdr, 4 * size, 0)
                        if st != ST_OK:
                            return st, q
                    _t_add(slots, tabs, hdr, t, code, h)
                else:
                    if t < 0:
                        continue
                    slot = _t_lookup(slots, tabs[t, T_OFF], tabs[t, T_MASK], code, h)
                    if slot < 0:
                        continue
                    if tabs[t, T_USED] == 1:
                        # The pixels lose their last voxel: they have no table.
                        if tabs[t, T_REF] == g:
                            _free_tab(slots, tabs, hdr, t)
                        else:
                            tabs[t, T_REF] -= g
                        for u in range(g):
                            dir1[grp[u]] = -1
                        hdr[H_NPIX] -= g
                        continue
                    if tabs[t, T_REF] != g:
                        st = _room(slots, tabs, hdr, tabs[t, T_MASK] + 1, 1)
                        if st != ST_OK:
                            return st, q
                        t = _clone(slots, tabs, hdr, t, g)
                        for u in range(g):
                            dir1[grp[u]] = t
                    slots[tabs[t, T_OFF] + slot] = DUMMY
                    tabs[t, T_USED] -= 1
        return ST_OK, ops.shape[0]

    @njit(cache=True)
    def _ci_touch(lut, hdr, bits, dirty, keys, shift, start):
        """Mark the footprints of the voxels `keys` (rows of lx, ly, ...) dirty.
        Returns the row to resume from when the dirty list is full, else -1."""
        rr = np.empty(8, np.int64)
        cc = np.empty(8, np.int64)
        cap = dirty.shape[0]
        for q in range(start, keys.shape[0]):
            nr, nc = _footprint(lut, hdr, shift, keys[q, 0], keys[q, 1], rr, cc)
            if nr == 0 or nc == 0:
                continue
            if hdr[H_NDIRTY] + nr * nc > cap:
                return q
            _mark(hdr, bits, dirty, rr, nr, cc, nc)
        return -1

    @njit(cache=True)
    def _ci_mark_ids(hdr, bits, dirty, ids):
        nd = hdr[H_NDIRTY]
        for q in range(ids.shape[0]):
            p = ids[q]
            w = p >> 6
            m = _U1 << np.uint64(p & 63)
            if (bits[w] & m) == 0:
                bits[w] |= m
                dirty[nd] = p
                nd += 1
        hdr[H_NDIRTY] = nd

    @njit(cache=True)
    def _ci_take(hdr, bits, dirty):
        nd = hdr[H_NDIRTY]
        out = np.empty(nd, np.int64)
        for q in range(nd):
            p = np.int64(dirty[q])
            out[q] = p
            bits[p >> 6] = 0
        hdr[H_NDIRTY] = 0
        return out

    @njit(cache=True)
    def _ci_gather(slots, tabs, dir0, dir1, hdr, rows, cols):
        """Voxels of the given pixels. Returns (local, offs, codes): `local[i]`
        is the index of pixel i's table among the distinct tables met (-1 for
        a pixel with no voxel or outside the map), and the codes of table k,
        in slot order, are codes[offs[k]:offs[k + 1]]."""
        H = hdr[H_ROWS]
        W = hdr[H_COLS]
        W4 = hdr[H_W4]
        n = rows.shape[0]
        stamp = hdr[H_STAMP] + 1
        hdr[H_STAMP] = stamp
        local = np.empty(n, np.int64)
        tids = np.empty(n, np.int64)
        nt = 0
        total = 0
        for i in range(n):
            r = rows[i]
            c = cols[i]
            local[i] = -1
            if r < 0 or r >= H or c < 0 or c >= W:
                continue
            blk = dir0[(r >> 2) * W4 + (c >> 2)]
            if blk < 0:
                continue
            t = dir1[blk * 16 + (((r & 3) << 2) | (c & 3))]
            if t < 0:
                continue
            if tabs[t, T_STAMP] != stamp:
                tabs[t, T_STAMP] = stamp
                tabs[t, T_AUX] = nt
                tids[nt] = t
                nt += 1
                total += tabs[t, T_USED]
            local[i] = tabs[t, T_AUX]
        offs = np.empty(nt + 1, np.int64)
        codes = np.empty(total, np.int64)
        k = 0
        for u in range(nt):
            t = tids[u]
            offs[u] = k
            off = tabs[t, T_OFF]
            for i in range(tabs[t, T_MASK] + 1):
                e = slots[off + i]
                if e >= 0:
                    codes[k] = e
                    k += 1
        offs[nt] = k
        return local, offs, codes

    @njit(cache=True)
    def _ci_pixels(dir0, dir1, hdr):
        # (rows, cols) of every pixel that has a voxel.
        W4 = hdr[H_W4]
        n = hdr[H_NPIX]
        rows = np.empty(n, np.int64)
        cols = np.empty(n, np.int64)
        k = 0
        for d0 in range(dir0.shape[0]):
            blk = dir0[d0]
            if blk < 0:
                continue
            r0 = (d0 // W4) << 2
            c0 = (d0 % W4) << 2
            for u in range(16):
                if dir1[blk * 16 + u] >= 0:
                    rows[k] = r0 + (u >> 2)
                    cols[k] = c0 + (u & 3)
                    k += 1
        return rows[:k], cols[:k]


class ColumnIndex:
    """The index of one ``GlobalSparseGrid`` wired to one ``MapDeltaBuffer``.

    Voxel creations and removals are queued and applied in one pass before
    anything reads the index, in the order they were queued.
    """

    QUEUE_MAX = 8192           # queued operations applied at the latest at this count
    PEND_MAX = 65536           # value-change marks resolved at the latest at this count

    def __init__(self, level_shifts) -> None:
        self._shifts = [int(s) for s in level_shifts]
        if max(self._shifts) > MAX_SHIFT:
            raise ValueError('level stride above 8 fine cells')
        self._buf = None
        self._base_res = 1.0
        self._sig = None
        self._ops: list = []
        self._pend: list = [[] for _ in self._shifts]
        self.queue_max = self.QUEUE_MAX
        self._alloc(0, 0)

    # -- storage -------------------------------------------------------------
    def _alloc(self, H: int, W: int) -> None:
        self.hdr = np.zeros(HDR_SIZE, np.int64)
        self.hdr[H_FREE_TAB] = -1
        self.hdr[H_FREE0:] = -1
        self.hdr[H_ROWS], self.hdr[H_COLS] = H, W
        self.hdr[H_W4] = (W + 3) >> 2
        self.slots = np.empty(1024, np.int64)
        self.tabs = np.zeros((128, T_COLS), np.int32)
        self.dir0 = np.full(((H + 3) >> 2) * ((W + 3) >> 2), -1, np.int32)
        self.dir1 = np.empty(64 * 16, np.int32)
        self.bits = np.zeros((H * W + 63) >> 6, np.uint64)
        self.dirty = np.empty(1024, np.int32)
        self.lut = np.zeros(0, np.int32)

    def bind(self, buf, base_res) -> None:
        self._buf = buf
        self._base_res = base_res
        self._sig = None

    def reset_tables(self) -> None:
        """Forget every voxel. The pixels that are dirty stay dirty."""
        if self._ops or any(self._pend):
            self._settle_dirty()
        ids = _ci_take(self.hdr, self.bits, self.dirty) if int(self.hdr[H_NDIRTY]) else None
        sig, lut, keep = self._sig, self.lut, self.hdr[[H_XLO, H_NX, H_YLO, H_NY]].copy()
        self._alloc(int(self.hdr[H_ROWS]), int(self.hdr[H_COLS]))
        self._sig, self.lut = sig, lut
        self.hdr[[H_XLO, H_NX, H_YLO, H_NY]] = keep
        if ids is not None:
            while ids.size > self.dirty.size:
                self._grow(ST_DIRTY)
            _ci_mark_ids(self.hdr, self.bits, self.dirty, ids)

    def _frame(self):
        b = self._buf
        return (b._offset_x_cm, b._offset_y_cm, b._map_resolution,
                b._full_h, b._full_w, self._base_res)

    def _sync(self) -> None:
        """Footprint lookup arrays for the buffer's current map frame."""
        sig = self._frame()
        if sig == self._sig:
            return
        b = self._buf
        H, W = int(b._full_h), int(b._full_w)
        if (H, W) != (int(self.hdr[H_ROWS]), int(self.hdr[H_COLS])):
            if int(self.hdr[H_NPIX]) or int(self.hdr[H_NDIRTY]):
                raise RuntimeError('2D map size changed under a populated column index')
            self._alloc(H, W)
        res = self._base_res
        mr = float(b._map_resolution)
        luts = []
        for axis, off, size in ((0, b._offset_x_cm, W), (1, b._offset_y_cm, H)):
            # The fine indices that land in [0, size) form one interval, as the
            # transform is monotone. It is found by evaluating the transform
            # over a range that ends outside the map on both sides.
            lo = int(np.floor(-float(off) / float(res))) - 8
            hi = int(np.ceil((size * mr - float(off)) / float(res))) + 8
            while True:
                ix = np.arange(lo, hi + 1, dtype=np.int64)
                xyz = np.zeros((ix.size, 3), dtype=np.float32)
                xyz[:, axis] = (ix + 0.5) * res
                rows, cols = b.world_cm_to_full_map_pixel(xyz)
                px = np.asarray(cols if axis == 0 else rows, dtype=np.int64)
                inside = (px >= 0) & (px < size)
                if not inside[0] and not inside[-1]:
                    break
                span = hi - lo + 1
                if span > (1 << 22):
                    raise RuntimeError('map frame out of range for the footprint lookup')
                lo -= span
                hi += span
            keep = np.flatnonzero(inside)
            if keep.size:
                a, z = int(keep[0]), int(keep[-1]) + 1
                luts.append((int(ix[a]), np.where(inside[a:z], px[a:z], -1).astype(np.int32)))
            else:
                luts.append((0, np.zeros(0, np.int32)))
        (xlo, lx), (ylo, ly) = luts
        self.lut = np.concatenate([lx, ly])
        self.hdr[H_XLO], self.hdr[H_NX] = xlo, lx.size
        self.hdr[H_YLO], self.hdr[H_NY] = ylo, ly.size
        self._sig = sig

    def _grow(self, status: int) -> None:
        # Half as much again: growth stays rare and little is held unused.
        if status == ST_SLOTS:
            new = np.empty(self.slots.size * 3 // 2, np.int64)
            new[:self.slots.size] = self.slots
            self.slots = new
        elif status == ST_TABS:
            new = np.zeros((self.tabs.shape[0] * 3 // 2, T_COLS), np.int32)
            new[:self.tabs.shape[0]] = self.tabs
            self.tabs = new
        elif status == ST_BLOCKS:
            new = np.empty((self.dir1.size // 16 * 3 // 2) * 16, np.int32)
            new[:self.dir1.size] = self.dir1
            self.dir1 = new
        elif status == ST_DIRTY:
            new = np.empty(self.dirty.size * 3 // 2, np.int32)
            new[:self.dirty.size] = self.dirty
            self.dirty = new
        else:
            raise RuntimeError(f'column index status {status}')

    # -- writes --------------------------------------------------------------
    def add(self, level: int, key) -> None:
        self._ops.append((1, self._shifts[level], level, key[0], key[1], key[2]))
        if len(self._ops) >= self.queue_max:
            self.flush()

    def remove(self, level: int, key) -> None:
        self._ops.append((0, self._shifts[level], level, key[0], key[1], key[2]))
        if len(self._ops) >= self.queue_max:
            self.flush()

    def touch(self, level: int, key) -> None:
        """The voxel's value changed: its footprint is dirty."""
        pend = self._pend[level]
        pend.append(key)
        if len(pend) >= self.PEND_MAX:
            self._resolve_pending()

    def touch_rows(self, level: int, keys: np.ndarray) -> None:
        """Mark the footprints of the voxels in the rows of ``keys`` dirty."""
        if keys.shape[0] == 0:
            return
        self._sync()
        keys = np.ascontiguousarray(keys, dtype=np.int64)
        shift = self._shifts[level]
        q = 0
        while True:
            q = _ci_touch(self.lut, self.hdr, self.bits, self.dirty, keys, shift, q)
            if q < 0:
                return
            self._grow(ST_DIRTY)

    def flush(self) -> None:
        """Apply the queued creations and removals."""
        if not self._ops:
            return
        self._sync()
        ops = np.array(self._ops, dtype=np.int64)
        self._ops = []
        q = 0
        while True:
            st, q = _ci_apply(self.slots, self.tabs, self.dir0, self.dir1, self.lut,
                              self.hdr, self.bits, self.dirty, ops, q)
            if st == ST_OK:
                return
            self._grow(st)

    def _resolve_pending(self) -> None:
        for level, pend in enumerate(self._pend):
            if pend:
                self._pend[level] = []
                self.touch_rows(level, np.array(pend, dtype=np.int64))

    # -- dirty pixels --------------------------------------------------------
    def _settle_dirty(self, extra=None) -> None:
        self._sync()
        self.flush()
        self._resolve_pending()
        if extra:
            W = int(self.hdr[H_COLS])
            ids = np.fromiter((r * W + c for r, c in extra), dtype=np.int64, count=len(extra))
            while int(self.hdr[H_NDIRTY]) + ids.size > self.dirty.size:
                self._grow(ST_DIRTY)
            _ci_mark_ids(self.hdr, self.bits, self.dirty, ids)

    def dirty_count(self, extra=None) -> int:
        """Number of dirty pixels, counting the ``(row, col)`` pixels in
        ``extra`` too."""
        self._settle_dirty()
        n = int(self.hdr[H_NDIRTY])
        if extra:
            W = int(self.hdr[H_COLS])
            bits = self.bits
            for r, c in extra:
                p = r * W + c
                n += not ((int(bits[p >> 6]) >> (p & 63)) & 1)
        return n

    def take_dirty(self, extra=None) -> np.ndarray:
        """The dirty pixels as ids ``row * W + col``, each once, in no
        particular order; nothing is dirty afterwards. ``extra`` adds
        ``(row, col)`` pixels marked outside the index."""
        self._settle_dirty(extra)
        return _ci_take(self.hdr, self.bits, self.dirty)

    def clear_dirty(self) -> None:
        self._pend = [[] for _ in self._shifts]
        # Queued creations and removals still have to reach the tables; the
        # marks they leave are dropped with the rest.
        self.flush()
        _ci_take(self.hdr, self.bits, self.dirty)

    # -- reads ---------------------------------------------------------------
    def n_pixels(self) -> int:
        """Number of pixels with at least one voxel."""
        self.flush()
        return int(self.hdr[H_NPIX])

    def gather(self, rows, cols):
        self.flush()
        return _ci_gather(self.slots, self.tabs, self.dir0, self.dir1, self.hdr,
                          np.ascontiguousarray(rows, dtype=np.int64),
                          np.ascontiguousarray(cols, dtype=np.int64))

    def pixels(self):
        self.flush()
        return _ci_pixels(self.dir0, self.dir1, self.hdr)

    def entries(self, r: int, c: int) -> list:
        """``(level, lx, ly, lz)`` of the voxels over pixel ``(r, c)``, in the
        order the pixel's set would iterate."""
        _, offs, codes = self.gather(np.array([r]), np.array([c]))
        return [decode(int(v)) for v in codes.tolist()]

    def items(self) -> list:
        """``[((row, col), [entries in set order]), ...]`` sorted by pixel."""
        rows, cols = self.pixels()
        local, offs, codes = self.gather(rows, cols)
        per_tab = [[decode(v) for v in codes[offs[k]:offs[k + 1]].tolist()]
                   for k in range(offs.size - 1)]
        out = [((int(r), int(c)), per_tab[k])
               for r, c, k in zip(rows.tolist(), cols.tolist(), local.tolist())]
        out.sort(key=lambda it: it[0])
        return out

    def nbytes(self) -> dict:
        """Bytes held (allocated arrays) and bytes in use."""
        held = (self.slots.nbytes + self.tabs.nbytes + self.dir0.nbytes + self.dir1.nbytes
                + self.bits.nbytes + self.dirty.nbytes + self.lut.nbytes + self.hdr.nbytes)
        used = (int(self.hdr[H_TOP]) * 8 + int(self.hdr[H_NTAB]) * T_COLS * 4
                + self.dir0.nbytes + int(self.hdr[H_NBLK]) * 64 + self.bits.nbytes
                + self.lut.nbytes + self.hdr.nbytes)
        return {'held': int(held), 'used': int(used), 'tables': int(self.hdr[H_NLIVE]),
                'pixels': int(self.hdr[H_NPIX])}


# ── self-test against real sets ────────────────────────────────────────────────
class _TestBuffer:
    """Map frame of a 64 x 64 pixel map with one pixel per fine cell."""
    _offset_x_cm = 100.0
    _offset_y_cm = 100.0
    _map_resolution = 5
    _full_h = 64
    _full_w = 64

    def world_cm_to_full_map_pixel(self, xyz):
        rows = ((xyz[:, 1] + self._offset_y_cm) / self._map_resolution).astype(int)
        cols = ((xyz[:, 0] + self._offset_x_cm) / self._map_resolution).astype(int)
        return rows, cols


def selftest(n_ops: int = 1500, seed: int = 0, shifts=(0, 1, 2), every: int = 100,
             span: int = 1, z_hi: int = 20) -> bool:
    """Random creations and removals on the index and on real sets of tuples;
    True when every pixel iterates alike at every comparison (one every
    ``every`` steps), and the hash of the codes is Python's tuple hash."""
    if njit is None:
        return False
    rng = np.random.default_rng(seed)
    for _ in range(200):
        lvl = int(rng.integers(0, 3))
        key = tuple(int(v) for v in rng.integers(-40, 40, size=3))
        if int(_code_hash(encode(lvl, key))) != hash((lvl,) + key) % (1 << 64):
            return False
    buf = _TestBuffer()
    ci = ColumnIndex(shifts)
    ci.bind(buf, 5.0)
    ref: dict = {}
    live: list = []

    def footprint(level, key):
        s = 1 << shifts[level]
        out = set()
        for dx in range(s):
            for dy in range(s):
                c, r = key[0] * s + dx + 20, key[1] * s + dy + 20
                if 0 <= r < 64 and 0 <= c < 64:
                    out.add((r, c))
        return out

    for step in range(n_ops):
        if live and rng.random() < 0.45:
            level, key = live.pop(int(rng.integers(0, len(live))))
            entry = (level,) + key
            for p in footprint(level, key):
                s = ref.get(p)
                if s is not None:
                    s.discard(entry)
                    if not s:
                        del ref[p]
            ci.remove(level, key)
        else:
            level = int(rng.choice(3, p=[0.45, 0.2, 0.35]))
            # a small patch, so pixels collect many voxels and tables resize
            key = (int(rng.integers(-span, span + 1)), int(rng.integers(-span, span + 1)),
                   int(rng.integers(-3, z_hi)))
            entry = (level,) + key
            for p in footprint(level, key):
                s = ref.get(p)
                if s is None:
                    ref[p] = {entry}
                else:
                    s.add(entry)
            ci.add(level, key)
            if (level, key) not in live:
                live.append((level, key))
        if step % every == 0 or step == n_ops - 1:
            got = ci.items()
            want = sorted(((p, list(s)) for p, s in ref.items()), key=lambda it: it[0])
            if got != want:
                return False
    # The dirty pixels: everything touched above, then one voxel and one pixel.
    if ci.n_pixels() != len(ref) or ci.dirty_count() != ci.take_dirty().size:
        return False
    ci.touch(2, (0, 0, 0))
    ci.touch_rows(1, np.array([[0, 0, 0]], dtype=np.int64))
    want = footprint(2, (0, 0, 0)) | {(0, 0)}
    if ci.dirty_count({(0, 0)}) != len(want):
        return False
    got = ci.take_dirty({(0, 0)})
    if sorted((int(p) // 64, int(p) % 64) for p in got) != sorted(want) or ci.dirty_count():
        return False
    ci.reset_tables()
    return ci.n_pixels() == 0 and not ci.items()


try:
    SELFTEST_OK = selftest()
except Exception:              # any failure keeps the dict-of-sets index
    SELFTEST_OK = False
