"""Checks column-block membership under the height-band pin.

Runs without habitat or a GPU:

    python sharp/tests/test_column_blocks.py

In column mode a block is an (x, y) column. In-band or out-of-band is decided
once per L2 cell, by whether the cell's vertical extent overlaps the band
[zlo, zhi]. A column owns and is scored on its in-band L2 cells and every finer
voxel inside them. Out-of-band cells belong to no block: the grid pins them at
L2 with the same rule, so no action needs to reach them.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))

import numpy as np

import sharp.rl.obs_builders as ob
from sharp.agent.py_mapadapt.voxel_map import GlobalSparseGrid
from sharp.class_levels import LEVEL_SHIFTS
from sharp.rl.obs_builders import (GLOBAL_MAP_BASE_RES_CM, set_column_mode,
                             super_block_membership)

F = 5
Z_LO, Z_HI = 25.0, 89.0
BASE = GLOBAL_MAP_BASE_RES_CM
H2 = (1 << LEVEL_SHIFTS[2]) * BASE
Z2_LO, Z2_HI = int(Z_LO // H2), int(Z_HI // H2)      # in-band L2 z-indices


def grid_with(heights_cm, level=0, xy=(3, 4)):
    """A grid holding one voxel per height, all in the same (x, y) footprint."""
    g = GlobalSparseGrid(num_features=F, num_levels=3)
    h = (1 << LEVEL_SHIFTS[level]) * BASE
    ix, feats = [], []
    for z_cm in heights_cm:
        # Place at the level's own grid, then express as fine indices so insert
        # routes it to `level`.
        k = int(z_cm // h)
        scale = 1 << LEVEL_SHIFTS[level]
        ix.append([xy[0] * scale, xy[1] * scale, k * scale])
        row = np.zeros(F, np.float32)
        row[0] = 1.0
        feats.append(row)
    g.insert(np.array(ix, dtype=np.int64), np.array(feats, dtype=np.float32),
             np.full(len(ix), level, dtype=np.int64))
    return g


# ── 1. a column owns and scores only its in-band L2 cells ───────────────────
set_column_mode(True, Z_LO, Z_HI)
# 2 cm (floor), 50 cm (in band), 240 cm (ceiling): one L0 voxel each.
g1 = grid_with([2.0, 50.0, 240.0], level=0)
l0_by, _l1_by, _l2_by, children, occupied = super_block_membership(g1, shift=0)

assert len(occupied) == 1, f'expected one column, got {occupied}'
col = next(iter(occupied))
assert col[2] == 0, f'column z-index must be forced to 0, got {col}'
assert len(children[col]) == 1, (
    f'column must own only the in-band L2 cell, owns {len(children[col])}')
assert next(iter(children[col]))[2] == int(50.0 // H2), 'wrong L2 cell owned'
assert len(l0_by.get(col, [])) == 1, (
    f'only the in-band voxel should be scored, got {len(l0_by.get(col, []))}')
assert ob.LAST_OOB_COUNTS == [2, 0, 0], (
    f'floor and ceiling voxels must be counted out of band, got {ob.LAST_OOB_COUNTS}')
print(f'1. column owns {len(children[col])} L2 cell, scored on '
      f'{len(l0_by[col])} voxel, {ob.LAST_OOB_COUNTS[0]} L0 voxels out of band OK')

# ── 2. a footprint with nothing in the band is no block ─────────────────────
g2 = grid_with([2.0, 240.0], level=0)          # floor + ceiling only
_, _, _, children2, occupied2 = super_block_membership(g2, shift=0)
assert not occupied2 and not children2, (
    f'an out-of-band-only footprint must not be a block, got {occupied2}')
print('2. out-of-band-only footprint is no block OK')

# ── 3. the children of a split in-band L2 cell all stay in the column ───────
# 95 cm lies in the L2 cell [80, 100), which overlaps the band. Its L1 child
# z = 9 spans [90, 100) and lies above Z_HI, but it inherits the verdict of its
# L2 cell, so it stays owned and scored.
g3 = grid_with([95.0], level=2)
_, _, l2_by3, children3, occupied3 = super_block_membership(g3, shift=0)
col3 = next(iter(occupied3))
assert len(children3[col3]) == 1 and col3 in l2_by3, 'L2 voxel at 95 cm in band'
blk = l2_by3[col3][0]
g3.split_block(blk)                              # L2 -> 8 L1 children

h1 = (1 << LEVEL_SHIFTS[1]) * BASE
above = [k for k in g3.levels[1] if k[2] * h1 > Z_HI]
assert above, 'expected some L1 children above Z_HI'

_, l1_by4, _, children4, occupied4 = super_block_membership(g3, shift=0)
col4 = next(iter(occupied4))
owned_l2 = {(k[0] >> 1, k[1] >> 1, k[2] >> 1) for k in g3.levels[1]}
assert set(children4[col4]) == owned_l2, 'the split L2 cell must stay owned'
assert len(l1_by4.get(col4, [])) == len(g3.levels[1]), (
    'every child of an in-band L2 cell must be scored')
print(f'3. split at 95 cm: {len(g3.levels[1])} children, {len(above)} above '
      f'Z_HI, all owned and scored OK')

# ── 4. non-column mode keeps every voxel ────────────────────────────────────
set_column_mode(False, Z_LO, Z_HI)
g5 = grid_with([2.0, 50.0, 240.0], level=0)
l0_by5, _, _, children5, occupied5 = super_block_membership(g5, shift=0)
# Three different heights -> three distinct 3D super-blocks, each scored.
assert len(occupied5) == 3, f'expected 3 3D blocks, got {len(occupied5)}'
assert sum(len(v) for v in l0_by5.values()) == 3, 'all voxels scored when off'
assert sum(len(v) for v in children5.values()) == 3
print('4. non-column mode keeps every voxel (3 blocks, all scored) OK')

# ── 5. the grid's height-band pin uses the same L2 rule ─────────────────────
set_column_mode(True, Z_LO, Z_HI)
g6 = GlobalSparseGrid(num_features=F, num_levels=3)
g6.set_pin_band(Z_LO, Z_HI, BASE)
z2 = np.arange(0, 16)
pin_in = g6.l2_in_band(z2)
assert np.array_equal(pin_in, (z2 >= Z2_LO) & (z2 <= Z2_HI)), 'pin band differs'
for z in z2:
    g = grid_with([z * H2 + 1.0], level=2)
    _, _, _, _, occ = super_block_membership(g, shift=0)
    assert bool(occ) == bool(pin_in[z]), f'pin and membership disagree at L2 z={z}'
print(f'5. pin and membership agree: L2 cells {Z2_LO}..{Z2_HI} '
      f'([{Z2_LO * H2:.0f}, {(Z2_HI + 1) * H2:.0f}) cm) in band OK')

print('\nALL CHECKS PASSED')
