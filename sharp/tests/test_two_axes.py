"""Checks the two-axis action path without habitat or a GPU:

    python sharp/tests/test_two_axes.py

Covers the grid side (height-band pin, priority-ordered frame writes, refused
keys, merge_gain_bytes exact against merge_block) and the ranking side (the two
candidate lists, the cuts and their conflict rule, the price tags).
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))

import numpy as np
from sharp.agent.py_mapadapt.voxel_map import GlobalSparseGrid
from sharp.class_levels import LEVEL_SHIFTS
from sharp.rl import threshold_action as thr
from sharp.rl import obs_builders as ob

F = 5
rng = np.random.default_rng(0)


def frame(n, spread=40, z=(0, 40)):
    ix = rng.integers(-spread, spread, size=(n, 3)).astype(np.int64)
    ix[:, 2] = rng.integers(z[0], z[1], size=n)
    feats = rng.random((n, F)).astype(np.float32)
    feats[:, 0] = 1.0
    rgb = rng.random((n, 3)).astype(np.float32)
    return ix, feats, rgb


def fresh(budget=0):
    g = GlobalSparseGrid(num_features=F, num_levels=3)
    g.budget_bytes = budget
    return g


# ── 1. height-band pin: out-of-band voxels land at L2, in-band at the default ─
g = fresh()
BASE = 5.0
g.set_pin_band(25.0, 90.0, BASE)          # L2 cells (20 cm) with index 1..4
ix, feats, rgb = frame(3000, z=(0, 40))   # z index 0..39 -> 0..200 cm
g.insert(ix, feats, np.zeros(len(ix), np.int64), rgb=rgb)
l2z = ix[:, 2] >> LEVEL_SHIFTS[2]
inb = g.l2_in_band(l2z)
for key in g.levels[0]:
    assert g.l2_in_band(np.array([key[2] >> 2]))[0], key
for key in g.levels[2]:
    assert not g.l2_in_band(np.array([key[2]]))[0], key
assert len(g.levels[1]) == 0
n_in = len({tuple(k) for k in ix[inb]})
assert len(g.levels[0]) == n_in, (len(g.levels[0]), n_in)
print(f'1. pin band OK   L0={len(g.levels[0])} (in-band) L2={len(g.levels[2])} (out-of-band)')

# ── 2. priority order: a cut frame drops the low-priority voxels first ───────
unb = fresh()
ix, feats, rgb = frame(4000)
unb.insert(ix, feats, np.zeros(len(ix), np.int64), rgb=rgb)
full = unb.byte_size()
g = fresh(full // 2)
pr = ix[:, 0].astype(np.float64)          # priority = x index
g.insert(ix, feats, np.zeros(len(ix), np.int64), rgb=rgb, priority=pr)
adm = g.admission
assert adm['voxels_refused'] > 0 and adm['frames_cut'] == 1
x_new = np.array([k[1][0] for k in adm['new_keys']])
x_ref = np.array([k[1][0] for k in adm['refused_keys']])
assert x_new.min() >= x_ref.max(), (x_new.min(), x_ref.max())
assert len(adm['new_keys']) == adm['voxels_admitted']
assert len(adm['refused_keys']) == adm['voxels_refused']
assert g.byte_size() <= g.budget_bytes
print(f'2. priority order OK   admitted={adm["voxels_admitted"]} refused={adm["voxels_refused"]} '
      f'lowest admitted x={x_new.min()} highest refused x={x_ref.max()}')

# ── 3. priority hook: the grid asks the owner when no priority is passed ────
g = fresh(full // 2)
g.priority_fn = lambda fine_ix, feats: -fine_ix[:, 0].astype(np.float64)
g.insert(ix, feats, np.zeros(len(ix), np.int64), rgb=rgb)
x_new = np.array([k[1][0] for k in g.admission['new_keys']])
x_ref = np.array([k[1][0] for k in g.admission['refused_keys']])
assert x_new.max() <= x_ref.min()
print('3. priority hook OK')

# ── 4. merge_gain_bytes predicts merge_block exactly ──────────────────────────
g = fresh()
for _ in range(3):
    ix, feats, rgb = frame(3000)
    g.insert(ix, feats, np.zeros(len(ix), np.int64), rgb=rgb)
# some free-count entries and some L1 so both branches are exercised
l0_by, l1_by = g._block_membership()
blocks = list(l0_by.keys())
for blk in blocks[:20]:
    g.merge_block(blk, l0_keys=l0_by[blk], l1_keys=l1_by.get(blk, []))
for lvl in (0, 1):
    keys = list(g.levels[lvl])[:200]
    for k in keys:
        g.free_count_levels[lvl][k] = 1
l0_by, l1_by = g._block_membership()
checked = 0
for blk in list(set(l0_by) | set(l1_by))[:80]:
    l0 = l0_by.get(blk, []); l1 = l1_by.get(blk, [])
    predicted = g.merge_gain_bytes(blk, l0_keys=l0, l1_keys=l1)
    before = g.byte_size()
    g.merge_block(blk, l0_keys=l0, l1_keys=l1)
    assert before - g.byte_size() == predicted, (blk, before - g.byte_size(), predicted)
    checked += 1
print(f'4. merge_gain_bytes exact on {checked} blocks OK')

# ── 5. bytes moved are counted ───────────────────────────────────────────────
g = fresh()
ix, feats, rgb = frame(3000)
g.insert(ix, feats, np.zeros(len(ix), np.int64), rgb=rgb)
l0_by, _ = g._block_membership()
blks = list(l0_by)[:30]
g.reset_admission_stats()
b0 = g.byte_size()
g.apply_block_actions(blks, [g.MERGE_ACTION] * len(blks), base_res_cm=BASE)
assert g.admission['bytes_merged'] == b0 - g.byte_size()
assert g.admission['merges_applied'] == len(blks)
b1 = g.byte_size()
g.apply_block_actions(blks, [g.SPLIT_ACTION] * len(blks), base_res_cm=BASE)
assert g.admission['bytes_split'] == g.byte_size() - b1
print(f'5. bytes moved OK   merged={g.admission["bytes_merged"]} split={g.admission["bytes_split"]}')

# ── 6. per-column costs match the grid's own accounting ──────────────────────
ob.set_column_mode(True, 25.0, 90.0)
g = fresh()
g.set_pin_band(25.0, 90.0, BASE)
for _ in range(3):
    ix, feats, rgb = frame(3000, z=(0, 40))
    g.insert(ix, feats, np.zeros(len(ix), np.int64), rgb=rgb)
membership = ob.super_block_membership(g, 0)
ixs = np.array(sorted(membership[4]), dtype=np.int64)
assert all(ix[2] == 0 for ix in ixs)
# every owned L2 cell is in-band, out-of-band cells belong to no column
for sb, cells in membership[3].items():
    for c in cells:
        assert g.l2_in_band(np.array([c[2]]))[0]
assert sum(ob.LAST_OOB_COUNTS) == len(g.levels[2])
split_cost, merge_gain = thr.compute_axis_costs(ixs, membership)
# all-L0 columns: nothing to split, merge frees n0 - parents (0 for a lone
# voxel, which is then not a merge candidate)
assert np.all(split_cost == 0)
assert np.all(merge_gain >= 0) and merge_gain.max() > 0
l0_by, l1_by = g._block_membership()
beta_free = g._bytes_feat + g._bytes_enc + g._bytes_rgb
for i in range(min(40, len(ixs))):
    sb = tuple(int(v) for v in ixs[i])
    exact = sum(g.merge_gain_bytes(c, l0_keys=l0_by.get(c, []), l1_keys=l1_by.get(c, []))
                for c in membership[3][sb])
    assert abs(exact - merge_gain[i] * beta_free) < 1e-6, (exact, merge_gain[i] * beta_free)
# after merging half the columns, they gain a split cost of 7 per L1 voxel
half = ixs[: len(ixs) // 2]
cells = [c for sb in half for c in membership[3][tuple(int(v) for v in sb)]]
g.apply_block_actions(cells, [g.MERGE_ACTION] * len(cells), base_res_cm=BASE)
membership = ob.super_block_membership(g, 0)
ixs2 = np.array(sorted(membership[4]), dtype=np.int64)
split_cost, merge_gain = thr.compute_axis_costs(ixs2, membership)
merged = {tuple(int(v) for v in sb) for sb in half}
for i, sb in enumerate(ixs2):
    key = tuple(int(v) for v in sb)
    n1 = len(membership[1].get(key, []))
    if key in merged:
        assert split_cost[i] == 7 * n1 and merge_gain[i] == n1 - len(membership[3][key]), key
    else:
        assert split_cost[i] == 0
print(f'6. axis costs OK   columns={len(ixs2)} merged={len(merged)}')

# ── 7. lists, cuts, conflicts, prices ────────────────────────────────────────
value      = np.array([1.00, 0.37, 0.02, 0.50, 0.10])
split_cost = np.array([280., 28.,  0.,   14.,  7.])
merge_gain = np.array([35.,  3.5,  28.,  0.,   2.])
order_s, order_m, split_pos, merge_pos = thr.build_axes(value, split_cost, merge_gain)
assert list(order_s) == [3, 4, 1, 0], order_s        # 0.036, 0.014, 0.013, 0.0036
assert list(order_m) == [2, 0, 4, 1], order_m        # 0.0007, 0.029, 0.05, 0.106
assert np.isnan(split_pos[2]) and np.isnan(merge_pos[3])
a, order, n_m, n_s, n_both = thr.actions_from_axes(5, order_s, order_m, q_m=0.5, q_s=0.5)
assert n_m == 2 and n_s == 2 and n_both == 0
assert a[2] == thr.MERGE and a[0] == thr.MERGE and a[3] == thr.SPLIT and a[4] == thr.SPLIT
assert list(order[:4]) == [2, 0, 3, 4]               # merges first, then splits in list order
a, order, n_m, n_s, n_both = thr.actions_from_axes(5, order_s, order_m, q_m=1.0, q_s=1.0)
assert n_both == 3 and a[3] == thr.SPLIT and a[2] == thr.MERGE
assert all(a[i] == thr.KEEP for i in (0, 1, 4))
q = thr.fractions_from_action(np.array([0.0, 100.0]))
assert abs(q[0] - 0.5) < 1e-9 and q[1] > 0.999
prices = thr.axis_prices(order_s, split_cost, (0.5, 1.0), beta=2.0, budget_bytes=100.0)
assert np.allclose(prices, [(14 + 7) * 2 / 100, (14 + 7 + 28 + 280) * 2 / 100])
r = thr.value_rank(value)
assert list(np.argsort(r)) == [2, 4, 1, 3, 0]
obs = thr.build_axes_obs(50.0, 100.0, 0.1, 0.2, 0.3, 5, 0.4, value,
                         np.tile([0.5, 0.25, 0.25], (5, 1)), np.zeros(4), np.zeros(3))
assert obs.shape == (thr.AXES_OBS_DIM,) and obs[0] == 0.5
obs = thr.build_axes_obs(50.0, 100.0, 0.1, 0.2, 0.3, 5, 0.4, value,
                         np.tile([0.5, 0.25, 0.25], (5, 1)), np.zeros(4), np.zeros(3),
                         goal_feats=[1.0, 0.5, 0.25])
assert obs.shape == (thr.axes_obs_dim(True),) and list(obs[-3:]) == [1.0, 0.5, 0.25]
print('7. lists / cuts / prices OK')

print('\nALL CHECKS PASSED')
