"""Checks the admission guard holds the byte budget on GlobalSparseGrid.

Runs without habitat or a GPU, so it is cheap enough for a login node:

    python sharp/tests/test_admission_guard.py

Every path that can allocate is covered, because the invariant is only as strong
as its least-guarded caller: a frame insert, the free-space ray pass, the SPLITs
in apply_block_actions, and the post-SPLIT history replay. That last one is the
reason this file exists — it wrote free-count entries straight into the store and
walked the map past its budget while every other path was already guarded.
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))

import numpy as np
from sharp.agent.py_mapadapt.voxel_map import GlobalSparseGrid

F = 5
rng = np.random.default_rng(0)


def frame(n, spread=40, origin=(0, 0, 0)):
    ix = rng.integers(-spread, spread, size=(n, 3)).astype(np.int64) + np.array(origin)
    feats = rng.random((n, F)).astype(np.float32)
    feats[:, 0] = 1.0
    rgb = rng.random((n, 3)).astype(np.float32)
    return ix, feats, rgb


def fresh(budget, default_level=0):
    g = GlobalSparseGrid(num_features=F, num_levels=3)
    g.budget_bytes = budget
    return g


# ── 1. byte_size is exactly linear in entry counts ───────────────────────────
g = fresh(0)
ix, feats, rgb = frame(2000)
g.insert(ix, feats, np.zeros(len(ix), np.int64), rgb=rgb)
expected = sum(
    len(g.levels[k]) * g._bytes_feat
    + len(g.rgb_sum_levels[k]) * g._bytes_rgb
    + len(g.free_count_levels[k]) * g._bytes_fc
    + len(g._keys_encoded[k]) * g._bytes_enc
    for k in range(3))
assert g.byte_size() == expected, (g.byte_size(), expected)
per_voxel = g.new_voxel_bytes(True)
print(f'1. byte_size linear OK   ({g.byte_size()/1e3:.1f} kB, '
      f'{per_voxel} B per voxel with rgb)')

# ── 2. unarmed grid is unbounded, armed grid stops at the budget ─────────────
unbounded = fresh(0)
for _ in range(10):
    ix, feats, rgb = frame(3000)
    unbounded.insert(ix, feats, np.zeros(len(ix), np.int64), rgb=rgb)
full_size = unbounded.byte_size()

BUDGET = full_size // 3
g = fresh(BUDGET)
for _ in range(10):
    ix, feats, rgb = frame(3000)
    g.insert(ix, feats, np.zeros(len(ix), np.int64), rgb=rgb)
    assert g.byte_size() <= BUDGET, f'OVER BUDGET: {g.byte_size()} > {BUDGET}'
print(f'2. insert respects budget OK   unbounded={full_size/1e6:.3f} MB, '
      f'budget={BUDGET/1e6:.3f} MB, used={g.byte_size()/1e6:.3f} MB '
      f'({100*g.byte_size()/BUDGET:.2f}% of budget)')
print(f'   admitted={g.admission["voxels_admitted"]} '
      f'refused={g.admission["voxels_refused"]} '
      f'frames_cut={g.admission["frames_cut"]}')
assert g.admission['voxels_refused'] > 0 and g.admission['frames_cut'] > 0

# ── 3. an existing voxel still accumulates after the map is full ─────────────
key = next(iter(g.levels[0]))
before = g.levels[0][key][0]
ix = np.array([key], dtype=np.int64)
feats = np.zeros((1, F), np.float32); feats[0, 0] = 1.0
g.insert(ix, feats, np.zeros(1, np.int64), rgb=np.zeros((1, 3), np.float32))
assert g.levels[0][key][0] == before + 1.0, 'existing voxel did not accumulate'
assert g.byte_size() <= BUDGET
print('3. existing voxels keep accumulating when full OK')

# ── 4. free-count entries are charged too ────────────────────────────────────
g2 = fresh(0)
ix, feats, rgb = frame(1500)
g2.insert(ix, feats, np.zeros(len(ix), np.int64), rgb=rgb)
tight = g2.byte_size() + 50 * g2._bytes_fc       # room for only ~50 fc entries
g2.budget_bytes = tight
samples = (ix[:800] + 0.5).astype(np.float32)    # rays landing on live voxels
n = g2.increment_free_count(samples, resolution=1.0)
assert g2.byte_size() <= tight, f'OVER BUDGET after free-count: {g2.byte_size()} > {tight}'
assert g2.admission['fc_refused'] > 0
print(f'4. free-count admission OK   created={n} refused={g2.admission["fc_refused"]} '
      f'used={g2.byte_size()} <= {tight}')

# ── 5. split_cost_bytes predicts split_block exactly ─────────────────────────
g3 = fresh(0)
ix, feats, rgb = frame(4000, spread=20)
g3.insert(ix, feats, np.full(len(ix), 1, np.int64), rgb=rgb)   # land at L1
samples = (ix[:2000] + 0.5).astype(np.float32)
g3.increment_free_count(samples, resolution=1.0)
l0_by, l1_by = g3._block_membership()
checked = 0
for blk in list(l1_by.keys())[:40]:
    predicted = g3.split_cost_bytes(blk, l1_keys=l1_by[blk])
    before = g3.byte_size()
    g3.split_block(blk, l1_keys=l1_by[blk])
    actual = g3.byte_size() - before
    assert predicted == actual, f'block {blk}: predicted {predicted} != actual {actual}'
    checked += 1
# and the L2 -> L1 branch
g4 = fresh(0)
ix, feats, rgb = frame(500, spread=10)
g4.insert(ix, feats, np.full(len(ix), 2, np.int64), rgb=rgb)   # land at L2
for blk in list(g4.levels[2].keys())[:20]:
    predicted = g4.split_cost_bytes(blk, l1_keys=[])
    before = g4.byte_size()
    g4.split_block(blk, l1_keys=[])
    assert predicted == g4.byte_size() - before, f'L2 block {blk}'
    checked += 1
print(f'5. split_cost_bytes exact on {checked} blocks OK')

# ── 6. actions: merges run first, splits stop when full ──────────────────────
g5 = fresh(0)
ix, feats, rgb = frame(6000, spread=24)
g5.insert(ix, feats, np.full(len(ix), 1, np.int64), rgb=rgb)   # all at L1
_, l1_by = g5._block_membership()
blocks = np.array(list(l1_by.keys())[:60], dtype=np.int64)
# Alternate SPLIT / MERGE, with the splits listed FIRST so ordering matters.
acts = np.array([0] * 30 + [2] * 30, dtype=np.int64)

start = g5.byte_size()
g5.budget_bytes = int(start * 1.10)              # only 10% headroom
g5.reset_admission_stats()
g5.apply_block_actions(blocks, acts, base_res_cm=5.0)
assert g5.byte_size() <= g5.budget_bytes, f'OVER: {g5.byte_size()} > {g5.budget_bytes}'
adm = g5.admission
print(f'6. action admission OK   splits applied={adm["splits_applied"]} '
      f'refused={adm["splits_refused"]}, used={g5.byte_size()} <= {g5.budget_bytes}')
assert adm['splits_refused'] > 0, 'expected the budget to stop some splits'
assert adm['splits_applied'] > 0, 'merges should have freed room for some splits'

# 6b. same actions with no budget: nothing is refused, order is the caller's
g6 = fresh(0)
ix2, feats2, rgb2 = frame(6000, spread=24)
g6.insert(ix2, feats2, np.full(len(ix2), 1, np.int64), rgb=rgb2)
g6.apply_block_actions(blocks, acts, base_res_cm=5.0)
assert g6.admission['splits_refused'] == 0
print('6b. unarmed grid refuses nothing OK')

# ── 7. long mixed run never breaches the budget ──────────────────────────────
g7 = fresh(0)
ix, feats, rgb = frame(2500, spread=30)
g7.insert(ix, feats, np.zeros(len(ix), np.int64), rgb=rgb)
g7.budget_bytes = int(g7.byte_size() * 1.5)
peak = 0
for step in range(60):
    ix, feats, rgb = frame(2500, spread=30 + step)
    g7.insert(ix, feats, np.zeros(len(ix), np.int64), rgb=rgb)
    g7.increment_free_count((ix[:600] + 0.5).astype(np.float32), resolution=1.0)
    l0_by, l1_by = g7._block_membership()
    blks = list(l1_by.keys())[:20] + list(g7.levels[2].keys())[:10]
    if blks:
        a = np.array([step % 3] * len(blks), dtype=np.int64)
        g7.apply_block_actions(np.array(blks, dtype=np.int64), a, base_res_cm=5.0)
    peak = max(peak, g7.byte_size())
    assert g7.byte_size() <= g7.budget_bytes, (
        f'step {step}: {g7.byte_size()} > {g7.budget_bytes}')
print(f'7. 60 mixed steps never breached OK   peak={peak} '
      f'budget={g7.budget_bytes} ({100*peak/g7.budget_bytes:.2f}% fill)')

# ── 8. replay_free_samples is charged too (the leak the smoke test caught) ────
# SPLIT children start with no free-count entry, and replay gives them their
# first one. Exercised the way GOAREnv does it: record frames, split, replay
# against the split whitelist.
g8 = fresh(0)
g8.set_free_sample_buffer_size(5)
ix, feats, rgb = frame(4000, spread=18)
g8.insert(ix, feats, np.full(len(ix), 1, np.int64), rgb=rgb)   # all at L1
for _ in range(5):
    s = (rng.integers(-18, 18, size=(1500, 3)) + 0.5).astype(np.float32)
    g8.record_free_samples(s, 1.0)

_, l1_by = g8._block_membership()
blocks = np.array(list(l1_by.keys())[:40], dtype=np.int64)
acts = np.zeros(len(blocks), dtype=np.int64)          # all SPLIT

g8.budget_bytes = int(g8.byte_size() * 1.30)          # room for the splits
g8.reset_admission_stats()
g8.apply_block_actions(blocks, acts, base_res_cm=5.0)
assert g8.byte_size() <= g8.budget_bytes, 'over budget after splits'
after_split = g8.byte_size()
# Now squeeze the budget to exactly what the map already holds: replay must
# create nothing at all. Before the fix this loop wrote entries regardless.
g8.budget_bytes = after_split
n = g8.replay_free_samples(1.0, g8._last_split_whitelist)
assert g8.byte_size() <= g8.budget_bytes, (
    f'OVER BUDGET after replay: {g8.byte_size()} > {g8.budget_bytes} '
    f'(+{g8.byte_size()-g8.budget_bytes} B)')
print(f'8. replay_free_samples admission OK   after_split={after_split} '
      f'after_replay={g8.byte_size()} <= {g8.budget_bytes}  '
      f'increments={n} fc_refused={g8.admission["fc_refused"]}')
assert g8.admission['fc_refused'] > 0, 'expected replay to be refused at the margin'
assert g8.byte_size() == after_split, 'replay allocated with zero headroom'

# ── 9. merge never allocates, so it is safe unguarded ────────────────────────
g9 = fresh(0)
ix, feats, rgb = frame(5000, spread=16)
g9.insert(ix, feats, np.zeros(len(ix), np.int64), rgb=rgb)     # all at L0
g9.increment_free_count((ix[:2500] + 0.5).astype(np.float32), 1.0)
l0_by, l1_by = g9._block_membership()
worst = 0
for blk in list(l0_by.keys())[:60]:
    before = g9.byte_size()
    g9.merge_block(blk, l0_keys=l0_by[blk], l1_keys=l1_by.get(blk, []))
    worst = max(worst, g9.byte_size() - before)
assert worst <= 0, f'a MERGE grew the map by {worst} B'
print(f'9. merge never allocates OK   worst delta={worst} B')

print('\nALL CHECKS PASSED (incl. replay)')
