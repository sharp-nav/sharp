"""Checks that the vectorised column membership and axis costs give the same
structures, in the same orders, as the Python loops they stand in for,
without habitat or a GPU:

    python sharp/tests/test_membership_fast.py [n_grids]

Grids are built by inserting random frames and then mixing random SPLIT and
MERGE actions, so the level dicts carry deletions and re-insertions. Each
grid is checked in column mode and in 3D block mode, with super-block shift 0
and 1, with and without an armed budget. Every dict is compared item by item
in order, the occupied set by its iteration order, the L2-block maps against
GlobalSparseGrid._block_membership, and the axis costs with np.array_equal.
"""
import sys, os, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))

import numpy as np

from sharp.agent.py_mapadapt.voxel_map import GlobalSparseGrid
from sharp.agent.py_mapadapt.map_delta import MapDeltaBuffer
from sharp.rl import obs_builders as ob
from sharp.rl import threshold_action as thr

rng = np.random.default_rng(0)
N_GRIDS = int(sys.argv[1]) if len(sys.argv) > 1 else 60
F = 5
BASE = 5.0


def same_items(a, b):
    return list(a.items()) == list(b.items())


def int_keys(d):
    """Every key and every listed key is a tuple of Python ints."""
    for k, v in d.items():
        if type(k) is not tuple or any(type(x) is not int for x in k):
            return False
        for e in v:
            if type(e) is not tuple or any(type(x) is not int for x in e):
                return False
    return True


def random_grid(n_frames, n_pts, spread, budget, pin, with_buffer):
    g = GlobalSparseGrid(num_features=F, num_levels=3)
    if with_buffer:
        buf = MapDeltaBuffer(1200, 5)
        g.set_delta_buffer(buf, BASE)
        buf.reset(abs_pose_start=(0.0, 0.0))
    if pin:
        g.set_pin_band(25.0, 89.0, BASE)
    g.budget_bytes = budget
    centre = rng.integers(-200, 200, size=3) * [1, 1, 0]
    for _ in range(n_frames):
        pts = rng.normal(size=(n_pts, 3)) * [spread, spread, 12] + [0, 0, 10] + centre
        ix = np.floor(pts).astype(np.int64)
        feats = rng.random((n_pts, F)).astype(np.float32)
        feats[:, 0] = 1.0
        g.insert(ix, feats, rng.integers(0, 3, size=n_pts),
                 rgb=rng.random((n_pts, 3)).astype(np.float32))
    return g


def random_actions(g, n_rounds):
    """Random SPLIT / MERGE on random L2 blocks, the membership passed from
    the vectorised builder or rebuilt by the grid at random."""
    for _ in range(n_rounds):
        l0b, l1b = g._block_membership()
        blocks = list(dict.fromkeys(list(l0b) + list(l1b) + list(g.levels[2])))
        if not blocks:
            return
        pick = rng.choice(len(blocks), size=min(len(blocks), int(rng.integers(1, 60))),
                          replace=False)
        ixs = [blocks[i] for i in pick]
        acts = rng.choice([g.SPLIT_ACTION, g.KEEP_ACTION, g.MERGE_ACTION], size=len(ixs))
        mem = None
        if rng.random() < 0.5:
            full = ob.super_block_membership_full(g, 0)
            mem = (full[5], full[6])
        g.reset_admission_stats()
        g.apply_block_actions(ixs, acts, base_res_cm=BASE, _membership=mem)


def check(g, shift):
    ref = ob.super_block_membership_ref(g, shift)
    oob_ref = list(ob.LAST_OOB_COUNTS)
    full = ob.super_block_membership_full(g, shift)
    oob_new = list(ob.LAST_OOB_COUNTS)
    assert oob_new == oob_ref, (oob_new, oob_ref)
    for a, b in zip(full[:4], ref[:4]):
        assert same_items(a, b)
        assert int_keys(a)
    assert isinstance(full[4], set) and list(full[4]) == list(ref[4])
    assert all(type(x) is int for k in full[4] for x in k)
    l0b, l1b = g._block_membership()
    assert same_items(full[5], l0b) and same_items(full[6], l1b)
    assert int_keys(full[5]) and int_keys(full[6])
    short = ob.super_block_membership(g, shift)
    assert ob.same_membership(short, ref) and list(ob.LAST_OOB_COUNTS) == oob_ref
    # Axis costs on the columns in occupied order, and on a shuffled subset
    # with a column that is not in the map.
    ixs = np.array(list(ref[4]), dtype=np.int64).reshape(-1, 3)
    cases = [ixs]
    if len(ixs) > 2:
        sub = ixs[rng.permutation(len(ixs))[: len(ixs) // 2]]
        cases.append(np.concatenate([sub, [[10 ** 5, 10 ** 5, 0]]]))
    for c in cases:
        a = thr.compute_axis_costs(c, full[:5])
        b = thr.compute_axis_costs_ref(c, ref)
        assert a[0].dtype == b[0].dtype == np.float64
        assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])
        assert a[0].tobytes() == b[0].tobytes() and a[1].tobytes() == b[1].tobytes()
    return len(ref[4]), sum(len(d) for d in g.levels)


n_checks = 0
n_vox_max = 0
t0 = time.perf_counter()
for trial in range(N_GRIDS):
    budget = 0.0
    if trial % 3 == 1:
        probe = random_grid(2, 1500, 30, 0.0, False, False)
        budget = float(probe.byte_size()) * rng.uniform(0.8, 2.0)
    g = random_grid(int(rng.integers(1, 5)), int(rng.integers(50, 2500)),
                    float(rng.choice([4, 20, 60])), budget,
                    pin=bool(trial % 2), with_buffer=(trial % 4 == 0))
    for rnd in range(3):
        random_actions(g, int(rng.integers(1, 4)))
        for col in (True, False):
            ob.set_column_mode(col, 25.0, 89.0)
            for shift in (0, 1):
                k, nv = check(g, shift)
                n_checks += 1
                n_vox_max = max(n_vox_max, nv)
# Empty grid and a grid with one voxel.
for col in (True, False):
    ob.set_column_mode(col, 25.0, 89.0)
    g = GlobalSparseGrid(num_features=F, num_levels=3)
    check(g, 0)
    g.insert(np.array([[3, -4, 7]], np.int64), np.ones((1, F), np.float32),
             np.array([2], np.int64))
    check(g, 1)
    n_checks += 2
print(f'membership and axis costs: {n_checks} checks on {N_GRIDS} random grids '
      f'(up to {n_vox_max} voxels) identical in content and order '
      f'({time.perf_counter() - t0:.1f} s)')


# ── timing ───────────────────────────────────────────────────────────────────
def best(f, reps=5):
    ts = []
    for _ in range(reps):
        t = time.perf_counter()
        f()
        ts.append(time.perf_counter() - t)
    return min(ts) * 1e3


ob.set_column_mode(True, 25.0, 89.0)
for n_target, spread in ((8000, 25), (50000, 70)):
    g = GlobalSparseGrid(num_features=F, num_levels=3)
    g.set_pin_band(25.0, 89.0, BASE)
    while sum(len(d) for d in g.levels) < n_target:
        pts = rng.normal(size=(4000, 3)) * [spread, spread, 12] + [0, 0, 10]
        ix = np.floor(pts).astype(np.int64)
        feats = np.ones((len(ix), F), np.float32)
        g.insert(ix, feats, rng.choice(3, size=len(ix), p=[0.5, 0.3, 0.2]))
    random_actions(g, 2)
    ref = ob.super_block_membership_ref(g, 0)
    ixs = np.array(list(ref[4]), dtype=np.int64)
    full = ob.super_block_membership_full(g, 0)
    t_ref = best(lambda: ob.super_block_membership_ref(g, 0))
    t_blk = best(lambda: g._block_membership())
    t_full = best(lambda: ob.super_block_membership_full(g, 0))
    t_ac_ref = best(lambda: thr.compute_axis_costs_ref(ixs, ref))
    t_ac = best(lambda: thr.compute_axis_costs(ixs, full[:5]))
    print(f'{sum(len(d) for d in g.levels)} voxels in {len(ixs)} columns: '
          f'membership ref {t_ref:.2f} ms + _block_membership {t_blk:.2f} ms, '
          f'full {t_full:.2f} ms; axis costs ref {t_ac_ref:.2f} ms, new {t_ac:.2f} ms')
print('OK')
