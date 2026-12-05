"""Checks that the fast paths of the planner and the value field give the same
results as the slow ones, without habitat or a GPU:

    python sharp/tests/test_fast_paths.py [n_maps]

Covers the OpenCV binary dilation against skimage, the narrow-band FMM of the
route corridor (corridor and route cells) and of the planner (short-term goal,
distance, stop, replan) against the full march, along robot walks with new
obstacles dropped on the route, the one-transform value field against the
max over the per-corridor fields, the exact distance transform against scipy
(with and without the feature window) and the footprint maximum at points
against scipy's maximum filter.
"""
import sys, os, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))

import numpy as np
import skimage.morphology as M
from scipy.ndimage import distance_transform_edt, maximum_filter

from sharp.agent.utils import morphology as fm
from sharp.agent.utils.edt import distance_transform_edt_exact, footprint_max_at
from sharp.agent.utils.fmm_planner import FMMPlanner
from sharp.rl.path_corridor import path_corridor_mask
from sharp.rl.path_corridor import route_value_field

rng = np.random.default_rng(0)
N_MAPS = int(sys.argv[1]) if len(sys.argv) > 1 else 6


def room_map(h, w):
    """Walls with door gaps plus clutter, as a boolean obstacle map."""
    obst = np.zeros((h, w), dtype=bool)
    for _ in range(rng.integers(3, 7)):
        if rng.random() < 0.5:
            r = rng.integers(10, h - 10)
            obst[r, :] = True
            for _ in range(rng.integers(1, 4)):
                c = rng.integers(5, w - 20)
                obst[r, c:c + rng.integers(10, 20)] = False
        else:
            c = rng.integers(10, w - 10)
            obst[:, c] = True
            for _ in range(rng.integers(1, 4)):
                r = rng.integers(5, h - 20)
                obst[r:r + rng.integers(10, 20), c] = False
    for _ in range(rng.integers(10, 40)):
        r, c = rng.integers(0, h), rng.integers(0, w)
        obst[r:r + rng.integers(1, 8), c:c + rng.integers(1, 8)] = True
    return obst


# ── dilation ─────────────────────────────────────────────────────────────────
n = 0
for trial in range(300):
    h, w = rng.integers(1, 120, size=2)
    kind = trial % 4
    if kind == 0:
        img = rng.random((h, w)) < rng.random() * 0.2
    elif kind == 1:
        img = (rng.random((h, w)) < 0.05).astype(np.float64) * rng.choice([1.0, 0.5, -2.0])
    elif kind == 2:
        img = rng.integers(0, 3, size=(h, w))
    else:
        img = np.where(rng.random((h, w)) < 0.02, np.nan, 0.0)
    fp = M.disk(int(rng.integers(0, 9)))
    assert np.array_equal(fm.binary_dilation(img, fp), M.binary_dilation(img, fp)), trial
    n += 1
# non-symmetric and even footprints take the skimage path
img = rng.random((50, 60)) < 0.1
for fp in (np.array([[1, 1, 0]]), np.ones((2, 2)), np.zeros((3, 3))):
    assert np.array_equal(fm.binary_dilation(img, fp), M.binary_dilation(img, fp))
print(f'dilation: {n} random cases identical to skimage')


# ── narrow-band FMM along robot walks ────────────────────────────────────────
def stg_of(planner, state):
    return planner.get_short_term_goal(list(state))


n_corr = n_band = n_plan = 0
for m in range(N_MAPS):
    H = W = 482 if m == 0 else int(rng.integers(150, 260))
    obst = room_map(H, W)
    free = np.argwhere(~M.binary_dilation(obst, M.disk(4)))
    goal_rc = free[rng.integers(len(free))]
    robot = free[rng.integers(len(free))]
    goal = np.zeros((H, W))
    goal[tuple(goal_rc)] = 1
    expl = np.ones((H, W))
    coll = np.zeros((H, W))
    vis = np.zeros((H, W))
    selem = M.disk(4)
    band = {}
    plan_hint = None
    for step in range(25):
        # Route corridor: banded (hint carried across steps) against full.
        ref = path_corridor_mask(obst, expl, robot, goal, coll, vis, selem,
                                 pessimistic=False, return_route=True)
        got = path_corridor_mask(obst, expl, robot, goal, coll, vis, selem,
                                 pessimistic=False, return_route=True, fmm_band=band)
        if ref[0] is None:
            assert got[0] is None
        else:
            assert np.array_equal(ref[0], got[0]) and ref[1] == got[1], (m, step)
        n_corr += 1

        # Planner: the same traversible construction as Agent_Helper._get_stg.
        trav = fm.binary_dilation(obst, selem) != True
        trav[robot[0] - 1:robot[0] + 2, robot[1] - 1:robot[1] + 2] = 1
        trav_p = np.ones((H + 2, W + 2))
        trav_p[1:-1, 1:-1] = trav
        g = np.zeros((H + 2, W + 2))
        g[1:-1, 1:-1] = goal
        state = (robot[0] + 1.0 + rng.random() * 0.9, robot[1] + 1.0 + rng.random() * 0.9)
        full = FMMPlanner(trav_p)
        full.set_multi_goal(g)
        fast = FMMPlanner(trav_p)
        d = fast.set_multi_goal(g, near=(int(state[0]), int(state[1])), hint=plan_hint)
        if plan_hint is not None and d is not None:
            n_band += 1
        plan_hint = d
        a, b = stg_of(full, state), stg_of(fast, state)
        assert a == b, (m, step, a, b)
        n_plan += 1

        # Walk the robot a few cells down the route, sometimes drop an obstacle
        # on the route ahead (the distance then jumps and the band misses).
        route = got[1]
        if len(route) > 6:
            robot = np.array(route[5])
            if rng.random() < 0.25 and len(route) > 30:
                r, c = route[20]
                obst[max(0, r - 6):r + 7, max(0, c - 6):c + 7] = True
                obst[robot[0] - 6:robot[0] + 7, robot[1] - 6:robot[1] + 7] = False
        else:
            robot = free[rng.integers(len(free))]
            band = {}
print(f'narrow band: {n_corr} corridors and {n_plan} planner steps identical '
      f'({n_band} planner steps kept the banded field)')


# ── value field ──────────────────────────────────────────────────────────────
def field_per_corridor(corridors, full_shape, window, res, scale):
    gx1, gx2, gy1, gy2 = window
    field = None
    for corr in corridors:
        if corr is None or not corr.any():
            continue
        full = np.zeros(full_shape, dtype=bool)
        full[gx1:gx2, gy1:gy2] = corr
        fld = np.exp(-(distance_transform_edt(~full) * res) / scale)
        field = fld if field is None else np.maximum(field, fld)
    return field


for trial in range(40):
    Hf = Wf = 240
    gx1, gy1 = rng.integers(0, 120, size=2)
    win = (gx1, gx1 + 120, gy1, gy1 + 120)
    corrs = []
    for _ in range(2):
        u = rng.random()
        if u < 0.15:
            corrs.append(None)
        elif u < 0.3:
            corrs.append(np.zeros((120, 120), dtype=bool))
        else:
            c = np.zeros((120, 120), dtype=bool)
            pts = rng.integers(0, 120, size=(rng.integers(1, 60), 2))
            c[pts[:, 0], pts[:, 1]] = True
            corrs.append(fm.binary_dilation(c, M.disk(int(rng.integers(0, 5)))))
    a = field_per_corridor(corrs, (Hf, Wf), win, 5.0, 100.0)
    b = route_value_field(corrs, (Hf, Wf), win, 5.0, 100.0)
    assert (a is None) == (b is None), trial
    if a is not None:
        assert np.array_equal(a, b) and np.array_equal(a.astype(np.float32),
                                                       b.astype(np.float32)), trial
print('value field: 40 cases bit-identical to the per-corridor max')


# ── exact distance transform ─────────────────────────────────────────────────
def same_edt(mask, box=None):
    a = distance_transform_edt(mask)
    b = distance_transform_edt_exact(mask, feature_box=box)
    return a.dtype == b.dtype == np.float64 and a.shape == b.shape and a.tobytes() == b.tobytes()


n_edt = 0
for trial in range(400):
    kind = trial % 8
    if kind == 0:
        shape = (1, int(rng.integers(1, 300)))
    elif kind == 1:
        shape = (int(rng.integers(1, 300)), 1)
    elif kind == 2:
        shape = (int(rng.integers(1, 40)) * 2, int(rng.integers(1, 40)) * 2 + 1)
    else:
        shape = tuple(int(v) for v in rng.integers(1, 160, size=2))
    p = 10 ** rng.uniform(-4, np.log10(0.5))          # fraction of False pixels
    m = rng.random(shape) >= p
    u = trial % 13
    if u == 0:
        m[:] = True                                    # no False pixel
    elif u == 1:
        m[:] = False                                   # all False
    elif u == 2:
        m[:] = True                                    # one False pixel
        m[rng.integers(shape[0]), rng.integers(shape[1])] = False
    elif u == 3:                                       # features on the border only
        m[:] = True
        side = rng.integers(4)
        if side == 0: m[0, rng.integers(shape[1], size=3)] = False
        if side == 1: m[-1, rng.integers(shape[1], size=3)] = False
        if side == 2: m[rng.integers(shape[0], size=3), 0] = False
        if side == 3: m[rng.integers(shape[0], size=3), -1] = False
    elif u == 4:                                       # the four corners
        m[:] = True
        m[0, 0] = m[0, -1] = m[-1, 0] = m[-1, -1] = False
    assert same_edt(m), (trial, shape, p)
    n_edt += 1
    # Features confined to a sub-window, the window passed as feature_box
    # (a window on the border of the array in part of the cases).
    H, W = shape
    r0 = 0 if trial % 5 == 0 else int(rng.integers(0, H))
    r1 = H if trial % 7 == 0 else int(rng.integers(r0 + 1, H + 1))
    c0 = 0 if trial % 3 == 0 else int(rng.integers(0, W))
    c1 = W if trial % 4 == 0 else int(rng.integers(c0 + 1, W + 1))
    m2 = np.ones(shape, bool)
    m2[r0:r1, c0:c1] = m[r0:r1, c0:c1]
    assert same_edt(m2, (r0, r1, c0, c1)), (trial, shape, (r0, r1, c0, c1))
    n_edt += 1
# A False pixel outside the window is refused.
m = np.ones((20, 20), bool)
m[0, 0] = False
try:
    distance_transform_edt_exact(m, feature_box=(5, 10, 5, 10))
    raise AssertionError('feature outside the window was accepted')
except ValueError:
    pass
# The value field size: 960x960 with a 480x480 window.
n_big = 0
for trial in range(6):
    H = W = 960
    gx1, gy1 = (int(v) for v in rng.integers(0, 481, size=2))
    if trial == 4:
        gx1, gy1 = 0, 480                              # window on the border
    win = (gx1, gx1 + 480, gy1, gy1 + 480)
    sub = np.zeros((480, 480), bool)
    pts = rng.integers(0, 480, size=(int(rng.integers(1, 6000)), 2))
    sub[pts[:, 0], pts[:, 1]] = True
    if trial % 2:
        sub = fm.binary_dilation(sub, M.disk(2))
    full = np.zeros((H, W), bool)
    full[win[0]:win[1], win[2]:win[3]] = sub
    assert same_edt(~full, win) and same_edt(~full), trial
    n_big += 1
print(f'exact distance transform: {n_edt} random cases and {n_big} 960x960 maps '
      f'bit-identical to scipy')


def best_ms(f, reps=5):
    ts = []
    for _ in range(reps):
        t = time.perf_counter()
        f()
        ts.append(time.perf_counter() - t)
    return min(ts) * 1e3


win = (240, 720, 200, 680)
sub = np.zeros((480, 480), bool)
pts = rng.integers(0, 480, size=(3000, 2))
sub[pts[:, 0], pts[:, 1]] = True
full = np.zeros((960, 960), bool)
full[win[0]:win[1], win[2]:win[3]] = sub
mask = ~full
t_sp = best_ms(lambda: distance_transform_edt(mask))
t_ex = best_ms(lambda: distance_transform_edt_exact(mask, feature_box=win))
t_nb = best_ms(lambda: distance_transform_edt_exact(mask))
print(f'  960x960, {int(full.sum())} feature pixels in a 480x480 window: scipy '
      f'{t_sp:.2f} ms, exact {t_ex:.2f} ms with the window, {t_nb:.2f} ms without')


# ── footprint maximum at points ──────────────────────────────────────────────
n_fp = 0
for trial in range(300):
    H, W = (int(v) for v in rng.integers(1, 70, size=2))
    half = int(rng.integers(1, 4))
    kind = trial % 4
    if kind == 0:
        f = (rng.integers(-3, 4, size=(H, W)) * 0.5).astype(np.float32)     # repeats
    elif kind == 1:
        f = np.zeros((H, W), np.float32)
        f[rng.random((H, W)) < 0.05] = rng.random() * 2 - 1
    elif kind == 2:
        f = -rng.random((H, W)).astype(np.float32)                          # negative
    else:
        f = np.exp(-rng.random((H, W)) * 10).astype(np.float32)
    K = int(rng.integers(0, 60))
    rows = np.concatenate([rng.integers(0, H, size=K), [0, 0, H - 1, H - 1],
                           rng.integers(0, H, size=4), [0, H - 1]])
    cols = np.concatenate([rng.integers(0, W, size=K), [0, W - 1, 0, W - 1],
                           [0, W - 1, 0, W - 1], rng.integers(0, W, size=2)])
    ref = maximum_filter(f, size=2 * half + 1, mode='nearest')[rows, cols]
    got = footprint_max_at(f, rows, cols, half)
    assert got.dtype == ref.dtype == np.float32 and got.tobytes() == ref.tobytes(), trial
    n_fp += 1
print(f'footprint maximum: {n_fp} random fields identical to scipy maximum_filter')
f = rng.random((960, 960)).astype(np.float32)
rows = rng.integers(0, 960, size=1000)
cols = rng.integers(0, 960, size=1000)
assert np.array_equal(footprint_max_at(f, rows, cols, 2),
                      maximum_filter(f, size=5, mode='nearest')[rows, cols])
t_sp = best_ms(lambda: maximum_filter(f, size=5, mode='nearest')[rows, cols])
t_ga = best_ms(lambda: footprint_max_at(f, rows, cols, 2))
print(f'  960x960 float32, 1000 points, half 2: scipy {t_sp:.2f} ms, gather {t_ga:.3f} ms')
print('OK')
