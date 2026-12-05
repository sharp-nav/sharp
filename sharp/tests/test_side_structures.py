"""Checks that the packed pixel index and the packed free-space frames of the
voxel map behave exactly like the dict of sets and the per-frame key arrays,
without habitat or a GPU:

    python sharp/tests/test_side_structures.py

Covers the hash tables of the index against real Python sets under random
creations and removals, the packed frames against numpy on random key sets,
and whole scripted episodes run three times, on a map with the set forms, on
a map with the packed forms and on a map in check mode: frames with free-space
rays, SPLIT and MERGE with the replay and the pruning, a budget with refusals,
the height-band pin, a band that moves, erasures and resets. After every step
the complete map state in iteration order, the pixel index, the repainted 2D
map and the confidence maps are compared.
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))

import numpy as np
import torch

from sharp.class_levels import LEVEL_SHIFTS
from sharp.agent.py_mapadapt import voxel_map as vm
from sharp.agent.py_mapadapt import column_index as cidx
from sharp.agent.py_mapadapt import free_frames as ff
from sharp.agent.py_mapadapt.voxel_map import GlobalSparseGrid
from sharp.agent.py_mapadapt.map_delta import MapDeltaBuffer
import sharp.agent.py_mapadapt.peanut_adapter as pa

assert vm._SIDE_PACKED, 'packed structures not available on this interpreter'
rng = np.random.default_rng(0)

# ── index tables against real sets ───────────────────────────────────────────
for seed, kw in enumerate((dict(n_ops=3000, every=1), dict(n_ops=6000, every=1, span=2, z_hi=40),
                           dict(n_ops=20000, every=13, span=3, z_hi=60),
                           dict(n_ops=20000, every=17, span=0, z_hi=400))):
    assert cidx.selftest(seed=seed + 1, **kw), (seed, kw)
print('index tables: 4 random histories iterate like the sets of tuples')

# ── packed frames against numpy ──────────────────────────────────────────────
OFF = 524288


def enc(x, y, z):
    return ((x + OFF) << 40) | ((y + OFF) << 20) | (z + OFF)


n_packed = 0
for trial in range(60):
    n = int(rng.integers(1, 6000))
    cx, cy = int(rng.integers(-3000, 3000)), int(rng.integers(-3000, 3000))
    zc, zs = int(rng.choice([0, 10, -70, 130])), int(rng.choice([4, 20, 90]))
    xyz = np.stack([cx + rng.integers(-40, 40, size=n), cy + rng.integers(-40, 40, size=n),
                    zc + rng.integers(-zs, zs, size=n)], 1)
    keys = np.unique(enc(xyz[:, 0], xyz[:, 1], xyz[:, 2]))
    for z_range in (None, (zc - 2, zc + 13), (zc - 30, zc + 35), (zc + 1000, zc + 1010)):
        rec = ff.pack_level(keys, z_range)
        if z_range is None:
            want = keys
        else:
            z = (keys & 0xFFFFF) - OFF
            want = keys[(z >= z_range[0]) & (z <= z_range[1])]
        assert rec.n_keys == keys.size and np.array_equal(rec.keys(), want), (trial, z_range)
        if rec.ids is not None:
            assert np.all(np.diff(rec.ids.astype(np.int64)) > 0)
            m = int(rng.integers(1, 3000))
            q = np.concatenate([rng.choice(keys, size=min(m, keys.size), replace=False),
                                enc(cx + rng.integers(-60, 60, size=m), cy + rng.integers(-60, 60, size=m),
                                    zc + rng.integers(-2 * zs, 2 * zs, size=m))])
            q = np.unique(q)
            rng.shuffle(q)
            counts = np.zeros(q.size, np.int64)
            first = np.full(q.size, -1, np.int64)
            ff._hits_nb(rec.ids, rec.masks, rec.meta, q >> 40, (q >> 20) & 0xFFFFF, q & 0xFFFFF,
                        counts, first, 7)
            found = np.isin(q, want)
            assert np.array_equal(counts, found.astype(np.int64)), (trial, z_range)
            assert np.array_equal(first, np.where(found, 7, -1)), (trial, z_range)
        n_packed += 1
print(f'packed frames: {n_packed} key sets unpack to the keys kept and answer membership like numpy')

# ── scene ────────────────────────────────────────────────────────────────────
ROOM = np.array([[0, 800], [0, 600], [0, 260]], dtype=np.float64)
BOXES = [np.array(b, dtype=np.float64) for b in (
    [[200, 260], [100, 400], [0, 75]], [[500, 520], [0, 350], [0, 260]],
    [[500, 520], [450, 600], [0, 260]], [[300, 340], [450, 480], [40, 120]],
    [[650, 700], [80, 130], [0, 200]])]


def raycast(cam, dirs):
    with np.errstate(divide='ignore', invalid='ignore'):
        inv = 1.0 / dirs
        t1 = (ROOM[:, 0][None] - cam[None]) * inv
        t2 = (ROOM[:, 1][None] - cam[None]) * inv
        best = np.nanmin(np.where(np.maximum(t1, t2) > 0, np.maximum(t1, t2), np.inf), axis=1)
        for b in BOXES:
            a1 = (b[:, 0][None] - cam[None]) * inv
            a2 = (b[:, 1][None] - cam[None]) * inv
            tn = np.max(np.minimum(a1, a2), axis=1)
            tf = np.min(np.maximum(a1, a2), axis=1)
            hit = (tf >= tn) & (tn > 0)
            best = np.where(hit & (tn < best), tn, best)
    return best


def scene_frame(step, n_frames, F, HW=56, keep_far=False):
    x = 100 + 550 * (step / max(1, n_frames - 1)) + rng.normal() * 10
    y = 200 + 120 * np.sin(step / 5.0)
    cam = np.array([x, y, 88.0])
    yaw = 0.35 * step + rng.normal() * 0.2
    u = (np.arange(HW) + 0.5) / HW * 2 - 1
    uu, vv = np.meshgrid(u, u)
    f = 1.0 / np.tan(np.deg2rad(79.0) / 2)
    d_cam = np.stack([np.full_like(uu, f), -uu, -vv], -1).reshape(-1, 3)
    c, s = np.cos(yaw), np.sin(yaw)
    dirs = d_cam @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]).T
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    t = raycast(cam, dirs) + rng.normal(size=HW * HW) * 1.5
    ok = (t > 50) & (t < 500)
    t[~ok] = 45050.0                                       # far pixels
    hit = cam[None] + dirs * t[:, None]
    hit[rng.random(len(hit)) < 0.01] += rng.normal(size=3) * 40
    if keep_far:
        ok |= rng.random(len(ok)) < 0.3
    N = hit.shape[0]
    coords = np.where(ok[None], 0.0, 2.0) * np.ones((3, N))
    feat = np.zeros((F, N), np.float32)
    feat[0] = 1.0
    feat[1:] = (rng.random((F - 1, N)) ** 4 * (rng.random((F - 1, N)) < 0.3)).astype(np.float32)
    rgb = rng.random((3, N)).astype(np.float32)
    return (torch.from_numpy(feat[None]), torch.from_numpy(coords[None].astype(np.float32)),
            torch.from_numpy(hit.T[None].astype(np.float32)), torch.from_numpy(rgb[None]),
            cam.astype(np.float32))


def new_grid(form, F, budget, pin, scope, buffer_size, start=(1.37, 2.91)):
    """A wired map in one form: 'sets', 'packed' or 'check'."""
    g = GlobalSparseGrid(num_features=F, num_levels=3)
    g._packed = form != 'sets'
    g._check = form == 'check'
    g._keep_ref = form != 'packed'
    buf = MapDeltaBuffer(1600, 5)
    g.set_delta_buffer(buf, 5.0)
    buf.reset(abs_pose_start=start)
    buf.set_z_bands((25.0, 89.0), all_z_classes={1, 4})
    g.set_free_sample_buffer_size(buffer_size)
    if pin is not None:
        g.set_pin_band(pin[0], pin[1], 5.0)
    if scope == 'levels':
        g.set_free_sample_scope()
    elif scope is not None:
        g.set_free_sample_scope(scope[0], scope[1], 5.0)
    if budget:
        g.budget_bytes = float(budget)
    return g, buf


def grid_state(g):
    """Every container of the map with its iteration order, and the pixel
    index with each pixel's voxels in set order."""
    s = {}
    for k in range(g.num_levels):
        s[f'lv{k}'] = [(key, v.tobytes()) for key, v in g.levels[k].items()]
        s[f'rgb{k}'] = [(key, v.tobytes()) for key, v in g.rgb_sum_levels[k].items()]
        s[f'fc{k}'] = [(key, type(v), v) for key, v in g.free_count_levels[k].items()]
        s[f'enc{k}'] = list(g._keys_encoded[k])
        s[f'dirty{k}'] = list(g._free_count_dirty[k])
        s[f'grace{k}'] = list(g._split_grace_levels[k].items())
    s['col'] = g.column_index_items()
    s['npix'] = g.column_pixel_count()
    s['fsb'] = list(g._free_sample_buffer)
    s['adm'] = {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in g.admission.items()}
    s['bytes'] = g.byte_size()
    s['pruned'] = g.ep_pruned
    s['pruned_log'] = [a.tobytes() for a in g.pruned_xyz_log]
    s['wl'] = {k: list(v) for k, v in g._last_split_whitelist.items()}
    return s


def same(a, b):
    return a.shape == b.shape and a.dtype == b.dtype and a.tobytes() == b.tobytes()


def same_nan(a, b):
    return (a.shape == b.shape and a.dtype == b.dtype
            and np.array_equal(np.isnan(a), np.isnan(b))
            and a[~np.isnan(a)].tobytes() == b[~np.isnan(b)].tobytes())


def in_band_blocks(g, band_l2):
    blocks = sorted({tuple(int(v) >> 2 for v in k) for k in g.levels[0]}
                    | {tuple(int(v) >> 1 for v in k) for k in g.levels[1]}
                    | set(g.levels[2].keys()))
    if band_l2 is not None:
        blocks = [b for b in blocks if band_l2[0] <= b[2] <= band_l2[1]]
    return blocks


FORMS = ('sets', 'packed', 'check')
SCENARIOS = {
    # name: (default level, budget bytes, rgb, actions every k frames, pin band,
    #        frame scope, buffer size, frames)
    'fine_nocap':     (0, 0,     True,  2, None,          'levels',     6,  14),
    'no_scope':       (1, 0.9e6, True,  1, (25.0, 89.0),  None,         5,  12),
    'policy_1mb':     (0, 1.0e6, True,  1, (25.0, 89.0),  (25.0, 89.0), 8,  18),
    'policy_small':   (0, 0.25e6, True, 1, (25.0, 89.0),  (25.0, 89.0), 12, 18),
    'policy_tiny':    (0, 0.06e6, True, 1, (25.0, 89.0),  (25.0, 89.0), 12, 14),
    'coarse_bud':     (2, 0.6e6, False, 2, (25.0, 89.0),  (25.0, 89.0), 4,  14),
    'guard_off_pin':  (0, 0,     True,  1, (25.0, 89.0),  (25.0, 89.0), 6,  12),
    'two_heights':    (0, 0.8e6, True,  1, (25.0, 89.0),  (25.0, 189.0), 8, 16),
}
vm.SIDE_CHECK.clear()
tot = dict(frames=0, fc_refused=0, splits=0, replays=0, band=0, full=0)
for name, (default_level, budget, use_rgb, act_every, pin, scope, bsize, n_frames) in SCENARIOS.items():
    F = 11
    maps = {f: new_grid(f, F, budget, pin, scope, bsize) for f in FORMS}
    m2d = {f: torch.zeros(4 + F - 1, maps[f][1]._full_h, maps[f][1]._full_w) for f in FORMS}
    h2 = 20.0
    band_l2 = None if not isinstance(scope, tuple) else (int(pin[0] // h2), int(pin[1] // h2))
    replays = 0
    for step in range(n_frames):
        feat, coords, world, rgb, cam = scene_frame(step, n_frames, F, HW=48,
                                                    keep_far=step % 4 == 3)
        act_seed = int(rng.integers(0, 2 ** 31))
        moved = name == 'two_heights' and step == n_frames // 2
        for f in FORMS:
            g, buf = maps[f]
            m = m2d[f]
            g.reset_admission_stats()
            if moved:
                # the band moves up: old detail compacted, everything repainted
                g.compact_outside_band(125.0, 189.0, 5.0)
                g.set_pin_band(125.0, 189.0, 5.0)
                buf.set_z_bands((125.0, 189.0), all_z_classes=set())
                for level in range(g.num_levels):
                    g.reproject_level_to_delta(level)
            pa.update_global_map(feat, coords, g, world, resolution=5.0,
                                 rgb_xyz=rgb if use_rgb else None, camera_xyz_cm=cam,
                                 default_level=default_level)
            n_dirty = len(buf)
            assert buf.apply_to_global_map_2D(m) == n_dirty, (name, step, f)
            if act_every and step % act_every == act_every - 1:
                bl2 = band_l2
                if name == 'two_heights' and step >= n_frames // 2:
                    bl2 = (int(125.0 // h2), int(189.0 // h2))
                blocks = in_band_blocks(g, bl2)
                if blocks:
                    r_act = np.random.default_rng(act_seed)
                    pick = r_act.choice(len(blocks), size=min(80, len(blocks)), replace=False)
                    bix = [blocks[i] for i in pick]
                    acts = r_act.choice([0, 1, 2], size=len(bix), p=[0.5, 0.15, 0.35])
                    g.apply_block_actions(bix, acts, base_res_cm=5.0)
                    wl = g._last_split_whitelist
                    if wl:
                        g.replay_free_samples(5.0, wl)
                        g.prune_by_free_count(5.0)
                        replays += f == 'packed'
                    buf.apply_to_global_map_2D(m)
            if step % 5 == 4:
                # erase a few voxels and repaint
                r_er = np.random.default_rng(act_seed + 1)
                for level in range(3):
                    ks = list(g.levels[level].keys())
                    for i in r_er.choice(len(ks), size=min(3, len(ks)), replace=False):
                        s = 1 << LEVEL_SHIFTS[level]
                        g.erase(np.array([(v * s + s * 0.5) * 5.0 for v in ks[i]], dtype=np.float32))
                buf.apply_to_global_map_2D(m)
        ref = grid_state(maps['sets'][0])
        H, W = maps['sets'][1]._full_h, maps['sets'][1]._full_w
        obst = np.nonzero(m2d['sets'][0].numpy() > 0.5)
        for f in FORMS[1:]:
            st = grid_state(maps[f][0])
            diff = [k for k in ref if ref[k] != st[k]]
            assert not diff, (name, step, f, diff)
            assert same(m2d['sets'].numpy(), m2d[f].numpy()), (name, step, f)
            for args, kw in (((), {}), ((25.0, 89.0, 5.0), {'min_evidence': 2.0}),
                             ((25.0, 89.0, 5.0), {'pixels': obst}),
                             ((125.0, 189.0, 5.0), {}), ((), {'pixels': (obst[0][::3], obst[1][::3])})):
                a = maps['sets'][0].confidence_map_2D(H, W, *args, **kw)
                b = maps[f][0].confidence_map_2D(H - (step % 2) * 9, W, *args, **kw)
                assert same_nan(a[:b.shape[0]], b), (name, step, f, args, kw)
        tot['frames'] += 1
        tot['fc_refused'] += maps['packed'][0].admission['fc_refused']
        tot['splits'] += maps['packed'][0].admission['splits_applied']
    g = maps['packed'][0]
    modes = [rec.mode for fr in g._free_frames for rec in fr]
    tot['band'] += modes.count(ff.BAND)
    tot['full'] += modes.count(ff.FULL)
    tot['replays'] += replays
    assert not g._col_index and not g._fp_cache and not g._free_sample_keys
    assert len(g._free_frames) == len(maps['sets'][0]._free_sample_keys) == min(bsize, n_frames)
    nb = g._cindex.nbytes()
    print(f'  {name}: {n_frames} frames, voxels {[len(g.levels[k]) for k in range(3)]}, '
          f'{replays} replays, index {nb["pixels"]} pixels in {nb["tables"]} tables, '
          f'frame levels band/full {modes.count(ff.BAND)}/{modes.count(ff.FULL)}, identical')
    # a reset empties the index and the frames in every form
    for f in FORMS:
        maps[f][0].reset()
        assert maps[f][0].column_pixel_count() == 0 and not maps[f][0].column_index_items()
bad = {k: v for k, v in vm.SIDE_CHECK.items() if k.endswith('_bad')}
assert not bad, bad
assert tot['fc_refused'] > 0 and tot['splits'] > 0 and tot['band'] > 0 and tot['full'] > 0
assert vm.SIDE_CHECK['replay_hits_n'] > 0 and vm.SIDE_CHECK['replay_with_refusal_n'] > 0
print(f'whole episodes: {tot["frames"]} frames in {len(SCENARIOS)} scenarios identical in the three '
      f'forms ({tot["splits"]} splits, {tot["replays"]} replays, {tot["fc_refused"]} free-count '
      f'refusals); check mode: ' + ' '.join(f'{k}={v}' for k, v in sorted(vm.SIDE_CHECK.items())))

# ── replay with whitelists smaller and larger than the frames ────────────────
n_walk = [0, 0]
for trial in range(6):
    F = 11
    maps = {f: new_grid(f, F, 0, None, None, 32) for f in FORMS}
    for step in range(10):
        feat, coords, world, rgb, cam = scene_frame(step, 10, F, HW=40 if step % 3 else 8)
        for f in FORMS:
            pa.update_global_map(feat, coords, maps[f][0], world, resolution=5.0, rgb_xyz=rgb,
                                 camera_xyz_cm=cam, default_level=int(step % 3))
    g0 = maps['sets'][0]
    for rep in range(4):
        budget = g0.byte_size() + g0._bytes_fc * int(rng.integers(0, 40))
        wl = {}
        for level in range(3):
            e = list(g0._keys_encoded[level])
            if not e:
                continue
            k = int(rng.integers(1, min(len(e), [30, 400, 3000, 20000][rep]) + 1))
            wl[level] = set(rng.choice(e, size=k, replace=False).tolist())
            for fr in maps['packed'][0]._free_frames:
                if fr[level].n_keys:
                    n_walk[k > fr[level].n_keys] += 1
        out = []
        for f in FORMS:
            g = maps[f][0]
            g.budget_bytes = float(budget)
            g.reset_admission_stats()
            out.append(g.replay_free_samples(5.0, {lv: set(s) for lv, s in wl.items()}))
        assert out[0] == out[1] == out[2], (trial, rep, out)
        ref = grid_state(g0)
        for f in FORMS[1:]:
            st = grid_state(maps[f][0])
            diff = [k for k in ref if ref[k] != st[k]]
            assert not diff, (trial, rep, f, diff)
bad = {k: v for k, v in vm.SIDE_CHECK.items() if k.endswith('_bad')}
assert not bad and min(n_walk) > 0, (bad, n_walk)
print(f'replay: 24 replays identical, {n_walk[0]} frame levels tested against the whitelist and '
      f'{n_walk[1]} walked in set order')

# ── a replay outside what the frames keep raises ─────────────────────────────
g, buf = new_grid('packed', 11, 0.5e6, (25.0, 89.0), (25.0, 89.0), 8)
for step in range(4):
    feat, coords, world, rgb, cam = scene_frame(step, 4, 11)
    pa.update_global_map(feat, coords, g, world, resolution=5.0, rgb_xyz=rgb,
                         camera_xyz_cm=cam, default_level=0)
assert any(rec.mode == ff.BAND for fr in g._free_frames for rec in fr)
# A level is cut to the band from the number of voxels the budget can hold: counted with
# the colour entry while every voxel has one, without it after an insert without colour.
with_colour, without = (int(g.budget_bytes // g.new_voxel_bytes(c)) for c in (True, False))
assert with_colour < without and g._colour_always
keys = [np.sort(enc(np.arange(n), 7, 5 >> k)) for k, n in enumerate((with_colour, without - 1, 9))]
assert [rec.mode for rec in g._pack_frame(keys)] == [ff.BAND, ff.BAND, ff.NONE]
keys[0] = keys[0][:-1]
assert [rec.mode for rec in g._pack_frame(keys)] == [ff.FULL, ff.BAND, ff.NONE]
# fine voxels above the band, as a SPLIT outside the stated band would leave
g.clear_pin_band()
g.budget_bytes = 0.0
ix = np.array(list(g.levels[0])[:5], dtype=np.int64) + [0, 0, 400]
g.insert(ix, np.ones((len(ix), 11), np.float32), np.zeros(len(ix), np.int64))
out_of_band = [vm._encode_key(tuple(int(v) for v in row)) for row in ix]
assert out_of_band and all(e in g._keys_encoded[0] for e in out_of_band)
g.insert(ix + [400, 0, 400], np.ones((len(ix), 11), np.float32), np.full(len(ix), 2, np.int64))
assert g._keys_encoded[2] and not g._colour_always
g.budget_bytes = 0.5e6
assert [rec.mode for rec in g._pack_frame(keys)] == [ff.FULL, ff.FULL, ff.NONE]
g.budget_bytes = 0.0
for wl in ({0: set(out_of_band)}, {2: set(list(g._keys_encoded[2])[:3])}):
    try:
        g.replay_free_samples(5.0, wl)
    except RuntimeError:
        pass
    else:
        raise AssertionError('a replay outside the frame scope did not raise')
print('replay outside the frame scope raises')
print('OK')
