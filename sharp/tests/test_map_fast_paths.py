"""Checks that the fast paths of the voxel map give bit-identical results to
the loops they replace, without habitat or a GPU:

    python sharp/tests/test_map_fast_paths.py

Covers the distinct-row helper against np.unique, the sequential float32 row
sums against np.add.at, the free-space ray sampler, the free-space key
encoding, the 2D repaint and the confidence map, each against a copy of the
original implementation, on random inputs and on maps built by inserting
frames. Then the fused free-space ray kernel against the sampler and the
encoding, the replay of free-sample records stored as key arrays against set
records under an armed budget, the confidence map at given pixels against the
full map, and whole scripted episodes through the map update on both paths,
comparing the complete grid state in order after every frame.
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
# These checks read the dict-of-sets pixel index and the per-frame key arrays
# of the map; the packed forms are checked in test_side_structures.py.
os.environ['MAP_SIDE_LEGACY'] = '1'

import numpy as np
import torch

from sharp.class_levels import LEVEL_SHIFTS
from sharp.agent.py_mapadapt import voxel_map as vm
from sharp.agent.py_mapadapt.voxel_map import GlobalSparseGrid
from sharp.agent.py_mapadapt.map_delta import MapDeltaBuffer
from sharp.agent.py_mapadapt.peanut_adapter import _sample_free_space

rng = np.random.default_rng(0)


# ── originals ────────────────────────────────────────────────────────────────
def sample_ref(hit_xyz_cm, camera_xyz_cm, step_cm=4.0, max_depth_cm=500.0):
    rays = hit_xyz_cm - camera_xyz_cm[None, :]
    dists = np.linalg.norm(rays, axis=1)
    dists = np.minimum(dists, max_depth_cm)
    valid = dists >= step_cm
    if not np.any(valid):
        return np.empty((0, 3), dtype=np.float32)
    rays = rays[valid]
    dists = dists[valid]
    dirs = rays / dists[:, None]
    max_steps = int(max_depth_cm / step_cm)
    t = np.arange(1, max_steps + 1, dtype=np.float32) * step_cm
    samples = camera_xyz_cm + dirs[:, None, :] * t[None, :, None]
    in_range = t[None, :] < (dists[:, None] - step_cm * 0.5)
    return samples[in_range].astype(np.float32)


def encode_ref(sample_xyz_cm, resolution, num_levels=3):
    samp = np.ascontiguousarray(sample_xyz_cm, dtype=np.float32)
    fine_ix = np.floor(samp / resolution).astype(np.int64)
    u0, first_ix = np.unique(vm._encode_keys_np(fine_ix), return_index=True)
    fine_u = fine_ix[first_ix]
    out = [u0]
    for level in range(1, num_levels):
        out.append(np.unique(vm._encode_keys_np(fine_u >> LEVEL_SHIFTS[level])))
    return out


def repaint_ref(buf, global_map_2D):
    grid = buf._grid
    nc = global_map_2D.shape[0]
    sem_start = 4
    n_sem_chan = min(max(0, nc - sem_start), max(0, grid.F - 1))
    z_lo, z_hi, all_z = buf._z_lo_cm, buf._z_hi_cm, buf._all_z_classes
    base_res = grid._base_resolution
    coarsest_shift = LEVEL_SHIFTS[len(LEVEL_SHIFTS) - 1]
    coarsest_stride = 1 << coarsest_shift
    D = len(buf._dirty)
    rows = np.empty(D, dtype=np.int64)
    cols = np.empty(D, dtype=np.int64)
    ch0 = np.zeros(D, dtype=np.float32)
    ch1 = np.zeros(D, dtype=np.float32)
    sem = np.zeros((D, n_sem_chan), dtype=np.float32) if n_sem_chan > 0 else None
    for i, (r, c) in enumerate(buf._dirty):
        rows[i], cols[i] = r, c
        voxels = grid._col_index.get((r, c))
        if not voxels:
            continue
        best0 = best1 = 0.0
        best_sem = sem[i] if sem is not None else None
        for level, lx, ly, lz in voxels:
            feat = grid.levels[level].get((lx, ly, lz))
            if feat is None:
                continue
            lz_coarse = lz >> (coarsest_shift - LEVEL_SHIFTS[level])
            z_cm = (lz_coarse * coarsest_stride + coarsest_stride * 0.5) * base_res
            in_band = (z_cm >= z_lo) and (z_cm <= z_hi)
            hits = float(feat[0])
            if hits < 1.0:
                hits = 1.0
            score0 = float(feat[0]) / hits
            if score0 > best1:
                best1 = score0
            if in_band and score0 > best0:
                best0 = score0
            if best_sem is not None:
                for cls in range(n_sem_chan):
                    if (cls in all_z) or in_band:
                        sc = float(feat[1 + cls]) / hits
                        if sc > best_sem[cls]:
                            best_sem[cls] = sc
        ch0[i], ch1[i] = best0, best1
    buf._dirty.clear()
    global_map_2D[0, rows, cols] = torch.from_numpy(ch0)
    global_map_2D[1, rows, cols] = torch.from_numpy(ch1)
    if sem is not None:
        for cls in range(n_sem_chan):
            global_map_2D[sem_start + cls, rows, cols] = torch.from_numpy(sem[:, cls])


def conf_ref(g, h, w, z_lo_cm=None, z_hi_cm=None, base_res_cm=None, min_evidence=0.0):
    band = (z_lo_cm is not None and z_hi_cm is not None and base_res_cm is not None)
    conf = np.full((h, w), np.nan, dtype=np.float32)
    for (r, c), voxels in g._col_index.items():
        if not voxels or not (0 <= r < h and 0 <= c < w):
            continue
        if band:
            cand = [v for v in voxels
                    if z_lo_cm <= (v[3] + 0.5) * (1 << LEVEL_SHIFTS[v[0]]) * base_res_cm <= z_hi_cm]
            if not cand:
                continue
        else:
            cand = list(voxels)
        v = max(cand, key=lambda e: e[0])
        lvl, key = v[0], (v[1], v[2], v[3])
        vec = g.levels[lvl].get(key)
        if vec is None:
            continue
        hit = float(vec[0])
        fc = float(g.free_count_levels[lvl].get(key, 0))
        denom = hit + fc
        if denom < min_evidence:
            continue
        conf[r, c] = (hit / denom) if denom > 0 else 1.0
    return conf


def same(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return a.shape == b.shape and a.dtype == b.dtype and a.tobytes() == b.tobytes()


# ── helpers ──────────────────────────────────────────────────────────────────
for trial in range(300):
    n = int(rng.integers(0, 3000))
    s = int(rng.choice([1, 2, 10, 200, 10 ** 6]))
    ix = rng.integers(-s, s + 1, size=(n, 3)).astype(np.int64)
    if trial % 7 == 0:
        ix = ix[:, [2, 0, 1]]
    rows, _ = vm._unique_rows(ix)
    assert same(rows, np.unique(ix, axis=0)), trial
    rows, inv = vm._unique_rows(ix, return_inverse=True)
    ref_rows, ref_inv = np.unique(ix, axis=0, return_inverse=True)
    assert same(rows, ref_rows) and np.array_equal(inv, np.asarray(ref_inv).reshape(-1)), trial
    if n and s < 10 ** 6:
        assert same(vm._encode_keys_np(rows), np.unique(vm._encode_keys_np(ix))), trial
    acc = np.zeros((max(1, len(rows)), 11), np.float32)
    acc_ref = acc.copy()
    vals = (rng.random((n, 11)) * rng.choice([1e-3, 1.0, 1e3])).astype(np.float32)
    vm._add_rows_seq(acc, inv, vals)
    np.add.at(acc_ref, inv, vals)
    assert same(acc, acc_ref), trial
print('distinct rows and row sums: 300 random cases identical to numpy')

# ── ray sampler and key encoding ─────────────────────────────────────────────
for trial in range(200):
    M = int(rng.integers(0, 3000))
    cam = (rng.normal(size=3) * 300).astype(rng.choice([np.float32, np.float64]))
    d = rng.uniform(0, 700, size=M)
    if trial % 3 == 0:          # distances on the step boundaries
        d = rng.integers(0, 130, size=M) * 4.0 + 2.0 + rng.choice([-1e-5, 0.0, 1e-5], size=M)
    v = rng.normal(size=(M, 3))
    v /= np.linalg.norm(v, axis=1, keepdims=True) + 1e-12
    hit = (cam + v * d[:, None]).astype(rng.choice([np.float32, np.float64]))
    if M and trial % 5 == 0:
        hit[rng.integers(0, M, size=5)] = np.nan
    a, b = sample_ref(hit, cam), _sample_free_space(hit, cam)
    assert same(a, b), trial
    if b.shape[0]:
        g = GlobalSparseGrid(num_features=3)
        for x, y in zip(encode_ref(b, 5.0), g.encode_free_sample_keys(b, 5.0)):
            assert same(x, y), trial
print('free-space sampler and key encoding: 200 random cases identical')

# ── repaint and confidence map on inserted maps ──────────────────────────────
n_px = 0
for trial in range(12):
    F = 11
    g = GlobalSparseGrid(num_features=F)
    buf = MapDeltaBuffer(1200, 5)
    g.set_delta_buffer(buf, 5.0)
    buf.reset(abs_pose_start=(rng.uniform(-2, 2), rng.uniform(-2, 2)))
    buf.set_z_bands((25.0, 89.0), all_z_classes={1, 4} if trial % 2 else None)
    m_new = torch.zeros(4 + F - 1, buf._full_h, buf._full_w)
    m_ref = m_new.clone()
    for frame in range(6):
        N = 4000
        pts = rng.normal(size=(N, 3)) * [150, 150, 60] + [0, 0, 70]
        ix = np.floor(pts / 5.0).astype(np.int64)
        feats = np.zeros((N, F), np.float32)
        feats[:, 0] = rng.choice([1.0, 0.5, 0.25], size=N)
        feats[:, 1:] = (rng.random((N, F - 1)) ** 3).astype(np.float32)
        if frame == 3:
            feats[rng.integers(0, N, size=20), rng.integers(0, F, size=20)] = np.nan
        g.insert(ix, feats, rng.integers(0, 3, size=N), rgb=rng.random((N, 3)).astype(np.float32))
        keys = list(g.levels[0].keys())
        for key in keys[:: max(1, len(keys) // 40)]:
            g.free_count_levels[0][key] = int(rng.integers(0, 4))
        if frame == 4:          # stale index entries: voxels gone from a level
            for key in keys[:30]:
                del g.levels[0][key]
        saved = set(buf._dirty)
        n_px += len(saved)
        buf.apply_to_global_map_2D(m_new)
        buf._dirty = saved
        repaint_ref(buf, m_ref)
        assert same(m_new.numpy(), m_ref.numpy()), (trial, frame)
        H, W = buf._full_h, buf._full_w
        assert same(g.confidence_map_2D(H, W), conf_ref(g, H, W)), (trial, frame)
        args = (25.0, 89.0, 5.0)
        assert same(g.confidence_map_2D(H, W, *args, min_evidence=1.5),
                    conf_ref(g, H, W, *args, min_evidence=1.5)), (trial, frame)
print(f'2D repaint and confidence map: {n_px} repainted pixels identical over 72 frames')


# ── originals of the free-sample record and its replay ───────────────────────
def record_ref(g, sample_xyz_cm, resolution, keys=None):
    if g._free_sample_buffer.maxlen == 0:
        return
    if sample_xyz_cm is None or sample_xyz_cm.shape[0] == 0:
        return
    g._free_sample_buffer.append(int(sample_xyz_cm.shape[0]))
    if keys is None:
        samp = np.ascontiguousarray(sample_xyz_cm, dtype=np.float32)
        keys = encode_ref(samp, resolution, g.num_levels)
    g._free_sample_keys.append([set(enc.tolist()) for enc in keys])


REPLAY_BRANCH = [0, 0]      # times replay_ref walked the whitelist, the frame set


def replay_ref(g, resolution, whitelist):
    if not whitelist or not g._free_sample_buffer:
        return 0
    total = 0
    free = g.bytes_free()
    cost = g._bytes_fc
    for level, allowed in whitelist.items():
        if not allowed:
            continue
        allowed_present = allowed & g._keys_encoded[level]
        if not allowed_present:
            continue
        free_store = g.free_count_levels[level]
        hit_frames = {}
        for per_level_keys in g._free_sample_keys:
            frame_keys = per_level_keys[level]
            if not frame_keys:
                continue
            if len(allowed_present) <= len(frame_keys):
                REPLAY_BRANCH[0] += 1
                for e in allowed_present:
                    if e in frame_keys:
                        hit_frames[e] = hit_frames.get(e, 0) + 1
            else:
                REPLAY_BRANCH[1] += 1
                for e in frame_keys:
                    if e in allowed_present:
                        hit_frames[e] = hit_frames.get(e, 0) + 1
        dirty = g._free_count_dirty[level]
        for enc, cnt in hit_frames.items():
            key = vm._decode_key(enc)
            prev = free_store.get(key)
            if prev is None:
                if cost > free:
                    g.admission['fc_refused'] += 1
                    continue
                free -= cost
                prev = 0
            free_store[key] = prev + cnt
            dirty.add(key)
            total += cnt
    return total


def update_ref(feat, coords, g, world_xyz_cm, resolution, rgb_xyz, camera_xyz_cm, default_level):
    """The map update on the sample array path with set records."""
    coords_np = coords.numpy()
    feat_np = feat.float().numpy()
    world_np = world_xyz_cm.numpy()
    rgb_np = rgb_xyz.float().numpy() if rgb_xyz is not None else None
    for b in range(feat.shape[0]):
        c = coords_np[b]
        in_bounds = ((c[0] > -1) & (c[0] < 1) & (c[1] > -1) & (c[1] < 1)
                     & (c[2] > -1) & (c[2] < 1))
        if not np.any(in_bounds):
            continue
        feats_b = feat_np[b].T[in_bounds]
        world_b = world_np[b].T[in_bounds]
        rgb_b = rgb_np[b].T[in_bounds] if rgb_np is not None else None
        ix_world = np.floor(world_b / resolution).astype(np.int64)
        levels = np.full(ix_world.shape[0], int(default_level), dtype=np.int64)
        g.insert(ix_world, feats_b, levels, rgb=rgb_b)
        if camera_xyz_cm is not None:
            free_samples = sample_ref(world_b, camera_xyz_cm)
            if free_samples.shape[0] > 0:
                keys = encode_ref(free_samples, resolution, g.num_levels)
                g.increment_free_count(free_samples, resolution, keys=keys)
                record_ref(g, free_samples, resolution, keys)
            g.prune_by_free_count(resolution)


def grid_state(g):
    """Every container of the grid with its iteration order. The free-sample
    records become sorted int lists so set records and array records compare."""
    s = {}
    for k in range(g.num_levels):
        s[f'lv{k}'] = [(key, v.tobytes()) for key, v in g.levels[k].items()]
        s[f'rgb{k}'] = [(key, v.tobytes()) for key, v in g.rgb_sum_levels[k].items()]
        s[f'fc{k}'] = list(g.free_count_levels[k].items())
        s[f'enc{k}'] = list(g._keys_encoded[k])
        s[f'dirty{k}'] = list(g._free_count_dirty[k])
        s[f'grace{k}'] = list(g._split_grace_levels[k].items())
    s['col'] = [(p, list(vs)) for p, vs in g._col_index.items()]
    s['fsk'] = [[sorted(int(v) for v in x) for x in fr] for fr in g._free_sample_keys]
    s['fsb'] = list(g._free_sample_buffer)
    s['adm'] = {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in g.admission.items()}
    s['bytes'] = g.byte_size()
    s['pruned'] = g.ep_pruned
    s['pruned_log'] = [a.tobytes() for a in g.pruned_xyz_log]
    s['wl'] = {k: list(v) for k, v in g._last_split_whitelist.items()}
    return s


def state_diff(a, b):
    return [k for k in a if a[k] != b[k]]


# ── fused ray kernel ─────────────────────────────────────────────────────────
from sharp.agent.py_mapadapt.peanut_adapter import _free_sample_keys

T_GRID = np.arange(1, 126, dtype=np.float32) * 4.0
EXACT = np.array([[4, 0, 0], [0, 10, 0], [0, 0, -6], [3.5, 0, 0], [0, 0, 0],
                  [502, 0, 0], [0, 498, 0], [0, 0, 500], [12, 16, 0], [6, 8, 0],
                  [0, -4, 0], [-3.99, 0, 0], [-4.01, 0, 0], [0, 0, 4.5],
                  [0, 0, 45050], [30000, 0, 33000]], np.float32)


def random_frame(trial, far=True):
    """Hits around a camera at (x, y, 88) cm: distances 10 cm to 6 m, 450 m
    far pixels, distances on the step boundaries, and NaN rows."""
    M = int(rng.integers(1000, 20001))
    if trial % 4 == 0:            # camera on a 0.5 cm lattice so cam + EXACT is exact
        cam = np.array([rng.integers(-18000, 18001) / 2.0,
                        rng.integers(-18000, 18001) / 2.0, 88.0], np.float32)
    else:
        cam = np.array([rng.uniform(-9000, 9000), rng.uniform(-9000, 9000), 88.0], np.float32)
    v = rng.normal(size=(M, 3))
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    d = np.exp(rng.uniform(np.log(10.0), np.log(600.0), size=M))
    if trial % 3 == 1:            # distances with dist - 2 near a t_k
        d = rng.integers(1, 130, size=M) * 4.0 + 2.0 + rng.choice([-1e-4, 0.0, 1e-4], size=M)
    if far:
        d[rng.random(M) < 0.1] = 45050.0
    hit = (cam.astype(np.float64) + v * d[:, None]).astype(np.float32)
    ne = EXACT.shape[0] if far else 14
    hit[:ne] = cam + EXACT[:ne]
    hit[rng.integers(EXACT.shape[0], M, size=3)] = np.nan
    return hit, cam


# Per-ray arithmetic of the first pass against numpy: directions and step
# counts bit for bit (this is what pins the norm's summation order).
n_dir = 0
for trial in range(60):
    hit, cam = random_frame(trial, far=trial % 2 == 0)
    n_keep, dirs, lo, hi, total, ok = vm._ray_bounds_nb(
        hit, cam, T_GRID, np.float32(4.0), np.float32(500.0), np.float32(2.0),
        np.float32(5.0), np.float32(vm._KEY_OFF))
    assert ok, trial
    rays = hit - cam[None, :]
    dists = np.minimum(np.linalg.norm(rays, axis=1), 500.0)
    valid = dists >= 4.0
    with np.errstate(invalid='ignore', divide='ignore'):
        dirs_ref = rays / dists[:, None]
    n_ref = np.zeros(hit.shape[0], np.int64)
    n_ref[valid] = np.searchsorted(T_GRID, dists[valid] - 4.0 * 0.5, side='left')
    assert np.array_equal(n_keep, n_ref), trial
    sel = n_ref > 0
    assert dirs[sel].tobytes() == dirs_ref[sel].astype(np.float32).tobytes(), trial
    assert total == n_ref.sum()
    n_dir += int(sel.sum())
print(f'ray kernel arithmetic: {n_dir} ray directions and step counts identical to numpy')

n_rays = n_samp = n_box = n_big = 0
for trial in range(120):
    far = trial % 3 != 2
    hit, cam = random_frame(trial, far=far)
    # Frames without far pixels at 5 cm keep a box small enough to mark.
    res = float(rng.choice([5.0, 5.0, 2.5, 1.0])) if far else 5.0
    g = GlobalSparseGrid(num_features=3)
    s = sample_ref(hit, cam)
    ref = encode_ref(s, res)
    cur = g.encode_free_sample_keys(_sample_free_space(hit, cam), res)
    got = g.encode_free_ray_keys(hit, cam, res)
    assert got is not None, trial
    keys, n = got
    assert isinstance(n, int) and n == s.shape[0], (trial, n, s.shape[0])
    assert len(keys) == len(ref) == 3, trial
    for lvl, (x, y) in enumerate(zip(ref, keys)):
        assert same(x, y), (trial, lvl, x.shape, y.shape)
        assert same(x, cur[lvl]), (trial, lvl)
    fine = np.floor(s / np.float32(res)).astype(np.int64)
    if np.prod(fine.max(0) - fine.min(0) + 1) > vm._DENSE_MAX_CELLS:
        n_big += 1
    else:
        n_box += 1
    n_rays += hit.shape[0]
    n_samp += n
assert n_box >= 30 and n_big >= 60, (n_box, n_big)
# Frames with no valid ray, rays too short for one sample, a single sample.
for exact in ([[3.9, 0, 0], [0, 0, 0], [1, 1, 1]], [[6, 0, 0], [0, 5, 0], [4, 0, 0]],
              [[6.5, 0, 0], [0, 4, 0]], [[np.nan] * 3], np.zeros((0, 3))):
    cam = np.array([1200.5, -340.0, 88.0], np.float32)
    hit = (cam + np.array(exact, np.float32)).reshape(-1, 3).astype(np.float32)
    s = sample_ref(hit, cam)
    keys, n = _free_sample_keys(hit, cam, GlobalSparseGrid(num_features=3), 5.0)
    assert n == s.shape[0], (exact, n, s.shape[0])
    if n:
        assert all(same(x, y) for x, y in zip(encode_ref(s, 5.0), keys)), exact
    else:
        assert keys is None or all(k.size == 0 and k.dtype == np.int64 for k in keys), exact
# Inputs left to the sample array path: float64 inputs, samples outside the
# key range, an infinite hit.
hit, cam = random_frame(1)
g = GlobalSparseGrid(num_features=3)
far_cam = cam + np.array([2.6e6, 0, 0], np.float32)
inf_hit = hit.copy()
inf_hit[20] = np.inf
for h_, c_ in ((hit.astype(np.float64), cam), (hit, cam.astype(np.float64)),
               (hit - cam + far_cam, far_cam), (inf_hit, cam)):
    assert g.encode_free_ray_keys(h_, c_, 5.0) is None
    keys, n = _free_sample_keys(h_, c_, g, 5.0)
    s = sample_ref(h_, c_)
    assert n == s.shape[0] and all(same(x, y) for x, y in
                                   zip(g.encode_free_sample_keys(s, 5.0), keys))
print(f'fused ray kernel: 120 frames ({n_box} dense box, {n_big} large box), {n_rays} rays, '
      f'{n_samp} samples, keys and counts identical; edge frames and fallbacks identical')


# ── scene for the multi-frame checks ─────────────────────────────────────────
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


def new_grid(F, budget, pin, buffer_size=32):
    g = GlobalSparseGrid(num_features=F, num_levels=3)
    buf = MapDeltaBuffer(1600, 5)
    g.set_delta_buffer(buf, 5.0)
    buf.reset(abs_pose_start=(1.37, 2.91))
    buf.set_z_bands((25.0, 89.0), all_z_classes={1, 4})
    g.set_free_sample_buffer_size(buffer_size)
    if pin is not None:
        g.set_pin_band(pin[0], pin[1], 5.0)
    if budget:
        g.budget_bytes = float(budget)
    return g, buf


# ── replay on array records against set records ──────────────────────────────
n_refused = n_replayed = 0
for trial in range(6):
    F = 11
    g_old, _ = new_grid(F, 0, None)
    g_new, _ = new_grid(F, 0, None)
    n_frames = 10
    for step in range(n_frames):
        feat, coords, world, rgb, cam = scene_frame(step, n_frames, F, HW=40 if step % 3 else 8)
        keep = coords[0].numpy()[0] < 1
        hit = world[0].numpy().T[keep].copy()
        ix = np.floor(hit / 5.0).astype(np.int64)
        fe = feat[0].numpy().T[keep].copy()
        lv = rng.integers(0, 3, size=ix.shape[0])
        for g in (g_old, g_new):
            g.insert(ix, fe, lv)
        s = sample_ref(hit, cam)
        if s.shape[0] == 0:
            continue
        keys = encode_ref(s, 5.0)
        g_old.increment_free_count(s, 5.0, keys=keys)
        record_ref(g_old, s, 5.0, keys)
        keys_new, n = _free_sample_keys(hit, cam, g_new, 5.0)
        g_new.increment_free_count(n, 5.0, keys=keys_new)
        g_new.record_free_samples(n, 5.0, keys=keys_new)
    assert all(isinstance(fr, vm._FrameKeys) and all(a.dtype == np.int64 for a in fr)
               for fr in g_new._free_sample_keys)
    assert not state_diff(grid_state(g_old), grid_state(g_new)), trial
    # Budgets a little above the current size so the replay refuses some new
    # free-count entries; whitelists smaller and larger than the frames.
    for rep in range(4):
        budget = g_old.byte_size() + g_old._bytes_fc * int(rng.integers(0, 40))
        wl = {}
        for level in range(3):
            enc = list(g_old._keys_encoded[level])
            if not enc:
                continue
            k = int(rng.integers(1, min(len(enc), [30, 400, 3000, 20000][rep]) + 1))
            wl[level] = set(rng.choice(enc, size=k, replace=False).tolist())
        for g in (g_old, g_new):
            g.budget_bytes = float(budget)
            g.reset_admission_stats()
        a = replay_ref(g_old, 5.0, wl)
        b = g_new.replay_free_samples(5.0, wl)
        assert a == b, (trial, rep, a, b)
        n_replayed += a
        n_refused += g_old.admission['fc_refused']
        diff = state_diff(grid_state(g_old), grid_state(g_new))
        assert not diff, (trial, rep, diff)
        assert g_old.byte_size() == g_new.byte_size() <= budget
assert n_refused > 0 and n_replayed > 0 and min(REPLAY_BRANCH) > 0
print(f'replay on array records: 24 replays, {n_replayed} increments, {n_refused} refused, '
      f'{REPLAY_BRANCH[0]} whitelist walks and {REPLAY_BRANCH[1]} frame walks, state identical')


# ── confidence map at given pixels ───────────────────────────────────────────
def same_nan(a, b):
    return (a.shape == b.shape and a.dtype == b.dtype
            and np.array_equal(np.isnan(a), np.isnan(b))
            and a[~np.isnan(a)].tobytes() == b[~np.isnan(b)].tobytes())


n_pix = 0
for trial in range(8):
    F = 11
    g, buf = new_grid(F, 0, None)
    m = torch.zeros(4 + F - 1, buf._full_h, buf._full_w)
    H, W = buf._full_h, buf._full_w
    for frame in range(4):
        N = 4000
        pts = rng.normal(size=(N, 3)) * [150, 150, 60] + [0, 0, 70]
        ix = np.floor(pts / 5.0).astype(np.int64)
        feats = np.zeros((N, F), np.float32)
        feats[:, 0] = rng.choice([1.0, 0.5, 0.25], size=N)
        g.insert(ix, feats, rng.integers(0, 3, size=N))
        keys = list(g.levels[0].keys())
        for key in keys[:: max(1, len(keys) // 40)]:
            g.free_count_levels[0][key] = int(rng.integers(0, 4))
        if frame == 2:          # stale index entries: voxels gone from a level
            for key in keys[:30]:
                del g.levels[0][key]
        buf.apply_to_global_map_2D(m)
        occupied = np.array(list(g._col_index.keys()))
        for args, kw in (((), {}), ((25.0, 89.0, 5.0), {'min_evidence': 1.5}),
                         ((25.0, 89.0, 5.0), {}), ((), {'min_evidence': 2.0})):
            hh, ww = (H, W) if trial % 3 else (H - 37, W - 11)    # also a smaller map
            full = g.confidence_map_2D(hh, ww, *args, **kw)
            pick = occupied[rng.integers(0, len(occupied), size=int(rng.integers(0, 3000)))]
            rows = np.concatenate([pick[:, 0], rng.integers(0, H, size=200), [-1, H, 0, H - 1]])
            cols = np.concatenate([pick[:, 1], rng.integers(0, W, size=200), [0, 0, -3, W]])
            if trial % 2:
                rows, cols = rows.astype(np.int32), cols.astype(np.int32)
            got = g.confidence_map_2D(hh, ww, *args, pixels=(rows, cols), **kw)
            inside = (rows >= 0) & (rows < hh) & (cols >= 0) & (cols < ww)
            r, c = rows[inside], cols[inside]
            assert same_nan(got[r, c], full[r, c]), (trial, frame, args)
            rest = np.ones(full.shape, dtype=bool)
            rest[r, c] = False
            assert got.shape == full.shape and np.isnan(got[rest]).all(), (trial, frame, args)
            n_pix += int(inside.sum())
            none = np.zeros(0, np.int64)
            assert np.isnan(g.confidence_map_2D(hh, ww, *args, pixels=(none, none), **kw)).all()
        assert same(g.confidence_map_2D(H, W), conf_ref(g, H, W))
print(f'confidence map at pixels: {n_pix} pixels identical to the full map, NaN elsewhere')


# ── whole map update, sample array path against the fused path ───────────────
import sharp.agent.py_mapadapt.peanut_adapter as pa

SCENARIOS = {
    # name: (default level, budget bytes, rgb, actions every k frames, pin band)
    'fine':       (0, 0, True, 0, None),
    'policy_bud': (0, 1.2e6, True, 2, None),
    'mixed_bud':  (1, 1.0e6, True, 1, (25.0, 89.0)),
    'coarse_bud': (2, 0.6e6, False, 3, (25.0, 89.0)),
}
n_frames = 18
tot_frames = tot_fc_refused = tot_splits = 0
for name, (default_level, budget, use_rgb, act_every, pin) in SCENARIOS.items():
    F = 11
    g_old, buf_old = new_grid(F, budget, pin)
    g_new, buf_new = new_grid(F, budget, pin)
    m_old = torch.zeros(4 + F - 1, buf_old._full_h, buf_old._full_w)
    m_new = m_old.clone()
    for step in range(n_frames):
        feat, coords, world, rgb, cam = scene_frame(step, n_frames, F, keep_far=step % 4 == 3)
        act_seed = int(rng.integers(0, 2 ** 31))
        for g, buf, m, old in ((g_old, buf_old, m_old, True), (g_new, buf_new, m_new, False)):
            g.reset_admission_stats()
            if old:
                update_ref(feat, coords, g, world, 5.0, rgb if use_rgb else None, cam, default_level)
            else:
                pa.update_global_map(feat, coords, g, world, resolution=5.0,
                                     rgb_xyz=rgb if use_rgb else None, camera_xyz_cm=cam,
                                     default_level=default_level)
            buf.apply_to_global_map_2D(m)
            if act_every and step % act_every == act_every - 1:
                blocks = sorted({tuple(int(v) >> 2 for v in k) for k in g.levels[0]}
                                | {tuple(int(v) >> 1 for v in k) for k in g.levels[1]}
                                | set(g.levels[2].keys()))
                if blocks:
                    r_act = np.random.default_rng(act_seed)
                    pick = r_act.choice(len(blocks), size=min(60, len(blocks)), replace=False)
                    bix = [blocks[i] for i in pick]
                    acts = r_act.choice([0, 1, 2], size=len(bix), p=[0.45, 0.2, 0.35])
                    g.apply_block_actions(bix, acts, base_res_cm=5.0)
                    wl = g._last_split_whitelist
                    if wl:
                        if old:
                            replay_ref(g, 5.0, wl)
                        else:
                            g.replay_free_samples(5.0, wl)
                        g.prune_by_free_count(5.0)
                    buf.apply_to_global_map_2D(m)
        diff = state_diff(grid_state(g_old), grid_state(g_new))
        assert not diff, (name, step, diff)
        assert same(m_old.numpy(), m_new.numpy()), (name, step)
        H, W = buf_old._full_h, buf_old._full_w
        assert same_nan(g_old.confidence_map_2D(H, W, 25.0, 89.0, 5.0, min_evidence=2.0),
                        g_new.confidence_map_2D(H, W, 25.0, 89.0, 5.0, min_evidence=2.0))
        tot_frames += 1
        tot_fc_refused += g_new.admission['fc_refused']
        tot_splits += g_new.admission['splits_applied']
    assert all(isinstance(fr, vm._FrameKeys) for fr in g_new._free_sample_keys)
    assert all(type(fr) is list for fr in g_old._free_sample_keys)
    print(f'  {name}: {n_frames} frames, voxels {[len(g_new.levels[k]) for k in range(3)]}, '
          f'free-count entries {[len(g_new.free_count_levels[k]) for k in range(3)]}, identical')
assert tot_fc_refused > 0 and tot_splits > 0
print(f'whole map update: {tot_frames} frames in {len(SCENARIOS)} scenarios identical on both paths '
      f'({tot_fc_refused} free-count refusals, {tot_splits} splits)')
print('OK')
