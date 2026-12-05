"""Memory of the data structures of the navigation stack next to the 3D map.

Runs sharp/rl_eval_policy.py unchanged (same Hydra overrides, same controllers)
with GOAREnv.step wrapped, and writes to $MEMPROBE_DIR:

steps.csv, one row per env step:
    the ray cache (the frames of free-space samples kept for replay after a
    SPLIT): number of frames, bytes of the sorted int64 key arrays it keeps
    (rc_key_bytes, 8 bytes per key), bytes of the Python sets built from them
    on first use (rc_set_bytes), bytes of the packed frames (rc_packed_bytes
    for their arrays, rc_packed_objects for the Python objects around them,
    rc_packed_levels as the number of levels stored whole / cut to the band /
    not stored), the keys and samples of the newest frame, the budgeted size
    of the 3D map (byte_size), and the pixel index of the 3D map: bytes of the
    packed index (ci_held allocated, ci_used in use), its tables and pixels.
snapshots.jsonl, at the first step, every MEMPROBE_EVERY steps and at the last
step of each episode:
    every numpy array and torch tensor reachable from the environment, one
    entry per owner path with its bytes and device (a buffer shared by several
    paths, e.g. the local 2D map that is a view of the global one, is counted
    once, at the first path that reaches it). Pure Python containers outside
    the 3D map are counted with sys.getsizeof over their contents. The 3D map
    stores that byte_size accounts for and the ray cache are left out of the
    walk (they are in steps.csv); the other members of the 3D map object
    (indices and caches next to the stores) are walked like everything else.
    The habitat simulator and the policy network are not walked.
    Also the number of nonzero cells of every channel of the global 2D map.
alt.jsonl, with MEMPROBE_ALT=1 (see below):
    key counts of the ray cache restricted to what a SPLIT child can be (levels
    0 and 1, L2 cell inside the pin band), the distinct keys among them, the
    entries of the column index, and the values the 2D grids hold.

Usage (same arguments as rl_eval_policy.py):
    MEMPROBE_DIR=/path python sharp/memory_eval.py run=rl_eval ...
"""
from __future__ import annotations

import collections
import csv
import json
import os
import sys
import time
import types

import runpy

import numpy as np
import torch

NAV = os.path.dirname(os.path.abspath(__file__))
if os.path.dirname(NAV) not in sys.path:
    sys.path.insert(0, os.path.dirname(NAV))   # the repository root, for the sharp package

OUT = os.environ.get('MEMPROBE_DIR', '.')
EVERY = int(os.environ.get('MEMPROBE_EVERY', '100'))
SNAPSHOTS = os.environ.get('MEMPROBE_SNAPSHOTS', '1') != '0'
# MEMPROBE_ALT=1: also alt.jsonl every MEMPROBE_ALT_EVERY steps, with the sizes
# of smaller exact representations (ray cache restricted to the levels and the
# height band SPLIT children can have, column index and 2D grid contents), and
# a per-step check that no SPLIT child falls outside that restriction
ALT = os.environ.get('MEMPROBE_ALT', '0') != '0'
ALT_EVERY = int(os.environ.get('MEMPROBE_ALT_EVERY', '25'))
os.makedirs(OUT, exist_ok=True)

_STATE = {'ep': -1, 'step': 0}
_STEP_F = None
_STEP_W = None

# 3D map members that byte_size() accounts for, and the ray cache
MAP3D_STORES = ('levels', 'rgb_sum_levels', 'free_count_levels', '_keys_encoded')
RAY_CACHE = ('_free_sample_keys', '_free_sample_buffer', '_free_frames')
SKIP_MODULES = ('habitat', 'habitat_sim', 'magnum', 'gym', 'gymnasium', 'stable_baselines3',
                'multiprocessing', 'threading', 'concurrent', 'numba', 'hydra', 'omegaconf',
                'logging', 'wandb', 'cv2', 'skimage', 'PIL', 'matplotlib', 'queue', '_io', 'io')
_SCALARS = (int, float, bool, complex, str, bytes, type(None), np.generic)


def _ray_cache(g) -> dict:
    keys = getattr(g, '_free_sample_keys', None) or []
    kb = sb = 0
    for fk in keys:
        for a in fk:
            kb += a.nbytes
        for s in getattr(fk, '_sets', None) or []:
            if s is not None:
                sb += sys.getsizeof(s) + len(s) * 32   # an encoded key is a 32-byte int
    newest = [a.size for a in keys[-1]] if keys else []
    buf = getattr(g, '_free_sample_buffer', None) or []
    # packed frames: array bytes, bytes of the Python objects around the
    # arrays, and how many levels are stored whole, cut to the band, not at all
    frames = getattr(g, '_free_frames', None) or []
    pb = po = 0
    modes = [0, 0, 0]
    for fr in frames:
        po += sys.getsizeof(fr)
        for rec in fr:
            pb += rec.nbytes()
            po += sys.getsizeof(rec)
            for name in rec.__slots__:
                a = getattr(rec, name)
                if isinstance(a, np.ndarray):
                    # header of the array object, and of the object that owns its buffer
                    po += sys.getsizeof(a) - (a.nbytes if a.flags.owndata else 0)
                    po += sys.getsizeof(a.base) if a.base is not None else 0
                elif isinstance(a, int):
                    po += sys.getsizeof(a)
            modes[rec.mode] += 1
    if frames and not keys:
        newest = [rec.n_keys for rec in frames[-1]]
    out = {'rc_frames': max(len(keys), len(frames)), 'rc_key_bytes': kb, 'rc_set_bytes': sb,
           'rc_packed_bytes': pb, 'rc_packed_objects': po,
           'rc_packed_levels': f'{modes[2]}/{modes[1]}/{modes[0]}',
           'rc_newest_keys': sum(newest),
           'rc_newest_keys_per_level': '/'.join(str(v) for v in newest),
           'rc_newest_samples': int(buf[-1]) if len(buf) else 0}
    ci = getattr(g, '_cindex', None)
    nb = ci.nbytes() if ci is not None else {}
    out.update(ci_held=nb.get('held', 0), ci_used=nb.get('used', 0),
               ci_tables=nb.get('tables', 0),
               ci_pixels=g.column_pixel_count() if hasattr(g, 'column_pixel_count')
               else len(getattr(g, '_col_index', None) or {}))
    return out


_KMASK, _KOFF = 0xFFFFF, 524288
_WL = collections.Counter()          # split children seen, and those outside levels 0-1 or the band


def _z2(keys: np.ndarray, level: int) -> np.ndarray:
    """L2 z-index of the cell holding each encoded key of this level."""
    return ((keys & _KMASK) - _KOFF) >> (2 - level)


def _check_whitelist(g) -> None:
    """Count the SPLIT children of the last step that a ray cache restricted to
    levels 0-1 inside the pin band would not cover."""
    wl = getattr(g, '_last_split_whitelist', None) or {}
    band = getattr(g, '_pin_l2_z', None)
    for level, keys in wl.items():
        if not keys:
            continue
        a = np.fromiter(keys, dtype=np.int64, count=len(keys))
        _WL['children'] += a.size
        if level not in (0, 1):
            _WL['outside_levels'] += a.size
            continue
        if band is not None:
            z2 = _z2(a, level)
            _WL['outside_band'] += int(((z2 < band[0]) | (z2 > band[1])).sum())


def _alternatives(env, g) -> dict:
    """Sizes the ray cache, the column index and the 2D grids would have in
    smaller exact representations, measured on the current state."""
    rec = {}
    band = getattr(g, '_pin_l2_z', None)
    frames = list(getattr(g, '_free_sample_keys', None) or [])
    n_all = n01 = nband = 0
    per_level = {0: [], 1: []}
    xs, ys, zs = [], [], []
    for fk in frames:
        for level, a in enumerate(fk):
            n_all += a.size
            if level > 1 or a.size == 0:
                continue
            n01 += a.size
            if band is not None:
                z2 = _z2(a, level)
                a = a[(z2 >= band[0]) & (z2 <= band[1])]
            nband += a.size
            per_level[level].append(a)
            if a.size:
                xs += [int(((a[0] >> 40) & _KMASK) - _KOFF), int(((a[-1] >> 40) & _KMASK) - _KOFF)]
                z = (a & _KMASK) - _KOFF
                zs += [int(z.min()), int(z.max())]
                y = ((a >> 20) & _KMASK) - _KOFF
                ys += [int(y.min()), int(y.max())]
    distinct = sum(int(np.unique(np.concatenate(v)).size) if v else 0 for v in per_level.values())
    rec.update(rc_frames=len(frames), rc_keys_all=n_all, rc_keys_l01=n01, rc_keys_band=nband,
               rc_distinct_band=distinct, rc_band=list(band) if band is not None else None,
               rc_band_x=[min(xs), max(xs)] if xs else None, rc_band_y=[min(ys), max(ys)] if ys else None,
               rc_band_z=[min(zs), max(zs)] if zs else None)
    ci = getattr(g, '_col_index', None) or {}
    rec.update(ci_pixels=len(ci), ci_entries=sum(len(s) for s in ci.values()),
               voxels_per_level=[len(s) for s in g.levels],
               fc_per_level=[len(s) for s in g.free_count_levels],
               fp_cache_entries=len(getattr(g, '_fp_cache', None) or {}))
    st = getattr(getattr(env, '_nav_agent', None), 'agent_states', None)
    gm2 = getattr(st, 'global_map_2D', None)
    if torch.is_tensor(gm2):
        rec['map2d_values'] = [sorted(set(torch.unique(gm2[c]).tolist()))[:8] for c in range(4)]
        rec['map2d_n_values'] = [int(torch.unique(gm2[c]).numel()) for c in range(4)]
    helper = getattr(st, 'helper', None)
    for name in ('collision_map', 'visited_vis'):
        a = getattr(helper, name, None)
        if isinstance(a, np.ndarray):
            rec[name + '_values'] = np.unique(a).tolist()[:8]
    for name in ('goal_maps', 'goal_map'):
        a = getattr(st, name, None)
        if isinstance(a, np.ndarray):
            rec[name + '_nonzero'] = int(np.count_nonzero(a))
    rec['whitelist'] = dict(_WL)
    return rec


def _storage(t) -> tuple:
    """Data pointer and bytes of the storage under a tensor (views share it)."""
    if hasattr(t, 'untyped_storage'):
        st = t.untyped_storage()
        return st.data_ptr(), st.nbytes()
    st = t.storage()
    return st.data_ptr(), st.size() * st.element_size()


def _skip(o) -> bool:
    if isinstance(o, (types.ModuleType, types.FunctionType, types.BuiltinFunctionType,
                      types.MethodType, type, types.FrameType, types.CodeType)):
        return True
    m = type(o).__module__ or ''
    return m.split('.')[0] in SKIP_MODULES


def _walk(root, grid_cls):
    """{path: [bytes, device]} for the arrays, tensors and Python containers
    reachable from root, and {path: other paths to the same buffer}."""
    out = collections.defaultdict(lambda: [0, ''])
    seen_obj, seen_buf = set(), {}
    aliases = collections.defaultdict(set)
    stack = [(root, 'env', 0)]
    n = 0
    while stack:
        o, path, depth = stack.pop()
        if id(o) in seen_obj or isinstance(o, _SCALARS):
            continue
        seen_obj.add(id(o))
        n += 1
        if n > 2_000_000:
            out['<walk truncated>'][0] += 1
            break
        if isinstance(o, np.ndarray):
            b = o
            while isinstance(b.base, np.ndarray):
                b = b.base
            key = ('np', b.__array_interface__['data'][0], b.nbytes)
            if key not in seen_buf:
                seen_buf[key] = path
                out[path][0] += b.nbytes
                out[path][1] = 'cpu'
            elif seen_buf[key] != path:
                aliases[seen_buf[key]].add(path)
            continue
        if torch.is_tensor(o):
            ptr, nb = _storage(o)
            key = ('t', o.device.type, ptr, nb)
            if key not in seen_buf:
                seen_buf[key] = path
                out[path][0] += nb
                out[path][1] = o.device.type
            elif seen_buf[key] != path:
                aliases[seen_buf[key]].add(path)
            continue
        if depth > 14 or _skip(o):
            continue
        if isinstance(o, dict):
            out[path][0] += sys.getsizeof(o)
            out[path][1] = out[path][1] or 'py'
            many = len(o) > 16
            for k, v in o.items():
                if not isinstance(k, _SCALARS):
                    stack.append((k, f'{path}[key]', depth + 1))
                elif isinstance(k, (int, float, str, bytes)):
                    out[path][0] += sys.getsizeof(k)
                if isinstance(v, (int, float, str, bytes)):
                    out[path][0] += sys.getsizeof(v)
                else:
                    stack.append((v, f'{path}[*]' if many else f'{path}[{k!r}]', depth + 1))
            continue
        if isinstance(o, (list, tuple, collections.deque, set, frozenset)):
            out[path][0] += sys.getsizeof(o)
            out[path][1] = out[path][1] or 'py'
            for v in o:
                if isinstance(v, (int, float, str, bytes)):
                    out[path][0] += sys.getsizeof(v)
                else:
                    stack.append((v, f'{path}[*]', depth + 1))
            continue
        attrs = {}
        if hasattr(o, '__dict__'):
            try:
                attrs = dict(vars(o))
            except TypeError:
                attrs = {}
        for s in getattr(type(o), '__slots__', ()) or ():
            if isinstance(s, str) and hasattr(o, s):
                attrs[s] = getattr(o, s)
        is_grid = isinstance(o, grid_cls)
        for k, v in reversed(list(attrs.items())):   # reversed: popped in definition order
            if is_grid and (k in MAP3D_STORES or k in RAY_CACHE):
                continue
            stack.append((v, f'{path}.{k}', depth + 1))
    return out, aliases


def install() -> None:
    import sharp.rl.goar_env as ge
    from sharp.agent.py_mapadapt.voxel_map import GlobalSparseGrid

    inner_step = ge.GOAREnv.step
    inner_reset = ge.GOAREnv.reset

    def grid_of(env):
        return getattr(env, '_global_map_3D', None)

    def snapshot(env, final: bool) -> None:
        t0 = time.time()
        try:
            items, aliases = _walk(env, GlobalSparseGrid)
            rec = {'ep': _STATE['ep'], 'step': _STATE['step'], 'final': final,
                   'items': sorted(([p, b, d] for p, (b, d) in items.items() if b > 0),
                                   key=lambda x: -x[1]),
                   'aliases': {k: sorted(v)[:5] for k, v in aliases.items()}}
            st = getattr(getattr(env, '_nav_agent', None), 'agent_states', None)
            gm2 = getattr(st, 'global_map_2D', None)
            if torch.is_tensor(gm2):
                rec['map2d_shape'] = list(gm2.shape)
                rec['map2d_nonzero_per_channel'] = (gm2 != 0).sum(dim=(1, 2)).tolist()
            g = grid_of(env)
            if g is not None:
                rec['grid_F'] = int(getattr(g, 'F', -1))
                rec['map3d_bytes'] = int(g.byte_size())
                rec.update(_ray_cache(g))
            if torch.cuda.is_available():
                rec['cuda_allocated'] = int(torch.cuda.memory_allocated())
            rec['walk_s'] = round(time.time() - t0, 3)
            with open(os.path.join(OUT, 'snapshots.jsonl'), 'a') as f:
                f.write(json.dumps(rec) + '\n')
        except Exception as e:  # the probe must never stop the evaluation
            print(f'[memprobe] snapshot failed: {e!r}', flush=True)

    def step(self, action):
        global _STEP_F, _STEP_W
        out = inner_step(self, action)
        _STATE['step'] += 1
        done = bool(out[2] or out[3]) if len(out) > 4 else bool(out[2])
        try:
            g = grid_of(self)
            row = {'ep': _STATE['ep'], 'step': _STATE['step'],
                   'map3d_bytes': int(g.byte_size()) if g is not None else -1}
            if g is not None:
                row.update(_ray_cache(g))
            if _STEP_W is None:
                _STEP_F = open(os.path.join(OUT, 'steps.csv'), 'w', newline='')
                _STEP_W = csv.DictWriter(_STEP_F, fieldnames=list(row))
                _STEP_W.writeheader()
            _STEP_W.writerow(row)
            if done:
                _STEP_F.flush()
        except Exception as e:
            print(f'[memprobe] step row failed: {e!r}', flush=True)
        if ALT:
            try:
                g = grid_of(self)
                if g is not None:
                    _check_whitelist(g)
                    if _STATE['step'] % ALT_EVERY == 0 or done:
                        t0 = time.time()
                        rec = {'ep': _STATE['ep'], 'step': _STATE['step'], 'final': done,
                               'map3d_bytes': int(g.byte_size())}
                        rec.update(_alternatives(self, g))
                        rec['alt_s'] = round(time.time() - t0, 3)
                        with open(os.path.join(OUT, 'alt.jsonl'), 'a') as f:
                            f.write(json.dumps(rec) + '\n')
            except Exception as e:
                print(f'[memprobe] alternatives failed: {e!r}', flush=True)
        if SNAPSHOTS and (_STATE['step'] == 1 or _STATE['step'] % EVERY == 0 or done):
            snapshot(self, done)
        return out

    def reset(self, *args, **kwargs):
        _STATE['ep'] += 1
        _STATE['step'] = 0
        return inner_reset(self, *args, **kwargs)

    ge.GOAREnv.step = step
    ge.GOAREnv.reset = reset


if __name__ == '__main__':
    install()
    script = os.path.join(NAV, 'rl_eval_policy.py')
    sys.argv[0] = script
    try:
        runpy.run_path(script, run_name='__main__')
    finally:
        if _STEP_F is not None:
            _STEP_F.close()
