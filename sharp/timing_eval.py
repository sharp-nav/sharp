"""Per-step wall-clock breakdown of the evaluation pipeline.

Runs sharp/rl_eval_policy.py unchanged (same Hydra overrides, same controllers),
with timers wrapped around every phase of a step: the simulator, the map
update, the value field and ranked lists, the decision (policy forward or
controller), the resolution actions, the navigation planner, and the reward
and telemetry work that only training and evaluation need.

Each timer records the inclusive time of a call (i_<name>), its own time with
the timed calls it makes subtracted (x_<name>), and the call count (n_<name>).
One row per env step goes to $TIMING_CSV (default: timing_steps.csv in the run
directory), plus one row per reset (step = -1). The decision of a step is
taken before env.step, and it is counted in the row of that step.

Each row also carries a fingerprint of the step (robot pose, action, short-term
goal, reward, path-length change of the actions, and CRC32 hashes of the
observation, the value field and the 2D map), so
two runs of the same episodes can be compared step by step for identical
behaviour. TIMING_GRID_FP=1 adds a hash of the whole 3D map with the iteration
order of its containers (fp_grid); it costs tens of milliseconds per step.

With TIMING_CHECK=1 every fast path also runs its slow counterpart on the same
inputs and the two results are compared: the OpenCV dilation against skimage,
the narrow-band route corridor against the full march, a banded FMM field
against the full field at the target cell and in the planner's short-term goal,
the one-transform value field against the max over per-corridor fields, the
banded path length of the reward against the full march, the exact distance
transform against scipy, the footprint max gather against the full maximum
filter, the confidence map at the window's obstacle pixels against the full
map, the vectorised column membership and axis costs against the loops they
replace, the vectorised depth preprocessing against the per-column loop, the
fused free-space ray kernel against the sample array path, and the planner's
prefetched FMM field against an in-process march on the same inputs.
Cumulative counts (chk_<name>_n, chk_<name>_bad) go into every row and are
printed at the end. The extra work makes the timers of such a run meaningless.

CUDA work is synchronised at every timer boundary, so asynchronous kernels are
charged to the phase that launched them. With TIMING_CPROFILE=<path> the whole
run also goes through cProfile and the stats are dumped to <path> (this slows
the run down, so do not read the timers of such a run as real costs).

Usage (same arguments as rl_eval_policy.py):
    TIMING_CSV=/path/timing.csv python sharp/timing_eval.py run=rl_eval ...
"""
from __future__ import annotations

import csv
import functools
import os
import platform
import socket
import sys
import time
from collections import defaultdict

import runpy

import torch

_STACK: list = []                    # [name, child seconds] per open timer
_REC: dict = defaultdict(float)      # timers of the step being recorded
_ROWS: list = []
_STATE = {'ep': -1, 'step': 0, 'adapter_before': None, 'env': None}
_CUDA = torch.cuda.is_available()


def _sync() -> None:
    if _CUDA and torch.cuda.is_initialized():
        torch.cuda.synchronize()


def _timed(name: str, fn):
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        _sync()
        t0 = time.perf_counter()
        _STACK.append([name, 0.0])
        try:
            return fn(*args, **kwargs)
        finally:
            _sync()
            dt = time.perf_counter() - t0
            _, child = _STACK.pop()
            _REC['i_' + name] += dt
            _REC['x_' + name] += dt - child
            _REC['n_' + name] += 1
            if _STACK:
                _STACK[-1][1] += dt
    return wrapper


def _patch(owner, attr: str, name: str | None = None) -> None:
    setattr(owner, attr, _timed(name or attr.lstrip('_'), getattr(owner, attr)))


def _map_stats(env) -> dict:
    gm = getattr(env, '_global_map_3D', None)
    value = getattr(env, '_ax_value', None)
    out = {'n_columns': 0 if value is None else int(len(value)),
           'mem_bytes': float('nan'), 'n_voxels': float('nan')}
    if gm is not None:
        out['mem_bytes'] = float(gm.byte_size())
        out['n_voxels'] = int(sum(gm.occupancy()))
    for k in ('ax_n_merge', 'ax_n_split'):
        out[k] = (getattr(env, '_ax_cut', None) or {}).get(k, float('nan'))
    return out


_CHK: dict = defaultdict(int)       # cumulative check counts


def _same(a, b) -> bool:
    import numpy as np
    if a is None or b is None:
        return a is None and b is None
    if isinstance(a, (tuple, list)):
        return (isinstance(b, (tuple, list)) and len(a) == len(b)
                and all(_same(x, y) for x, y in zip(a, b)))
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        a, b = np.asarray(a), np.asarray(b)
        return a.shape == b.shape and a.dtype == b.dtype and np.array_equal(a, b)
    return a == b


def _same_nan(a, b) -> bool:
    import numpy as np
    a, b = np.asarray(a), np.asarray(b)
    return a.shape == b.shape and a.dtype == b.dtype and np.array_equal(a, b, equal_nan=True)


def _items(d) -> list:
    return [(k, list(v)) for k, v in d.items()]


def _count(name: str, ok: bool, detail: str = '') -> None:
    _CHK[f'chk_{name}_n'] += 1
    if not ok:
        _CHK[f'chk_{name}_bad'] += 1
        print(f'[timing check] MISMATCH {name} ep={_STATE["ep"]} step={_STATE["step"]} {detail}',
              flush=True)


def install_checks() -> None:
    """Run every fast path next to its slow counterpart and count mismatches."""
    import copy
    import numpy as np
    import skimage.morphology
    from scipy.ndimage import distance_transform_edt
    from sharp.agent.utils import morphology as fm
    import sharp.agent.utils.fmm_planner as fp
    import sharp.rl.path_corridor as pc

    fast_dilate = fm.binary_dilation

    def dilate(image, footprint):
        got = fast_dilate(image, footprint)
        _count('dilate', _same(got, skimage.morphology.binary_dilation(image, footprint)))
        return got
    fm.binary_dilation = dilate

    corridor = pc.path_corridor_mask

    def corridor_checked(*args, **kwargs):
        if kwargs.get('fmm_band') is None:
            return corridor(*args, **kwargs)
        ref = corridor(*args, **{**kwargs, 'fmm_band': None})
        got = corridor(*args, **kwargs)
        _count('corridor', _same(ref, got))
        return got
    pc.path_corridor_mask = corridor_checked

    set_multi_goal = fp.FMMPlanner.set_multi_goal
    stg = fp.FMMPlanner.get_short_term_goal

    def set_multi_goal_checked(self, goal_map, near=None, hint=None):
        got = set_multi_goal(self, goal_map, near=near, hint=hint)
        if near is not None and hint is not None:
            ref = copy.copy(self)
            set_multi_goal(ref, goal_map)
            r, c = int(near[0]), int(near[1])
            fd = ref.fmm_dist
            want = float(fd[r, c]) if fd[r, c] < float(fd.max()) - 0.5 else None
            _count('fmm_near', _same(got, want), f'banded={got} full={want}')
            _CHK['chk_fmm_band_kept'] += int(not np.array_equal(self.fmm_dist, fd))
            self._chk_full = fd
        return got
    fp.FMMPlanner.set_multi_goal = set_multi_goal_checked

    def stg_checked(self, state):
        got = stg(self, state)
        full = self.__dict__.pop('_chk_full', None)
        if full is not None:
            ref = copy.copy(self)
            ref.fmm_dist = full
            want = stg(ref, state)
            _count('stg', _same(tuple(got), tuple(want)), f'banded={got} full={want}')
        return got
    fp.FMMPlanner.get_short_term_goal = stg_checked

    value_field = pc.route_value_field

    def value_field_checked(corridors, full_shape, window, res_cm, scale_cm):
        got = value_field(corridors, full_shape, window, res_cm, scale_cm)
        gx1, gx2, gy1, gy2 = window
        want = None
        for corr in corridors:
            if corr is None or not corr.any():
                continue
            full = np.zeros(full_shape, dtype=bool)
            full[gx1:gx2, gy1:gy2] = corr
            d_cm = distance_transform_edt(~full) * res_cm
            fld = np.exp(-d_cm / scale_cm)
            want = fld if want is None else np.maximum(want, fld)
        _count('value_field', _same(got, want))
        return got
    pc.route_value_field = value_field_checked

    import sharp.rl.goar_env as ge
    path_len = ge._planned_path_len

    def path_len_checked(*args, hint=None, **kwargs):
        got = path_len(*args, hint=hint, **kwargs)
        if hint is not None:
            want = path_len(*args, **kwargs)
            _count('reward_path_len', repr(got) == repr(want), f'banded={got!r} full={want!r}')
        return got
    ge._planned_path_len = path_len_checked

    from scipy.ndimage import maximum_filter
    import sharp.agent.utils.edt as edt_mod
    from sharp.agent.py_mapadapt.voxel_map import GlobalSparseGrid
    from sharp.agent.agent_helper import Agent_Helper
    import sharp.rl.obs_builders as ob
    import sharp.rl.threshold_action as thr

    edt_exact = edt_mod.distance_transform_edt_exact

    def edt_checked(mask, *args, **kwargs):
        got = edt_exact(mask, *args, **kwargs)
        _count('edt_exact', _same(got, distance_transform_edt(mask)))
        return got
    edt_mod.distance_transform_edt_exact = edt_checked

    fp_max = edt_mod.footprint_max_at

    def fp_max_checked(field, rows, cols, half):
        got = fp_max(field, rows, cols, half)
        want = maximum_filter(field, size=2 * half + 1, mode='nearest')[rows, cols]
        _count('footprint_max', _same(got, want))
        return got
    edt_mod.footprint_max_at = fp_max_checked

    conf_map = GlobalSparseGrid.confidence_map_2D

    def conf_checked(self, h, w, *args, pixels=None, **kwargs):
        got = conf_map(self, h, w, *args, pixels=pixels, **kwargs)
        full = None
        if pixels is not None:
            full = conf_map(self, h, w, *args, **kwargs)
            r, c = pixels
            rest = np.ones(full.shape, dtype=bool)
            rest[r, c] = False
            _count('conf_pixels', _same_nan(got[r, c], full[r, c]) and bool(np.isnan(got[rest]).all()))
        return got
    GlobalSparseGrid.confidence_map_2D = conf_checked

    if hasattr(ob, 'super_block_membership_ref'):
        memb_full = ob.super_block_membership_full

        def memb_checked(gm, shift):
            got = memb_full(gm, shift)
            oob = list(ob.LAST_OOB_COUNTS)
            ref = ob.super_block_membership_ref(gm, shift)
            ok = (all(_items(got[i]) == _items(ref[i]) for i in range(3))
                  and _items(got[3]) == _items(ref[3])
                  and list(got[4]) == list(ref[4]) and oob == list(ob.LAST_OOB_COUNTS))
            l0, l1 = gm._block_membership()
            ok = ok and _items(got[5]) == _items(l0) and _items(got[6]) == _items(l1)
            ob.LAST_OOB_COUNTS = oob
            _count('membership', ok)
            return got
        ob.super_block_membership_full = memb_checked
    else:
        print('[timing check] no super_block_membership_ref, membership not checked', flush=True)

    if hasattr(thr, 'compute_axis_costs_ref'):
        costs = thr.compute_axis_costs

        def costs_checked(ixs, membership):
            got = costs(ixs, membership)
            want = thr.compute_axis_costs_ref(ixs, membership)
            _count('axis_costs', _same(got[0], want[0]) and _same(got[1], want[1]))
            return got
        thr.compute_axis_costs = costs_checked
    else:
        print('[timing check] no compute_axis_costs_ref, costs not checked', flush=True)

    import sharp.agent.py_mapadapt.peanut_adapter as pa
    ray_keys = pa._free_sample_keys

    def ray_keys_checked(hit, cam, grid, resolution, *args, **kwargs):
        got = ray_keys(hit, cam, grid, resolution, *args, **kwargs)
        samples = pa._sample_free_space(hit, cam, *args, **kwargs)
        n = int(samples.shape[0])
        want = (grid.encode_free_sample_keys(samples, resolution) if n else None, n)
        ok = got[1] == want[1] and (got[0] is None) == (want[0] is None)
        if ok and got[0] is not None:
            ok = len(got[0]) == len(want[0]) and all(_same(a, b) for a, b in zip(got[0], want[0]))
        _count('ray_keys', ok)
        return got
    pa._free_sample_keys = ray_keys_checked

    from sharp.agent.utils.fmm_planner import FMMPlanner
    take = Agent_Helper._take_prefetch

    def take_checked(self, traversible, goal, near):
        hint = self._planner_band_hint if self._planner_fmm_band else None
        got = take(self, traversible, goal, near)
        if got is not None:
            ref = FMMPlanner(traversible, unreachable_far=self._fmm_unreachable_far)
            d = ref.set_multi_goal(goal, near=near, hint=hint)
            # The distance at the robot is read only in band mode (it becomes
            # the next band hint); without the band the planner ignores it.
            ok = _same(got[0], ref.fmm_dist) and (not self._planner_fmm_band or got[1] == d)
            _count('planner_prefetch', ok)
        return got
    Agent_Helper._take_prefetch = take_checked

    if hasattr(Agent_Helper, '_preprocess_depth_ref'):
        depth_fn = Agent_Helper._preprocess_depth

        def depth_checked(self, depth, min_d, max_d):
            want = Agent_Helper._preprocess_depth_ref(self, np.array(depth, copy=True), min_d, max_d)
            got = depth_fn(self, depth, min_d, max_d)
            _count('depth_preprocess', _same(got, want))
            return got
        Agent_Helper._preprocess_depth = depth_checked
    else:
        print('[timing check] no _preprocess_depth_ref, depth not checked', flush=True)


def _crc(a) -> int | None:
    import zlib
    import numpy as np
    if a is None:
        return None
    if isinstance(a, dict):
        return zlib.crc32(b''.join(np.ascontiguousarray(a[k]).tobytes() for k in sorted(a)))
    return zlib.crc32(np.ascontiguousarray(a).tobytes())


def _fingerprint(env, action, obs, reward=None) -> dict:
    """Pose, action and hashes of what the step produced (read outside the timers)."""
    import numpy as np
    out = {}
    try:
        st = env._nav_agent.agent_states
        pose = st.abs_pose
        if pose is not None:
            out.update(rx=float(pose[0]), ry=float(pose[1]), ro=float(pose[2]))
        out['act'] = ' '.join(f'{v:.9g}' for v in np.ravel(np.asarray(action, dtype=np.float64)))
        # The short-term goal of the plan the step followed. With the planner
        # run ahead (plan_in_value_wait) the helper already holds the next one.
        stg = getattr(env, '_stg_used', None)
        if stg is None:
            stg = getattr(env._nav_agent.agent_helper, 'stg', None)
        out['stg'] = None if stg is None else f'{float(stg[0]):.6f} {float(stg[1]):.6f}'
        out['fp_obs'] = _crc(obs)
        out['reward'] = None if reward is None else repr(float(reward))
        out['dpath'] = repr(float(getattr(env, '_last_dpath', float('nan'))))
        out['fp_value'] = _crc(getattr(env, '_value_field', None))
        m2d = getattr(st, 'global_map_2D', None)
        if m2d is not None:
            m2d = m2d[:2].detach().cpu().numpy() if hasattr(m2d, 'detach') else np.asarray(m2d)[:2]
        out['fp_map2d'] = _crc(m2d)
        if os.environ.get('TIMING_GRID_FP') == '1':
            out['fp_grid'] = _grid_fp(getattr(env, '_global_map_3D', None))
    except Exception as e:                      # a fingerprint must never break the run
        out['fp_error'] = repr(e)
    return out


def _grid_fp(g) -> str | None:
    """Hash of the 3D map: every container's contents in iteration order (the
    order decides tie-breaks and which entries the budget refuses), the pixel
    index (pixels sorted, each pixel's voxels in the order its set iterates)
    and the sample counts of the recorded free-space frames. The hash does
    not depend on the form the pixel index and the frames are stored in."""
    import hashlib
    import pickle
    if g is None:
        return None
    h = hashlib.sha1()
    for k in range(g.num_levels):
        h.update(pickle.dumps([(key, v.tobytes()) for key, v in g.levels[k].items()]))
        h.update(pickle.dumps([(key, v.tobytes()) for key, v in g.rgb_sum_levels[k].items()]))
        h.update(pickle.dumps(list(g.free_count_levels[k].items())))
        h.update(pickle.dumps(list(g._keys_encoded[k])))
        h.update(pickle.dumps(list(g._split_grace_levels[k].items())))
    if hasattr(g, 'column_index_items'):
        items = g.column_index_items()
    else:
        items = sorted(((p, list(vs)) for p, vs in g._col_index.items()), key=lambda it: it[0])
    h.update(pickle.dumps([(tuple(int(v) for v in p), [tuple(int(v) for v in e) for e in vs])
                           for p, vs in items]))
    h.update(pickle.dumps(([int(v) for v in g._free_sample_buffer], g.ep_pruned, g.byte_size())))
    return h.hexdigest()[:16]


def _adapter_timers() -> dict:
    from sharp.agent.py_mapadapt.peanut_adapter import get_timers
    return get_timers()


def _flush() -> None:
    path = os.environ.get('TIMING_CSV') or os.path.join(os.getcwd(), 'timing_steps.csv')
    keys: list = []
    for r in _ROWS:
        for k in r:
            if k not in keys:
                keys.append(k)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(_ROWS)


def _row(env, step: int) -> dict:
    timers = dict(_REC)
    row = {'host': socket.gethostname(), 'ep': _STATE['ep'], 'step': step,
           'budget_mb': float(getattr(env, '_budget', float('nan'))) / 1e6}
    row.update(_map_stats(env))
    after = _adapter_timers()
    before = _STATE['adapter_before'] or {}
    for k in ('insert', 'free_sample', 'encode', 'free_count', 'record', 'prune'):
        row[f'a_{k}'] = after.get(k, 0.0) - before.get(k, 0.0)
    row.update(timers)
    st = getattr(getattr(getattr(env, '_nav_agent', None), 'agent_helper', None),
                 'prefetch_stats', None)
    if isinstance(st, dict):
        for k, v in st.items():
            row[f'prefetch_{k}'] = v
    row.update(_CHK)
    return row


def install() -> None:
    from habitat.core.env import Env
    from stable_baselines3.common.base_class import BaseAlgorithm

    from sharp.agent.agent_helper import Agent_Helper
    from sharp.agent.agent_state import Agent_State
    from sharp.agent.mapping import Semantic_Mapping
    import sharp.agent.mapping as mapping_mod
    import sharp.agent.py_mapadapt.peanut_adapter as adapter_mod
    from sharp.agent.py_mapadapt.map_delta import MapDeltaBuffer
    from sharp.agent.py_mapadapt.voxel_map import GlobalSparseGrid
    from sharp.agent.peanut_agent import PEANUT_Agent
    import sharp.rl.budget_cut as bc
    import sharp.rl.path_corridor as pc
    import sharp.rl.threshold_action as thr
    import sharp.rl.goar_env as ge
    import scipy.ndimage as ndi

    # Simulator: in a deployment this is the camera.
    _patch(Env, 'step', 'sim_step')
    # Decision: PPO forward pass or the controller of a baseline.
    _patch(BaseAlgorithm, 'predict', 'decide')
    for cls in (bc.BudgetCutController, bc.RadiusController, bc.RandomActionsController,
                bc.ConstController):
        _patch(cls, 'predict', 'decide')

    # Perception and map update.
    _patch(PEANUT_Agent, 'update_maps')
    _patch(PEANUT_Agent, 'plan_step')
    _patch(Agent_Helper, 'preprocess_inputs')
    _patch(Agent_Helper, '_plan', 'nav_plan')
    _patch(Agent_Helper, '_get_stg', 'nav_fmm')
    _patch(Agent_State, 'update_global_map_2D', 'map2d_window')
    _patch(Agent_State, 'update_goal_map')
    _patch(Semantic_Mapping, 'forward', 'backproject')
    _patch(mapping_mod, 'update_global_map', 'map3d_update')
    _patch(adapter_mod, '_sample_free_space', 'free_sample')
    _patch(adapter_mod, '_free_sample_keys', 'free_sample_keys')
    _patch(MapDeltaBuffer, 'apply_to_global_map_2D', 'repaint_2d')
    for m in ('insert', 'increment_free_count', 'prune_by_free_count',
              'encode_free_sample_keys', 'record_free_samples', 'replay_free_samples',
              'apply_block_actions', 'confidence_map_2D'):
        _patch(GlobalSparseGrid, m, 'grid_' + m)

    # Value field, columns, ranked lists, observation.
    for m in ('_build_obs', '_update_value_field', '_value_field_begin', '_value_field_end',
              '_prefetch_planner_fmm', '_early_plan', '_column_values', '_apply_actions',
              '_insert_priority', '_replay_and_prune_after_split',
              '_planned_dist_now', '_route_clearance_now', '_compute_reward',
              '_add_frame_terms', '_voxel_keys_value', '_path_corridor_block_mask',
              '_dualpath_block_scores'):
        _patch(ge.GOAREnv, m)
    for m in ('compute_all_block_scores', 'super_block_membership',
              'compute_block_features', 'compute_level_counts', 'compute_axis_costs',
              'build_axes', 'axis_prices', 'build_axes_obs', 'actions_from_axes',
              'value_rank'):
        _patch(thr, m)
    _patch(pc, 'path_corridor_mask', 'route_fmm')
    _patch(ndi, 'distance_transform_edt', 'edt')
    try:
        import sharp.agent.utils.edt as edt_mod
        _patch(edt_mod, 'distance_transform_edt_exact', 'edt')
        _patch(edt_mod, 'footprint_max_at', 'footprint_max')
    except (ImportError, AttributeError) as e:
        print(f'[timing] edt module not timed: {e!r}', flush=True)
    # Waits on the helper processes: every collected result, and the planner's
    # wait on its prefetched field (a part of the former).
    import sharp.rl.route_worker as rw
    _patch(rw.Pool, 'result', 'pool_wait')
    _patch(Agent_Helper, '_wait_prefetch', 'nav_pool_wait')
    try:
        import sharp.rl.obs_builders as ob
        _patch(ob, 'super_block_membership_full', 'super_block_membership')
    except AttributeError as e:
        print(f'[timing] membership not timed: {e!r}', flush=True)

    step_inner = _timed('env_step', ge.GOAREnv.step)
    reset_inner = _timed('env_reset', ge.GOAREnv.reset)

    def step(self, action):
        _STATE['adapter_before'] = _adapter_timers()
        out = step_inner(self, action)
        _STATE['step'] += 1
        row = _row(self, _STATE['step'])
        row.update(_fingerprint(self, action, out[0], out[1]))
        info = out[4] if len(out) > 4 else {}
        if out[2] or out[3]:
            row['success'] = float(info.get('success', 0.0) or 0.0)
        _ROWS.append(row)
        _REC.clear()
        if out[2] or out[3]:
            _flush()
        return out

    def reset(self, *args, **kwargs):
        _REC.clear()
        _STATE['ep'] += 1
        _STATE['step'] = 0
        _STATE['adapter_before'] = _adapter_timers()
        out = reset_inner(self, *args, **kwargs)
        _ROWS.append(_row(self, -1))
        _REC.clear()
        return out

    ge.GOAREnv.step = step
    ge.GOAREnv.reset = reset


def _describe_machine() -> None:
    cpu = platform.processor()
    try:
        with open('/proc/cpuinfo') as f:
            cpu = next(l.split(':', 1)[1].strip() for l in f if l.startswith('model name'))
    except Exception:
        pass
    gpu = torch.cuda.get_device_name(0) if _CUDA else 'none'
    print(f'[timing] host={socket.gethostname()} cpu={cpu} gpu={gpu} '
          f'affinity={len(os.sched_getaffinity(0))} cores '
          f'torch_threads={torch.get_num_threads()} '
          f'OMP_NUM_THREADS={os.environ.get("OMP_NUM_THREADS")}', flush=True)


if __name__ == '__main__':
    if os.environ.get('TIMING_CHECK', '0') not in ('', '0'):
        install_checks()
    install()
    _describe_machine()
    # Run the eval script as __main__, so Hydra finds its config next to it.
    script = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'rl_eval_policy.py')
    sys.argv[0] = script
    prof_path = os.environ.get('TIMING_CPROFILE')
    try:
        if prof_path:
            import cProfile
            prof = cProfile.Profile()
            prof.enable()
            try:
                runpy.run_path(script, run_name='__main__')
            finally:
                prof.disable()
                prof.dump_stats(prof_path)
        else:
            runpy.run_path(script, run_name='__main__')
    finally:
        if _ROWS:
            _flush()
        if _CHK:
            print('[timing check] ' + ' '.join(f'{k}={v}' for k, v in sorted(_CHK.items())),
                  flush=True)
        sys.stdout.flush()
