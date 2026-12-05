"""Checks that the planner FMM prefetch, the helper pool and the vectorised
depth preprocessing give the same results as the in-process code, without
habitat or a GPU:

    cd nav && OMP_NUM_THREADS=1 python tests/test_planner_prefetch.py [n_steps]

1. A verbatim copy of the first form of Agent_Helper._plan/_get_stg (the
   reference below) and the current code are driven with the same random
   planner inputs, with and without a prefetch running, and every piece of
   planner state is compared after every step.
2. The pool's 'field' job matches FMMPlanner.set_multi_goal in process, in band
   and full mode; its 'corridor' job matches path_corridor_mask.
3. prefetch_stats counts a hit on every step of a normal sequence and misses
   when the state changes between the prefetch and the plan.
4. _preprocess_depth matches the column loop _preprocess_depth_ref, and the
   point-goal state array matches the one built from a full-size allocation.
"""
import math
import os
import sys
import time
import types

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))

import numpy as np
import skimage.morphology

from sharp.agent.agent_helper import Agent_Helper
from sharp.agent.utils import morphology as fast_morph
from sharp.agent.utils.fmm_planner import FMMPlanner
import sharp.agent.utils.pose as pu
import sharp.agent.utils.visualization as vu
from sharp.rl.path_corridor import path_corridor_mask
from sharp.rl.route_worker import Pool, drop_shared_pool, shared_pool, shared_worker

N_STEPS = int(sys.argv[1]) if len(sys.argv) > 1 else 24
rng = np.random.default_rng(0)
failures = []


def check(name, ok):
    if not ok:
        failures.append(name)
        print('FAIL', name)


# ---------------------------------------------------------------------------
# Reference: the first form of _plan and _get_stg, copied verbatim (the call
# of _get_stg goes to the copy).
# ---------------------------------------------------------------------------

def ref_plan(self, planner_inputs):
    args = self.args

    self.last_loc = self.curr_loc

    # Obstacle map
    map_pred = np.rint(planner_inputs['obstacle'])

    self.found_goal = planner_inputs['found_goal']
    goal = planner_inputs['goal']

    # Get pose prediction and global policy planning window
    start_x, start_y, start_o, gx1, gx2, gy1, gy2 = \
        planner_inputs['pose_pred']
    gx1, gx2, gy1, gy2 = int(gx1), int(gx2), int(gy1), int(gy2)
    planning_window = [gx1, gx2, gy1, gy2]

    # Get curr loc
    self.curr_loc = [start_x, start_y, start_o]
    r, c = start_y, start_x
    start_exact = [r * 100.0 / args.map_resolution - gx1,
                   c * 100.0 / args.map_resolution - gy1]
    start = [int(r * 100.0 / args.map_resolution - gx1),
             int(c * 100.0 / args.map_resolution - gy1)]
    start = pu.threshold_poses(start, map_pred.shape)

    # Get last loc
    last_start_x, last_start_y = self.last_loc[0], self.last_loc[1]
    r, c = last_start_y, last_start_x
    last_start = [int(r * 100.0 / args.map_resolution - gx1),
                  int(c * 100.0 / args.map_resolution - gy1)]
    last_start = pu.threshold_poses(last_start, map_pred.shape)
    self.last_start = last_start
    self.visited_vis[gx1:gx2, gy1:gy2] = \
        vu.draw_line(last_start, start,
                     self.visited_vis[gx1:gx2, gy1:gy2])

    lookahead_px = 40.0 / args.map_resolution  # ~40cm ahead
    ahead_r = start[0] + lookahead_px * math.sin(math.radians(start_o))
    ahead_c = start[1] + lookahead_px * math.cos(math.radians(start_o))
    ahead_rc = pu.threshold_poses(
        [int(round(ahead_r)), int(round(ahead_c))], map_pred.shape)
    self.last_ahead_obstacle = float(map_pred[ahead_rc[0], ahead_rc[1]])
    self.last_ahead_world_r = float(ahead_r + gx1)
    self.last_ahead_world_c = float(ahead_c + gy1)

    # Collision check
    self.last_collided = False
    if self.last_action == 1:
        x1, y1, t1 = self.last_loc
        x2, y2, _ = self.curr_loc
        buf = 4 if self.prev_blocked < self.block_threshold else 2
        length = 2

        if abs(x1 - x2) < 0.05 and abs(y1 - y2) < 0.05:
            self.col_width += 2
            if self.col_width == 7:
                length = 4
                buf = 3
            self.col_width = min(self.col_width, 1)
        else:
            self.col_width = 1

        dist = pu.get_l2_distance(x1, x2, y1, y2)
        if dist < args.collision_threshold:  # Collision
            self.last_collided = True
            self.prev_blocked += 1
            width = self.col_width
            for i in range(length):
                for j in range(width):
                    wx = x1 + 0.05 * \
                        ((i + buf) * np.cos(np.deg2rad(t1))
                         + (j - width // 2) * np.sin(np.deg2rad(t1)))
                    wy = y1 + 0.05 * \
                        ((i + buf) * np.sin(np.deg2rad(t1))
                         - (j - width // 2) * np.cos(np.deg2rad(t1)))
                    r, c = wy, wx
                    r, c = int(r * 100 / args.map_resolution), \
                        int(c * 100 / args.map_resolution)
                    [r, c] = pu.threshold_poses([r, c],
                                                self.collision_map.shape)
                    self.collision_map[r, c] = 1

        else:
            if self.prev_blocked >= self.block_threshold:
                self.untrap.reset()
            self.prev_blocked = 0

    # Deterministic Local Policy
    stg, stop = ref_get_stg(self, map_pred, start_exact, np.copy(goal),
                            planning_window)
    self.last_stg_rc = (float(stg[0]), float(stg[1]))
    self.last_relative_angle = float('nan')

    if stop and planner_inputs['found_goal'] == 1:
        action = 0
    else:
        (stg_x, stg_y) = stg

        # Stay within global map
        stg_x = np.clip(stg_x, self.edge_buffer, self.local_w - self.edge_buffer - 1)
        stg_y = np.clip(stg_y, self.edge_buffer, self.local_h - self.edge_buffer - 1)

        angle_st_goal = math.degrees(math.atan2(stg_x - start[0],
                                                stg_y - start[1]))
        angle_agent = (start_o) % 360.0
        if angle_agent > 180:
            angle_agent -= 360

        relative_angle = (angle_agent - angle_st_goal) % 360.0
        if relative_angle > 180:
            relative_angle -= 360
        self.last_relative_angle = float(relative_angle)

        if relative_angle > self.args.turn_angle / 2.:
            action = 3  # Right
        elif relative_angle < -self.args.turn_angle / 2.:
            action = 2  # Left
        else:
            action = 1  # Forward

    self.last_raw_turn_action = action

    is_turn = action in (2, 3)
    was_turn = self._previous_action in (2, 3)
    debounce_enabled = bool(getattr(self.args, 'reversal_debounce', True))
    self.last_reversal_blocked = bool(
        debounce_enabled and is_turn and was_turn
        and action != self._previous_action)
    if self.last_reversal_blocked:
        action = 1

    self.last_untrapped = self.prev_blocked >= self.block_threshold
    if self.last_untrapped:
        if self._previous_action == 1:
            action = self.untrap.get_action()
        else:
            action = 1
    self._previous_action = action
    return action


def ref_get_stg(self, grid, start, goal, planning_window):
    [gx1, gx2, gy1, gy2] = planning_window

    x1, y1, = 0, 0
    x2, y2 = grid.shape

    if gx2 == self.full_w:
        grid[x2 - 1] = 1
    if gy2 == self.full_h:
        grid[:, y2 - 1] = 1

    if gx1 == 0:
        grid[x1] = 1
    if gy1 == 0:
        grid[y1] = 1

    def add_boundary(mat, value=1):
        h, w = mat.shape
        new_mat = np.zeros((h + 2, w + 2)) + value
        new_mat[1:h + 1, 1:w + 1] = mat
        return new_mat

    traversible = fast_morph.binary_dilation(
        grid[x1:x2, y1:y2],
        self.selem) != True

    traversible[self.collision_map[gx1:gx2, gy1:gy2]
                [x1:x2, y1:y2] == 1] = 0
    traversible[self.visited_vis[gx1:gx2, gy1:gy2][x1:x2, y1:y2] == 1] = 1

    traversible[int(start[0] - x1) - 1:int(start[0] - x1) + 2,
                int(start[1] - y1) - 1:int(start[1] - y1) + 2] = 1

    traversible = add_boundary(traversible)
    goal = add_boundary(goal, value=0)

    planner = FMMPlanner(traversible, unreachable_far=self._fmm_unreachable_far)

    selem = skimage.morphology.disk(8 if self.found_goal == 1 else 2)

    is_toilet = self.info['goal_name'] == 'toilet'
    if is_toilet:
        selem = skimage.morphology.disk(6 if self.found_goal == 1 else 2)

    if self.point_goal_mode:
        selem = skimage.morphology.disk(0)

    goal = fast_morph.binary_dilation(
        goal, selem) != True

    goal = 1 - goal * 1.
    state = [start[0] - x1 + 1, start[1] - y1 + 1]
    if self._planner_fmm_band:
        self._planner_band_hint = planner.set_multi_goal(
            goal, near=(int(state[0]), int(state[1])), hint=self._planner_band_hint)
    else:
        planner.set_multi_goal(goal)

    stg_x, stg_y, distance, stop, replan = planner.get_short_term_goal(state)

    if replan and bool(getattr(self.args, 'replan_erosion_fallback', True)):
        if self.args.only_explore:
            self.agent_states.next_preset_goal()

        grid = skimage.morphology.binary_erosion(grid.astype(bool)).astype(int)
        traversible = fast_morph.binary_dilation(
            grid[x1:x2, y1:y2],
            self.selem) != True

        traversible[self.collision_map[gx1:gx2, gy1:gy2]
                    [x1:x2, y1:y2] == 1] = 0
        traversible[self.visited_vis[gx1:gx2, gy1:gy2][x1:x2, y1:y2] == 1] = 1

        traversible[int(start[0] - x1) - 1:int(start[0] - x1) + 2,
                    int(start[1] - y1) - 1:int(start[1] - y1) + 2] = 1

        traversible = add_boundary(traversible)

        planner = FMMPlanner(traversible, unreachable_far=self._fmm_unreachable_far)
        planner.set_multi_goal(goal)

        state = [start[0] - x1 + 1, start[1] - y1 + 1]

        stg_x, stg_y, distance, stop, replan = planner.get_short_term_goal(state)

    if (not self.point_goal_mode and self.found_goal == 1
            and distance > self.args.magnify_goal_when_hard):
        radius = 2
        step = 0

        while distance > 100:
            step += 1
            if step > 8 or (is_toilet and step > 2):
                break
            selem = skimage.morphology.disk(radius)
            goal = fast_morph.binary_dilation(
                goal, selem) != True
            goal = 1 - goal * 1.
            planner.set_multi_goal(goal)

            stg_x, stg_y, distance, stop, replan = planner.get_short_term_goal(
                state)

    stg_x, stg_y = stg_x + x1 - 1, stg_y + y1 - 1
    self.stg = (stg_x, stg_y)

    if planner.fmm_dist is not None:
        self.last_fmm_dist = planner.fmm_dist.copy()
        self.last_fmm_window = (gx1, gx2, gy1, gy2)
        self.last_fmm_start = [start[0] - x1 + 1, start[1] - y1 + 1]

    return (stg_x, stg_y), stop


def ref_plan_act(self, planner_inputs):
    """plan_act of the helper, with the reference _plan."""
    self.timestep += 1
    self.goal_name = planner_inputs['goal_name']
    action = ref_plan(self, planner_inputs)
    self.last_action = action
    return action


# ---------------------------------------------------------------------------
# Helpers and random planner inputs
# ---------------------------------------------------------------------------

STUB_STATES = types.SimpleNamespace(next_preset_goal=lambda: None,
                                    target_pred=None, value=None, dd_wt=None)


def make_args(local, band=False, far=False):
    """The fields Agent_Helper reads, for a local window of `local` cells
    (full map twice as large, 5 cm cells)."""
    return types.SimpleNamespace(
        fmm_unreachable_far=far, planner_fmm_band=band,
        frame_height=120, frame_width=160,
        env_frame_height=480, env_frame_width=640,
        goal_mode='point', col_rad=4,
        map_size_cm=local * 2 * 5, map_resolution=5, global_downscaling=2,
        num_sem_categories=10, visualize=0,
        collision_threshold=0.20, turn_angle=30,
        reversal_debounce=True, replan_erosion_fallback=True, only_explore=0,
        magnify_goal_when_hard=100, min_depth=0.5, max_depth=5.0,
        use_gt_seg=0, dump_location='.')


def make_helper(args, point, goal_name):
    # goal_mode 'point' skips the segmentation model; the planner mode is set
    # afterwards, since only _get_stg reads it.
    h = Agent_Helper(args, STUB_STATES)
    h.point_goal_mode = point
    h.reset()
    h.info = {'goal_name': goal_name}
    return h


def room_map(h, w):
    """Walls with door gaps plus clutter, as a float32 0/1 map with a few
    fractional cells (the map is rounded by the planner)."""
    obst = np.zeros((h, w), dtype=np.float32)
    for _ in range(int(rng.integers(2, 6))):
        if rng.random() < 0.5:
            r = int(rng.integers(8, h - 8))
            obst[r, :] = 1
            for _ in range(int(rng.integers(1, 4))):
                c = int(rng.integers(4, w - 16))
                obst[r, c:c + int(rng.integers(8, 16))] = 0
        else:
            c = int(rng.integers(8, w - 8))
            obst[:, c] = 1
            for _ in range(int(rng.integers(1, 4))):
                r = int(rng.integers(4, h - 16))
                obst[r:r + int(rng.integers(8, 16)), c] = 0
    for _ in range(int(rng.integers(5, 25))):
        r, c = int(rng.integers(0, h)), int(rng.integers(0, w))
        obst[r:r + int(rng.integers(1, 6)), c:c + int(rng.integers(1, 6))] = 1
    frac = rng.random((h, w)) < 0.01
    obst[frac] = rng.choice([0.3, 0.7], size=int(frac.sum())).astype(np.float32)
    return obst


class Walk:
    """Random planner inputs: a robot that walks in small steps (sometimes not
    at all) in a window that moves now and then, on a map that changes a
    little every step, towards a goal that moves now and then."""

    def __init__(self, local, res=5):
        self.local, self.res = local, res
        self.full = local * 2
        self.obst = room_map(local, local)
        self.goal = np.zeros((local, local))
        self.new_window()
        self.new_goal()
        self.r = float(rng.uniform(self.gx1 + 5, self.gx2 - 5))
        self.c = float(rng.uniform(self.gy1 + 5, self.gy2 - 5))
        self.o = float(rng.choice([0.0, 30.0, 90.0, 180.0, 270.0]))

    def new_window(self):
        edges = [0, (self.full - self.local) // 2, self.full - self.local]
        self.gx1 = int(rng.choice(edges))
        self.gy1 = int(rng.choice(edges))
        self.gx2, self.gy2 = self.gx1 + self.local, self.gy1 + self.local

    def new_goal(self):
        self.goal[:] = 0
        r, c = int(rng.integers(3, self.local - 3)), int(rng.integers(3, self.local - 3))
        self.goal[r - 1:r + 2, c - 1:c + 2] = 1

    def step(self, found_goal, goal_name):
        if rng.random() < 0.08:
            self.new_window()
            self.r = float(np.clip(self.r, self.gx1 + 3, self.gx2 - 4))
            self.c = float(np.clip(self.c, self.gy1 + 3, self.gy2 - 4))
        if rng.random() < 0.15:
            self.new_goal()
        flip = rng.random(self.obst.shape) < 0.003
        self.obst[flip] = 1 - np.rint(self.obst[flip])
        u = rng.random()
        if u < 0.3:
            pass                                   # no move: collision branch
        elif u < 0.45:
            step_px = 1.5                          # a short move, still a collision
        else:
            step_px = 5.0                          # a 25 cm step
        if u >= 0.3:
            self.r = float(np.clip(self.r + step_px * math.sin(math.radians(self.o)),
                                   self.gx1 + 2, self.gx2 - 3))
            self.c = float(np.clip(self.c + step_px * math.cos(math.radians(self.o)),
                                   self.gy1 + 2, self.gy2 - 3))
        if rng.random() < 0.4:
            self.o = (self.o + float(rng.choice([-30.0, 30.0]))) % 360.0
        pose = np.array([self.c * self.res / 100.0, self.r * self.res / 100.0, self.o,
                         self.gx1, self.gx2, self.gy1, self.gy2], dtype=np.float64)
        return {'obstacle': self.obst.copy(), 'exp_pred': np.ones_like(self.obst),
                'pose_pred': pose, 'goal': self.goal.copy(),
                'found_goal': int(found_goal), 'goal_name': goal_name}


def same_opt(a, b):
    return (a is None and b is None) or (a is not None and b is not None and a == b)


def compare_state(ref, new, action_ref, action_new):
    """Names of the planner state fields that differ between the two helpers."""
    bad = []
    if action_ref != action_new:
        bad.append('action')
    if not np.array_equal(np.asarray(ref.stg, dtype=np.float64),
                          np.asarray(new.stg, dtype=np.float64)):
        bad.append('stg')
    for name in ('collision_map', 'visited_vis'):
        if not np.array_equal(getattr(ref, name), getattr(new, name)):
            bad.append(name)
    for name in ('col_width', 'prev_blocked', '_previous_action', 'last_action',
                 'last_collided', 'last_start'):
        if getattr(ref, name) != getattr(new, name):
            bad.append(name)
    for name in ('last_loc', 'curr_loc'):
        if not np.array_equal(np.asarray(getattr(ref, name), dtype=np.float64),
                              np.asarray(getattr(new, name), dtype=np.float64)):
            bad.append(name)
    if not same_opt(ref._planner_band_hint, new._planner_band_hint):
        bad.append('_planner_band_hint')
    a, b = ref.last_fmm_dist, new.last_fmm_dist
    if not ((a is None and b is None) or
            (a is not None and b is not None and a.dtype == b.dtype and np.array_equal(a, b))):
        bad.append('last_fmm_dist')
    if ref.last_fmm_start != new.last_fmm_start or ref.last_fmm_window != new.last_fmm_window:
        bad.append('last_fmm_start/window')
    return bad


def run_sequence(local, band, far, point, goal_name, steps, pool=None, perturb=False):
    """Reference and current helper on the same inputs. With `pool`, the
    current helper prefetches every step; with `perturb`, the inputs or the
    state change after the prefetch on some steps (both helpers see the
    change). Returns (n_steps, n_differing_steps, prefetch_stats)."""
    args = make_args(local, band, far)
    ref = make_helper(args, point, goal_name)
    new = make_helper(args, point, goal_name)
    walk = Walk(local)
    n_bad = 0
    found_goal = 0
    for t in range(steps):
        if rng.random() < 0.25:
            found_goal = 1 - found_goal
        pin = walk.step(found_goal, goal_name)
        if pool is not None:
            new.prefetch_planner_fmm(pin, pool, 2)       # the call goar_env makes
            if perturb and t % 3 == 1:
                r, c = int(rng.integers(0, local - 12)), int(rng.integers(0, local - 12))
                pin['obstacle'][r:r + 12, c:c + 12] = 1.0
            if perturb and t % 3 == 2:
                la = 1 if new.last_action != 1 else 2
                ref.last_action = new.last_action = la
        a_ref = ref_plan_act(ref, pin)
        a_new = new.plan_act(pin)['action']
        bad = compare_state(ref, new, a_ref, a_new)
        if bad:
            n_bad += 1
            if n_bad <= 3:
                print('  step %d differs in %s (local=%d band=%s far=%s point=%s %s)'
                      % (t, bad, local, band, far, point, goal_name))
        # arrival_sync_forward: the env tells the navigator it moved forward
        if rng.random() < 0.4:
            for h in (ref, new):
                h.last_action = 1
                h._previous_action = 1
    return steps, n_bad, dict(new.prefetch_stats)


# ---------------------------------------------------------------------------
# 1. plan/state equality, without and with the prefetch
# ---------------------------------------------------------------------------

pool = shared_pool(3)
# Count the waits on a prefetched field, the way the timing harness wraps it.
WAITS = [0]
_wait = Agent_Helper._wait_prefetch


def _counted_wait(self, pool_, slot):
    WAITS[0] += 1
    return _wait(self, pool_, slot)


Agent_Helper._wait_prefetch = _counted_wait
t0 = time.time()
configs = [(band, far, point, name)
           for band in (False, True) for far in (False, True)
           for point in (False, True) for name in ('toilet', 'chair')]
tot = bad_no = bad_pf = 0
hits = misses = none = errs = 0
for band, far, point, name in configs:
    n, b, _ = run_sequence(120, band, far, point, name, N_STEPS)
    tot += n
    bad_no += b
    n, b, st = run_sequence(120, band, far, point, name, N_STEPS, pool=pool)
    bad_pf += b
    hits += st['hit']
    misses += st['miss']
    none += st['none']
    errs += st['error']
print('1a. 120x120, %d configs x %d steps: without prefetch %d/%d steps differ; '
      'with prefetch %d/%d differ, prefetch hit %d miss %d none %d error %d (%.1f s)'
      % (len(configs), N_STEPS, bad_no, tot, bad_pf, tot, hits, misses, none, errs,
         time.time() - t0))
check('1a plan equality without prefetch', bad_no == 0)
check('1a plan equality with prefetch', bad_pf == 0)
check('1a prefetch hit on every step', hits == tot and misses == 0 and none == 0 and errs == 0)
check('1a every hit waits through _wait_prefetch', WAITS[0] == hits)

t0 = time.time()
big_steps = max(3, N_STEPS // 6)
tot = bad_pf = hits = 0
for band, far, point, name in [(True, False, True, 'chair'), (False, True, False, 'toilet')]:
    n, b, st = run_sequence(480, band, far, point, name, big_steps, pool=pool)
    tot += n
    bad_pf += b
    hits += st['hit']
print('1b. 480x480, 2 configs x %d steps with prefetch: %d/%d steps differ, %d hits (%.1f s)'
      % (big_steps, bad_pf, tot, hits, time.time() - t0))
check('1b 480x480 plan equality with prefetch', bad_pf == 0 and hits == tot)

# ---------------------------------------------------------------------------
# 3. misses when the state changes between the prefetch and the plan
# ---------------------------------------------------------------------------

tot = bad_pf = hits = misses = 0
for band in (False, True):
    n, b, st = run_sequence(120, band, False, True, 'chair', N_STEPS, pool=pool, perturb=True)
    tot += n
    bad_pf += b
    hits += st['hit']
    misses += st['miss']
print('3. perturbed sequences, %d steps: %d differ, prefetch hit %d miss %d'
      % (tot, bad_pf, hits, misses))
check('3 perturbed plans equal the reference', bad_pf == 0)
check('3 perturbation causes misses', misses > 0 and hits + misses == tot)

# a prefetch nobody planned on is dropped by reset()
args = make_args(120)
h = make_helper(args, True, 'chair')
h.prefetch_planner_fmm(Walk(120).step(0, 'chair'), pool, 2)
check('reset drops the prefetch (pending before)', h._prefetch is not None and pool.pending(2))
h.reset()
check('reset drops the prefetch', h._prefetch is None)
pool.submit(2, 'field', np.ones((5, 5), bool), np.eye(5, dtype=bool), None, None, False)
check('the dropped result is discarded at the next submit', pool.result(2)[0].shape == (5, 5))

# ---------------------------------------------------------------------------
# Time of the prefetch input construction (no helper: a recording pool)
# ---------------------------------------------------------------------------

class RecordingPool:
    def __init__(self):
        self.jobs = []

    def submit(self, slot, kind, *args, **kwargs):
        self.jobs.append((slot, kind, args, kwargs))


rec = RecordingPool()
h = make_helper(make_args(480, band=True), True, 'chair')
walk = Walk(480)
h.last_action = 1
times = []
for _ in range(20):
    pin = walk.step(1, 'chair')
    t0 = time.perf_counter()
    h.prefetch_planner_fmm(pin, rec, slot=1)
    times.append(time.perf_counter() - t0)
    h._prefetch = None
print('timing: prefetch input construction on 480x480: median %.2f ms, mean %.2f ms, max %.2f ms'
      % (1e3 * np.median(times), 1e3 * np.mean(times), 1e3 * np.max(times)))
check('prefetch sends bool arrays of the padded size',
      all(j[2][0].dtype == bool and j[2][0].shape == (482, 482) and j[2][1].dtype == bool
          for j in rec.jobs))

# ---------------------------------------------------------------------------
# 2. pool jobs against in-process calls
# ---------------------------------------------------------------------------

n = bad = n_band_used = 0
for trial in range(6):
    size = int([60, 122, 200][trial % 3])
    trav = ~(room_map(size, size) > 0.5)
    trav = fast_morph.binary_dilation(~trav, skimage.morphology.disk(2)) != True
    goal = np.zeros((size, size), bool)
    gr, gc = int(rng.integers(2, size - 2)), int(rng.integers(2, size - 2))
    goal[gr - 1:gr + 2, gc - 1:gc + 2] = True
    near = (int(rng.integers(1, size - 1)), int(rng.integers(1, size - 1)))
    for far in (False, True):
        # full march
        p = FMMPlanner(trav.astype(np.float64), unreachable_far=far)
        d0 = p.set_multi_goal(goal.astype(np.float64), near=near, hint=None)
        pool.submit(0, 'field', trav, goal, near, None, far)
        fd, dn = pool.result(0)
        n += 1
        ok = fd.dtype == p.fmm_dist.dtype and np.array_equal(fd, p.fmm_dist) and same_opt(dn, d0)
        bad += not ok
        pool.submit(1, 'field', trav, goal, None, None, far)
        fd, dn = pool.result(1)
        n += 1
        bad += not (np.array_equal(fd, p.fmm_dist) and dn is None)
        # band march hinted by the distance of the full one (used when finite)
        for hint in (d0, 1.0, 1e9):
            p2 = FMMPlanner(trav.astype(np.float64), unreachable_far=far)
            d2 = p2.set_multi_goal(goal.astype(np.float64), near=near, hint=hint)
            pool.submit(1, 'field', trav, goal, near, hint, far)
            fd, dn = pool.result(1)
            n += 1
            ok = fd.dtype == p2.fmm_dist.dtype and np.array_equal(fd, p2.fmm_dist) and same_opt(dn, d2)
            bad += not ok
            n_band_used += int(hint is not None and d0 is not None
                               and not np.array_equal(p2.fmm_dist, p.fmm_dist))
print('2a. field job: %d calls, %d differ (%d with a field cut by the band)' % (n, bad, n_band_used))
check('2a field job equals set_multi_goal', bad == 0)

n = bad = n_route = 0
w = shared_worker()
check('shared_worker uses slot 0 of the shared pool', w.pool is pool and w.slot == 0)
selem = skimage.morphology.disk(3)
for seq in range(2):
    H, W = (int(v) for v in rng.integers(80, 160, size=2))
    obst = rng.random((H, W)) < 0.01
    c = int(rng.integers(10, W - 10))
    obst[:, c] = True
    obst[int(rng.integers(0, H - 15)):, c][:int(rng.integers(0, 15))] = False
    goal = np.zeros((H, W))
    goal[int(rng.integers(0, H)), int(rng.integers(0, W))] = 1
    expl = (rng.random((H, W)) < 0.8).astype(np.float32)
    band_a, band_b = {}, {}
    r, cc = int(rng.integers(0, H)), int(rng.integers(0, W))
    for step in range(6):
        obst[rng.random((H, W)) < 0.002] ^= True
        r = int(np.clip(r + rng.integers(-3, 4), 0, H - 1))
        cc = int(np.clip(cc + rng.integers(-3, 4), 0, W - 1))
        coll = (rng.random((H, W)) < 0.001).astype(float)
        vis = np.zeros((H, W))
        vis[r, cc] = 1
        a = (obst.copy(), expl, (r, cc), goal, coll, vis, selem)
        kw = dict(pessimistic=False, return_route=True)
        want = path_corridor_mask(*a, fmm_band=band_a, **kw)
        if step == 2:                                     # a result left uncollected
            w.submit(*a, fmm_band={}, **kw)
        w.submit(*a, fmm_band=band_b, **kw)
        got = w.result(band_b)
        n += 1
        n_route += bool(want[1])
        ok = (repr(band_a) == repr(band_b) and type(want) == type(got)
              and ((want[0] is None and got[0] is None) or
                   (want[0] is not None and got[0] is not None and np.array_equal(want[0], got[0])
                    and want[0].dtype == got[0].dtype))
              and list(want[1]) == list(got[1]))
        bad += not ok
print('2b. corridor job: %d calls, %d differ (%d with a route)' % (n, bad, n_route))
check('2b corridor job equals path_corridor_mask', bad == 0)

# pool mechanics: pending flags, a dropped result, errors, a closed pool, a fork
trav6 = np.ones((6, 6), bool)
trav6[0, 5] = False                                           # one unreachable cell
pool.submit(1, 'field', trav6, np.eye(6, dtype=bool), None, None, False)
check('pending after submit', pool.pending(1) and not pool.pending(0))
pool.submit(1, 'field', trav6, np.eye(6, dtype=bool), None, None, True)
fd, _ = pool.result(1)
check('an uncollected result is dropped at the next submit',
      float(fd[0, 5]) == 36.0 and not pool.pending(1))
try:
    pool.submit(1, 'no_such_job', 1)
    pool.result(1)
    check('job error surfaces', False)
except RuntimeError:
    check('job error surfaces', True)
try:
    pool.result(1)
    check('result without a job raises', False)
except RuntimeError:
    check('result without a job raises', True)
check('shared_pool grows', len(shared_pool(4)) == 4 and shared_pool(1) is pool)
pid = os.fork()
if pid == 0:
    child = shared_pool(1)
    ok = child is not pool and child._pid == os.getpid()
    child.submit(0, 'field', np.ones((4, 4), bool), np.eye(4, dtype=bool), None, None, False)
    ok = ok and child.result(0)[0].shape == (4, 4)
    child.close()
    os._exit(0 if ok else 1)
_, status = os.waitpid(pid, 0)
check('a forked child gets its own pool', os.WEXITSTATUS(status) == 0)
check('the parent pool survives the child', pool.pending(0) is False and all(h.alive() for h in pool._slots))
p2 = Pool(1)
p2.close()
try:
    p2.submit(0, 'field', np.ones((4, 4), bool), np.eye(4, dtype=bool), None, None, False)
    check('closed pool raises', False)
except RuntimeError:
    check('closed pool raises', True)
drop_shared_pool()
check('drop closes the pool', pool.closed and all(not h.alive() for h in pool._slots))

# ---------------------------------------------------------------------------
# 4. depth preprocessing and the point-mode state array
# ---------------------------------------------------------------------------

h = make_helper(make_args(120), True, 'chair')
n = bad = 0
for trial in range(6):
    depth = rng.uniform(0.0, 1.2, size=(480, 640, 1)).astype(np.float32)
    depth[rng.random(depth.shape) < 0.05] = 0.0
    cols = {0: 0.0, 1: 0.5, 2: 0.9, 3: 0.95, 4: 1.0}
    for c, frac in cols.items():
        col = rng.uniform(0.01, 0.98, size=480).astype(np.float32)
        k = int(round(frac * 480))
        col[rng.permutation(480)[:k]] = 0.0
        depth[:, c, 0] = col
    depth[:, 5, 0] = 0.0                                      # all zeros
    col = np.zeros(480, np.float32)                          # 95 percent zeros, valid above 0.99
    col[rng.permutation(480)[:24]] = rng.uniform(0.995, 1.1, size=24).astype(np.float32)
    depth[:, 6, 0] = col
    want = h._preprocess_depth_ref(depth.copy(), 0.5, 5.0)
    got = h._preprocess_depth(depth.copy(), 0.5, 5.0)
    n += 1
    bad += not (want.dtype == got.dtype and want.shape == got.shape and np.array_equal(want, got))
    # a float64 image keeps its dtype too
    want = h._preprocess_depth_ref(depth.astype(np.float64), 0.5, 5.0)
    got = h._preprocess_depth(depth.astype(np.float64), 0.5, 5.0)
    n += 1
    bad += not (want.dtype == got.dtype and np.array_equal(want, got))
print('4a. depth preprocessing: %d images, %d differ' % (n, bad))
check('4a depth equals the column loop', bad == 0)
check('4a depth dtype float32', got.dtype == np.float64 and
      h._preprocess_depth(depth, 0.5, 5.0).dtype == np.float32)

# the point-mode state: the full-size allocation subsampled, as a reference
args = h.args
rgb = rng.integers(0, 256, size=(480, 640, 3)).astype(np.uint8)
depth = rng.uniform(0.0, 1.0, size=(480, 640, 1)).astype(np.float32)
got = h._preprocess_obs(rgb, depth, {})
ds = args.env_frame_width // args.frame_width
sem = np.zeros((480, 640, args.num_sem_categories), dtype=np.float32)
d = h._preprocess_depth_ref(depth, args.min_depth, args.max_depth)
rgb_s = np.asarray(h.res(rgb.astype(np.uint8)))
d = d[ds // 2::ds, ds // 2::ds]
sem = sem[ds // 2::ds, ds // 2::ds]
want = np.concatenate((rgb_s, np.expand_dims(d, axis=2), sem), axis=2).transpose(2, 0, 1)
print('4b. point-mode state: shape %s dtype %s' % (got.shape, got.dtype))
check('4b point-mode state equals the full-size allocation',
      got.shape == want.shape and got.dtype == want.dtype and np.array_equal(got, want))
h.point_goal_mode = False
h.args.use_gt_seg = 1
h.goal_cat = 0
got2 = h._preprocess_obs(rgb, depth, {'goalseg': np.zeros((480, 640), np.float32)})
check('4b object-mode state has the same shape', got2.shape == got.shape and np.array_equal(got2, want))

print()
if failures:
    print('FAILED: %d check(s): %s' % (len(failures), failures))
    sys.exit(1)
print('all checks passed')
