"""Single Gymnasium env wrapper for GOAR (Goal-Oriented Adaptive Resolution) RL.

GOAREnv  - configurable obs strategy + weighted reward.

Observation strategy is chosen via cfg.obs.kind:
    full     -> build_block_obs        (top-N/2 score + bottom-N/2 score)
    nearest  -> build_block_obs_nearest (N super-blocks nearest to robot)

The goal (cfg.goal_mode): 'point' resolves ONE target per episode in reset() —
world position + map pixel from the same point (rl/goal_resolve.py) — and that
single point drives the planner, the STOP decision, success/SPL and the distance
reward. 'semantic' leaves the goal to PEANUT's object detection and measures with
habitat's distance_to_goal. Nothing else in the codebase defines a goal.

Point goal: success is one ground-truth check, run after every action: is the
robot within cfg.success_distance of the target point, measured straight-line
between two habitat sim positions? Nothing about the agent's map, pose estimate
or STOP decision enters into it — the agent's own STOP is overridden to FORWARD
so it keeps going until it arrives or runs out of steps. `min_distance_to_goal`
records the closest approach, so a near miss is visible.

Object goal: the Habitat challenge rule, untouched. The agent's STOP goes through
to habitat and ends the episode; habitat's own SUCCESS / SPL measures score it
(STOP called within TASK.SUCCESS.SUCCESS_DISTANCE of a goal view point).
point_challenge_rule=true applies the same rule to a point goal (the PointNav
challenge: STOP within TASK.SUCCESS.SUCCESS_DISTANCE, geodesic, of the point).

Reward is a weighted sum of named terms; weights live in configs/reward/*.yaml:
    w_dist  * dist_progress    (prev_dist - cur_dist) / init_dist
    w_fmm   * fmm_value        -mean FMM distance (m), task signal
    w_dtg   * -goal_distance (m)
    w_over  * -over            over   = max(0, used - budget) / budget
    w_slack *  slack           slack  = max(0, budget - used) / budget
    w_recov *  over_recov      rewards MERGE/KEEP when over budget
    w_fine  *  frac_split      fraction of valid blocks that received SPLIT
    w_split_all * frac_split   sanity-check alias

To add a new obs strategy: extend obs_builders.py and add a branch in _build_obs.
"""
from __future__ import annotations

import os
import time
import zlib

import numpy as np
import gymnasium as gym
from gymnasium import spaces

from sharp.class_levels import GLOBAL_MAP_BASE_RES_CM, LEVEL_SHIFTS
from sharp.agent.py_mapadapt.memory_tracker import EpisodeMemoryTracker, set_memory_tracker
from sharp.agent.py_mapadapt.peanut_adapter import reset_timers, get_timers
from sharp.rl.obs_builders import (
    build_block_obs, build_block_obs_nearest, build_block_obs_nearest_levels,
    build_block_obs_multilevel, get_obs_feature_names,
)
from sharp.rl.goal_resolve import resolve_point_goal
from sharp.slam.pose_source import Twc_from_habitat, depth_to_mm, interp_pose, metres_to_mm
from sharp.rl.rewards import fmm_reward
from sharp.rl.rl_policy_ppo import SPLIT, KEEP, MERGE
from sharp.rl import threshold_action as _thr


def _planned_path_len(obstacle_win, start, goal_win, collision_win, visited_win, selem,
                      hint=None):
    """FMM path length (pixels) from `start` to `goal_win` on `obstacle_win`.

    Mirrors the traversible construction in agent_helper._get_stg (dilate obstacle
    with `selem`; force collision cells blocked, visited cells free; clear a 3x3
    around the robot; pad a 1-border) so the number is comparable to the planner's
    own FMM. Used to measure the WITHIN-STEP change in planned route length caused
    by SPLIT/MERGE (run before vs after _apply_actions with the same goal/start).
    Returns the distance, or inf if the goal is unreachable, or nan on failure.
    With `hint`, a guess of the distance, the FMM marches only out to the hint
    plus a margin and falls back to the full march when the robot lies outside
    that band (FMMPlanner.set_multi_goal); the returned number is the same.
    Keep in sync with _get_stg if its traversible logic changes.
    """
    import skimage.morphology as _morph
    from sharp.agent.utils import morphology as _fm
    from sharp.agent.utils.fmm_planner import FMMPlanner
    try:
        trav = _fm.binary_dilation(obstacle_win.astype(bool), selem) != True
        trav[collision_win == 1] = 0
        trav[visited_win == 1] = 1
        sr, sc = int(start[0]), int(start[1])
        trav[max(0, sr - 1):sr + 2, max(0, sc - 1):sc + 2] = 1

        def _addb(mat, value):
            h, w = mat.shape
            out = np.zeros((h + 2, w + 2)) + value
            out[1:h + 1, 1:w + 1] = mat
            return out

        trav = _addb(trav.astype(np.float64), 1)
        g = _addb(np.asarray(goal_win, dtype=np.float64), 0)
        g = _fm.binary_dilation(g, _morph.disk(2)) != True
        g = 1.0 - g * 1.0
        planner = FMMPlanner(trav)
        r, c = sr + 1, sc + 1
        if hint is not None and np.isfinite(hint):
            planner.set_multi_goal(g, near=(r, c), hint=hint)
        else:
            planner.set_multi_goal(g)
        fd = planner.fmm_dist
        if fd is None or not (0 <= r < fd.shape[0] and 0 <= c < fd.shape[1]):
            return float('nan')
        d = float(fd[r, c])
        return d if d < float(fd.max()) - 0.5 else float('inf')
    except Exception:
        return float('nan')


_OBS_BUILDERS = {
    'full':       build_block_obs,
    'nearest':    build_block_obs_nearest,
    # Like 'nearest' but each block also carries its 3-way resolution
    # composition [frac_fine, frac_medium, frac_coarse] (9 features total).
    'nearest_levels': build_block_obs_nearest_levels,
    # 'memory_scalar' uses build_block_obs_nearest internally for block selection
    # but returns only a 1-D obs (current map byte size). Matches SplitSanityEnv
    # from the "working dummy policy" sanity check.
    'memory_scalar': None,
    # 'multilevel' selects up to n_fine L0 + n_medium L1 + n_coarse L2 voxels
    # nearest to the robot and returns per-voxel features for all three levels.
    'multilevel': None,
}


def _proc_rss_mb() -> float:
    """Resident memory of this process (MB), from /proc; nan where unavailable."""
    try:
        with open('/proc/self/statm') as f:
            return int(f.read().split()[1]) * os.sysconf('SC_PAGE_SIZE') / 1e6
    except Exception:
        return float('nan')


def _quat_xyzw(q) -> np.ndarray:
    """A habitat agent rotation (np.quaternion) in coefficient order [x, y, z, w]."""
    return np.array([q.x, q.y, q.z, q.w], dtype=np.float64)


def _pin_single_episode(hab_env, episode) -> None:
    """Force hab_env.reset() to always replay this exact episode."""
    from habitat.core.dataset import EpisodeIterator
    hab_env._dataset.episodes = [episode]
    hab_env._episode_iterator = EpisodeIterator(
        [episode],
        cycle=True,
        shuffle=False,
        group_by_scene=False,
        max_scene_repeat_episodes=-1,
        max_scene_repeat_steps=-1,
    )


def _pin_episode_pool(hab_env, episodes, shuffle: bool = True) -> None:
    """Restrict hab_env.reset() to cycle through exactly this fixed pool of
    episodes (one full pass, then reshuffled) instead of the whole val split.
    Installed ONCE (unlike _pin_single_episode, which is re-applied every
    reset()) — habitat's own EpisodeIterator advances/reshuffles internally on
    every subsequent hab_env.reset() call, so no per-reset re-pinning needed."""
    from habitat.core.dataset import EpisodeIterator
    episodes = list(episodes)
    hab_env._dataset.episodes = episodes
    hab_env._episode_iterator = EpisodeIterator(
        episodes,
        cycle=True,
        shuffle=shuffle,
        group_by_scene=False,
        max_scene_repeat_episodes=-1,
        max_scene_repeat_steps=-1,
    )


class GOAREnv(gym.Env):
    """Block-feature obs + weighted reward.

    Obs:    {block_feats (N,6), budget_chan (2,), valid_mask (N,)}
    Action: MultiDiscrete([3]*N) - per-block {SPLIT=0, KEEP=1, MERGE=2}
    """

    metadata = {'render_modes': []}

    def __init__(
        self,
        hab_env,
        nav_agent,
        cfg,
        episode=None,
        episode_pool=None,               # list of episodes: cycle through this fixed
                                          # pool (reshuffled every full pass) instead
                                          # of replaying a single pinned episode. Takes
                                          # priority over `episode` when set. Installed
                                          # ONCE here (habitat's own EpisodeIterator
                                          # advances on every subsequent hab_env.reset()).
        budget_bytes: float = 0.0,
    ) -> None:
        super().__init__()
        self._hab_env   = hab_env
        self._nav_agent = nav_agent
        self._episode   = episode
        self._episode_pool = episode_pool
        if episode_pool is not None:
            self._episode = None   # pool takes priority; reset() must not re-pin a single ep
            _pin_episode_pool(hab_env, episode_pool,
                              shuffle=bool(getattr(cfg, 'shuffle_episodes', True)))

        # The goal. 'point' resolves one target per episode in reset() (world
        # position + the map pixel the planner routes to, both from the same
        # point); 'semantic' leaves the goal to PEANUT's own object detection and
        # measures distance with habitat's distance_to_goal.
        self._goal_mode    = str(getattr(cfg, 'goal_mode', 'semantic'))
        self._success_dist = float(getattr(cfg, 'success_distance', 0.3))
        self._map_size_cm  = float(cfg.map_size_cm)
        self._goal_row     = -1
        self._goal_col     = -1
        self._target_world_pos = None
        self._use_pt_goal  = False
        self._budget       = float(budget_bytes)
        # Per-episode budget randomization: if a non-empty discrete set is given,
        # reset() samples self._budget from it each episode so the policy
        # generalizes across memory regimes instead of overfitting one budget.
        # Empty list → fixed budget (budget_bytes above).
        _bset = getattr(cfg, 'budget_choices_bytes', None) or []
        self._budget_choices = [float(b) for b in _bset]
        # Dedicated RNG for that draw
        self._seed = int(getattr(cfg, 'seed', 0) or 0)
        self._budget_rng = np.random.default_rng(self._seed)
        # Start perturbation (training only): every reset moves the start pose
        # to a navigable point near the episode's own start, see _perturb_start.
        self._perturb_radius   = float(getattr(cfg, 'start_perturb_radius_m', 0.0) or 0.0)
        self._perturb_floor    = float(getattr(cfg, 'start_perturb_floor_m', 0.3))
        self._perturb_clear    = float(getattr(cfg, 'start_perturb_clearance_m', 0.3))
        self._perturb_min_goal = float(getattr(cfg, 'start_perturb_min_goal_m', 1.0))
        self._perturb_goal_rat = float(getattr(cfg, 'start_perturb_goal_ratio', 0.3))
        self._perturb_yaw      = bool(getattr(cfg, 'start_perturb_random_yaw', True))
        self._perturb_tries    = int(getattr(cfg, 'start_perturb_tries', 20))
        self._perturb_per_ep   = bool(getattr(cfg, 'start_perturb_per_episode', False))
        self._perturb_rng = np.random.default_rng([self._seed, 0, 7])
        self._base_starts: dict = {}      # episode key -> (position, rotation, goal dist)
        self._start_shift_m = 0.0

        self._n_blocks      = int(cfg.num_blocks)
        self._cam_height_cm = float(cfg.camera_height) * 100.0
        self._map_res_cm    = float(cfg.map_resolution)
        self._block_group_shift = int(getattr(cfg, 'block_group_shift', 0))
        self._max_ep_steps  = int(getattr(cfg, 'max_episode_length', 10_000))
        # max_episode_length is THE step cap. The nav agent keeps its own counter
        # (peanut_agent.update_maps -> args.timestep_limit) which, at the config
        # defaults (499 vs 500), would end the episode one step earlier than ours
        # — two caps one step apart, so which one "timed out" an episode depended
        # on the launcher. Push the agent's past ours so it can never bind first.
        nav_agent.args.timestep_limit = max(
            int(nav_agent.args.timestep_limit), self._max_ep_steps + 1)

        # Column-block mode: restrict super-blocks to 2D (x,y) columns inside the
        # influential BEV obstacle band [bev_z_lo_cm, bev_z_hi_cm] — the only
        # heights the planner's obstacle projection uses. Set once here so every
        # super_block_membership() call (obs, scoring, apply) sees columns.
        self._column_blocks = bool(getattr(cfg, 'column_blocks', False))
        self._bev_z_lo_cm = float(getattr(cfg, 'bev_z_lo_cm', 25.0) or 25.0)
        _zhi = getattr(cfg, 'bev_z_hi_cm', None)
        self._bev_z_hi_cm = float(_zhi) if _zhi is not None else (self._cam_height_cm + 1.0)
        from sharp.rl.obs_builders import set_column_mode
        set_column_mode(self._column_blocks, self._bev_z_lo_cm, self._bev_z_hi_cm)
        # Hovering agent (rl/drone_mode.py): the scene mesh replaces the navmesh
        # and the band follows the flight height. None keeps the ground robot.
        from sharp.rl.drone_mode import DroneMode
        self._drone = DroneMode.from_cfg(cfg)
        if self._drone is not None:
            self._bev_z_lo_cm, self._bev_z_hi_cm = self._drone.band_cm()
            set_column_mode(self._column_blocks, self._bev_z_lo_cm, self._bev_z_hi_cm)

        # Dual-path block score (read from cfg here, NOT self._nav_agent.args,
        # which does not carry these keys → the override was being ignored).
        self._score_mode        = str(getattr(cfg, 'score_mode', '') or '')
        self._dualpath_lambda   = float(getattr(cfg, 'dualpath_lambda', 0.1))
        self._dualpath_conf_tau = float(getattr(cfg, 'dualpath_conf_tau', 0.7))
        self._dualpath_cost_w   = float(getattr(cfg, 'dualpath_cost_w', 0.5))   # combined = task*(1-w*impact)
        # When False, drop the memory_impact term entirely: combined = task (the
        # pure path-fidelity score, no memory-cost modulation). Use to isolate the
        # task signal or when memory is not the binding constraint.
        self._dualpath_use_memimpact = bool(getattr(cfg, 'dualpath_use_memimpact', True))
        # Budget-gated memory cost (only with dualpath + use_memimpact). When on,
        # the memory-cost term is scaled by how FULL the map is relative to the
        # budget: fill_gate = clip((used/budget)/fill_ref, 0, 1). So the same block
        # is penalised heavily when near/over budget (→ the policy MERGEs to fit)
        # and barely at all when memory is plentiful (→ keeps resolution). This is
        # what makes the learned cut budget-ADAPTIVE: combined depends on the
        # budget, not just the obs. Off by default → combined is
        # task*(1-w*imp_n).
        self._dualpath_budget_gate = bool(getattr(cfg, 'dualpath_budget_gate', False))
        self._dualpath_fill_ref    = float(getattr(cfg, 'dualpath_fill_ref', 0.8) or 0.8)
        # Gate shape. True (default): clip to [0,1] — bounded cost, saturates at
        # full (right for TRAINING). False: linear (used/budget), unbounded above
        # — so a 4MB budget weighs the cost ~2x an 8MB one on the same map, giving
        # graded, monotone differences across budgets (right for VISUALISATION).
        self._dualpath_gate_clip   = bool(getattr(cfg, 'dualpath_gate_clip', True))

        # Pruning cache: rolling free-sample buffer size (replayed against SPLIT
        # children) and the prune confidence threshold.
        self._split_replay_buffer_size = int(getattr(cfg, 'split_replay_buffer_size', 0))
        self._prune_conf_threshold = float(getattr(cfg, 'prune_conf_threshold', 0.5))

        # Action space: 'per_block' (MultiDiscrete([3]*N)) or 'threshold' (cut
        # points applied to all occupied super-blocks, on a flat summary obs).
        self._action_mode = str(getattr(cfg, 'action_mode', 'per_block'))
        self._th_scores       = None        # per-block scores for threshold apply
        self._th_shortcut     = None        # per-block raw task value (for floor + logging)
        self._th_comp         = None        # per-block level composition (K,3) for logging
        self._th_onpath       = None        # per-block route-corridor mask (K,) bool
        self._th_task         = None        # dualpath task value (route closeness), per block
        self._th_memimpact    = None        # predicted split memory impact (norm), per block
        self._th_combined     = None        # value/cost = task / memory_impact (norm), per block
        self._th_nvox         = None        # per-block per-level voxel counts (K,3), cost model
        self._last_thresholds = (0.0, 1.0)
        # Cut on value-per-byte (s_i / split cost) instead of the raw score. The
        # per-step allocation is a knapsack, whose optimal threshold is on the
        # density, not the value — see sharp/rl/README.md §3/§8 and
        # threshold_action.score_per_byte. Changes the score axis for EVERYTHING
        # that cuts on it (the PPO policy included), not just budget_cut.
        self._score_per_byte  = bool(getattr(cfg, 'score_per_byte', False))
        # On-path merge floor: never MERGE a super-block whose task value
        # (shortcut) is >= this, regardless of the learned merge band c1. 0 (or
        # <0) disables it — the policy's threshold alone decides. Protects the
        # route to the goal structurally; pair with action_mode=threshold.
        self._onpath_merge_tau = float(getattr(cfg, 'onpath_merge_tau', 0.0))
        # Preventive route-corridor protection: never MERGE a super-block whose
        # footprint lies on the planned route to the goal, decided BEFORE the merge
        # on a PESSIMISTIC (known-free-only) FMM so the corridor follows the real
        # doorway, not an optimistic phantom shortcut through unobserved space.
        # Catches the chokepoint the `shortcut` feature misses (shortcut≈0 on a
        # straight doorway). Logged per-block as `on_path`. See rl/path_corridor.py.
        self._protect_path_corridor = bool(getattr(cfg, 'protect_path_corridor', False))
        self._corridor_pessimistic  = bool(getattr(cfg, 'corridor_pessimistic', True))
        # Compute the route corridor (the on_path mask) over the OPTIMISTIC obstacle
        # map — obstacle cells with conf < dualpath_conf_tau dropped — so the corridor
        # follows the shortcut the map could expose once contested/over-thick
        # chokepoints clear, rather than the route on the currently-observed map.
        # Affects every consumer of _th_onpath (route-in-score and the MERGE veto).
        self._onpath_optimistic = bool(getattr(cfg, 'onpath_optimistic', True))
        # Route-in-score: fold route-corridor membership INTO the threshold score
        # (score = w*on_path + (1-w)*coarseness) so the policy can LEARN to keep the
        # corridor and merge off-path instead of relying on the hard veto. Uses the
        # SAME corridor mask, as a feature; pair with protect_path_corridor=false to
        # test learned route protection. See rl/threshold_action.block_scores_route.
        self._route_in_score = bool(getattr(cfg, 'route_in_score', False))
        self._route_score_w  = float(getattr(cfg, 'route_score_w', 0.8))
        # Two-axis action (threshold mode). The policy emits two fractions:
        # q_m of the merge list (value / merge_gain ascending) to MERGE and q_s
        # of the split list (value / split_cost descending) to SPLIT. Value is
        # exp(-d / value_scale_cm) with d the distance from the column footprint
        # to the planned route. See threshold_action's two-axis section.
        self._two_axes = (self._action_mode == 'threshold'
                          and bool(getattr(cfg, 'two_axes', False)))
        self._value_scale_cm = float(getattr(cfg, 'value_scale_cm', 100.0) or 100.0)
        # A column counts as on-path when its value says the route is within
        # one L2 cell (20 cm) of the footprint.
        self._onpath_value_tau = float(np.exp(-20.0 / self._value_scale_cm))
        # Pin every voxel outside the height band at L2 on insert, and hand
        # the grid a per-point priority so a cut frame drops out-of-band and
        # low-value voxels first. Column mode only.
        self._pin_out_of_band = bool(getattr(cfg, 'pin_out_of_band', False))
        # Object goal: a column whose footprint holds the goal category on the
        # 2D semantic map gets value 1 and leaves the merge list, so the
        # evidence PEANUT's STOP test needs is never coarsened away.
        self._protect_goal_class = bool(getattr(cfg, 'protect_goal_class', False))
        # The admission half alone: a cut frame writes its goal-category
        # points first, but goal columns stay on the merge list.
        self._protect_goal_class_admit = bool(getattr(cfg, 'protect_goal_class_admit', False))
        # The value half alone: goal columns get value 1 but keep their merge_gain.
        self._goal_class_value = bool(getattr(cfg, 'goal_class_value', False))
        # Object goal: append found_goal, the fraction of columns holding the
        # goal category and the goal-class share of the last step's refused
        # voxels to the two-axis obs (threshold_action.AXES_OBS_GOAL_NAMES).
        self._obs_goal_feats = bool(getattr(cfg, 'obs_goal_feats', False))
        # Shared map fixes, applied to every controller alike (see
        # configs/rl/default.yaml): class-aware pruning, split hit counts, and
        # the room apply_block_actions leaves for the step's own frame, as a
        # multiple of the EMA of voxels admitted per step.
        self._prune_keep_semantic = bool(getattr(cfg, 'prune_keep_semantic', False))
        self._split_keep_hits     = bool(getattr(cfg, 'split_keep_hits', False))
        self._frame_reserve_mult  = float(getattr(cfg, 'frame_reserve_mult', 0.0) or 0.0)
        # Point goal scored like the PointNav challenge: the agent's STOP goes
        # through and habitat's own SUCCESS / SPL decide (STOP within
        # TASK.SUCCESS.SUCCESS_DISTANCE, geodesic). Off: the arrival rule below.
        self._point_challenge = bool(getattr(cfg, 'point_challenge_rule', False))
        # Where the agent's pose comes from. 'gt': habitat's GPS+compass (with the
        # pose_noise_* drift on top when set). 'slam': a SLAM package fed the
        # RGB-D stream (sharp/slam); its estimate reaches the agent as
        # raw_obs['est_pose']. Scoring is ground truth either way.
        self._pose_src = None
        pose_source = str(getattr(cfg, 'pose_source', 'gt') or 'gt')
        if pose_source == 'slam':
            if float(cfg.pose_noise_xy) > 0 or float(cfg.pose_noise_th) > 0:
                raise ValueError('pose_source=slam replaces the pose; pose_noise_xy / '
                                 'pose_noise_th only apply to pose_source=gt')
            if self._drone is not None or self._perturb_radius > 0:
                # The estimate is planar and starts at the episode's start pose.
                raise ValueError('pose_source=slam supports neither the hovering agent '
                                 'nor start_perturb_radius_m')
            from sharp.slam.client import get_pose_source
            sim_cfg = hab_env._config.SIMULATOR
            self._pose_src = get_pose_source(
                cfg, float(sim_cfg.FORWARD_STEP_SIZE), float(sim_cfg.TURN_ANGLE))
            # Frames the SLAM sees per action: the in-between ones are rendered
            # for it alone (a camera streaming while the robot moves).
            self._slam_substeps = max(1, int(cfg.slam_substeps))
            self._slam_depth_range = (float(cfg.min_depth), float(cfg.max_depth))
            # slam_depth_min / slam_depth_max > 0: the SLAM's depth frames come
            # from the simulator's own depth with that range instead of the
            # agent's depth sensor (min_depth..max_depth).
            lo = float(getattr(cfg, 'slam_depth_min', 0.0) or 0.0)
            hi = float(getattr(cfg, 'slam_depth_max', 0.0) or 0.0)
            self._slam_sim_depth = ((lo if lo > 0 else self._slam_depth_range[0],
                                     hi if hi > 0 else self._slam_depth_range[1])
                                    if lo > 0 or hi > 0 else None)
        elif pose_source != 'gt':
            raise ValueError("pose_source must be 'gt' or 'slam', got %r" % pose_source)
        # Fixed references for the guard observations / reward: new voxels per
        # step (admit_rate_norm) and task value lost per step (r_refuse).
        self._admit_rate_ref = float(getattr(cfg, 'admit_rate_ref', 2000.0) or 2000.0)
        self._refuse_ref     = float(getattr(cfg, 'refuse_ref', 100.0) or 100.0)
        self._ema_alpha      = float(getattr(cfg, 'guard_ema_alpha', 0.05) or 0.05)
        self._w_refuse       = float(getattr(cfg, 'w_refuse', 0.0))
        # Object-goal terms: every refused entry counts (route value or not),
        # a terminal success bonus, and a per-step living cost.
        self._w_refuse_all   = float(getattr(cfg, 'w_refuse_all', 0.0))
        self._refuse_all_ref = float(getattr(cfg, 'refuse_all_ref', 500.0) or 500.0)
        self._w_success      = float(getattr(cfg, 'w_success', 0.0))
        self._w_step         = float(getattr(cfg, 'w_step', 0.0))
        # Object-goal milestones: a one-off bonus when PEANUT first detects the
        # goal, and the route terms zeroed on a step whose goal PEANUT moved.
        self._w_found        = float(getattr(cfg, 'w_found', 0.0))
        self._mask_route_on_goal_switch = bool(getattr(cfg, 'mask_route_on_goal_switch', False))
        self._w_clear        = float(getattr(cfg, 'w_clear', 0.0))
        # Two-axis observation entries zeroed after the vector is built
        # (names from threshold_action.AXES_OBS_NAMES); the input size is kept.
        _mask = list(getattr(cfg, 'axes_obs_mask', None) or [])
        _bad = [n for n in _mask if n not in _thr.AXES_OBS_NAMES]
        if _bad:
            raise ValueError('axes_obs_mask: unknown entries %s (known: %s)'
                             % (_bad, _thr.AXES_OBS_NAMES))
        self._axes_obs_mask_ix = np.array(
            [_thr.AXES_OBS_NAMES.index(n) for n in _mask], dtype=np.int64)
        # Route value field: max over the real route and the optimistic one
        # (low-confidence obstacles dropped), or the real route alone.
        self._value_field_optimistic = bool(getattr(cfg, 'value_field_optimistic', True))
        # Helper processes for the fast-marching work of a step (rl/route_worker.py):
        # slot 0 traces the real route, slot 1 the optimistic route, slot 2 marches
        # the planner's field for the next step. Each helper runs the same
        # function on the same inputs as this process would, so the results are
        # the same; a helper that fails is replaced by in-process computation.
        # 0 keeps everything in this process.
        self._fmm_workers = int(getattr(cfg, 'fmm_workers', 3) or 0)
        self._fmm_pool_obj = None
        # Two axes: run the navigation planner of the next step while the route
        # helpers are still marching (see _early_plan). Off with visualize, since
        # the planner then draws a frame that reads this step's statistics.
        self._plan_in_value_wait = bool(getattr(cfg, 'plan_in_value_wait', False))
        self._early_plan_ok = False     # the frame of this step is in the map, no episode end
        self._early_nav = None          # (planner inputs, action) planned ahead
        self._pre_plan = None           # helper windows as they were before that plan
        # L2-block keyed voxel lists of the map the last observation was built on,
        # handed to apply_block_actions so it does not walk the map again.
        self._l2_membership = None
        # Column value: 'route' (distance to the planned route, the default)
        # or 'radius' (1 within value_radius_m of the robot, else 0), the
        # latter for the fine-near / coarse-far baseline.
        self._value_mode = str(getattr(cfg, 'value_mode', 'route') or 'route')
        if self._value_mode not in ('route', 'radius'):
            raise ValueError("value_mode must be 'route' or 'radius' (got %r)" % self._value_mode)
        self._value_radius_cm = 100.0 * float(getattr(cfg, 'value_radius_m', 0.0) or 0.0)
        # Forget every voxel farther than this from the robot after each frame
        # (0: keep everything). Bounds the map the way a local-window stack does.
        self._forget_radius_cm = 100.0 * float(getattr(cfg, 'forget_radius_m', 0.0) or 0.0)
        self._forgotten_voxels = 0
        self._clear_cap      = float(getattr(cfg, 'clear_cap', 10.0) or 10.0)
        # Approach terms: near = planned route to the long-term goal shorter
        # than approach_dist_m (see _add_frame_terms).
        self._approach_dist_m = float(getattr(cfg, 'approach_dist_m', 2.0))
        self._near_mult       = float(getattr(cfg, 'near_mult', 0.0))
        self._w_headroom      = float(getattr(cfg, 'w_headroom', 0.0))
        # Per-step state of the two-axis path.
        self._ax_value = self._ax_split_cost = self._ax_merge_gain = None
        self._ax_split_pos = self._ax_merge_pos = None
        self._ax_order_s = self._ax_order_m = None
        self._ax_beta = 0.0
        self._ax_cut = {}               # what the last action asked for
        self._last_fracs = (0.0, 0.0)
        self._value_field = None        # full-map route value, last known
        self._route_bands = ({}, {})    # FMM band hints of the real / optimistic route
        self._route_full = None         # planned route cells, full-map pixels
        self._value_field_max = None    # its footprint max-filter, cached
        self._refuse_ema = 0.0
        self._admit_ema = 0.0
        self._frame_ema = 0.0
        self._last_splits_refused_frac = 0.0
        self._last_clear = float('nan')
        self._oob_voxels = 0
        self._n_goal_value_cols = 0
        self._obs_goal = (0.0, 0.0)     # goal_col_frac, goal_refused_frac of the last obs
        self._churn_merged: set = set()
        self._churn_count = 0
        # Memory diagnostic: with mem_trace=true, tracemalloc runs in this
        # worker and every reset() prints the allocation sites that grew most
        # since the previous episode, next to the process RSS.
        self._mem_trace = bool(getattr(cfg, 'mem_trace', False))
        self._mem_trace_alloc = bool(getattr(cfg, 'mem_trace_alloc', False))
        self._mem_trim = bool(getattr(cfg, 'mem_trim', False))
        self._mem_snap = None
        if self._mem_trace and self._mem_trace_alloc:
            import tracemalloc
            tracemalloc.start(15)
        # Budget guardrail (reactive). Read on the fill f = mem_before/budget, i.e.
        # BEFORE this step's action: at f >= guard_f_stop every SPLIT is demoted to
        # KEEP, and at f >= guard_f_panic (must be >= guard_f_stop, it nests inside)
        # the lowest-scoring unprotected blocks are additionally forced to MERGE.
        # Purely reactive: it bounds the fill at which splitting stops, NOT the size
        # of the step, so one allowed step from just under guard_f_stop can still
        # overshoot by whatever its splits cost. 0 disables.
        self._guard_f_stop     = float(getattr(cfg, 'guard_f_stop', 0.0))
        self._guard_f_panic    = float(getattr(cfg, 'guard_f_panic', 0.0))
        self._guard_panic_frac = float(getattr(cfg, 'guard_panic_frac', 0.25))
        # Admission guard (hard). Unlike the reactive pair above, which read a
        # fill fraction and rewrite the action vector, this one lives in the map
        # itself: every new voxel, every free-count entry and every SPLIT is
        # priced against the remaining budget at the moment it would be
        # allocated, and refused if it does not fit. A frame is written until
        # the budget runs out and cut there. MERGE runs before SPLIT so a step
        # can spend what it frees. byte_size() <= memory_budget_bytes therefore
        # holds at every instant, which is what a robot that simply stops
        # writing to a full map would do. See GlobalSparseGrid._admit.
        self._guard_admit = bool(getattr(cfg, 'guard_admit', False))
        # Save per-episode BEV backgrounds (agent occupancy + GT navmesh top-down)
        # for spatial plots of the policy. Rendered at episode end (map +
        # sim still intact) and stashed in telemetry for the logger to write.
        self._save_bev = bool(getattr(cfg, 'save_bev', False))
        # Periodic training video (video_every_steps > 0). The schedule is in GLOBAL
        # env steps, which only the trainer knows, so the trainer arms this worker
        # via arm_video() (VecEnv.env_method) and the worker records its NEXT
        # episode end-to-end, then reports the frame dir through telemetry
        # ('vis_ep_dir') for the trainer to convert to mp4. Rendering is otherwise
        # OFF: the agent was constructed with visualize=3 so the legend/vis buffers
        # exist, but nothing is drawn until armed. Only rank 0 gets here with a
        # renderer at all (see rl/vec_env.make_env).
        self._video_mode  = int(getattr(cfg, 'video_every_steps', 0) or 0) > 0
        self._video_armed = False
        self._vis_ep_dir  = None    # frame dir of the episode being recorded
        if self._video_mode:
            self._set_visualize(0)
        # Per-step profiling: when on, step() times each phase
        # (habitat sim / planner+FMM / map update / block ops) and samples GPU
        # stats into the t_* / gpu_* history.csv columns, to find the bottleneck
        # and decide whether to parallelize habitat across GPUs. Off → zero cost.
        self._profile = bool(getattr(cfg, 'profile', False))
        self._gpu_index = int(getattr(cfg, 'sem_gpu_id', 0) or 0)

        obs_kind = str(getattr(getattr(cfg, 'obs', None), 'kind', 'full'))
        if obs_kind not in _OBS_BUILDERS:
            raise ValueError(
                f'Unknown obs.kind={obs_kind!r}; expected one of {sorted(_OBS_BUILDERS)}')
        self._obs_kind = obs_kind
        self._obs_builder = _OBS_BUILDERS[obs_kind]

        # Multilevel obs parameters (only used when obs_kind == 'multilevel').
        obs_cfg = getattr(cfg, 'obs', None)
        self._ml_n_fine   = int(getattr(obs_cfg, 'n_fine',   100))
        self._ml_n_medium = int(getattr(obs_cfg, 'n_medium', 100))
        self._ml_n_coarse = int(getattr(obs_cfg, 'n_coarse', 100))

        # Reward weights (all 0 -> no signal; pull from cfg with safe defaults).
        self._w_dist      = float(getattr(cfg, 'w_dist',      0.0))
        self._w_fmm       = float(getattr(cfg, 'w_fmm',       0.0))
        self._w_dtg       = float(getattr(cfg, 'w_dtg',       0.0))
        self._w_over      = float(getattr(cfg, 'w_over',      0.0))
        self._w_slack     = float(getattr(cfg, 'w_slack',     0.0))
        self._w_recov     = float(getattr(cfg, 'w_recov',     0.0))
        self._w_fine      = float(getattr(cfg, 'w_fine',      0.0))
        self._w_split_all = float(getattr(cfg, 'w_split_all', 0.0))

        # Step-function budget reward. Active when w_budget_zone != 0; values
        # are added as: w_budget_zone * (over | under | ok) per step.
        #   used > budget                -> r_zone_over
        #   used < r_zone_lo * budget    -> r_zone_under
        #   r_zone_lo * budget <= used <= budget -> r_zone_ok
        self._w_budget_zone = float(getattr(cfg, 'w_budget_zone', 0.0))
        self._r_zone_over   = float(getattr(cfg, 'r_zone_over',  -10.0))
        self._r_zone_under  = float(getattr(cfg, 'r_zone_under',  -2.0))
        self._r_zone_ok     = float(getattr(cfg, 'r_zone_ok',      5.0))
        self._r_zone_lo     = float(getattr(cfg, 'r_zone_lo',      0.8))

        # Piecewise-linear budget reward: rises from bl_r_lo at ratio=0 to
        # bl_r_peak at ratio=bl_ratio_peak, then falls linearly back to bl_r_lo
        # at ratio=bl_ratio_end and continues with the same slope beyond.
        self._w_budget_linear  = float(getattr(cfg, 'w_budget_linear',  0.0))
        self._bl_r_lo          = float(getattr(cfg, 'bl_r_lo',         -1.0))
        self._bl_r_peak        = float(getattr(cfg, 'bl_r_peak',        5.0))
        self._bl_ratio_peak    = float(getattr(cfg, 'bl_ratio_peak',    0.75))
        self._bl_ratio_end     = float(getattr(cfg, 'bl_ratio_end',     1.2))

        # One-sided action-conditioned memory reward:
        #   f<1 :  r_mem = w_mem * (frac_split - frac_merge) * (1 - f)
        #   f>=1:  r_mem = w_mem * frac_split * clip(1 - f, -3, 0)
        # where f = mem_before / budget. Captured pre-action in step() so the
        # reward depends on the state the policy reacted to, not on the
        # post-action result. The one-sided shape avoids a positive "rescue"
        # attractor that would pay the policy to live over budget.
        self._w_mem            = float(getattr(cfg, 'w_mem',            0.0))
        self._mem_before_bytes = 0.0

        # ── Stable score-allocation + exact-budget reward (the "converge" preset) ──
        # Two SYMMETRIC, BOUNDED terms designed for a stable, oscillation-free
        # objective that the policy can maximise:
        #
        # 1. r_score_alloc (w_score_alloc): rewards putting resolution WHERE the
        #    score is high. raw = mean(score*fineness) - mean((1-score)*fineness),
        #    where fineness = frac_fine + 0.5*frac_med per block (1=all L0, 0=all
        #    L2). Bounded in [-1, 1]. Discriminates every allocation → dense
        #    gradient (the missing signal that left the policy stuck).
        #
        # 2. r_budget_exact (w_budget_exact): reward filling UP TO the budget, then
        #    a bounded overshoot penalty — f<=1 → raw=f (peak +1 at budget),
        #    f>1 → raw=-clip((f-1)/tol, 0, 1). Asymmetric so the low fill at
        #    episode start (when refining is correct) is NOT punished; the policy
        #    is pushed to use the budget then stop before overflowing — the
        #    fine→coarse dynamic. Bounded [-1,1], no overshoot blow-up. Same scale
        #    as r_score_alloc → the two terms are commensurate and the total reward
        #    has a clean, bounded, maximisable landscape.
        self._w_score_alloc  = float(getattr(cfg, 'w_score_alloc',  0.0))
        # Scale the coarsening half of r_score_alloc by the fill (used/budget):
        # at the cap the trade is the original one, with headroom nothing pays
        # for a smaller map (object goal: the goal may be anywhere off the
        # current route). The "fine where the score is high" half is untouched.
        self._score_alloc_fill_gate = bool(getattr(cfg, 'score_alloc_fill_gate', False))
        self._w_budget_exact = float(getattr(cfg, 'w_budget_exact', 0.0))
        self._budget_exact_tol = float(getattr(cfg, 'budget_exact_tol', 0.25) or 0.25)

        # Potential-based memory-distance reward:
        #   r_mem_dist = w_mem_dist * (|f_before - target| - |f_after - target|)
        # where f = used/budget and target = mem_target. Rewards MOVING memory
        # toward the target each step: a SPLIT that overshoots the target is
        # penalised, a MERGE that pulls an over-budget map back toward it is
        # rewarded. Uses the action's own before/after byte size (the next
        # splat is excluded) so the signal is attributed to this step's action.
        self._w_mem_dist = float(getattr(cfg, 'w_mem_dist', 0.0))
        self._mem_target = float(getattr(cfg, 'mem_target', 0.9))

        # Within-step planned-path-length counterfactual (path-fidelity reward
        # signal). When on, step() runs the FMM to the current goal on the
        # obstacle map before vs after _apply_actions; the delta attributes route
        # lengthening/blocking to this step's SPLIT/MERGE. Off by default (costs
        # 2 extra FMM solves/step). Auto-enabled when the path-fidelity reward
        # weight w_dpath is set.
        self._w_dpath    = float(getattr(cfg, 'w_dpath',    0.0))
        self._dpath_cap  = float(getattr(cfg, 'dpath_cap', 100.0))
        # Dense task proxy: per-step penalty whenever the goal is UNREACHABLE on
        # the post-action obstacle map (the route is broken). Stronger/denser than
        # the sparse within-step Δpath, so the policy is pushed to keep the route
        # open even when that costs memory. Reuses the d_after FMM solve.
        self._w_unreach  = float(getattr(cfg, 'w_unreach', 0.0))
        # Potential-based reachability recovery. A flat w_unreach penalty alone is
        # a CONSTANT once the route is already broken (∂r/∂action≈0 in the blocked
        # regime → the value function absorbs it and the policy ignores it; this is
        # why thr_v5 left r_unreach pinned at its floor while merging everything).
        # This term rewards the *transition* of reopening the route (and penalises
        # newly blocking it), restoring a gradient OUT of the blocked state.
        self._w_unreach_recov = float(getattr(cfg, 'w_unreach_recov', 0.0))
        self._last_reachable = True
        self._prev_reachable = True
        # Cap on the over-budget fraction used for r_over so a map 3x over budget
        # is not 3x worse than 1x over (prevents r_over from saturating the reward
        # and drowning the path-fidelity signal). inf = no cap.
        self._over_cap   = float(getattr(cfg, 'over_cap', float('inf')))
        self._measure_dpath = (bool(getattr(cfg, 'measure_dpath', False))
                               or self._w_dpath != 0.0 or self._w_unreach != 0.0
                               or self._w_unreach_recov != 0.0)
        self._last_dpath    = float('nan')
        # Path-length FMMs of the reward march only out to the last measured
        # distance plus a margin (full march when the robot lies outside it).
        self._reward_fmm_band = bool(getattr(cfg, 'reward_fmm_band', False))
        self._dpath_hint = None
        self._route_dist_m  = float('nan')

        self._tracker = EpisodeMemoryTracker()
        set_memory_tracker(self._tracker)

        self._planner_inputs  = None
        self._block_ixs       = None        # (N, 3) - voxel indices (at own level for multilevel)
        self._block_levels    = None        # (N,) int8 — only used for multilevel obs
        self._valid_mask_np   = None
        self._super_to_l2     = {}          # super-block -> [L2 child indices]
        self._global_map_3D   = None
        self._prev_dist       = 999.0
        self._init_dist       = 1.0
        self._path_len        = 0.0     # metres walked this episode (for SPL)
        self._min_dist        = float('inf')   # closest the robot ever came
        self._reset_pose_log()
        self._last_actions_np = None
        self._ep_step         = 0
        self.last_goal        = 0
        self._env_id          = 0           # worler id within a VecEnv

        # CSV-logging telemetry. Populated at the end of every step() so an
        # external callback can read it without recomputing anything.
        self._last_block_feats      = None  # (N, 6) features the policy saw
        self._last_reward_breakdown = {}    # weighted contributions + raw scalars
        self._last_step_telemetry   = None  # full dict for the CSV row
        self._scene_id              = ''

        N = self._n_blocks
        if self._two_axes:
            # Flat guard-aware summary obs; 2-real Box action (sigmoid → q_m, q_s).
            self.observation_space = spaces.Box(
                -np.inf, np.inf, shape=(_thr.axes_obs_dim(self._obs_goal_feats),),
                dtype=np.float32)
            self.action_space = spaces.Box(-10.0, 10.0, shape=(2,), dtype=np.float32)
        elif self._action_mode == 'threshold':
            # Flat global summary obs; 3-real Box action (softmax → score bands).
            self.observation_space = spaces.Box(
                -np.inf, np.inf, shape=(_thr.OBS_DIM,), dtype=np.float32)
            self.action_space = spaces.Box(-10.0, 10.0, shape=(3,), dtype=np.float32)
        elif self._obs_kind == 'memory_scalar':
            self.observation_space = spaces.Box(0.0, np.inf, shape=(1,), dtype=np.float32)
        elif self._obs_kind == 'multilevel':
            N_ml = self._ml_n_fine + self._ml_n_medium + self._ml_n_coarse
            self.observation_space = spaces.Dict({
                'block_feats': spaces.Box(-np.inf, np.inf, shape=(N_ml, 6), dtype=np.float32),
                'budget_chan': spaces.Box(0.0, 2.0, shape=(2,), dtype=np.float32),
                'valid_mask':  spaces.MultiBinary(N_ml),
            })
        else:
            # Per-block feature dim is the length of the obs builder's feature
            # schema (6 for full/nearest, 9 for nearest_levels), so adding obs
            # features only requires updating OBS_FEATURE_NAMES.
            n_feats = len(get_obs_feature_names(self._obs_kind))
            self.observation_space = spaces.Dict({
                'block_feats': spaces.Box(-np.inf, np.inf, shape=(N, n_feats), dtype=np.float32),
                'budget_chan': spaces.Box(0.0, 2.0, shape=(2,), dtype=np.float32),
                'valid_mask':  spaces.MultiBinary(N),
            })
        if self._action_mode == 'threshold':
            pass  # action_space already set above (Box)
        elif self._obs_kind == 'multilevel':
            self.action_space = spaces.MultiDiscrete([3] * N_ml)
        else:
            self.action_space = spaces.MultiDiscrete([3] * N)

    # ── periodic video ────────────────────────────────────────────────────────

    def _set_visualize(self, level: int) -> None:
        """Flip the nav agent's render switch. agent_helper reads args.visualize on
        every step, so this takes effect immediately; the legend / vis buffers it
        needs were allocated at construction time (visualize=3) and are untouched."""
        self._nav_agent.args.visualize = int(level)

    # ── start perturbation ────────────────────────────────────────────────────
    def _perturb_start(self, raw_obs):
        """Move this episode's start to a random navigable point near its own
        start, with a random yaw, and return the observations from there.

        Habitat has already placed the agent at the stored start and loaded the
        scene, so the scene's navmesh is available for the checks. A sample is
        accepted when it is navigable, on the same floor, reachable from the
        original start by a path not much longer than the radius, clear of
        obstacles, and leaves a goal that is neither trivially close nor much
        easier or harder than the original (geodesic distance within a ratio).
        The episode object (a per-worker clone) gets the new start, so the GPS
        and compass, the map frame and the point goal all follow it. When no
        sample passes, the stored start is kept."""
        hab_env = self._hab_env
        ep = getattr(hab_env, 'current_episode', None)
        sim = hab_env.sim
        pf = sim.pathfinder
        if ep is None or pf is None:
            return raw_obs
        key = (str(ep.scene_id), str(ep.episode_id))
        if key not in self._base_starts:
            goals = list(getattr(ep, 'goals', None) or [])
            cands = [vp.agent_state.position for g in goals
                     for vp in (getattr(g, 'view_points', None) or [])]
            if not cands:
                cands = [g.position for g in goals if getattr(g, 'position', None)]
            self._base_starts[key] = (
                [float(v) for v in ep.start_position],
                [float(v) for v in ep.start_rotation],
                [np.asarray(c, dtype=np.float32) for c in cands])
        base_pos, base_rot, cands = self._base_starts[key]
        base = np.asarray(base_pos, dtype=np.float32)
        rng = self._perturb_rng
        if self._perturb_per_ep:
            ep_key = zlib.crc32(f'{key[0].split("/")[-1]}|{key[1]}'.encode())
            rng = np.random.default_rng([self._seed, ep_key, 7])

        def goal_dist(p):
            if not cands:
                return float('nan')
            return min(float(sim.geodesic_distance(p, c)) for c in cands)

        d_base = goal_dist(base)
        # A start in a narrow passage has no neighbour with the nominal
        # clearance, so a candidate only has to be as clear as the stored start.
        clear_thr = self._perturb_clear
        try:
            clear_thr = min(clear_thr, float(pf.distance_to_closest_obstacle(base, 2.0)))
        except Exception:
            pass
        # Habitat reseeds the navmesh sampler with the fixed simulator seed on
        # every scene change, which would hand back the same candidate sequence
        # on every visit of an episode. Seed it from the per-worker stream.
        try:
            pf.seed(int(rng.integers(1, 2**31 - 1)))
        except Exception:
            pass
        chosen = None
        rej = dict(sample=0, navigable=0, floor=0, shift=0, clear=0, goal=0)
        for _ in range(max(1, self._perturb_tries)):
            try:
                p = pf.get_random_navigable_point_near(base, float(self._perturb_radius),
                                                       max_tries=20)
            except Exception as exc:
                rej['sample'] = repr(exc)
                break
            p = np.asarray(p, dtype=np.float32)
            if not np.all(np.isfinite(p)) or not pf.is_navigable(p):
                rej['navigable'] += 1
                continue
            if abs(float(p[1]) - float(base[1])) > self._perturb_floor:
                rej['floor'] += 1
                continue
            d_shift = float(sim.geodesic_distance(base, p))
            if not np.isfinite(d_shift) or d_shift > 2.0 * self._perturb_radius + 0.5:
                rej['shift'] += 1
                continue
            try:
                if float(pf.distance_to_closest_obstacle(p, 2.0)) < clear_thr:
                    rej['clear'] += 1
                    continue
            except Exception:
                pass
            if cands:
                d_goal = goal_dist(p)
                if not np.isfinite(d_goal) or d_goal < self._perturb_min_goal or (
                        np.isfinite(d_base) and d_base > 0 and
                        abs(d_goal - d_base) / d_base > self._perturb_goal_rat):
                    rej['goal'] += 1
                    continue
            chosen = p
            break
        if chosen is None:
            print('[perturb] env %d: no candidate accepted for %s ep %s, kept the '
                  'stored start (clearance threshold %.2f m, rejections %s)'
                  % (self._env_id, key[0].split('/')[-1], key[1], clear_thr, rej))
            self._start_shift_m = 0.0
            return raw_obs
        if self._perturb_yaw:
            yaw = float(rng.uniform(0.0, 2.0 * np.pi))
            rot = [0.0, float(np.sin(yaw / 2.0)), 0.0, float(np.cos(yaw / 2.0))]
        else:
            rot = list(base_rot)
        pos = [float(v) for v in chosen]
        # Teleport, then re-derive everything habitat computed at reset from the
        # start pose: the episode's start, the sensors (gps/compass read the
        # episode start) and the measures (SPL keeps the start-to-goal distance).
        sim_obs = sim.get_observations_at(pos, rot, keep_agent_at_new_pose=True)
        if sim_obs is None:
            self._start_shift_m = 0.0
            return raw_obs
        ep.start_position = pos
        ep.start_rotation = rot
        ep._shortest_path_cache = None
        obs = dict(sim_obs)
        obs.update(hab_env.task.sensor_suite.get_observations(
            observations=sim_obs, episode=ep, task=hab_env.task))
        hab_env.task.measurements.reset_measures(episode=ep, task=hab_env.task,
                                                 observations=obs)
        self._start_shift_m = float(np.linalg.norm(chosen - base))
        return obs

    def set_env_id(self, env_id: int) -> None:
        """Record this env's rank inside a VecEnv and give it an INDEPENDENT
        budget-sampling stream. Without the re-seed every worker draws the same
        per-episode budget (see _budget_rng in __init__)."""
        self._env_id = int(env_id)
        self._budget_rng = np.random.default_rng([self._seed, self._env_id])
        self._perturb_rng = np.random.default_rng([self._seed, self._env_id, 7])

    def arm_video(self) -> bool:
        """Record the NEXT episode of this worker. Called by the trainer through
        VecEnv.env_method when the global step counter crosses video_every_steps.
        Arming mid-episode is deliberate: a video must start at a reset to be a
        watchable episode, so the flag is consumed by the next reset()."""
        self._video_armed = True
        return True

    # ── gym API ───────────────────────────────────────────────────────────────

    def reset(self, *, seed=None, options=None):
        if self._mem_trace:
            self._report_mem_trace()
        elif self._mem_trim:
            # Return freed heap to the OS between episodes. Costs milliseconds
            # and keeps each worker's resident size from drifting up over a
            # long run (sharp/rl/README.md, memory).
            try:
                import ctypes
                ctypes.CDLL('libc.so.6').malloc_trim(0)
            except Exception:
                pass
        if self._episode is not None:
            _pin_single_episode(self._hab_env, self._episode)

        # Decide BEFORE the sim/agent reset so the very first frame is captured.
        # video_every_steps mode: record only when the trainer armed us. Otherwise
        # visualize=3 records every episode.
        if self._video_mode:
            recording = self._video_armed
            self._set_visualize(3 if recording else 0)
            self._video_armed = False
        else:
            recording = int(getattr(self._nav_agent.args, 'visualize', 0)) == 3

        raw_obs = self._hab_env.reset()
        if self._perturb_radius > 0:
            raw_obs = self._perturb_start(raw_obs)
        if self._pose_src is not None:
            self._slam_begin(raw_obs)
        self._nav_agent.reset()
        if self._drone is not None:
            self._drone.begin_episode(self, self._hab_env.current_episode)
        # agent_helper writes frames to <dump>/episodes/thread_<rank>/eps_<n>/,
        # where n is its own post-reset episode counter minus one.
        ah = self._nav_agent.agent_helper
        self._vis_ep_dir = (
            os.path.join(str(self._nav_agent.args.dump_location), 'episodes',
                         'thread_%d' % int(ah.rank), 'eps_%d' % (ah.episode_no - 1))
            if recording else None)
        reset_timers()
        self._tracker.reset()

        # Randomize the memory budget per episode (if a discrete set was
        # configured), so observations/rewards (all normalized by self._budget)
        # span memory regimes. Logged per-episode as mem_budget_bytes.
        if self._budget_choices:
            self._budget = float(self._budget_rng.choice(self._budget_choices))

        # PointNav datasets (habitat=gibson) have no object goal sensor.
        self.last_goal = int(raw_obs.get('objectgoal', [-1])[0])
        ep = getattr(self._hab_env, 'current_episode', None)
        self._scene_id = str(getattr(ep, 'scene_id', '')) if ep is not None else ''

        # Resolve THE goal for this episode, before the first map update: the
        # planner needs the pixel and every distance below needs the world point.
        if self._goal_mode == 'point' and ep is not None:
            self._goal_row, self._goal_col, self._target_world_pos = resolve_point_goal(
                ep, self._hab_env.sim, self._map_size_cm, self._map_res_cm,
                geodesic=(self._drone.geodesic_from_start if self._drone is not None else None))
            if self._drone is not None:
                self._drone.after_goal(self, self._target_world_pos)
        else:
            self._goal_row, self._goal_col, self._target_world_pos = -1, -1, None
        self._use_pt_goal = self._target_world_pos is not None
        self._nav_agent.agent_states.fixed_goal_global = (
            [self._goal_row, self._goal_col] if self._use_pt_goal else None)
        # NOTE: do NOT clear _last_step_telemetry here. SB3's DummyVecEnv
        # auto-resets *between* env.step() and the callback's _on_step(), so
        # clearing it now would drop the terminal row. The next step() will
        # overwrite it; if no step ever happens, the callback sees None and
        # bails (its existing guard).
        self._last_reward_breakdown = {}
        self._last_block_feats = None
        self._last_actions_np = None

        self._global_map_3D = (
            self._nav_agent.agent_states.sem_map_module.global_map_3D)
        # Pruning cache: size the rolling free-sample buffer so SPLIT children
        # get pruned from accumulated viewing history (0 disables).
        self._global_map_3D.set_free_sample_buffer_size(self._split_replay_buffer_size)
        self._global_map_3D.prune_conf_threshold = self._prune_conf_threshold
        # Arm the admission guard with THIS episode's budget, before the first
        # frame is splatted below. 0 leaves the map unbounded.
        self._global_map_3D.budget_bytes = self._budget if self._guard_admit else 0.0
        self._global_map_3D.prune_keep_semantic = self._prune_keep_semantic
        self._global_map_3D.split_keep_hits = self._split_keep_hits
        self._global_map_3D.reserve_bytes = 0.0
        self._global_map_3D.reset_admission_stats()
        # Height-band pin and frame write order, before the first frame.
        if (self._pin_out_of_band and self._column_blocks) or self._protect_goal_class \
                or self._protect_goal_class_admit:
            if self._pin_out_of_band and self._column_blocks:
                pin_lo, pin_hi = (self._drone.pin_band_cm() if self._drone is not None
                                  else (self._bev_z_lo_cm, self._bev_z_hi_cm))
                self._global_map_3D.set_pin_band(pin_lo, pin_hi, GLOBAL_MAP_BASE_RES_CM)
            else:
                self._global_map_3D.clear_pin_band()
            self._global_map_3D.priority_fn = self._insert_priority
        else:
            self._global_map_3D.clear_pin_band()
            self._global_map_3D.priority_fn = None
        # What the recorded free-space frames keep for the replay after a
        # SPLIT. Column actions only refine L2 cells of the obstacle band, so
        # with the pin on the frames keep the band of the body, at both
        # heights for an agent that changes height. Without the pin they keep
        # every height.
        if self._pin_out_of_band and self._column_blocks and self._obs_kind != 'multilevel':
            keep_lo, keep_hi = (self._drone.band_hull_cm() if self._drone is not None
                                else (self._bev_z_lo_cm, self._bev_z_hi_cm))
            self._global_map_3D.set_free_sample_scope(keep_lo, keep_hi, GLOBAL_MAP_BASE_RES_CM)
        else:
            self._global_map_3D.set_free_sample_scope()
        self._value_field = None
        self._value_field_max = None
        self._route_bands = ({}, {})
        self._route_full = None
        self._refuse_ema = 0.0
        self._admit_ema = 0.0
        self._frame_ema = 0.0
        self._last_splits_refused_frac = 0.0
        self._last_clear = float('nan')
        self._churn_merged = set()
        self._churn_count = 0
        self._ax_cut = {}

        d0 = self._goal_distance()
        self._prev_dist = d0 if np.isfinite(d0) else 999.0
        self._init_dist = d0 if (np.isfinite(d0) and d0 > 0) else 1.0
        self._path_len  = 0.0
        self._min_dist  = d0
        self._reset_pose_log()
        if not np.isfinite(d0):
            print('[goal] WARNING: no goal for this episode (scene=%s) — it '
                  'cannot succeed' % os.path.basename(self._scene_id))

        self._planner_inputs = self._nav_agent.update_maps(raw_obs)
        self._early_nav = self._pre_plan = self._stg_used = None
        self._early_plan_ok = True
        # A goal found on the first frame (always, for a point goal) is not a
        # detection the episode made: no r_found for it.
        self._found_rewarded = bool(self._planner_inputs.get('found_goal', 0))
        self._prev_goal_px = None
        self._ep_step = 0
        self._last_reachable = True
        self._prev_reachable = True
        self._dpath_hint = None
        self._prefetch_planner_fmm()
        return self._build_obs(), {}

    def step(self, action: np.ndarray):
        # Start this step's admission tally from zero. The guard counts both the
        # SPLITs it refuses (below, in _apply_actions) and the voxels it refuses
        # when the step's new frame is splatted (later, in update_maps), so the
        # counters have to be cleared before either happens.
        if self._global_map_3D is not None:
            self._global_map_3D.reset_admission_stats()
        # Snapshot the obs the policy saw this step BEFORE we recompute obs at
        # the end of the call. (block_ixs / valid_mask / block_feats currently
        # reflect the obs that produced `action`.)
        prev_block_ixs   = (None if self._block_ixs     is None else self._block_ixs.copy())
        prev_valid_mask  = (None if self._valid_mask_np is None else self._valid_mask_np.copy())
        prev_block_feats = (None if self._last_block_feats is None
                            else self._last_block_feats.copy())
        prev_super_to_l2 = dict(self._super_to_l2) if self._super_to_l2 else {}
        # Threshold mode: snapshot the per-block scores/composition the policy
        # acted on (overwritten by _build_obs at the end of step()), so the CSV
        # logger can attribute each block's task-score vs coarseness vs action.
        prev_th_scores = (None if self._th_scores is None else self._th_scores.copy())
        prev_th_shortcut = (None if self._th_shortcut is None else self._th_shortcut.copy())
        prev_th_comp   = (None if self._th_comp   is None else self._th_comp.copy())
        prev_th_task      = (None if self._th_task      is None else self._th_task.copy())
        prev_th_memimpact = (None if self._th_memimpact is None else self._th_memimpact.copy())
        prev_th_combined  = (None if self._th_combined  is None else self._th_combined.copy())
        prev_ax = {
            k: (None if v is None else v.copy()) for k, v in (
                ('prev_ax_value',      self._ax_value),
                ('prev_ax_split_cost', self._ax_split_cost),
                ('prev_ax_merge_gain', self._ax_merge_gain),
                ('prev_ax_split_pos',  self._ax_split_pos),
                ('prev_ax_merge_pos',  self._ax_merge_pos),
            )}
        prev_dist_before = float(self._prev_dist)

        # Preventive route-corridor protection mask for this step: read the mask
        # computed by the PREVIOUS _build_obs call (same timing as _th_scores —
        # _planner_inputs is updated at the end of step via update_maps, so the
        # mask must be computed AFTER update_maps, not here at step start).
        onpath_now = self._th_onpath  # may be None (disabled / first step / no route)

        apply_order = None
        if self._two_axes:
            # Box(2) → sigmoid → (q_m, q_s): cut the merge list from the cheap
            # end and the split list from the best end. Merges are applied
            # first, then the splits in split-list order.
            q_m, q_s = _thr.fractions_from_action(np.asarray(action, dtype=np.float64))
            self._last_fracs = (q_m, q_s)
            self._last_thresholds = (q_m, q_s)
            K = 0 if self._ax_value is None else len(self._ax_value)
            if K > 0:
                actions_np, apply_order, n_m, n_s, n_both = _thr.actions_from_axes(
                    K, self._ax_order_s, self._ax_order_m, q_m, q_s)
                beta = self._ax_beta
                ask_free  = float(self._ax_merge_gain[self._ax_order_m[:n_m]].sum()) * beta
                ask_spend = float(self._ax_split_cost[self._ax_order_s[:n_s]].sum()) * beta
            else:
                actions_np = np.zeros(0, dtype=np.int64)
                n_m = n_s = n_both = 0
                ask_free = ask_spend = 0.0
            self._ax_cut = {
                'ax_q_m': q_m, 'ax_q_s': q_s,
                'ax_n_merge_list': 0 if self._ax_order_m is None else int(len(self._ax_order_m)),
                'ax_n_split_list': 0 if self._ax_order_s is None else int(len(self._ax_order_s)),
                'ax_n_merge': int(n_m), 'ax_n_split': int(n_s), 'ax_n_both': int(n_both),
                'ax_bytes_ask_free': ask_free, 'ax_bytes_ask_spend': ask_spend,
            }
        elif self._action_mode == 'threshold':
            # Continuous Box(3) → softmax → score-band cut points → per-block
            # SPLIT/KEEP/MERGE over ALL occupied super-blocks (no headroom mask;
            # split/merge are no-ops where there is none).
            c1, c2 = _thr.thresholds_from_action(np.asarray(action, dtype=np.float64))
            self._last_thresholds = (c1, c2)
            if self._th_scores is not None and len(self._th_scores) > 0:
                actions_np = _thr.actions_from_scores(
                    self._th_scores, c1, c2,
                    shortcut=self._th_shortcut, onpath_tau=self._onpath_merge_tau)
            else:
                actions_np = np.zeros(0, dtype=np.int64)
        else:
            actions_np = np.asarray(action, dtype=np.int64)
            if self._valid_mask_np is not None:
                actions_np = actions_np.copy()
                actions_np[~self._valid_mask_np] = KEEP

        # Apply the corridor veto: any MERGE on an on-path block becomes KEEP
        # (holds resolution); SPLIT is untouched, so a protected block can refine.
        # Gated on protect_path_corridor — the mask may also be computed purely for
        # route_in_score (a feature, not a veto), in which case we must NOT veto.
        if (self._protect_path_corridor and onpath_now is not None
                and len(actions_np) > 0 and len(onpath_now) == len(actions_np)):
            actions_np = actions_np.copy()
            actions_np[(actions_np == MERGE) & onpath_now] = KEEP

        # Snapshot memory + per-level occupancy BEFORE _apply_actions so the
        # CSV row can attribute the delta (bytes freed, voxels collapsed) to
        # this step's SPLIT/MERGE/KEEP actions. After _apply_actions but before
        # the next splat (update_maps) the only thing that changed the map is
        # this step's actions.
        gm = self._global_map_3D
        mem_before = float(gm.byte_size()) if gm is not None else 0.0
        occ_before = gm.occupancy()        if gm is not None else [0, 0, 0]
        self._mem_before_bytes = mem_before

        # Budget guardrail: stop splitting once the map is nearly full, and force
        # MERGE on the least valuable blocks once it is over. Runs last, on the
        # fill BEFORE this step's action, so it overrides the policy AND the
        # corridor veto's KEEPs — except that corridor-protected blocks are never
        # force-merged (the veto's whole point is that coarsening them can close
        # the route irreversibly).
        guard_state = 0
        n_split_gated = 0
        n_merge_forced = 0
        f_before = (mem_before / self._budget) if self._budget > 0 else 0.0
        if (self._guard_f_stop > 0.0 and len(actions_np) > 0
                and f_before >= self._guard_f_stop):
            actions_np = actions_np.copy()
            gated = actions_np == SPLIT
            n_split_gated = int(gated.sum())
            actions_np[gated] = KEEP
            guard_state = 1
            # Panic tier: nested inside the stop tier, so guard_f_panic below
            # guard_f_stop never fires. Needs per-block scores to pick the least
            # valuable blocks, so it is a no-op outside threshold mode.
            if (self._guard_f_panic > 0.0 and f_before >= self._guard_f_panic
                    and self._th_scores is not None
                    and len(self._th_scores) == len(actions_np)):
                protected = np.zeros(len(actions_np), dtype=bool)
                if (self._protect_path_corridor and onpath_now is not None
                        and len(onpath_now) == len(actions_np)):
                    protected |= np.asarray(onpath_now, dtype=bool)
                if (self._onpath_merge_tau > 0.0 and self._th_shortcut is not None
                        and len(self._th_shortcut) == len(actions_np)):
                    protected |= self._th_shortcut >= self._onpath_merge_tau
                cand = np.flatnonzero((actions_np != MERGE) & ~protected)
                k = int(self._guard_panic_frac * len(actions_np))
                if k > 0 and len(cand) > 0:
                    forced = cand[np.argsort(self._th_scores[cand], kind='stable')][:k]
                    actions_np[forced] = MERGE
                    n_merge_forced = int(len(forced))
                guard_state = 2

        self._last_actions_np = actions_np
        # Per-step profiler (no-op cost when self._profile is off — we still
        # create the lightweight object but never sample GPU / read map timers).
        prof = None
        if self._profile:
            from sharp.rl.profiling import StepTimer
            prof = StepTimer()
            map_timers_before = get_timers()
        # Counterfactual: planned route length to the goal before vs after the
        # resolution actions (same goal/start; only the obstacle map changes).
        # The two _planned_dist_now() FMM solves are attributed to the planner
        # phase (t_fmm) since they run the same FMMPlanner as plan_step.
        measure_clear = self._w_clear != 0.0
        c_before = c_after = float('nan')
        if self._global_map_3D is not None:
            # Room kept for this step's frame: what a typical frame has been
            # bringing (admitted or refused), scaled. Splits beyond it are
            # refused (splits_refused).
            self._global_map_3D.reserve_bytes = (
                self._frame_reserve_mult * self._frame_ema
                * self._global_map_3D.new_voxel_bytes(True))
        if prof is not None:
            with prof('fmm'):
                d_before = self._planned_dist_now() if self._measure_dpath else float('nan')
                c_before = self._route_clearance_now() if measure_clear else float('nan')
            with prof('block_ops'):
                self._apply_actions(actions_np, order=apply_order)
            if self._measure_dpath or measure_clear:
                with prof('fmm'):
                    d_after = self._planned_dist_now() if self._measure_dpath else float('nan')
                    c_after = self._route_clearance_now() if measure_clear else float('nan')
        else:
            d_before = self._planned_dist_now() if self._measure_dpath else float('nan')
            c_before = self._route_clearance_now() if measure_clear else float('nan')
            self._apply_actions(actions_np, order=apply_order)
            if self._measure_dpath:
                d_after = self._planned_dist_now()
            c_after = self._route_clearance_now() if measure_clear else float('nan')
        self._last_clear_pair = (c_before, c_after)
        self._last_clear = (c_after - c_before) if (np.isfinite(c_before)
                                                    and np.isfinite(c_after)) else float('nan')
        # Guard feedback on the action phase: how many of the requested SPLITs
        # the map refused. Churn: columns merged earlier in the episode that
        # are now split again.
        if self._two_axes and self._global_map_3D is not None:
            adm_a = self._global_map_3D.admission
            # The grid counts refusals per L2 cell, so count the request in cells too.
            n_req = 0
            if self._block_ixs is not None and len(actions_np) == len(self._block_ixs):
                for i in np.flatnonzero(actions_np == SPLIT):
                    key = tuple(int(v) for v in self._block_ixs[i])
                    n_req += len(self._super_to_l2.get(key, ()))
            self._n_splits_requested = n_req
            self._last_splits_refused_frac = (
                min(1.0, int(adm_a.get('splits_refused', 0)) / n_req) if n_req > 0 else 0.0)
            if self._block_ixs is not None and len(actions_np) == len(self._block_ixs):
                for i in np.flatnonzero(actions_np == MERGE):
                    self._churn_merged.add(tuple(int(v) for v in self._block_ixs[i]))
                for i in np.flatnonzero(actions_np == SPLIT):
                    key = tuple(int(v) for v in self._block_ixs[i])
                    if key in self._churn_merged:
                        self._churn_merged.discard(key)
                        self._churn_count += 1
        if self._measure_dpath:
            # Reachability of the post-action map (dense task proxy). nan (FMM
            # failed / no planner inputs) → treat as reachable (no signal).
            self._last_reachable = not np.isinf(d_after)
            if np.isfinite(d_before) and np.isfinite(d_after):
                self._last_dpath = d_after - d_before
            elif np.isfinite(d_before) and np.isinf(d_after):
                self._last_dpath = float('inf')   # action blocked the route
            else:
                self._last_dpath = float('nan')
        # Post-action route distance (m) for the approach terms: reuses d_after,
        # an extra FMM solve only when those terms are on without it.
        if self._measure_dpath:
            route_px = d_after
        elif self._near_mult != 0.0 or self._w_headroom != 0.0:
            route_px = self._planned_dist_now()
        else:
            route_px = float('nan')
        self._route_dist_m = route_px * self._map_res_cm / 100.0

        if getattr(self._nav_agent.args, 'visualize', 0):
            vm = (self._valid_mask_np
                  if self._valid_mask_np is not None
                  else np.ones(len(actions_np), dtype=bool))
            n_split = int(np.sum((actions_np == SPLIT) & vm))
            n_keep  = int(np.sum((actions_np == KEEP)  & vm))
            n_merge = int(np.sum((actions_np == MERGE) & vm))
            n_valid = int(np.sum(vm))
            gm = self._global_map_3D
            vis_used = float(gm.byte_size()) if gm is not None else 0.0
            occ      = gm.occupancy()        if gm is not None else [0, 0, 0]
            self._nav_agent.agent_helper.rl_step_stats = {
                "step_actions": (n_split, n_keep, n_merge, n_valid),
                "occupancy":    occ,
                "memory":       (vis_used, self._budget),
            }
            self._nav_agent.agent_helper.rl_memory_history = self._tracker.history()

        # Arrival rule (point goal, default): arriving ends the episode, not
        # stopping. Success is decided by where the robot IS (see _goal_distance
        # / the check after hab_env.step below), so the agent's own STOP — a
        # map-space guess that fires early, late, or hundreds of times in a row
        # against an obstacle — is not allowed to end anything. It becomes
        # FORWARD and the agent keeps going until it either reaches the point or
        # runs out of steps.
        # Challenge rule (object goal always, point goal with
        # point_challenge_rule): STOP is the agent's call and goes through to
        # habitat, whose own measures score it.
        arrival_rule = self._use_pt_goal and not self._point_challenge
        early, self._early_nav, self._pre_plan = self._early_nav, None, None
        if early is not None and early[0] is self._planner_inputs:
            # Planned at the end of the last step from these same inputs and the
            # same planner state (_early_plan), so it is the action plan_step
            # would return here.
            nav_action = early[1]
        elif self._planner_inputs is not None:
            if prof is not None:
                with prof('plan_step'):
                    nav_action = self._nav_agent.plan_step(self._planner_inputs)
            else:
                nav_action = self._nav_agent.plan_step(self._planner_inputs)
        if self._planner_inputs is not None:
            # The short-term goal of the plan this step follows, for logging.
            self._stg_used = getattr(self._nav_agent.agent_helper, 'stg', None)
            if arrival_rule and nav_action.get('action') == 0:
                nav_action = {'action': 1}
                if getattr(self._nav_agent.args, 'arrival_sync_forward', False):
                    # tell the navigator it moved forward, so its collision check runs
                    helper = self._nav_agent.agent_helper
                    helper.last_action = 1
                    helper._previous_action = 1
        else:
            # Backstop: the nav agent's own step counter ran out (it should not
            # beat max_episode_length — see timestep_limit in __init__).
            nav_action = {'action': 0}

        self._ep_step += 1
        state_before = self._hab_env.sim.get_agent_state()
        pos_before = np.asarray(state_before.position, dtype=np.float64)
        if prof is not None:
            with prof('hab_step'):
                raw_obs = self._hab_env.step(nav_action)
        else:
            raw_obs = self._hab_env.step(nav_action)
        done = bool(self._hab_env.episode_over)
        if self._drone is not None and self._drone.infeasible:
            done = True   # start or goal blocked at the flight height: ends at once
        self._path_len += float(np.linalg.norm(
            np.asarray(self._hab_env.sim.get_agent_state().position,
                       dtype=np.float64) - pos_before))
        # pose_source=slam: the SLAM sees this action's frames and its estimate
        # replaces GPS+compass for the map update below. On the last step too,
        # so the final pose error is defined.
        if self._pose_src is not None:
            self._slam_step(raw_obs, state_before, nav_action)

        # Reward AFTER the sim step so the progress term sees the distance the
        # action actually produced (before it, cur == prev and progress is 0).
        cur_dist = self._goal_distance()
        reward   = self._compute_reward(cur_dist)
        if np.isfinite(cur_dist):
            self._prev_dist = cur_dist

        # THE success check. _min_dist keeps the closest the robot ever came, so
        # an episode that just missed is distinguishable from one that never
        # arrived.
        self._min_dist = min(self._min_dist, cur_dist)
        if arrival_rule:
            # Pure habitat ground truth, evaluated after every single action —
            # did the robot get within success_distance of the point?
            success = float(cur_dist < self._success_dist)
            if success and self._drone is not None and self._drone.wants_return():
                # first leg done: the episode goes on, back to the start at the
                # second height, and is scored on that leg
                self._drone.begin_return(self)
                success = 0.0
                cur_dist = self._goal_distance()
            elif success:
                done = True
        else:
            # Habitat's own SUCCESS measure — the agent called STOP within
            # TASK.SUCCESS.SUCCESS_DISTANCE of the goal (view points for an
            # object, the point for PointNav). No STOP, no success, so it can
            # only be non-zero once the episode is over.
            success = (float(self._hab_env.get_metrics().get('success', 0.0) or 0.0)
                       if done else 0.0)
        if not done:
            if prof is not None:
                with prof('update_maps'):
                    self._planner_inputs = self._nav_agent.update_maps(raw_obs)
            else:
                self._planner_inputs = self._nav_agent.update_maps(raw_obs)
            if self._planner_inputs is None:
                done = True
            if self._forget_radius_cm > 0.0:
                self._forgotten_voxels = self._forget_far_columns()
            if self._drone is not None:
                # After the frame of this step is in the map, so the next frame
                # is captured and unprojected at the new height.
                self._drone.maybe_change(self)
                self._drone.after_step(self)
            self._prefetch_planner_fmm()
        self._log_pose(raw_obs, mapped=not done)
        # Terms that depend on the frame just inserted: what the guard refused
        # and how much task value that was, plus the guard EMAs the obs reads.
        reward = self._add_frame_terms(reward, success)

        # Decided last, so a success on the final step is not also a truncation.
        truncated = (not done) and (self._ep_step >= self._max_ep_steps)

        info = self._hab_env.get_metrics() if (done or truncated) else {}
        if done or truncated:
            if arrival_rule:
                # Overwrite habitat's success/spl/distance_to_goal: they score
                # the dataset's goal, not the point we navigated to. Same
                # formulas, applied to the goal that was actually used. Under
                # the challenge rule habitat's own measures stand.
                info['success']          = success
                info['spl']              = success * self._init_dist / max(
                    self._path_len, self._init_dist, 1e-6)
                info['distance_to_goal'] = float(cur_dist)
            info['min_distance_to_goal'] = float(self._min_dist)
            info['goal_height_gap']      = float(self._goal_height_gap())
            # Point goal: reached the point, or ran out of steps trying. Object
            # goal: also 'stop' — the agent stopped outside the success radius.
            # min_distance_to_goal says which near-miss is which.
            if success:
                info['terminated_reason'] = 'success'
            elif self._drone is not None and self._drone.infeasible:
                info['terminated_reason'] = 'drone_infeasible'
            elif done and not arrival_rule and nav_action.get('action') == 0:
                info['terminated_reason'] = 'stop'
            else:
                info['terminated_reason'] = 'max_steps'
            if self._drone is not None:
                info.update(self._drone.info())
            info['mem_mean_bytes'] = self._tracker.mean_bytes()
            info['mem_last_bytes'] = self._tracker.last_bytes()
            info['mem_max_bytes']  = self._tracker.max_bytes()
            info['initial_distance_to_goal'] = float(self._init_dist)
            # Metres actually walked (the SPL denominator). Read next to
            # initial_distance_to_goal it separates "took a long way round"
            # (path_length >> init_dist) from "barely moved" (both small).
            info['path_length']              = float(self._path_len)
            info.update(self._pose_summary())
            info['objectgoal_id']            = int(self.last_goal)
            info['scene_id']                 = str(self._scene_id)

        # Per-step profiling fields (only when self._profile): phase wall times
        # (t_*), the map-op sub-breakdown (delta of peanut_adapter timers over
        # this step), and a GPU snapshot. All nan/absent when profiling is off.
        prof_fields: dict = {}
        if prof is not None:
            from sharp.rl.profiling import gpu_stats
            prof_fields.update(prof.as_dict())          # t_fmm/block_ops/plan_step/hab_step/update_maps
            mt_after = get_timers()
            # 'encode' + 'record' attribute the rest of t_update_maps.
            for k in ('insert', 'free_sample', 'encode', 'free_count', 'record',
                      'prune'):
                prof_fields[f't_map_{k}'] = float(
                    mt_after.get(k, 0.0) - map_timers_before.get(k, 0.0))
            prof_fields.update(gpu_stats(self._gpu_index))

        # Per-step telemetry for the CSV logger.  Captured BEFORE _build_obs()
        # below so prev_* arrays still describe the obs the policy acted on.
        gm = self._global_map_3D
        mem_used = float(gm.byte_size()) if gm is not None else 0.0
        occ      = gm.occupancy()        if gm is not None else [0, 0, 0]
        rx, ry, _ = self._robot_xyz_cm()
        nav_a = int(nav_action.get('action', 0))

        if prev_valid_mask is not None and prev_valid_mask.any():
            vm = prev_valid_mask
            n_valid = int(vm.sum())
            n_split = int(np.sum((actions_np == SPLIT) & vm))
            n_keep  = int(np.sum((actions_np == KEEP)  & vm))
            n_merge = int(np.sum((actions_np == MERGE) & vm))
        else:
            vm = None
            n_valid = n_split = n_keep = n_merge = 0

        bd = self._last_reward_breakdown
        mem_delta = mem_used - mem_before
        # What the admission guard refused this step, across both the action
        # phase and the frame splatted after it. Empty dict when it is off.
        adm = (self._global_map_3D.admission
               if self._global_map_3D is not None else {})
        st = self._nav_agent.agent_states
        ah = self._nav_agent.agent_helper
        goal_cat = int(getattr(st, 'goal_cat', -1))

        # BEV backgrounds for plots — render now (episode finished but map +
        # sim are still intact; SB3's VecEnv resets right after step() returns) and
        # hand off to the logger via telemetry.
        bev_payload = None
        if self._save_bev and (done or truncated):
            from sharp.rl.bev_export import render_episode_bev
            bev_payload = render_episode_bev(self)

        self._last_step_telemetry = {
            'step':                self._ep_step,
            'nav_action':          nav_a,
            'reward':              float(reward),
            'done':                bool(done),
            'truncated':           bool(truncated),
            'prev_dtg':            prev_dist_before,
            'cur_dtg':             float(self._prev_dist),
            'min_dtg':             float(self._min_dist),
            'goal_dh_m':           float(self._goal_height_gap()),
            'mem_used_bytes':      mem_used,
            'mem_budget_bytes':    float(self._budget),
            'start_shift_m':       float(self._start_shift_m),
            'mem_tracker_last_bytes': float(self._tracker.last_bytes()),
            # Pruning / refinement effect of THIS step's actions.
            # _before  : measured immediately before _apply_actions.
            # _after   : measured immediately after  _apply_actions.
            # delta    : after - before (negative => memory freed by MERGE).
            # freed    : max(0, -delta) (positive bytes returned).
            # added    : max(0,  delta) (positive bytes consumed by SPLIT).
            'mem_before_bytes':    mem_before,
            'mem_after_bytes':     mem_used,
            'mem_delta_bytes':     mem_delta,
            'mem_freed_bytes':     max(0.0, -mem_delta),
            'mem_added_bytes':     max(0.0,  mem_delta),
            'occ_before_l0':       int(occ_before[0]),
            'occ_before_l1':       int(occ_before[1]),
            'occ_before_l2':       int(occ_before[2]),
            'occ_delta_l0':        int(occ[0]) - int(occ_before[0]),
            'occ_delta_l1':        int(occ[1]) - int(occ_before[1]),
            'occ_delta_l2':        int(occ[2]) - int(occ_before[2]),
            # Net change in total occupied voxels.
            # MERGE-dominant step => voxels_collapsed > 0.
            # SPLIT-dominant step => voxels_added > 0.
            'voxels_collapsed':    max(0,
                (int(occ_before[0]) + int(occ_before[1]) + int(occ_before[2]))
              - (int(occ[0])        + int(occ[1])        + int(occ[2]))),
            'voxels_added':        max(0,
                (int(occ[0])        + int(occ[1])        + int(occ[2]))
              - (int(occ_before[0]) + int(occ_before[1]) + int(occ_before[2]))),
            'occ_l0':              int(occ[0]),
            'occ_l1':              int(occ[1]),
            'occ_l2':              int(occ[2]),
            # Pruning cache (raycast-replay) activity for THIS step's SPLITs:
            # cached free-sample frames replayed against the new children, and
            # voxels then removed by prune_by_free_count. >0 ⇒ cache is thinning.
            'free_samples_replayed': int(getattr(self, '_free_samples_replayed', 0)),
            'voxels_pruned_step':    int(getattr(self, '_voxels_pruned_step', 0)),
            'robot_x_cm':          float(rx),
            'robot_y_cm':          float(ry),
            # Ground-truth pose (GPS+compass, start frame) and the estimate's
            # error against it. slam_state is PoseFilter's 0 ok / 1 lost /
            # 2 re-anchored and t_slam the seconds the SLAM cost this step
            # (both nan unless pose_source=slam).
            **self._pose_tel,
            # Resident memory of this worker process, to catch growth over an
            # episode or a run (each worker owns a sim, a segmenter and a map).
            'proc_rss_mb':         _proc_rss_mb(),
            'n_blocks_total':      int(actions_np.shape[0]),
            'n_valid':             n_valid,
            'n_split':             n_split,
            'n_keep':              n_keep,
            'n_merge':             n_merge,
            # Budget guardrail activity for THIS step (counts are pre-veto actions
            # the guardrail overrode, so n_split/n_keep/n_merge above already
            # reflect the override).
            'guard_state':         guard_state,
            'n_split_gated':       n_split_gated,
            'n_merge_forced':      n_merge_forced,
            # Admission guard activity for THIS step: what the budget refused at
            # the moment it would have been allocated. n_voxels_refused > 0 means
            # the step's frame was cut part-way through; n_splits_refused > 0
            # means refinement stopped because the map was full.
            'n_voxels_admitted':   int(adm.get('voxels_admitted', 0)),
            'n_voxels_refused':    int(adm.get('voxels_refused', 0)),
            'n_frames_cut':        int(adm.get('frames_cut', 0)),
            'n_fc_refused':        int(adm.get('fc_refused', 0)),
            'n_splits_admitted':   int(adm.get('splits_applied', 0)),
            'n_splits_refused':    int(adm.get('splits_refused', 0)),
            'n_splits_requested':  int(getattr(self, '_n_splits_requested', 0)),
            'n_merges_applied':    int(adm.get('merges_applied', 0)),
            'bytes_merged':        int(adm.get('bytes_merged', 0)),
            'bytes_split':         int(adm.get('bytes_split', 0)),
            # Object-goal diagnostics: where the goal evidence stands in
            # PEANUT's goal test (agent_state.update_goal_map), whether the
            # planner proposed STOP, and how many goal-class voxels the guard
            # refused or the pruner deleted this step, and how many columns
            # goal_class_value raised to value 1 on the obs the policy acted on.
            'goal_px_raw':         int(getattr(st, 'goal_px_raw', 0)),
            'goal_px_eroded':      int(getattr(st, 'goal_px_eroded', 0)),
            'goal_px_excl':        int(getattr(st, 'goal_px_excl', 0)),
            'found_goal':          int(self._planner_inputs.get('found_goal', 0) or 0)
                                   if self._planner_inputs is not None else 0,
            'planner_stop':        int(bool(getattr(ah, 'last_stop', False))),
            'n_goal_refused':      int(adm['refused_class'][goal_cat])
                                   if goal_cat >= 0 and len(adm.get('refused_class', ())) > goal_cat else 0,
            'n_goal_pruned':       int(adm['pruned_class'][goal_cat])
                                   if goal_cat >= 0 and len(adm.get('pruned_class', ())) > goal_cat else 0,
            'n_goal_value_cols':   int(self._n_goal_value_cols),
            'n_voxels_pruned':     int(adm.get('voxels_pruned', 0)),
            # Two-axis action: what the policy asked for and what it cost.
            **{k: self._ax_cut.get(k, 0) for k in (
                'ax_q_m', 'ax_q_s', 'ax_n_merge_list', 'ax_n_split_list',
                'ax_n_merge', 'ax_n_split', 'ax_n_both',
                'ax_bytes_ask_free', 'ax_bytes_ask_spend')},
            'refuse_ema':          float(self._refuse_ema),
            'admit_rate_norm':     float(min(1.0, self._admit_ema / self._admit_rate_ref)),
            'splits_refused_frac': float(self._last_splits_refused_frac),
            'churn_cols':          int(self._churn_count),
            # Voxels outside the height band (pinned at L2) as of the obs the
            # policy acted on, and their approximate byte share of the budget.
            'oob_voxels':          int(self._oob_voxels),
            'oob_bytes':           int(self._oob_voxels * (gm.new_voxel_bytes(True) if gm is not None else 0)),
            'oob_frac':            (float(self._oob_voxels * gm.new_voxel_bytes(True) / self._budget)
                                    if (gm is not None and self._budget > 0) else 0.0),
            # obs_goal_feats inputs of the obs the policy acted on (0 when off).
            'obs_goal_col_frac':     float(self._obs_goal[0]),
            'obs_goal_refused_frac': float(self._obs_goal[1]),
            'raw_clear_before':    float(getattr(self, '_last_clear_pair', (float('nan'),) * 2)[0]),
            'raw_clear_after':     float(getattr(self, '_last_clear_pair', (float('nan'),) * 2)[1]),
            'planned_dpath':       float(self._last_dpath),
            'thr_c1':              float(self._last_thresholds[0]),
            'thr_c2':              float(self._last_thresholds[1]),
            # LEFT/RIGHT oscillation debug (agent_helper._plan) — relative_angle
            # is the STG-vs-heading angle feeding the ±turn_angle/2 threshold;
            # a value hovering near that boundary across steps indicates
            # threshold chatter, a value swinging in sign by a large margin
            # indicates the FMM route itself is alternating sides.
            'stg_row':             float(self._nav_agent.agent_helper.last_stg_rc[0]),
            'stg_col':             float(self._nav_agent.agent_helper.last_stg_rc[1]),
            'relative_angle':      float(self._nav_agent.agent_helper.last_relative_angle),
            'raw_turn_action':     int(self._nav_agent.agent_helper.last_raw_turn_action),
            'untrapped':           bool(self._nav_agent.agent_helper.last_untrapped),
            # Planned robot->goal route this step, as ';'-separated "r:c" pixels
            # on the FULL map. The score's per-block distance-to-route is derived
            # from this same route, so logging it makes that distance measurable
            # offline against where the robot actually went.
            'opt_path':            self._opt_path_str(),
            # Ground-truth physics collision on the PREVIOUS forward action, and
            # what the raw (pre-dilation) obstacle map claims is ~40cm ahead of
            # the agent right now, in world-frame pixels so the same physical
            # cell is comparable across steps. Together: collided=True with
            # ahead_obstacle=0 => map is missing a real obstacle; ahead_obstacle
            # flickering at a fixed (ahead_world_r, ahead_world_c) with
            # collided=False => spurious/churn-induced obstacle.
            'collided':            bool(self._nav_agent.agent_helper.last_collided),
            'ahead_obstacle':      float(self._nav_agent.agent_helper.last_ahead_obstacle),
            'ahead_world_r':       float(self._nav_agent.agent_helper.last_ahead_world_r),
            'ahead_world_c':       float(self._nav_agent.agent_helper.last_ahead_world_c),
            # True when this step's LEFT<->RIGHT reversal was debounced into
            # FORWARD (oscillating_planner.md, Solution 1).
            'reversal_blocked':    bool(self._nav_agent.agent_helper.last_reversal_blocked),
            # Reward breakdown (filled by _compute_reward).
            **bd,
            # Side channels for history_blocks.csv.
            'prev_block_ixs':      prev_block_ixs,
            'prev_valid_mask':     prev_valid_mask,
            'prev_block_feats':    prev_block_feats,
            'prev_th_scores':      prev_th_scores,
            'prev_th_shortcut':    prev_th_shortcut,
            'prev_th_comp':        prev_th_comp,
            'prev_th_onpath':      onpath_now,
            'prev_th_task':        prev_th_task,
            'prev_th_memimpact':   prev_th_memimpact,
            'prev_th_combined':    prev_th_combined,
            **prev_ax,
            'actions_np':          actions_np.copy(),
            'super_to_l2_sizes':   {
                k: len(v) for k, v in prev_super_to_l2.items()
            } if prev_super_to_l2 else {},
            'bev':                 bev_payload,
            # Frame dir of a periodic-video episode, on its LAST step only — the
            # trainer turns it into an mp4 (the worker cannot: ffmpeg + wandb live
            # in the main process). None on every other step/episode.
            'vis_ep_dir':          (self._vis_ep_dir
                                    if (done or truncated) else None),
        }
        # Per-step profiling columns (empty dict when profiling is off).
        self._last_step_telemetry.update(prof_fields)
        # Ship the full per-step telemetry OUT through info so callbacks work
        # across a SubprocVecEnv process boundary (they can't read self.env).
        info['telemetry'] = self._last_step_telemetry
        info['env_id']    = int(self._env_id)
        self._early_plan_ok = not (done or truncated)
        return self._build_obs(), reward, done, truncated, info

    # ── public helpers ────────────────────────────────────────────────────────

    def pin_episode(self, episode) -> None:
        self._episode = episode

    @property
    def tracker(self) -> EpisodeMemoryTracker:
        return self._tracker

    @property
    def hab_env(self):
        return self._hab_env

    @property
    def obs_kind(self) -> str:
        """The obs builder selected by cfg.obs.kind. Used by CSV logging to
        derive the per-block feature schema without waiting for the first step."""
        return self._obs_kind

    @property
    def goal_rc(self) -> tuple:
        """Full-map pixel of this episode's goal, or (-1, -1) in semantic mode."""
        return (self._goal_row, self._goal_col)

    # ── goal / obs / reward ───────────────────────────────────────────────────

    def _goal_distance(self) -> float:
        """HORIZONTAL straight-line distance (m) between the agent and the goal.

        Point mode: |agent_position - target_position| over the ground plane
        (habitat is y-up, so x and z), both positions straight from the
        simulator. No map, no navmesh, no pose estimate, no planner — ground
        truth that cannot be fooled by what the agent believes.

        Deliberately NOT geodesic: geodesic runs through the navmesh, so a target
        that snapped to the far side of a thin wall reads 12 m while the robot
        stands on it (episode 1287).

        Deliberately IGNORES height. The agent plans on a single-floor BEV, so the
        task it is actually given is a 2D pixel; reaching it is the task
        completed, and this metric measures map quality (did coarsening break the
        route) rather than whether the goal was well chosen. A goal one storey up
        therefore counts once the robot is under it — `goal_dh_m` records the
        height gap so those episodes stay countable.

        Semantic mode: habitat's distance_to_goal, which there IS the goal.
        """
        if self._target_world_pos is not None:
            pos = self._hab_env.sim.get_agent_state().position
            tgt = self._target_world_pos
            return float(np.hypot(pos[0] - tgt[0], pos[2] - tgt[2]))
        return float(self._hab_env.get_metrics().get(
            'distance_to_goal', float('inf')) or float('inf'))

    def _goal_height_gap(self) -> float:
        """|agent height - goal height| (m), 0.0 in semantic mode. Not part of the
        success test — logged so off-floor goals can be counted afterwards."""
        if self._target_world_pos is None:
            return 0.0
        return float(abs(self._hab_env.sim.get_agent_state().position[1]
                         - self._target_world_pos[1]))

    # ── pose source (pose_source=slam) and pose-error log ─────────────────────

    def _slam_frame(self, obs, pos, quat, sim_obs):
        """One camera frame for the SLAM: (rgb, depth in uint16 mm, ground-truth
        pose in the SLAM's convention). Only the oracle backend reads the pose.
        sim_obs: the simulator's raw observations of the same render, read only
        when the SLAM has its own depth range."""
        if self._slam_sim_depth is None:
            depth = depth_to_mm(obs['depth'], *self._slam_depth_range)
        else:
            if sim_obs is None or 'depth' not in sim_obs:
                raise RuntimeError('slam_depth_min / slam_depth_max need the simulator\'s raw '
                                   'depth (sim._prev_sim_obs["depth"]), which is not there')
            depth = metres_to_mm(sim_obs['depth'], *self._slam_sim_depth)
        return (np.ascontiguousarray(obs['rgb'][..., :3], dtype=np.uint8), depth,
                Twc_from_habitat(pos, quat, *self._slam_start))

    def _slam_begin(self, raw_obs) -> None:
        """New episode: restart the SLAM on the first frame; the estimate is the origin."""
        ep = self._hab_env.current_episode
        self._slam_start = (np.asarray(ep.start_position, dtype=np.float64),
                            np.asarray(ep.start_rotation, dtype=np.float64))
        st = self._hab_env.sim.get_agent_state()
        raw_obs['est_pose'] = self._pose_src.begin_episode(self._slam_frame(
            raw_obs, np.asarray(st.position, dtype=np.float64), _quat_xyzw(st.rotation),
            getattr(self._hab_env.sim, '_prev_sim_obs', None)))

    def _slam_step(self, raw_obs, state_before, nav_action) -> None:
        """Feed the SLAM what the camera saw during this action and attach its
        estimate to raw_obs. The frames between the poses before and after the
        action are rendered here for the SLAM alone; the map and the planner
        only ever see raw_obs."""
        t0 = time.perf_counter()
        sim = self._hab_env.sim
        st = sim.get_agent_state()
        p0, q0 = np.asarray(state_before.position, dtype=np.float64), _quat_xyzw(state_before.rotation)
        p1, q1 = np.asarray(st.position, dtype=np.float64), _quat_xyzw(st.rotation)
        action = int(nav_action.get('action', 0))
        moved = not (np.allclose(p0, p1, atol=1e-6)
                     and (np.allclose(q0, q1, atol=1e-6) or np.allclose(q0, -q1, atol=1e-6)))
        frames = []
        # get_observations_at puts the agent back, but overwrites the sim's
        # record of the last step's observations.
        prev_sim_obs = getattr(sim, '_prev_sim_obs', None)
        if action != 0 and moved:
            for k in range(1, self._slam_substeps):
                p, q = interp_pose(p0, q0, p1, q1, k / self._slam_substeps)
                obs = sim.get_observations_at([float(v) for v in p], [float(v) for v in q])
                if obs is not None:
                    frames.append(self._slam_frame(obs, p, q, getattr(sim, '_prev_sim_obs', None)))
            if prev_sim_obs is not None:
                sim._prev_sim_obs = prev_sim_obs
        frames.append(self._slam_frame(raw_obs, p1, q1, prev_sim_obs))
        raw_obs['est_pose'] = self._pose_src.step(frames, action)
        self._slam_dt = time.perf_counter() - t0

    def _reset_pose_log(self) -> None:
        self._pose_n, self._pose_sq = 0, 0.0
        self._pose_final = (float('nan'), float('nan'))
        self._pose_tel = dict.fromkeys(
            ('gt_x_cm', 'gt_y_cm', 'pose_err_cm', 'yaw_err_deg', 'slam_state', 't_slam',
             'slam_dfwd_cm', 'slam_dleft_cm', 'slam_dyaw_deg', 'slam_tilt_deg', 'slam_lift_cm'),
            float('nan'))

    def _log_pose(self, raw_obs, mapped: bool) -> None:
        """Error of the agent's pose estimate against GPS+compass after this step.
        Logging only. Without a SLAM the estimate exists only on steps that ran
        update_maps, so an episode's last step is skipped there."""
        self._pose_tel = dict.fromkeys(self._pose_tel, float('nan'))
        if self._pose_src is not None:
            est = raw_obs['est_pose']
            self._pose_tel['slam_state'] = int(self._pose_src.state)
            self._pose_tel['t_slam'] = float(self._slam_dt)   # s: in-between renders + SLAM
            # What the SLAM itself reported for this step, before the gate
            # (slam.pose_source.relative_motion); nan while it is lost.
            rel = self._pose_src.raw
            if rel is not None and np.all(np.isfinite(rel)):
                self._pose_tel.update(
                    slam_dfwd_cm=float(rel[0]) * 100.0, slam_dleft_cm=float(rel[1]) * 100.0,
                    slam_dyaw_deg=float(np.rad2deg(rel[2])), slam_tilt_deg=float(np.rad2deg(rel[3])),
                    slam_lift_cm=float(rel[4]) * 100.0)
        elif mapped and self._nav_agent.last_sim_location is not None:
            est = self._nav_agent.last_sim_location
        else:
            return
        if 'gps' not in raw_obs or 'compass' not in raw_obs:
            return
        ex, ey, eo = (float(np.squeeze(v)) for v in est)
        gx, gy = float(raw_obs['gps'][0]), -float(raw_obs['gps'][1])
        go = float(np.squeeze(raw_obs['compass']))
        err = float(np.hypot(ex - gx, ey - gy))
        yaw_err = abs(float(np.rad2deg((eo - go + np.pi) % (2.0 * np.pi) - np.pi)))
        self._pose_n += 1
        self._pose_sq += err * err
        self._pose_final = (err, yaw_err)
        self._pose_tel.update(gt_x_cm=gx * 100.0, gt_y_cm=gy * 100.0,
                              pose_err_cm=err * 100.0, yaw_err_deg=yaw_err)

    def _pose_summary(self) -> dict:
        """Episode totals of the pose error; the slam_* fields are nan without a SLAM."""
        out = {
            'pose_err_rmse_m':   (float(np.sqrt(self._pose_sq / self._pose_n))
                                  if self._pose_n else float('nan')),
            'pose_err_final_m':  self._pose_final[0],
            'yaw_err_final_deg': self._pose_final[1],
            'slam_lost_frac':    float('nan'),
            'slam_reanchors':    float('nan'),
        }
        if self._pose_src is not None:
            out.update(self._pose_src.stats())
        return out

    def _build_obs(self):
        self._n_goal_value_cols = 0
        if self._action_mode == 'threshold':
            gm = self._global_map_3D
            if gm is None:
                self._th_scores = np.zeros(0, dtype=np.float32)
                self._th_shortcut = np.zeros(0, dtype=np.float32)
                self._th_comp   = np.zeros((0, 3), dtype=np.float32)
                self._th_nvox   = np.zeros((0, 3), dtype=np.float32)
                self._th_onpath = None
                self._block_ixs = np.zeros((0, 3), dtype=np.int64)
                self._valid_mask_np = np.zeros(0, dtype=bool)
                self._super_to_l2 = {}
                self._l2_membership = None
                self._last_block_feats = np.zeros((0, 0), dtype=np.float32)
                if self._two_axes:
                    return np.zeros(_thr.axes_obs_dim(self._obs_goal_feats), dtype=np.float32)
                return _thr.build_threshold_obs(0.0, self._budget,
                                                np.zeros(0), np.zeros((0, 3)))
            # Two axes: the route FMMs start first, so the helpers trace them
            # while this process builds the column lists and their costs.
            vf_tok = self._value_field_begin() if self._two_axes else None
            from sharp.rl.obs_builders import super_block_membership_full
            full_membership = super_block_membership_full(gm, self._block_group_shift)
            self._l2_membership = (full_membership[5], full_membership[6])
            (ixs, scores, shortcut, comp, counts,
             membership) = _thr.compute_all_block_scores(
                gm, self._robot_xyz_cm(), self._nav_agent.agent_helper,
                self._nav_agent.agent_states.delta_buffer_3D, self._cam_height_cm,
                self._goal_row, self._goal_col, self._block_group_shift,
                # Two axes rank columns by the value field, and the shortcut
                # feature is read only by the on-path merge floor.
                legacy_features=(not self._two_axes or self._onpath_merge_tau > 0.0),
                membership=full_membership[:5])
            self._block_ixs     = ixs
            self._th_shortcut   = shortcut # (K,) raw task value — for floor + per-block logging
            self._th_comp       = comp     # (K,3) frac_fine/med/coarse — for per-block logging
            self._th_nvox       = counts   # (K,3) per-level voxel counts — SPLIT/MERGE cost model
            # Route-corridor mask for the NEXT step's action application, the score
            # (route_in_score) and logging. Needed when EITHER the veto or the
            # route-in-score feature is on. _planner_inputs was updated by
            # update_maps earlier this step, so it reflects the current plan. None
            # when neither uses it, or no known route yet (early in the episode).
            self._th_onpath = (self._path_corridor_block_mask()
                               if (self._protect_path_corridor or self._route_in_score)
                               else None)
            # Fold route membership into the score so the thresholds can cut on it
            # (block_scores' shortcut is ≈0 on the route). Falls back to the
            # shortcut score on steps with no known route yet (mask None).
            if self._route_in_score and self._th_onpath is not None:
                scores = _thr.block_scores_route(self._th_onpath, comp,
                                                 self._route_score_w)
            # Dual-path score: max closeness to the real route OR the optimistic
            # (confidence-gated) route. Visualised via the per-block `score`.
            if self._score_mode == 'dualpath':
                task = self._dualpath_block_scores()
                if task is not None and len(task) == len(ixs):
                    if self._dualpath_use_memimpact:
                        # memory_impact: predicted L0 voxels a full SPLIT would add
                        # (L2→64, L1→8 children). Cost side of the tradeoff.
                        l1_by, l2_by = membership[1], membership[2]
                        impact = np.array([
                            63.0 * len(l2_by.get(tuple(int(v) for v in ix), ()))
                            + 7.0 * len(l1_by.get(tuple(int(v) for v in ix), ()))
                            for ix in ixs], dtype=np.float32)
                        imp_n = impact / impact.max() if impact.max() > 0 else impact
                        # Budget gate: scale the cost term by how full the map is
                        # relative to the budget, so the SAME block is penalised
                        # more when near/over budget and ~0 when memory is ample —
                        # this is what makes the cut budget-adaptive. fill_gate=1
                        # (no gating) when disabled.
                        if self._dualpath_budget_gate and self._budget > 0:
                            fill = float(gm.byte_size()) / self._budget
                            g = fill / self._dualpath_fill_ref
                            # clip→bounded saturating (training); else linear,
                            # only floored at 0 (graded across budgets, for viz).
                            fill_gate = float(np.clip(g, 0.0, 1.0)
                                              if self._dualpath_gate_clip
                                              else max(0.0, g))
                        else:
                            fill_gate = 1.0
                        # combined: task dominates, memory cost only MODULATES it
                        # (task * (1 - w*gate*impact_n)). The (1-...) factor is
                        # floored at 0 so an unclipped (viz) gate that pushes
                        # w*gate*imp_n past 1 cannot flip the score negative —
                        # combined stays in [0, task], preserving the ordering.
                        mod = np.maximum(0.0, 1.0 - self._dualpath_cost_w
                                         * fill_gate * imp_n)
                        comb_n = (task * mod).astype(np.float32)
                    else:
                        # memory_impact disabled: score is the pure task value.
                        imp_n = np.zeros(len(ixs), dtype=np.float32)
                        comb_n = task.astype(np.float32)
                    self._th_task      = task.astype(np.float32)
                    self._th_memimpact = imp_n.astype(np.float32)
                    self._th_combined  = comb_n.astype(np.float32)
                    scores = comb_n.astype(np.float32)   # policy cuts on combined
                else:
                    self._th_task = self._th_memimpact = self._th_combined = None
            # Value-per-byte axis (score_per_byte): re-rank whatever score mode
            # produced above by s_i / split_cost_i. Applied LAST so it composes
            # with every mode, and only changes the ORDER blocks are cut in —
            # the cut itself is still a threshold on a [0,1] axis.
            if self._score_per_byte:
                scores = _thr.score_per_byte(scores, counts)
            axes_obs = None
            if self._two_axes:
                from sharp.rl import obs_builders as _ob
                self._oob_voxels = int(sum(_ob.LAST_OOB_COUNTS))
                split_cost, merge_gain = _thr.compute_axis_costs(ixs, membership)
                if vf_tok is not None and (vf_tok['real_slot'] is not None
                                           or vf_tok['opt_slot'] is not None):
                    self._early_plan()
                self._value_field_end(vf_tok)
                value = self._column_values(ixs)
                if self._goal_class_value:
                    # Unlike protect_goal_class, merge_gain is kept: goal columns
                    # are only reordered (up the split list, to the costly end
                    # of the merge list), not withdrawn from the memory a merge
                    # can free. Withdrawing them starved admission.
                    goal = self._goal_class_columns(ixs)
                    value[goal] = 1.0
                    self._n_goal_value_cols = int(goal.sum())
                if self._protect_goal_class:
                    keep = self._goal_class_columns(ixs)
                    value[keep] = 1.0
                    merge_gain[keep] = 0.0   # no merge_gain -> not on the merge list
                order_s, order_m, split_pos, merge_pos = _thr.build_axes(
                    value, split_cost, merge_gain)
                self._ax_value, self._ax_split_cost, self._ax_merge_gain = (
                    value.astype(np.float32), split_cost, merge_gain)
                self._ax_split_pos, self._ax_merge_pos = split_pos, merge_pos
                self._ax_order_s, self._ax_order_m = order_s, order_m
                used = float(gm.byte_size())
                nvox = float(sum(gm.occupancy()))
                self._ax_beta = used / nvox if nvox > 0 else 0.0
                # r_score_alloc reads _th_scores: value alone, ranked.
                scores = _thr.value_rank(value)
                self._th_task = value.astype(np.float32)
                merge_prices = _thr.axis_prices(order_m, merge_gain, _thr.MERGE_GAIN_QS,
                                                self._ax_beta, self._budget)
                split_prices = _thr.axis_prices(order_s, split_cost, _thr.SPLIT_COST_QS,
                                                self._ax_beta, self._budget)
                frac_on_path = float(np.mean(value >= self._onpath_value_tau)) if len(value) else 0.0
                goal_feats = None
                if self._obs_goal_feats:
                    pi = self._planner_inputs
                    adm = gm.admission
                    cat = int(getattr(self._nav_agent.agent_states, 'goal_cat', -1))
                    rc = adm.get('refused_class', ())
                    self._obs_goal = (
                        float(self._goal_class_columns(ixs).mean()) if len(ixs) else 0.0,
                        float(rc[cat]) / max(1, int(adm.get('voxels_refused', 0)))
                        if 0 <= cat < len(rc) else 0.0)
                    found = float(int(pi.get('found_goal', 0) or 0)) if pi is not None else 0.0
                    goal_feats = [found, *self._obs_goal]
                axes_obs = _thr.build_axes_obs(
                    used, self._budget, self._refuse_ema,
                    min(1.0, self._admit_ema / self._admit_rate_ref),
                    self._last_splits_refused_frac, len(ixs), frac_on_path,
                    value, comp, merge_prices, split_prices, goal_feats)
                if len(self._axes_obs_mask_ix):
                    axes_obs[self._axes_obs_mask_ix] = 0.0
            self._th_scores     = scores
            self._valid_mask_np = np.ones(len(ixs), dtype=bool)
            self._super_to_l2   = membership[3]      # super_to_l2_children
            self._block_levels  = None
            # (K, 0) sentinel so the per-block CSV writer is a no-op for threshold.
            self._last_block_feats = np.zeros((len(ixs), 0), dtype=np.float32)
            if axes_obs is not None:
                return axes_obs
            used = float(gm.byte_size())
            return _thr.build_threshold_obs(used, self._budget, scores, comp)

        if self._obs_kind == 'memory_scalar':
            _, self._block_ixs, self._valid_mask_np, self._super_to_l2 = (
                build_block_obs_nearest(
                    self._global_map_3D, self._n_blocks, self._robot_xyz_cm(),
                    self._nav_agent.agent_helper,
                    self._nav_agent.agent_states.delta_buffer_3D,
                    self._cam_height_cm, self._budget,
                    self._goal_row, self._goal_col,
                    block_group_shift=self._block_group_shift,
                ))
            self._block_levels = None
            # (N, 0) sentinel — memory_scalar has no per-block features but the
            # CSV per-block writer still expects a non-None array to fire.
            self._last_block_feats = np.zeros((self._n_blocks, 0), dtype=np.float32)
            used = float(self._global_map_3D.byte_size()) if self._global_map_3D else 0.0
            ratio = (used / self._budget) if self._budget > 0 else 0.0
            return np.array([ratio], dtype=np.float32)

        if self._obs_kind == 'multilevel':
            obs, self._block_ixs, self._block_levels, self._valid_mask_np, self._super_to_l2 = (
                build_block_obs_multilevel(
                    self._global_map_3D,
                    n_fine=self._ml_n_fine,
                    n_medium=self._ml_n_medium,
                    n_coarse=self._ml_n_coarse,
                    robot_xyz_cm=self._robot_xyz_cm(),
                    agent_helper=self._nav_agent.agent_helper,
                    delta_buffer_3D=self._nav_agent.agent_states.delta_buffer_3D,
                    cam_height_cm=self._cam_height_cm,
                    budget_bytes=self._budget,
                    goal_row=self._goal_row,
                    goal_col=self._goal_col,
                ))
            self._last_block_feats = np.asarray(obs['block_feats'], dtype=np.float32).copy()
            return obs

        obs, self._block_ixs, self._valid_mask_np, self._super_to_l2 = (
            self._obs_builder(
                self._global_map_3D, self._n_blocks, self._robot_xyz_cm(),
                self._nav_agent.agent_helper,
                self._nav_agent.agent_states.delta_buffer_3D,
                self._cam_height_cm, self._budget,
                self._goal_row, self._goal_col,
                block_group_shift=self._block_group_shift,
            ))
        self._block_levels = None
        # Snapshot the features the policy will see this step; the CSV logger
        # reads them after env.step() returns and pairs them with the action
        # the policy actually sampled.
        self._last_block_feats = np.asarray(obs['block_feats'], dtype=np.float32).copy()
        return obs

    def _compute_reward(self, cur_dist: float) -> float:
        # cur_dist: goal distance AFTER this step's action (see _goal_distance);
        # self._prev_dist is still the distance before it.
        # All raw scalars and weighted contributions are recorded so the CSV
        # logger can attribute a step's reward to specific terms even when a
        # weight is zero (raw scalar still reveals what the env "saw").
        bd: dict = {
            'r_total':          0.0,
            'r_dist':           0.0,
            'r_fmm':            0.0,
            'r_dtg':            0.0,
            'r_over':           0.0,
            'r_slack':          0.0,
            'r_recov':          0.0,
            'r_budget_zone':    0.0,
            'r_fine':           0.0,
            'r_budget_linear':  0.0,
            'r_mem':            0.0,
            'r_mem_dist':       0.0,
            'r_score_alloc':    0.0,
            'raw_score_alloc':  float('nan'),
            'r_budget_exact':   0.0,
            'raw_budget_exact': float('nan'),
            'r_dpath':          0.0,
            'raw_dpath':        float('nan'),
            'r_unreach':        0.0,
            'r_clear':          0.0,
            'raw_clear':        float('nan'),
            'r_refuse':         0.0,
            'r_refuse_all':     0.0,
            'raw_refuse_all':   0,
            'r_success':        0.0,
            'r_step':           0.0,
            'r_headroom':       0.0,
            'raw_near':         0.0,
            'raw_route_dist_m': float('nan'),
            'r_found':          0.0,
            'raw_goal_switch':  0,
            'raw_refuse_lost':      float('nan'),
            'raw_refuse_new_value': float('nan'),
            'raw_dist_progress':   float('nan'),
            'raw_fmm_mean_m':      float('nan'),
            'raw_dtg_m':           float('nan'),
            'raw_mem_used_bytes':  float('nan'),
            'raw_mem_over_frac':   float('nan'),
            'raw_mem_slack_frac':  float('nan'),
            'raw_frac_split':      float('nan'),
            'raw_frac_merge':      float('nan'),
            'raw_mem_before_frac': float('nan'),
            'raw_mem_after_frac':  float('nan'),
            'budget_zone':        '',
        }

        if np.isfinite(cur_dist):
            progress = (self._prev_dist - float(cur_dist)) / max(self._init_dist, 1e-6)
            bd['raw_dist_progress'] = float(progress)
            bd['raw_dtg_m']         = float(cur_dist)
            if self._w_dist != 0.0:
                bd['r_dist'] = self._w_dist * float(progress)
            if self._w_dtg != 0.0:
                bd['r_dtg'] = self._w_dtg * -float(cur_dist)

        fmm_raw = fmm_reward(self._nav_agent.agent_helper, self._map_res_cm)
        bd['raw_fmm_mean_m'] = float(fmm_raw)
        if self._w_fmm != 0.0:
            bd['r_fmm'] = self._w_fmm * float(fmm_raw)

        if self._budget > 0 and self._global_map_3D is not None:
            used = float(self._global_map_3D.byte_size())
            over  = max(0.0, used - self._budget) / self._budget
            slack = max(0.0, self._budget - used) / self._budget
            bd['raw_mem_used_bytes'] = used
            bd['raw_mem_over_frac']  = over
            bd['raw_mem_slack_frac'] = slack
            if self._w_over != 0.0:
                # Cap the over-fraction so a map far over budget does not produce
                # a runaway penalty that drowns the path-fidelity signal.
                bd['r_over']  = -self._w_over * min(over, self._over_cap)
            if self._w_slack != 0.0:
                bd['r_slack'] = self._w_slack * slack
            if self._w_recov != 0.0 and over > 0 and self._last_actions_np is not None:
                vm = self._valid_mask_np
                if vm is not None and vm.any():
                    n_merge = int(np.sum((self._last_actions_np == MERGE) & vm))
                    bd['r_recov'] = self._w_recov * over * n_merge / int(vm.sum())

            # Step-function budget reward (three zones).
            if used > self._budget:
                bd['budget_zone'] = 'over'
                zone_r = self._r_zone_over
            elif used < self._r_zone_lo * self._budget:
                bd['budget_zone'] = 'under'
                zone_r = self._r_zone_under
            else:
                bd['budget_zone'] = 'ok'
                zone_r = self._r_zone_ok
            if self._w_budget_zone != 0.0:
                bd['r_budget_zone'] = self._w_budget_zone * zone_r

        # Piecewise-linear budget reward.
        if self._w_budget_linear != 0.0 and self._budget > 0 \
                and self._global_map_3D is not None:
            used  = float(self._global_map_3D.byte_size())
            ratio = used / self._budget
            peak  = self._bl_ratio_peak
            r_lo  = self._bl_r_lo
            r_pk  = self._bl_r_peak
            if ratio <= peak:
                slope = (r_pk - r_lo) / peak
                raw = r_lo + slope * ratio
            else:
                slope = (r_lo - r_pk) / (self._bl_ratio_end - peak)
                raw = r_pk + slope * (ratio - peak)
            bd['r_budget_linear'] = self._w_budget_linear * raw

        # Action shaping: fraction SPLIT / MERGE.
        frac_split = 0.0
        frac_merge = 0.0
        have_actions = False
        if self._last_actions_np is not None and self._valid_mask_np is not None:
            vm = self._valid_mask_np
            if vm.any():
                have_actions = True
                n_valid = float(vm.sum())
                frac_split = float(np.sum((self._last_actions_np == SPLIT) & vm)) / n_valid
                frac_merge = float(np.sum((self._last_actions_np == MERGE) & vm)) / n_valid
                bd['raw_frac_split'] = frac_split
                bd['raw_frac_merge'] = frac_merge
                if self._w_fine != 0.0 or self._w_split_all != 0.0:
                    bd['r_fine'] = (self._w_fine + self._w_split_all) * frac_split

        # One-sided memory reward. Uses mem_BEFORE the action so the signal
        # depends on the state the policy reacted to.
        #   f < 1 (under): r_mem = w_mem * (frac_split - frac_merge) * (1 - f)
        #                  SPLIT rewarded, MERGE penalised, scaled by headroom.
        #   f >= 1 (over): r_mem = w_mem * frac_split * clip(1 - f, -3, 0)
        #                  SPLIT penalised; MERGE is neutral (no positive
        #                  "rescue" attractor that pays the policy to live
        #                  over budget). MERGE is still favoured indirectly
        #                  via value propagation: merging now lowers future f
        #                  and unlocks future under-budget SPLIT reward.
        if self._w_mem != 0.0 and self._budget > 0 and have_actions:
            f = self._mem_before_bytes / self._budget
            bd['raw_mem_before_frac'] = float(f)
            if f < 1.0:
                bd['r_mem'] = self._w_mem * (frac_split - frac_merge) * (1.0 - f)
            else:
                shaping = float(np.clip(1.0 - f, -3.0, 0.0))
                bd['r_mem'] = self._w_mem * frac_split * shaping

        # Potential-based memory-distance shaping. Φ(s) = -|f - target|, so
        # r = Φ(after) - Φ(before) = |f_before - target| - |f_after - target|.
        # Positive when this step's action moved memory toward the target.
        if self._w_mem_dist != 0.0 and self._budget > 0 \
                and self._global_map_3D is not None:
            f_after  = float(self._global_map_3D.byte_size()) / self._budget
            f_before = self._mem_before_bytes / self._budget
            tgt = self._mem_target
            bd['raw_mem_after_frac'] = f_after
            bd['r_mem_dist'] = self._w_mem_dist * (
                abs(f_before - tgt) - abs(f_after - tgt))

        # Path-fidelity penalty: this step's SPLIT/MERGE lengthened (or blocked)
        # the planned route to the goal. Δpath>0 → route got longer (a MERGE bulged
        # the obstacle footprint onto the path); Δpath=inf → route blocked → full
        # cap penalty. nan (not measured / FMM failed) → no signal this step.
        if self._w_dpath != 0.0:
            dp = self._last_dpath
            if np.isinf(dp):
                pen = self._dpath_cap
                bd['raw_dpath'] = self._dpath_cap
            elif np.isfinite(dp):
                pen = float(np.clip(dp, 0.0, self._dpath_cap))
                bd['raw_dpath'] = float(dp)
            else:
                pen = 0.0
            bd['r_dpath'] = -self._w_dpath * pen

        # Reachability shaping on the post-action map (route broken = goal
        # unreachable). Two parts summed into r_unreach:
        #   flat  (-w_unreach * unreach_now): a standing cost while broken —
        #         discourages parking in the route-broken state.
        #   recov (-w_unreach_recov * Δunreach): potential-based, rewards the
        #         transition of REOPENING the route (+) and penalises newly
        #         BLOCKING it (-). The flat term alone is inert once already
        #         broken (a constant the action can't move); recov restores the
        #         gradient back to a reachable map. See thr_v5 post-mortem.
        if (self._w_unreach != 0.0 or self._w_unreach_recov != 0.0) \
                and self._measure_dpath:
            unreach_now  = 0.0 if self._last_reachable else 1.0
            unreach_prev = 0.0 if self._prev_reachable else 1.0
            bd['r_unreach'] = (
                -self._w_unreach * unreach_now
                - self._w_unreach_recov * (unreach_now - unreach_prev))
            self._prev_reachable = self._last_reachable

        # Goal switch: PEANUT moved its long-term goal before detecting the
        # object (found_goal 0 in the planner inputs this step runs on), so this
        # step plans to another pixel and r_unreach's recovery half compares two
        # goals. The planner's goal is global_goals (window coordinates) plus the
        # window offset, so a window re-centre moves it too. Point goal:
        # found_goal is always 1, never a switch.
        st = self._nav_agent.agent_states
        goal_px = (int(st.global_goals[0][0]) + int(st.local_map_bounds[0]),
                   int(st.global_goals[0][1]) + int(st.local_map_bounds[2]))
        pin = self._planner_inputs
        found = pin is not None and bool(pin.get('found_goal', 0))
        prev = self._prev_goal_px
        if (prev is not None and not found
                and max(abs(goal_px[0] - prev[0]), abs(goal_px[1] - prev[1])) > 1):
            bd['raw_goal_switch'] = 1
            if self._mask_route_on_goal_switch:
                bd['r_dpath'] = 0.0
                bd['r_unreach'] = 0.0
        self._prev_goal_px = goal_px

        # Route clearance: change in the free margin around the planned route
        # caused by this step's actions (same bracket as dpath). A merge near
        # the corridor thickens obstacles and eats margin before it blocks
        # anything, so this fires on steps where dpath is still zero.
        if np.isfinite(self._last_clear):
            bd['raw_clear'] = float(self._last_clear)
            if self._w_clear != 0.0:
                bd['r_clear'] = self._w_clear * float(self._last_clear)

        # Score-allocation reward: put resolution where the score is high. Reads
        # the axis the policy actually cut on (_th_scores, whatever score mode and
        # rank map produced it) together with the level composition of the same
        # blocks (_th_comp, [frac_fine, frac_med, frac_coarse]). On a rank-
        # normalised axis the score is uniform on (0,1), so raw collapses to
        # 2*Cov(rank, fineness): "are the fine voxels in the high-ranked blocks".
        if self._w_score_alloc != 0.0 and self._th_scores is not None \
                and self._th_comp is not None and len(self._th_scores) > 0 \
                and len(self._th_scores) == len(self._th_comp):
            s = np.clip(np.asarray(self._th_scores, dtype=np.float64), 0.0, 1.0)
            fine = self._th_comp[:, 0] + 0.5 * self._th_comp[:, 1]   # 1=L0 .. 0=L2
            gate = 1.0
            if self._score_alloc_fill_gate and self._budget > 0 and self._global_map_3D is not None:
                gate = min(1.0, float(self._global_map_3D.byte_size()) / self._budget)
            alloc = float(np.mean(s * fine) - gate * np.mean((1.0 - s) * fine))  # ∈[-1,1]
            bd['raw_score_alloc'] = alloc
            bd['r_score_alloc'] = self._w_score_alloc * alloc

        # Budget reward: reward FILLING up to the budget, then penalise overshoot
        # — teaches the fine→coarse dynamic (refine freely while there is budget
        # headroom, then stop splitting / start merging before overflowing).
        #   f <= 1 :  raw = f           (ramp up: a fuller map is better, peak +1
        #                                at the budget — "the budget is to be USED")
        #   f >  1 :  raw = -clip((f-1)/tol, 0, 1)   (bounded overshoot penalty)
        # Asymmetric (unlike the earlier symmetric tent which wrongly punished the
        # low fill at episode start, when refining is correct). Bounded in [-1, 1].
        if self._w_budget_exact != 0.0 and self._budget > 0 \
                and self._global_map_3D is not None:
            f = float(self._global_map_3D.byte_size()) / self._budget
            if f <= 1.0:
                raw = f
            else:
                raw = -min(1.0, (f - 1.0) / self._budget_exact_tol)
            bd['raw_budget_exact'] = raw
            bd['r_budget_exact'] = self._w_budget_exact * raw

        bd['r_total'] = (
            bd['r_dist'] + bd['r_fmm'] + bd['r_dtg']
            + bd['r_over'] + bd['r_slack'] + bd['r_recov']
            + bd['r_budget_zone'] + bd['r_fine']
            + bd['r_budget_linear']
            + bd['r_mem']
            + bd['r_mem_dist']
            + bd['r_score_alloc']
            + bd['r_budget_exact']
            + bd['r_dpath']
            + bd['r_unreach']
            + bd['r_clear']
        )
        self._last_reward_breakdown = bd
        return float(bd['r_total'])

    def _add_frame_terms(self, reward: float, success: float = 0.0) -> float:
        """Reward terms and running stats that depend on the frame the map just
        took in: the fraction it refused, the new-voxel rate, the task value
        lost to the guard (r_refuse), every entry it refused (r_refuse_all,
        weighted up near the long-term goal), the headroom kept while near it
        (r_headroom), plus the terminal success bonus, the first-detection
        bonus and the living cost. Called after update_maps, so the step's
        reward includes the frame its own action left room for."""
        gm = self._global_map_3D
        bd = self._last_reward_breakdown
        adm = gm.admission if gm is not None else {}
        n_adm = int(adm.get('voxels_admitted', 0))
        n_ref = int(adm.get('voxels_refused', 0))
        frac = n_ref / (n_adm + n_ref) if (n_adm + n_ref) > 0 else 0.0
        a = self._ema_alpha
        self._refuse_ema = (1.0 - a) * self._refuse_ema + a * frac
        self._admit_ema  = (1.0 - a) * self._admit_ema + a * float(n_adm)
        self._frame_ema  = (1.0 - a) * self._frame_ema + a * float(n_adm + n_ref)
        lost = new_value = 0.0
        if self._two_axes or self._w_refuse != 0.0:
            refused = adm.get('refused_keys', ())
            new = adm.get('new_keys', ())
            if len(refused):
                lost = float(self._voxel_keys_value(refused).sum())
            new_value = lost + (float(self._voxel_keys_value(new).sum()) if len(new) else 0.0)
        if bd:
            bd['raw_refuse_lost'] = lost
            bd['raw_refuse_new_value'] = new_value
        r = 0.0
        if self._w_refuse != 0.0 and self._refuse_ref > 0:
            r = -self._w_refuse * min(1.0, lost / self._refuse_ref)
        # Route-value-independent refusal count: new voxels, free-count
        # entries and splits the guard dropped this step (mixed units, it is a
        # saturating penalty).
        n_all = n_ref + int(adm.get('fc_refused', 0)) + int(adm.get('splits_refused', 0))
        # Approach: within approach_dist_m of the long-term goal (planned route,
        # after this step's action) refusals weigh (1 + near_mult) and free
        # budget is paid for, so the frame that carries the object fits.
        near = float(np.isfinite(self._route_dist_m)
                     and self._route_dist_m < self._approach_dist_m)
        r_all = 0.0
        if self._w_refuse_all != 0.0:
            r_all = (-self._w_refuse_all * (1.0 + self._near_mult * near)
                     * min(1.0, n_all / self._refuse_all_ref))
        r_head = 0.0
        if self._w_headroom != 0.0:
            used = float(gm.byte_size()) if gm is not None else 0.0
            fill = min(1.0, used / self._budget) if self._budget > 0 else 0.0
            r_head = self._w_headroom * near * (1.0 - fill)
        r_succ = self._w_success * float(success)
        r_step = -self._w_step
        # Once per episode, on the step whose frame made found_goal go 0 -> 1.
        r_found = 0.0
        pin = self._planner_inputs
        if not self._found_rewarded and pin is not None and pin.get('found_goal', 0):
            self._found_rewarded = True
            r_found = self._w_found
        if bd:
            bd['r_refuse'] = r
            bd['r_refuse_all'] = r_all
            bd['raw_refuse_all'] = n_all
            bd['r_headroom'] = r_head
            bd['raw_near'] = near
            bd['raw_route_dist_m'] = self._route_dist_m
            bd['r_success'] = r_succ
            bd['r_step'] = r_step
            bd['r_found'] = r_found
            bd['r_total'] = bd.get('r_total', 0.0) + r + r_all + r_head + r_succ + r_step + r_found
        return float(reward) + r + r_all + r_head + r_succ + r_step + r_found

    # ── internals ─────────────────────────────────────────────────────────────

    def _opt_path_str(self, max_pts: int = 64) -> str:
        """Planned route as ';'-separated "r:c" FULL-map pixels, downsampled.

        agent_helper holds the route in window pixels together with the window
        origin it was traced in; the window re-centres on the agent every step,
        so only full-map coordinates stay comparable across steps. Empty string
        when no route is known (early in an episode, or the FMM found none).
        """
        ah   = self._nav_agent.agent_helper
        path = getattr(ah, 'last_opt_path', None)
        win  = getattr(ah, 'last_opt_path_window', None)
        if not path or win is None:
            return ''
        gx1, _, gy1, _ = win
        stride = max(1, len(path) // max_pts)
        return ';'.join('%d:%d' % (int(r) + gx1, int(c) + gy1)
                        for r, c in path[::stride])

    def _report_mem_trace(self) -> None:
        import gc
        gc.collect()
        rss = _proc_rss_mb()
        trimmed = float('nan')
        if self._mem_trim:
            # Hand freed heap back to the OS: a large drop here means the
            # growth was allocator fragmentation, not live data.
            try:
                import ctypes
                ctypes.CDLL('libc.so.6').malloc_trim(0)
                trimmed = _proc_rss_mb()
            except Exception:
                pass
        scene = os.path.basename(self._scene_id)[:11]
        if not self._mem_trace_alloc:
            print('[mem_trace] env %d ep %d scene %s rss %.0f MB after_trim %.0f MB' % (
                self._env_id, getattr(self, '_ep_index', 0), scene, rss, trimmed), flush=True)
            self._ep_index = getattr(self, '_ep_index', 0) + 1
            return
        import tracemalloc
        snap = tracemalloc.take_snapshot()
        cur, peak = tracemalloc.get_traced_memory()
        print('[mem_trace] env %d ep %d scene %s rss %.0f MB after_trim %.0f MB traced %.0f MB' % (
            self._env_id, getattr(self, '_ep_index', 0), scene, rss, trimmed, cur / 1e6), flush=True)
        if self._mem_snap is not None:
            stats = snap.compare_to(self._mem_snap, 'lineno')
            for s in stats[:10]:
                if s.size_diff <= 0:
                    break
                fr = s.traceback[0]
                print('[mem_trace]   +%7.2f MB  (%d blocks)  %s:%d' % (
                    s.size_diff / 1e6, s.count_diff, fr.filename.split('/')[-1], fr.lineno), flush=True)
            # Largest live allocation sites, for what is retained.
            top = snap.statistics('lineno')[:5]
            for s in top:
                fr = s.traceback[0]
                print('[mem_trace]   live %7.1f MB  %s:%d' % (
                    s.size / 1e6, fr.filename.split('/')[-1], fr.lineno), flush=True)
        self._mem_snap = snap
        self._ep_index = getattr(self, '_ep_index', 0) + 1

    # ── two-axis helpers ──────────────────────────────────────────────────────

    def _update_value_field(self) -> bool:
        """Refresh the full-map route value field, value = exp(-d / scale) with d
        the distance (cm) to the planned route, max over the real route and the
        optimistic one (low-confidence obstacles dropped). Kept from the last
        step when no route can be traced, so a broken route does not reshuffle
        the axes. Returns True when a new field was computed.
        The refresh has two halves so the route FMMs can run in helper processes
        while the caller does other work in between: _value_field_begin starts
        them, _value_field_end collects them and builds the field."""
        return self._value_field_end(self._value_field_begin())

    def _value_field_begin(self):
        """First half of the refresh: read the planning window off the 2D map,
        start the real route in helper slot 0, build the confidence map at the
        window's obstacle pixels (the only pixels it is read at) and start the
        optimistic route in slot 1. Returns the token _value_field_end needs,
        or None when no refresh is possible. A route without a helper
        slot is traced in _value_field_end, in this process."""
        pin = self._planner_inputs
        gm  = self._global_map_3D
        if pin is None or gm is None:
            return None
        gm2d = getattr(self._nav_agent.agent_states, 'global_map_2D', None)
        if gm2d is None:
            return None
        try:
            sx, sy, _so, gx1, gx2, gy1, gy2 = [float(v) for v in pin['pose_pred']]
            gx1, gx2, gy1, gy2 = int(gx1), int(gx2), int(gy1), int(gy2)
            res = self._map_res_cm
            H, W = gx2 - gx1, gy2 - gy1
            sr = min(max(int(sy * 100.0 / res - gx1), 0), H - 1)
            sc = min(max(int(sx * 100.0 / res - gy1), 0), W - 1)
            # Only the obstacle and explored channels of the window leave the GPU.
            m = gm2d[:2, gx1:gx2, gy1:gy2]
            m = m.detach().cpu().numpy() if hasattr(m, 'detach') else np.asarray(m)
            obst = m[0] > 0.5
            expl = m[1]
            goal = np.asarray(pin['goal'])
            ah   = self._nav_agent.agent_helper
            # Copies: _early_plan may draw into the helper's maps before
            # _value_field_end reads these.
            coll = ah.collision_map[gx1:gx2, gy1:gy2].copy()
            vis  = ah.visited_vis[gx1:gx2, gy1:gy2].copy()
            db   = self._nav_agent.agent_states.delta_buffer_3D
            tok = {'win': (gx1, gx2, gy1, gy2), 'res': res, 'start': (sr, sc),
                   'obst': obst, 'expl': expl, 'goal': goal, 'coll': coll, 'vis': vis,
                   'selem': ah.selem, 'full': (int(db._full_h), int(db._full_w)),
                   'obst_opt': None, 'real_slot': None, 'opt_slot': None}
            pool = self._fmm_pool()
            if pool is not None:
                try:
                    pool.submit(0, 'corridor', obst, expl, (sr, sc), goal, coll, vis, ah.selem,
                                pessimistic=False, return_route=True,
                                fmm_band=self._route_bands[0])
                    tok['real_slot'] = 0
                except Exception as e:
                    pool = self._drop_fmm_pool(e)
            if self._value_field_optimistic:
                # The confidence map is read only at the window's obstacle
                # pixels. Both paths give the same values there; the pixel
                # path is the cheaper one when those pixels are few next to
                # the columns of the whole map.
                rows, cols = np.nonzero(obst)
                px = ((rows + gx1, cols + gy1)
                      if 2 * len(rows) < gm.column_pixel_count() else None)
                if self._column_blocks:
                    conf_full = gm.confidence_map_2D(
                        tok['full'][0], tok['full'][1],
                        z_lo_cm=self._bev_z_lo_cm, z_hi_cm=self._bev_z_hi_cm,
                        base_res_cm=GLOBAL_MAP_BASE_RES_CM, pixels=px)
                else:
                    conf_full = gm.confidence_map_2D(tok['full'][0], tok['full'][1], pixels=px)
                conf = conf_full[gx1:gx2, gy1:gy2]
                tok['obst_opt'] = obst & ~(np.isfinite(conf) & (conf < self._dualpath_conf_tau))
                if pool is not None and self._fmm_workers >= 2:
                    try:
                        pool.submit(1, 'corridor', tok['obst_opt'], expl, (sr, sc), goal, coll,
                                    vis, ah.selem, pessimistic=False,
                                    fmm_band=self._route_bands[1])
                        tok['opt_slot'] = 1
                    except Exception as e:
                        pool = self._drop_fmm_pool(e)
            return tok
        except Exception:
            return None

    def _value_field_end(self, tok) -> bool:
        """Second half of the refresh: collect the routes (or trace them here),
        then the distance transform and the field. Returns True when a new
        field was computed."""
        if tok is None:
            return False
        from sharp.rl.path_corridor import path_corridor_mask, route_value_field
        try:
            gx1, gx2, gy1, gy2 = tok['win']
            rest = (tok['start'], tok['goal'], tok['coll'], tok['vis'], tok['selem'])
            corr_real, route = None, []
            pool = self._fmm_pool()
            if tok['real_slot'] is not None and pool is not None:
                try:
                    corr_real, route = pool.result(tok['real_slot'], self._route_bands[0])
                except Exception as e:
                    # A helper that fails falls back to this process, same result.
                    pool = self._drop_fmm_pool(e)
                    tok['real_slot'] = None
            if tok['real_slot'] is None or pool is None:
                corr_real, route = path_corridor_mask(
                    tok['obst'], tok['expl'], *rest, pessimistic=False,
                    return_route=True, fmm_band=self._route_bands[0])
            corr_opt = None
            if self._value_field_optimistic:
                if tok['opt_slot'] is not None and pool is not None:
                    try:
                        corr_opt = pool.result(tok['opt_slot'], self._route_bands[1])
                    except Exception as e:
                        pool = self._drop_fmm_pool(e)
                        tok['opt_slot'] = None
                if tok['opt_slot'] is None or pool is None:
                    corr_opt = path_corridor_mask(
                        tok['obst_opt'], tok['expl'], *rest, pessimistic=False,
                        fmm_band=self._route_bands[1])
            if route:
                # The planned route itself, full-map pixels, for r_clear.
                self._route_full = np.asarray(route, dtype=np.int64) + np.array([gx1, gy1])
            field = route_value_field((corr_real, corr_opt), tok['full'], tok['win'],
                                      tok['res'], self._value_scale_cm)
            if field is None:
                return False
            self._value_field = field.astype(np.float32)
            self._value_field_max = None
            return True
        except Exception:
            return False

    def _fmm_pool(self):
        """The helper pool of fmm_workers (one per process, shared by the envs it
        builds), started on first use. None when helpers are off."""
        if self._fmm_workers <= 0:
            return None
        if self._fmm_pool_obj is None:
            try:
                from sharp.rl.route_worker import shared_pool
                self._fmm_pool_obj = shared_pool(self._fmm_workers)
            except Exception as e:
                return self._drop_fmm_pool(e)
        return self._fmm_pool_obj

    def _drop_fmm_pool(self, err):
        """Stop using the helpers for the rest of this env's life; every FMM then
        runs in this process, with the same result. Returns None."""
        print(f'[goar_env] fmm_workers off after an error: {err!r}', flush=True)
        if self._fmm_pool_obj is not None:
            try:
                from sharp.rl.route_worker import drop_shared_pool
                drop_shared_pool()
            except Exception:
                pass
        self._fmm_pool_obj = None
        self._fmm_workers = 0
        return None

    def _early_plan(self) -> None:
        """Run the navigation planner of the next step now, while the route
        helpers march, and keep its action for the next step (plan_in_value_wait).

        The planner reads the planner inputs of update_maps (a snapshot of the 2D
        map, fixed until the next frame) and its own state (pose history,
        collision and visited maps, counters). Between here and the next step's
        call nothing else changes that state, and the only reader of it is the
        reward's path-length measure, which reads the collision and visited
        windows: copies of them as they are now go to it (_planned_dist_now).
        The policy's decision and the actions change the 3D map and the live 2D
        map, which the planner does not read, and they draw no random numbers.
        So the plan made here is the plan the next step would make, the random
        draws of its untrap recovery included."""
        if (not self._plan_in_value_wait or not self._early_plan_ok
                or self._planner_inputs is None
                or getattr(self._nav_agent.args, 'visualize', 0)):
            return
        self._early_plan_ok = False
        pin = self._planner_inputs
        try:
            gx1, gx2, gy1, gy2 = (int(float(v)) for v in pin['pose_pred'][3:7])
            ah = self._nav_agent.agent_helper
            self._pre_plan = (pin, ah.collision_map[gx1:gx2, gy1:gy2].copy(),
                              ah.visited_vis[gx1:gx2, gy1:gy2].copy())
        except Exception:
            self._pre_plan = None
            return
        self._early_nav = (pin, self._nav_agent.plan_step(pin))

    def _prefetch_planner_fmm(self) -> None:
        """Start the planner's FMM for the next step in helper slot 2, right after
        the frame is in the map. The planner reads a snapshot of the 2D map taken
        in update_maps, so its input is fixed from here on and does not depend
        on the policy's next decision or on the actions. The planner picks the
        field up only when its own inputs match the ones sent, and marches
        itself otherwise."""
        if self._planner_inputs is None or self._fmm_workers < 3:
            return
        pool = self._fmm_pool()
        if pool is None:
            return
        try:
            self._nav_agent.agent_helper.prefetch_planner_fmm(self._planner_inputs, pool, 2)
        except Exception as e:
            self._drop_fmm_pool(e)

    def _column_stride_cm(self) -> float:
        from sharp.rl.block_features import _block_center_world_cm
        return float(
            _block_center_world_cm((1, 0, 0), GLOBAL_MAP_BASE_RES_CM, self._block_group_shift)[0]
            - _block_center_world_cm((0, 0, 0), GLOBAL_MAP_BASE_RES_CM, self._block_group_shift)[0])

    def _footprint_half(self) -> int:
        """Half side, in pixels, of the window a column footprint covers."""
        return max(1, int((self._column_stride_cm() / 2.0) / self._map_res_cm))

    def _footprint_max(self, field: np.ndarray) -> np.ndarray:
        """Full-map field dilated to each pixel's column footprint."""
        from scipy.ndimage import maximum_filter
        return maximum_filter(field, size=2 * self._footprint_half() + 1, mode='nearest')

    def _column_pixels(self, fm: np.ndarray, ixs: np.ndarray):
        """Map pixel (rows, cols) of each column's centre, clipped into fm."""
        centers = ((np.asarray(ixs, dtype=np.float64) + 0.5)
                   * self._column_stride_cm()).astype(np.float32)
        db = self._nav_agent.agent_states.delta_buffer_3D
        rows, cols = db.world_cm_to_full_map_pixel(centers)
        rows = np.clip(rows, 0, fm.shape[0] - 1)
        cols = np.clip(cols, 0, fm.shape[1] - 1)
        return rows, cols

    def _sample_columns(self, fm: np.ndarray, ixs: np.ndarray) -> np.ndarray:
        """Read a footprint-dilated full-map field at each column's centre."""
        rows, cols = self._column_pixels(fm, ixs)
        return fm[rows, cols]

    def _sample_columns_max(self, field: np.ndarray, ixs: np.ndarray) -> np.ndarray:
        """Max of a full-map field over each column's footprint: the value the
        footprint-dilated field has at the column centre, read without
        dilating the whole map."""
        from sharp.agent.utils.edt import footprint_max_at
        rows, cols = self._column_pixels(field, ixs)
        return footprint_max_at(field, rows, cols, self._footprint_half())

    def _column_values(self, ixs: np.ndarray) -> np.ndarray:
        """value_i per column: max of the route value field over the column's
        footprint. All ones while no route has ever been traced."""
        K = len(ixs)
        if K == 0:
            return np.zeros(0, dtype=np.float64)
        if self._value_mode == 'radius':
            return (self._column_robot_dist_cm(ixs) <= self._value_radius_cm).astype(np.float64)
        if self._value_field is None:
            return np.ones(K, dtype=np.float64)
        return self._sample_columns_max(self._value_field, ixs).astype(np.float64)

    def _column_robot_dist_cm(self, ixs: np.ndarray) -> np.ndarray:
        """Floor-plane distance from each column's centre to the robot, cm."""
        stride = self._column_stride_cm()
        centers = (np.asarray(ixs, dtype=np.float64)[:, :2] + 0.5) * stride
        rx, ry, _ = self._robot_xyz_cm()
        return np.hypot(centers[:, 0] - rx, centers[:, 1] - ry)

    def _forget_far_columns(self) -> int:
        """Erase every voxel farther than forget_radius_m from the robot on
        the floor plane, at every level and in or out of the height band, and
        repaint the 2D map. Returns the number of voxels erased."""
        gm = self._global_map_3D
        if gm is None or self._forget_radius_cm <= 0.0:
            return 0
        rx, ry, _ = self._robot_xyz_cm()
        res = GLOBAL_MAP_BASE_RES_CM
        n = 0
        for level in range(gm.num_levels):
            keys = list(gm.levels[level].keys())
            if not keys:
                continue
            stride = 1 << LEVEL_SHIFTS[level]
            k = np.asarray(keys, dtype=np.float64)
            centers = (k * stride + stride * 0.5) * res
            far = np.flatnonzero(np.hypot(centers[:, 0] - rx, centers[:, 1] - ry)
                                 > self._forget_radius_cm)
            for i in far:
                gm.erase(centers[i].astype(np.float32))
            n += len(far)
        if n:
            buf = self._nav_agent.agent_states.delta_buffer_3D
            buf.apply_to_global_map_2D(self._nav_agent.agent_states.global_map_2D)
        return n

    def _goal_class_columns(self, ixs: np.ndarray) -> np.ndarray:
        """Columns whose footprint holds the goal category on global_map_2D
        (channel 4 + goal_cat, the one agent_state's goal test reads). All
        False with no object goal, i.e. in point mode."""
        st = self._nav_agent.agent_states
        cat = int(getattr(st, 'goal_cat', -1))
        if len(ixs) == 0 or cat < 0:
            return np.zeros(len(ixs), dtype=bool)
        m = st.global_map_2D[4 + cat]
        m = (m.detach().cpu().numpy() if hasattr(m, 'detach') else np.asarray(m)) > 0
        return self._sample_columns_max(m.astype(np.float32), ixs) > 0

    def _voxel_keys_value(self, keys) -> np.ndarray:
        """Route value at the map pixel of each (level, key) voxel."""
        n = len(keys)
        if n == 0:
            return np.zeros(0, dtype=np.float64)
        if self._value_field is None:
            return np.ones(n, dtype=np.float64)
        lv = np.fromiter((k[0] for k in keys), dtype=np.int64, count=n)
        ix = np.array([k[1] for k in keys], dtype=np.float64).reshape(n, 3)
        scale = (1 << np.asarray(LEVEL_SHIFTS, dtype=np.int64))[lv].astype(np.float64)
        world = (ix + 0.5) * scale[:, None] * GLOBAL_MAP_BASE_RES_CM
        db = self._nav_agent.agent_states.delta_buffer_3D
        rows, cols = db.world_cm_to_full_map_pixel(world)
        f = self._value_field
        rows = np.clip(rows, 0, f.shape[0] - 1)
        cols = np.clip(cols, 0, f.shape[1] - 1)
        return f[rows, cols].astype(np.float64)

    def _insert_priority(self, fine_ix: np.ndarray, feats: np.ndarray) -> np.ndarray:
        """Write order for a frame: in-band voxels first, by route value, then
        the out-of-band ones. A cut frame drops the ceiling before the doorway.
        With protect_goal_class, points segmented as the goal category go first
        of all: a cut frame must not drop the object PEANUT's STOP test needs."""
        gm = self._global_map_3D
        n = len(fine_ix)
        pr = np.zeros(n, dtype=np.float64)
        if gm is None or n == 0:
            return pr
        inb = gm.l2_in_band(fine_ix[:, 2] >> LEVEL_SHIFTS[2])
        if inb.any():
            if self._value_field is None:
                pr[inb] = 1.0
            else:
                world = (fine_ix[inb].astype(np.float64) + 0.5) * GLOBAL_MAP_BASE_RES_CM
                db = self._nav_agent.agent_states.delta_buffer_3D
                rows, cols = db.world_cm_to_full_map_pixel(world)
                f = self._value_field
                rows = np.clip(rows, 0, f.shape[0] - 1)
                cols = np.clip(cols, 0, f.shape[1] - 1)
                pr[inb] = 1.0 + f[rows, cols]
        if self._protect_goal_class or self._protect_goal_class_admit:
            # feats channel 1 + c is semantic category c (mapping.py), the
            # same c that agent_state reads at global_map_2D channel 4 + c.
            cat = int(getattr(self._nav_agent.agent_states, 'goal_cat', -1))
            if 0 <= cat < np.asarray(feats).shape[1] - 1:
                pr[np.asarray(feats)[:, 1 + cat] > 0] = 3.0
        return pr

    def _route_clearance_now(self) -> float:
        """Mean free margin along the planned route, in robot radii: the
        distance transform of the obstacle map read at every route cell, capped
        at clear_cap. The route is the one traced when the value field was last
        refreshed (full-map pixels), the obstacle map is the live one, so the
        before/after pair around the actions is a clean counterfactual. nan
        when no route is known."""
        from scipy.ndimage import distance_transform_edt
        route = self._route_full
        gm2d = getattr(self._nav_agent.agent_states, 'global_map_2D', None)
        if route is None or len(route) == 0 or gm2d is None:
            return float('nan')
        try:
            col_rad = max(1.0, float(getattr(self._nav_agent.args, 'col_rad', 4.0)))
            pad = int(self._clear_cap * col_rad) + 1
            m = gm2d[0]
            m = m.detach().cpu().numpy() if hasattr(m, 'detach') else np.asarray(m)
            H, W = m.shape
            r0 = max(0, int(route[:, 0].min()) - pad); r1 = min(H, int(route[:, 0].max()) + pad + 1)
            c0 = max(0, int(route[:, 1].min()) - pad); c1 = min(W, int(route[:, 1].max()) + pad + 1)
            obst = m[r0:r1, c0:c1] > 0.5
            if not obst.any():
                return float(self._clear_cap)
            edt = distance_transform_edt(~obst)
            r = np.clip(route[:, 0] - r0, 0, edt.shape[0] - 1)
            c = np.clip(route[:, 1] - c0, 0, edt.shape[1] - 1)
            return float(np.minimum(edt[r, c] / col_rad, self._clear_cap).mean())
        except Exception:
            return float('nan')

    def _planned_dist_now(self) -> float:
        """FMM path length from the robot to the current goal on the LIVE obstacle
        map (global_map_2D channel 0), using this step's goal/start/window. Called
        before and after _apply_actions to form the within-step counterfactual."""
        pin = self._planner_inputs
        if pin is None:
            return float('nan')
        ah    = self._nav_agent.agent_helper
        gm2d  = getattr(self._nav_agent.agent_states, 'global_map_2D', None)
        if gm2d is None:
            return float('nan')
        try:
            sx, sy, _so, gx1, gx2, gy1, gy2 = [float(v) for v in pin['pose_pred']]
            gx1, gx2, gy1, gy2 = int(gx1), int(gx2), int(gy1), int(gy2)
            res = self._map_res_cm
            H, W = gx2 - gx1, gy2 - gy1
            sr = min(max(int(sy * 100.0 / res - gx1), 0), H - 1)
            sc = min(max(int(sx * 100.0 / res - gy1), 0), W - 1)
            obst = gm2d[0, gx1:gx2, gy1:gy2]
            obst = obst.detach().cpu().numpy() if hasattr(obst, 'detach') else np.asarray(obst)
            obst = obst > 0.5
            goal = np.asarray(pin['goal'])
            pre = self._pre_plan
            if pre is not None and pre[0] is pin:
                # The next plan already ran (_early_plan): these are the windows
                # as they were before it, the ones this measure reads in the
                # order without the early plan.
                coll, vis = pre[1], pre[2]
            else:
                coll = ah.collision_map[gx1:gx2, gy1:gy2]
                vis  = ah.visited_vis[gx1:gx2, gy1:gy2]
            d = _planned_path_len(obst, (sr, sc), goal, coll, vis, ah.selem,
                                  hint=self._dpath_hint if self._reward_fmm_band else None)
            self._dpath_hint = d if np.isfinite(d) else None
            return d
        except Exception:
            return float('nan')

    def _path_corridor_block_mask(self):
        """Boolean (K,) over self._block_ixs: True if the block's footprint lies on
        the planned route corridor (robot→goal). The corridor is routed on the
        observed obstacle map, or — when onpath_optimistic — on the confidence-gated
        (optimistic) map where low-confidence obstacle cells are dropped, so the
        corridor follows the shortcut the map could expose. Protects doorways /
        chokepoints from MERGE so a single coarsening can't close the route. None if
        it cannot be computed (no planner inputs / goal unreachable on known space
        yet). Mirrors the window/start/goal construction of _planned_dist_now, then
        tests each super-block footprint."""
        from sharp.rl.path_corridor import path_corridor_mask
        from sharp.rl.block_features import _block_center_world_cm
        # Clear any stale route up front: every code path below either overwrites
        # last_opt_path with a fresh route or leaves it None. Without this, an early
        # return / exception keeps the PREVIOUS step's route on screen forever (the
        # cyan path "freezes" and stops updating) instead of disappearing.
        ah0 = getattr(self._nav_agent, 'agent_helper', None)
        if ah0 is not None:
            ah0.last_opt_path = None
            ah0.last_opt_path_window = None
        pin = self._planner_inputs
        if pin is None or self._block_ixs is None or len(self._block_ixs) == 0:
            return None
        gm2d = getattr(self._nav_agent.agent_states, 'global_map_2D', None)
        if gm2d is None:
            return None
        try:
            sx, sy, _so, gx1, gx2, gy1, gy2 = [float(v) for v in pin['pose_pred']]
            gx1, gx2, gy1, gy2 = int(gx1), int(gx2), int(gy1), int(gy2)
            res = self._map_res_cm
            H, W = gx2 - gx1, gy2 - gy1
            sr = min(max(int(sy * 100.0 / res - gx1), 0), H - 1)
            sc = min(max(int(sx * 100.0 / res - gy1), 0), W - 1)
            m = gm2d.detach().cpu().numpy() if hasattr(gm2d, 'detach') else np.asarray(gm2d)
            obst = m[0, gx1:gx2, gy1:gy2] > 0.5
            expl = m[1, gx1:gx2, gy1:gy2]
            goal = np.asarray(pin['goal'])
            ah   = self._nav_agent.agent_helper
            coll = ah.collision_map[gx1:gx2, gy1:gy2]
            vis  = ah.visited_vis[gx1:gx2, gy1:gy2]

            # Optimistic route: drop obstacle cells with conf < tau so contested /
            # over-thick chokepoints are treated as passable when routing.
            obst_route = obst
            gm = self._global_map_3D
            if self._onpath_optimistic and gm is not None:
                db = self._nav_agent.agent_states.delta_buffer_3D
                if self._column_blocks:
                    conf_full = gm.confidence_map_2D(
                        int(db._full_h), int(db._full_w),
                        z_lo_cm=self._bev_z_lo_cm, z_hi_cm=self._bev_z_hi_cm,
                        base_res_cm=GLOBAL_MAP_BASE_RES_CM)
                else:
                    conf_full = gm.confidence_map_2D(int(db._full_h), int(db._full_w))
                conf = conf_full[gx1:gx2, gy1:gy2]
                obst_route = obst & ~(np.isfinite(conf) & (conf < self._dualpath_conf_tau))

            corridor, route_cells = path_corridor_mask(
                obst_route, expl, (sr, sc), goal, coll, vis, ah.selem,
                pessimistic=self._corridor_pessimistic, return_route=True)
            # Persist the route (window pixels + window origin) for visualization:
            # _visualize draws it on the BEV panel as the optimistic planned path.
            ah.last_opt_path = route_cells
            ah.last_opt_path_window = (gx1, gx2, gy1, gy2)
            if corridor is None:
                return None

            # Map each super-block centre → full-map pixel → window pixel, and flag
            # it on-path if its footprint (half-edge in px) overlaps the corridor.
            stride_cm = float(_block_center_world_cm(
                (1, 0, 0), GLOBAL_MAP_BASE_RES_CM, self._block_group_shift)[0]
                - _block_center_world_cm(
                    (0, 0, 0), GLOBAL_MAP_BASE_RES_CM, self._block_group_shift)[0])
            half = max(1, int((stride_cm / 2.0) / res))
            db = self._nav_agent.agent_states.delta_buffer_3D
            centers = np.array(
                [_block_center_world_cm(tuple(int(v) for v in ix),
                                        GLOBAL_MAP_BASE_RES_CM, self._block_group_shift)
                 for ix in self._block_ixs], dtype=np.float32)
            rows, cols = db.world_cm_to_full_map_pixel(centers)
            mask = np.zeros(len(self._block_ixs), dtype=bool)
            for i in range(len(self._block_ixs)):
                wr, wc = int(rows[i]) - gx1, int(cols[i]) - gy1
                r0, r1 = max(0, wr - half), min(H, wr + half + 1)
                c0, c1 = max(0, wc - half), min(W, wc + half + 1)
                if r0 < r1 and c0 < c1 and corridor[r0:r1, c0:c1].any():
                    mask[i] = True
            return mask
        except Exception:
            return None

    def _dualpath_block_scores(self):
        """Per-super-block (K,) score = max(exp(-λ·d_real), exp(-λ·d_opt)):
        closeness to the REAL planned route AND to the OPTIMISTIC route where
        low-confidence obstacle cells (conf < dualpath_conf_tau) are removed
        before routing — so contested/over-thick chokepoints the real route
        avoids score high on the optimistic side. None if uncomputable."""
        from scipy.ndimage import distance_transform_edt
        from sharp.rl.path_corridor import path_corridor_mask
        from sharp.rl.block_features import _block_center_world_cm
        pin = self._planner_inputs
        gm  = self._global_map_3D
        if (pin is None or gm is None or self._block_ixs is None
                or len(self._block_ixs) == 0):
            return None
        gm2d = getattr(self._nav_agent.agent_states, 'global_map_2D', None)
        if gm2d is None:
            return None
        try:
            sx, sy, _so, gx1, gx2, gy1, gy2 = [float(v) for v in pin['pose_pred']]
            gx1, gx2, gy1, gy2 = int(gx1), int(gx2), int(gy1), int(gy2)
            res = self._map_res_cm
            H, W = gx2 - gx1, gy2 - gy1
            sr = min(max(int(sy * 100.0 / res - gx1), 0), H - 1)
            sc = min(max(int(sx * 100.0 / res - gy1), 0), W - 1)
            m = gm2d.detach().cpu().numpy() if hasattr(gm2d, 'detach') else np.asarray(gm2d)
            obst = m[0, gx1:gx2, gy1:gy2] > 0.5
            expl = m[1, gx1:gx2, gy1:gy2]
            goal = np.asarray(pin['goal'])
            ah   = self._nav_agent.agent_helper
            coll = ah.collision_map[gx1:gx2, gy1:gy2]
            vis  = ah.visited_vis[gx1:gx2, gy1:gy2]
            db   = self._nav_agent.agent_states.delta_buffer_3D
            # Confidence crop (band-filtered in column mode), used to gate the
            # optimistic obstacle map: drop obstacle cells with conf < tau.
            if self._column_blocks:
                conf_full = gm.confidence_map_2D(
                    int(db._full_h), int(db._full_w),
                    z_lo_cm=self._bev_z_lo_cm, z_hi_cm=self._bev_z_hi_cm,
                    base_res_cm=GLOBAL_MAP_BASE_RES_CM)
            else:
                conf_full = gm.confidence_map_2D(int(db._full_h), int(db._full_w))
            conf = conf_full[gx1:gx2, gy1:gy2]
            tau = self._dualpath_conf_tau
            obst_opt = obst & ~(np.isfinite(conf) & (conf < tau))

            # pessimistic=False (unexplored treated free) so a route to the goal
            # exists even before the goal region is observed — else the corridor
            # is None whenever the goal is in unexplored space and the score
            # collapses to ~0 everywhere. The real↔optimistic difference is then
            # purely the confidence-gating of obstacles (obst vs obst_opt).
            corr_real = path_corridor_mask(obst, expl, (sr, sc), goal, coll, vis,
                                           ah.selem, pessimistic=False)
            corr_opt  = path_corridor_mask(obst_opt, expl, (sr, sc), goal, coll, vis,
                                           ah.selem, pessimistic=False)
            lam = self._dualpath_lambda

            def _onfield(corr):
                if corr is None or not corr.any():
                    return np.zeros((H, W), dtype=np.float32)
                return np.exp(-lam * distance_transform_edt(~corr)).astype(np.float32)

            field = np.maximum(_onfield(corr_real), _onfield(corr_opt))

            stride_cm = float(
                _block_center_world_cm((1, 0, 0), GLOBAL_MAP_BASE_RES_CM, self._block_group_shift)[0]
                - _block_center_world_cm((0, 0, 0), GLOBAL_MAP_BASE_RES_CM, self._block_group_shift)[0])
            half = max(1, int((stride_cm / 2.0) / res))
            centers = np.array(
                [_block_center_world_cm(tuple(int(v) for v in ix),
                                        GLOBAL_MAP_BASE_RES_CM, self._block_group_shift)
                 for ix in self._block_ixs], dtype=np.float32)
            rows, cols = db.world_cm_to_full_map_pixel(centers)
            out = np.zeros(len(self._block_ixs), dtype=np.float32)
            for i in range(len(self._block_ixs)):
                wr, wc = int(rows[i]) - gx1, int(cols[i]) - gy1
                r0, r1 = max(0, wr - half), min(H, wr + half + 1)
                c0, c1 = max(0, wc - half), min(W, wc + half + 1)
                if r0 < r1 and c0 < c1:
                    out[i] = float(field[r0:r1, c0:c1].max())
            return out
        except Exception:
            return None

    def _robot_xyz_cm(self) -> tuple:
        abs_pose = self._nav_agent.agent_states.abs_pose
        if abs_pose is not None:
            return (float(abs_pose[0]) * 100.0,
                    float(abs_pose[1]) * 100.0,
                    self._cam_height_cm)
        return (0.0, 0.0, self._cam_height_cm)

    def _replay_and_prune_after_split(self, gm) -> None:
        """Pruning cache: replay cached free-samples against the SPLIT children
        of the last apply_block_actions, then prune them — so over-thick coarse
        obstacles get thinned on the same step they are refined. Accumulates the
        free-samples-replayed / voxels-pruned counts for this step's telemetry."""
        wl = getattr(gm, '_last_split_whitelist', None)
        if wl:
            self._free_samples_replayed += int(
                gm.replay_free_samples(GLOBAL_MAP_BASE_RES_CM, wl))
            self._voxels_pruned_step += int(
                gm.prune_by_free_count(GLOBAL_MAP_BASE_RES_CM))

    def _apply_actions(self, actions_np: np.ndarray, order=None) -> None:
        """Apply per-block actions. `order` (a permutation of block indices)
        fixes the order the blocks reach the grid in, which matters under the
        admission guard: it stops at the first SPLIT that does not fit."""
        gm = self._global_map_3D
        # Reset the pruning-cache counters for this step (accumulated by
        # _replay_and_prune_after_split, read into the step telemetry dict).
        self._free_samples_replayed = 0
        self._voxels_pruned_step = 0
        if gm is None or self._block_ixs is None:
            return

        buf = self._nav_agent.agent_states.delta_buffer_3D

        if self._obs_kind == 'multilevel' and self._block_levels is not None:
            # Each obs slot lives at its own level (0=L0 fine, 1=L1 medium,
            # 2=L2 coarse).  Translate every slot to the L2 block index that
            # apply_block_actions expects, then deduplicate with priority
            # SPLIT > KEEP > MERGE so conflicting actions on the same L2 block
            # are resolved deterministically.
            _prio = {SPLIT: 0, KEEP: 1, MERGE: 2}
            l2_action_map: dict = {}
            vm = self._valid_mask_np
            for i in range(len(self._block_ixs)):
                if vm is not None and not vm[i]:
                    continue
                lvl = int(self._block_levels[i])
                shift = LEVEL_SHIFTS[2] - LEVEL_SHIFTS[lvl]  # 2/1/0 for L0/L1/L2
                l2k = (int(self._block_ixs[i, 0]) >> shift,
                       int(self._block_ixs[i, 1]) >> shift,
                       int(self._block_ixs[i, 2]) >> shift)
                a = int(actions_np[i])
                if l2k not in l2_action_map or _prio[a] < _prio[l2_action_map[l2k]]:
                    l2_action_map[l2k] = a
            if l2_action_map:
                l2_ixs  = np.array(list(l2_action_map.keys()),   dtype=np.int64)
                l2_acts = np.array(list(l2_action_map.values()), dtype=np.int64)
                gm.apply_block_actions(l2_ixs, l2_acts, base_res_cm=GLOBAL_MAP_BASE_RES_CM)
                self._replay_and_prune_after_split(gm)
            buf.apply_to_global_map_2D(self._nav_agent.agent_states.global_map_2D)
            return

        # Standard path: super-block or direct L2 indices.
        # Expand each super-block action into per-L2-child actions. Each
        # super-block covers 2^(3*shift) L2 voxels; we broadcast the action
        # only to L2 children that actually contain voxels (the rest no-op).
        if (self._block_group_shift > 0 or self._column_blocks) and self._super_to_l2:
            l2_ixs_list: list = []
            l2_acts_list: list = []
            for i in (range(len(self._block_ixs)) if order is None else order):
                sb = (int(self._block_ixs[i, 0]),
                      int(self._block_ixs[i, 1]),
                      int(self._block_ixs[i, 2]))
                children = self._super_to_l2.get(sb)
                if not children:
                    continue
                a = int(actions_np[i])
                l2_ixs_list.extend(children)
                l2_acts_list.extend([a] * len(children))
            if not l2_ixs_list:
                return
            l2_ixs  = np.asarray(l2_ixs_list,  dtype=np.int64)
            l2_acts = np.asarray(l2_acts_list, dtype=np.int64)
        elif order is not None:
            l2_ixs  = self._block_ixs[order]
            l2_acts = actions_np[order]
        else:
            l2_ixs  = self._block_ixs
            l2_acts = actions_np

        # Nothing touches the grid between _build_obs and this call, so the
        # L2-block voxel lists of that pass are the lists of the grid now.
        gm.apply_block_actions(
            l2_ixs, l2_acts,
            base_res_cm=GLOBAL_MAP_BASE_RES_CM,
            _membership=self._l2_membership,
        )
        self._l2_membership = None
        self._replay_and_prune_after_split(gm)
        buf.apply_to_global_map_2D(self._nav_agent.agent_states.global_map_2D)
