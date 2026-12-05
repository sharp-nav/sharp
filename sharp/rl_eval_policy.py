from __future__ import annotations  # PEP 585 builtin generics on Python 3.8
# --------------- VERSION PATCHES ----------------
from habitat.datasets.object_nav.object_nav_dataset import ObjectGoalNavEpisode
import inspect

_orig_init = ObjectGoalNavEpisode.__init__
_valid_params = set(inspect.signature(_orig_init).parameters.keys())
_dropped_fields_seen = set()
def _patched_init(self, *args, **kwargs):
    dropped = set(kwargs.keys()) - _valid_params
    new = dropped - _dropped_fields_seen
    if new:
        _dropped_fields_seen.update(new)
    kwargs = {k: v for k, v in kwargs.items() if k in _valid_params}
    _orig_init(self, *args, **kwargs)
ObjectGoalNavEpisode.__init__ = _patched_init

import habitat.sims.habitat_simulator.habitat_simulator as _hab_sim
_orig_overwrite = _hab_sim.overwrite_config
def _patched_overwrite(config_from, config_to, ignore_keys=set(), **kwargs):
    ignore_keys = ignore_keys | {
        'mass', 'angular_acceleration', 'angular_friction',
        'coefficient_of_restitution', 'linear_acceleration', 'linear_friction',
    }
    return _orig_overwrite(config_from, config_to, ignore_keys, **kwargs)
_hab_sim.overwrite_config = _patched_overwrite
# ------------------------------------------------
"""Evaluate a trained GOAR policy across multiple episodes.

Loads an SB3 PPO checkpoint and rolls it out deterministically over a set of
val episodes.  Reports success, SPL, DTG, return, and mean memory per episode;
writes a CSV summary; optionally produces per-episode videos and logs to wandb.

Usage
-----
    python sharp/rl_eval_policy.py \\
        run=rl_eval \\
        exp.tag=eval_run1 \\
        policy_save_path=/path/to/policy.zip \\
        +n_eval_episodes=20 \\
        +eval_start_ep=0

Options
-------
    controller      policy | budget_cut — 'policy' loads the PPO checkpoint;
                    'budget_cut' uses the non-learned budget cut (no checkpoint,
                    action_mode=threshold only; knobs under cfg.bcut)
    obs.kind        full | nearest  (default: from configs/obs/default.yaml)
    reward          default | all_fine | all_merge  (Hydra group)
    n_eval_episodes number of episodes to evaluate (default: 20)
    eval_start_ep   first episode index (default: 0)
    episode_indices comma-separated list of indices overrides start/n
    goal_mode       point | semantic — MUST match the training run
    use_wandb       true/false (default: false)
    deterministic   true/false — whether to use deterministic policy (default: true)
"""
import csv
import os
import sys

import habitat
import hydra
import numpy as np
import torch
from habitat.core.env import Env
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf

# This SB3 build calls torch.load(..., weights_only=...), but the env's older torch
# does not accept that kwarg → PPO.load crashes with
# "'weights_only' is an invalid keyword argument for Unpickler()". Only patch when
# torch.load genuinely lacks the parameter (mirrors rl_train.py).
if 'weights_only' not in inspect.signature(torch.load).parameters:
    _orig_torch_load = torch.load
    def _torch_load_compat(*args, **kwargs):
        kwargs.pop('weights_only', None)
        return _orig_torch_load(*args, **kwargs)
    torch.load = _torch_load_compat
from stable_baselines3 import PPO

from sharp.agent.peanut_agent import PEANUT_Agent
from sharp.agent.py_mapadapt.memory_tracker import clear_memory_tracker
from sharp.agent.agent_helper import frames_to_video
from sharp.agent.py_mapadapt.ply_export import export_global_grid_mesh_ply
from sharp.hydra_utils import flatten_habitat_opts, apply_depth_noise, apply_actuation_noise
from sharp.rl.budget_cut import (BudgetCutController, ConstController, RadiusController,
                           RandomActionsController, ReserveController)
from sharp.rl.episode_factory import clone_with_overrides
from sharp.rl.goar_env import GOAREnv


# ── Single-episode rollout ────────────────────────────────────────────────────

def _save_step_ply(env, ply_dir, step, *, show_pruned=False):
    """Export the current 3D grid as a level-coloured mesh PLY for this step."""
    gm = getattr(env, '_global_map_3D', None)
    if gm is None:
        return
    try:
        export_global_grid_mesh_ply(
            gm, os.path.join(ply_dir, f'step_{step:04d}.ply'),
            color_by='by_level', show_pruned=show_pruned)
    except Exception as exc:
        print(f'  [warn] step PLY {step} failed: {exc}')


# Per-step debug CSV columns for the LEFT/RIGHT oscillation investigation.
# Pulled straight from GOAREnv.step()'s info['telemetry'] (sharp/rl/goar_env.py),
# which rl_eval_policy.py otherwise discards after each step.
_STEP_DEBUG_COLS = [
    'ep_idx', 'step', 'nav_action', 'reward', 'done', 'truncated',
    'robot_x_cm', 'robot_y_cm', 'proc_rss_mb',
    'stg_row', 'stg_col', 'relative_angle', 'raw_turn_action', 'untrapped',
    'collided', 'ahead_obstacle', 'ahead_world_r', 'ahead_world_c',
    'reversal_blocked',
    'n_split', 'n_keep', 'n_merge', 'planned_dpath',
    # The score-axis cut points the policy (or controller=budget_cut) emitted.
    'thr_c1', 'thr_c2',
    # Budget guardrail activity + the fill it reacted to.
    'mem_used_bytes', 'guard_state', 'n_split_gated', 'n_merge_forced',
    # Admission guard activity: what the budget refused at allocation time.
    'n_voxels_admitted', 'n_voxels_refused', 'n_frames_cut', 'n_fc_refused',
    'n_splits_admitted', 'n_splits_refused', 'n_splits_requested',
    'n_merges_applied', 'bytes_merged', 'bytes_split',
    # Two-axis action and the guard-aware observations behind it.
    'ax_q_m', 'ax_q_s', 'ax_n_merge_list', 'ax_n_split_list',
    'ax_n_merge', 'ax_n_split', 'ax_n_both',
    'ax_bytes_ask_free', 'ax_bytes_ask_spend',
    'refuse_ema', 'admit_rate_norm', 'splits_refused_frac', 'churn_cols',
    'oob_voxels', 'oob_bytes', 'oob_frac',
    'obs_goal_col_frac', 'obs_goal_refused_frac',
    'r_total', 'r_dpath', 'r_unreach', 'r_clear', 'r_refuse', 'r_score_alloc',
    'r_refuse_all', 'raw_refuse_all', 'r_success', 'r_step',
    'r_headroom', 'raw_near', 'raw_route_dist_m',
    'r_found', 'raw_goal_switch',
    'raw_clear', 'raw_refuse_lost', 'raw_refuse_new_value',
    # Object-goal diagnostics (see goar_env telemetry): goal-class pixels at
    # the three stages of PEANUT's goal test, its verdict, the planner's STOP
    # proposal, goal-class voxels the guard refused / the pruner deleted,
    # columns goal_class_value raised to value 1.
    'cur_dtg', 'min_dtg', 'goal_px_raw', 'goal_px_eroded', 'goal_px_excl',
    'found_goal', 'planner_stop', 'n_goal_refused', 'n_goal_pruned',
    'n_goal_value_cols',
    'n_voxels_pruned', 'voxels_pruned_step', 'free_samples_replayed',
    # Planned robot->goal route, full-map pixels, for measuring how far
    # the route sits from geometry the robot later drives through.
    'opt_path',
    # Ground-truth pose (start frame) and the error of the agent's estimate
    # (robot_x_cm / robot_y_cm) against it. Only with pose_source=slam:
    # slam_state 0 ok / 1 lost / 2 rejected, t_slam (s per step), and what the
    # SLAM itself reported for the step before the gate (slam_d*: forward /
    # left / heading change; slam_tilt_deg / slam_lift_cm: the part of its
    # step a planar robot cannot do).
    'gt_x_cm', 'gt_y_cm', 'pose_err_cm', 'yaw_err_deg', 'slam_state', 't_slam',
    'slam_dfwd_cm', 'slam_dleft_cm', 'slam_dyaw_deg', 'slam_tilt_deg', 'slam_lift_cm',
]


# Hovering-agent fields (rl/drone_mode.py); None for the ground robot.
_DRONE_COLS = ['drone_feasible', 'drone_infeasible_reason', 'drone_height', 'drone_initial_fmm_m',
               'drone_change_step', 'drone_steps_after', 'drone_collisions_after', 'drone_mem_at_change_mb',
               'drone_leg', 'drone_leg1_steps', 'drone_leg1_success', 'drone_leg2_dist_m', 'drone_leg2_seen_frac']
# MAP-ADAPT mapper memory (agent/py_mapadapt/cpp_mapper.py); absent for our map.
_MAPADAPT_COLS = ['mem_a_mean_mb', 'mem_a_max_mb', 'mem_b_mean_mb', 'mem_b_max_mb',
                  'mem_c_mean_mb', 'mem_c_max_mb', 'n_allocated_max', 'n_observed_max',
                  'frames_refused', 'frames_goal_admitted']
def _dump_fig_npz(env, path, metrics, xy_cm):
    """Data of one finished episode for the map figures (scripts/fig_behavior.py): the planner's 2D map, the
    robot path and the goal in the frame of the 3D map (cm), and the voxel keys, hit counts and RGB sums per level."""
    from sharp.class_levels import LEVEL_SHIFTS, GLOBAL_MAP_BASE_RES_CM
    gm = env._global_map_3D
    st = env._nav_agent.agent_states
    db = st.delta_buffer_3D
    res = float(db._map_resolution)
    off = np.array([float(db._offset_x_cm), float(db._offset_y_cm)])
    half = float(db._map_size_cm) / 2.0
    xy = np.array([[half - off[0], half - off[1]]] + [list(p) for p in xy_cm], dtype=np.float64)
    out = dict(
        map2d=(st.global_map_2D[:2].detach().cpu().numpy() > 0.5).astype(np.uint8),
        map_res_cm=res, offset_xy_cm=off, goal_rc=np.array(env.goal_rc, dtype=np.int64),
        traj=np.concatenate([xy, np.full_like(xy, np.nan)], axis=1),
        base_res_cm=float(GLOBAL_MAP_BASE_RES_CM), level_shifts=np.array(LEVEL_SHIFTS, dtype=np.int64),
        success=float(metrics['success']), steps=int(metrics['steps']), mem_max_mb=float(metrics['mem_max_mb']))
    nan3 = np.full(3, np.nan, dtype=np.float32)
    for k in range(gm.num_levels):
        store, rgbs = gm.levels[k], gm.rgb_sum_levels[k]
        out[f'keys_l{k}'] = np.array(list(store.keys()), dtype=np.int32).reshape(-1, 3)
        out[f'hits_l{k}'] = np.array([float(v[0]) for v in store.values()], dtype=np.float32)
        out[f'rgb_sum_l{k}'] = np.array([np.asarray(rgbs.get(key, nan3), dtype=np.float32)[:3] for key in store],
                                        dtype=np.float32).reshape(-1, 3)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    np.savez_compressed(path, **out)
    return sum(len(out[f'keys_l{k}']) for k in range(gm.num_levels))


_POSE_COLS = ['pose_err_rmse_m', 'pose_err_final_m', 'yaw_err_final_deg',
              'slam_lost_frac', 'slam_reanchors']


def _run_episode(env, model, *, deterministic: bool = True, ply_dir=None,
                 show_pruned=False, step_rows=None, ep_idx=None) -> dict:
    obs, _ = env.reset()
    done = False
    ep_ret = 0.0
    steps = 0
    # Admission-guard totals for the episode: how much the budget turned away,
    # and on how many steps it had to.
    adm_voxels_refused = adm_splits_refused = 0
    adm_frames_cut = adm_steps_refusing = 0
    if ply_dir is not None:
        os.makedirs(ply_dir, exist_ok=True)
        _save_step_ply(env, ply_dir, 0, show_pruned=show_pruned)  # initial map
    while not done:
        action, _ = model.predict(obs, deterministic=deterministic)
        obs, r, terminated, truncated, info = env.step(action)
        done    = terminated or truncated
        ep_ret += r
        steps  += 1
        tel = info.get('telemetry') or {}
        v_ref = int(tel.get('n_voxels_refused') or 0)
        s_ref = int(tel.get('n_splits_refused') or 0)
        adm_voxels_refused += v_ref
        adm_splits_refused += s_ref
        adm_frames_cut     += int(tel.get('n_frames_cut') or 0)
        adm_steps_refusing += int(v_ref > 0 or s_ref > 0)
        if step_rows is not None:
            row = {col: tel.get(col) for col in _STEP_DEBUG_COLS if col != 'ep_idx'}
            row['ep_idx'] = ep_idx
            step_rows.append(row)
        if ply_dir is not None:
            _save_step_ply(env, ply_dir, steps, show_pruned=show_pruned)
    # MAP-ADAPT baseline: its three memory counts (cpp_mapper module docstring).
    cpp = env._nav_agent.agent_states.sem_map_module.cpp_mapper
    mapadapt_mem = cpp.episode_stats() if cpp is not None else {}
    # success / spl / distance_to_goal / terminated_reason all come from
    # GOAREnv, measured against the goal the agent actually navigated to.
    return {
        **mapadapt_mem,
        'success':     float(info.get('success', 0.0) or 0.0),
        'spl':         float(info.get('spl', 0.0) or 0.0),
        'dtg':         float(info.get('distance_to_goal', 0.0) or 0.0),
        # Goal distance at episode start. Compare against the final 'dtg':
        # initial ≈ final means the agent made no real progress at all.
        'initial_dtg': float(info.get('initial_distance_to_goal', 0.0) or 0.0),
        # Closest approach over the episode. A failure with min_dtg just above
        # success_distance is a near miss, not a navigation failure.
        'min_dtg':     float(info.get('min_distance_to_goal', float('nan'))),
        # Height gap to the goal. Not part of the success test; >1m means the
        # goal was on another storey and was reached by standing under it.
        'goal_dh_m':   float(info.get('goal_height_gap', float('nan'))),
        # Metres walked (the SPL denominator): path_len >> initial_dtg means a
        # detour, path_len ≈ 0 with a large dtg means the agent never moved.
        'path_len_m':  float(info.get('path_length', 0.0) or 0.0),
        'steps':       steps,
        'return':      ep_ret,
        'mem_mean_mb': env.tracker.mean_bytes() / 1e6,
        'mem_max_mb':  env.tracker.max_bytes() / 1e6,
        # Admission guard: how hard the budget bound this episode. All zero
        # either means the guard is off or the map never filled up.
        'adm_voxels_refused': adm_voxels_refused,
        'adm_splits_refused': adm_splits_refused,
        'adm_frames_cut':     adm_frames_cut,
        'adm_frac_steps_refusing': (adm_steps_refusing / steps) if steps else 0.0,
        'terminated_reason': str(info.get('terminated_reason', '')),
        **{k: info.get(k) for k in _DRONE_COLS},
        # Error of the agent's pose estimate against ground truth: RMS over the
        # episode and at its end. 0 with a perfect pose. slam_lost_frac is the
        # share of steps the SLAM had no pose (dead-reckoned instead) and
        # slam_reanchors how often its pose was rejected; nan without a SLAM.
        **{k: float(info.get(k, float('nan'))) for k in _POSE_COLS},
    }


# ── Entry point ───────────────────────────────────────────────────────────────

@hydra.main(version_base=None, config_path='../configs', config_name='config')
def main(cfg: DictConfig):
    OmegaConf.set_struct(cfg, False)
    cfg.cuda          = (not cfg.no_cuda) and torch.cuda.is_available()
    cfg.dump_location = HydraConfig.get().runtime.output_dir
    cfg.only_explore  = 0
    cfg.use_mapadapt  = True
    OmegaConf.set_struct(cfg, True)

    # ── CLI overrides ─────────────────────────────────────────────────────────
    n_eval        = int(getattr(cfg, 'n_eval_episodes', 20))
    eval_start    = int(getattr(cfg, 'eval_start_ep',    0))
    deterministic = bool(getattr(cfg, 'deterministic',  True))
    use_wandb     = bool(getattr(cfg, 'use_wandb',      False))
    make_video    = bool(getattr(cfg, 'visualize',       3))

    # Support explicit comma-separated episode index list: +episode_indices=0,3,7
    ep_indices_raw = getattr(cfg, 'episode_indices', None)
    if ep_indices_raw is not None:
        explicit_indices = [int(x) for x in str(ep_indices_raw).split(',')]
    else:
        explicit_indices = None

    controller  = str(getattr(cfg, 'controller', 'policy'))
    # rl_eval.yaml marks policy_save_path mandatory ('???'), which raises on
    # access — budget_cut does not need one, so treat missing as empty.
    policy_path = ('' if OmegaConf.is_missing(cfg, 'policy_save_path')
                   else str(cfg.policy_save_path or ''))
    if controller == 'policy':
        if not policy_path:
            raise ValueError('policy_save_path must be set (checkpoint .zip file).')
        if policy_path.endswith('.zip'):
            policy_path = policy_path[:-4]   # SB3.load strips the extension itself
    elif controller in ('budget_cut', 'reserve', 'radius', 'random_actions', 'const'):
        if str(getattr(cfg, 'action_mode', '')) != 'threshold':
            raise ValueError(f'controller={controller} requires action_mode=threshold.')
        if controller == 'radius' and str(getattr(cfg, 'value_mode', 'route')) != 'radius':
            raise ValueError('controller=radius requires value_mode=radius.')
    else:
        raise ValueError(f'unknown controller={controller!r} '
                         '(policy | budget_cut | reserve | radius | random_actions | const)')

    log_dir = cfg.dump_location
    os.makedirs(log_dir, exist_ok=True)

    # ── Wandb ─────────────────────────────────────────────────────────────────
    run = None
    if use_wandb:
        import wandb
        run = wandb.init(
            project=getattr(cfg, 'wandb_project', 'sharp'),
            name='%s_%s' % (cfg.run.name, cfg.exp.tag),
            config=OmegaConf.to_container(cfg, resolve=True, throw_on_missing=False),
        )

    # ── Habitat env ───────────────────────────────────────────────────────────
    config = habitat.get_config(opts=flatten_habitat_opts(cfg.habitat))
    config.defrost()
    apply_depth_noise(config, cfg)
    apply_actuation_noise(config, cfg)
    config.SEED = 100
    config.SIMULATOR.HABITAT_SIM_V0.GPU_DEVICE_ID = cfg.sem_gpu_id
    config.ENVIRONMENT.ITERATOR_OPTIONS.SHUFFLE                   = bool(
        getattr(cfg, 'shuffle_episodes', False))
    config.ENVIRONMENT.ITERATOR_OPTIONS.MAX_SCENE_REPEAT_STEPS    = -1
    config.ENVIRONMENT.ITERATOR_OPTIONS.MAX_SCENE_REPEAT_EPISODES = -1
    config.DATASET.SPLIT = str(getattr(cfg, 'dataset_split', 'val') or 'val')
    config.freeze()

    hab_env   = Env(config=config)
    nav_agent = PEANUT_Agent(args=cfg, task_config=config)

    # ── Episode list ──────────────────────────────────────────────────────────
    # Snapshot the full episode list NOW: GOAREnv.reset() pins a single episode,
    # replacing hab_env._dataset.episodes with a 1-element list, so indexing it
    # again on the 2nd episode would IndexError.
    all_episodes = list(hab_env._dataset.episodes)
    n_total = len(all_episodes)
    if explicit_indices is not None:
        indices = [i % n_total for i in explicit_indices]
    else:
        end = min(eval_start + n_eval, n_total)
        indices = list(range(eval_start, end))
    print(f'Evaluating {len(indices)} episodes  (indices {indices[0]}..{indices[-1]})')
    print(f'Policy: {policy_path}.zip' if controller == 'policy'
          else f'Controller: {controller} (no checkpoint)')
    print(f'Obs kind: {cfg.obs.kind}  |  deterministic: {deterministic}')

    # ── Load policy / build controller ────────────────────────────────────────
    if controller == 'const':
        model = ConstController(cfg)
        print(f'Constant controller: q_m={model.q_m} q_s={model.q_s}')
    elif controller == 'budget_cut':
        model = BudgetCutController(cfg)
        print(f'Budget-cut controller: f_target={model.f_target} '
              f'split_max_frac={model.split_max_frac} '
              f'merge_max_frac={model.merge_max_frac}')
    elif controller == 'reserve':
        model = ReserveController(cfg)
        print(f'Reserve controller: k_steps={model.k_steps} rho_max={model.rho_max} '
              f'ema_alpha={model.alpha}')
    elif controller == 'radius':
        model = RadiusController(cfg)
        print(f'Radius controller: value_radius_m={cfg.value_radius_m} '
              f'forget_radius_m={getattr(cfg, "forget_radius_m", 0)}')
    elif controller == 'random_actions':
        model = RandomActionsController(cfg)
        print(f'Random actions controller: seed={cfg.seed}')
    else:
        device = 'cuda' if cfg.cuda else 'cpu'
        model  = PPO.load(policy_path, device=device)
        print(f'Loaded policy from {policy_path}.zip  (device={device})')

    # ── Collect results (streamed to CSV as each episode finishes, so the file
    # is readable mid-run instead of only after the whole job completes) ───────
    csv_path = os.path.join(log_dir, 'eval_results.csv')
    fieldnames = ['condition', 'ep_idx', 'scene', 'target', 'budget_mb',
                  'goal_row', 'goal_col', 'success', 'spl', 'dtg', 'initial_dtg',
                  'path_len_m', 'steps', 'return', 'mem_mean_mb', 'mem_max_mb',
                  'min_dtg', 'goal_dh_m',
                  'adm_voxels_refused', 'adm_splits_refused', 'adm_frames_cut',
                  'adm_frac_steps_refusing', 'terminated_reason', 'start_shift_m', *_DRONE_COLS,
                  *_MAPADAPT_COLS, *_POSE_COLS]
    slam_pose = str(getattr(cfg, 'pose_source', 'gt') or 'gt') == 'slam'
    rows = []
    step_rows = []
    csv_f = open(csv_path, 'w', newline='')
    csv_writer = csv.DictWriter(csv_f, fieldnames=fieldnames)
    csv_writer.writeheader()
    csv_f.flush()

    for i_ep, ep_idx in enumerate(indices):
        base_ep = all_episodes[ep_idx]
        episode = clone_with_overrides(base_ep)
        scene   = os.path.basename(episode.scene_id)
        target  = getattr(episode, 'object_category', '?')

        print(f'\n[{i_ep+1}/{len(indices)}] ep_idx={ep_idx}  scene={scene}  '
              f'target={target}')
        sys.stdout.flush()

        # Recreate env per episode so the nav_agent starts fresh. The env
        # resolves this episode's goal itself (cfg.goal_mode).
        env = GOAREnv(
            hab_env, nav_agent, cfg,
            episode=episode,
            budget_bytes=float(cfg.memory_budget_bytes),
        )

        # save_ply + ply_per_step → write one PLY per step (a sequence playable in
        # play_ply_frames) under maps/eval_ep<idx>_frames/step_XXXX.ply.
        save_ply     = bool(getattr(cfg, 'save_ply', False))
        ply_per_step = bool(getattr(cfg, 'ply_per_step', False))
        show_pruned  = bool(getattr(cfg, 'visualize_pruned', False))
        step_ply_dir = None
        if save_ply and ply_per_step:
            step_ply_dir = os.path.join(log_dir, 'maps', f'eval_ep{ep_idx:04d}_frames')

        # The env is rebuilt per episode; the non-learned controllers read
        # this episode's lists and map off it.
        if hasattr(model, 'env'):
            model.env = env

        metrics = _run_episode(env, model, deterministic=deterministic,
                               ply_dir=step_ply_dir, show_pruned=show_pruned,
                               step_rows=step_rows, ep_idx=ep_idx)
        if step_ply_dir is not None:
            print(f'  3D map frames → {step_ply_dir}/  ({metrics["steps"] + 1} PLYs)')

        gr, gc = env.goal_rc      # resolved during _run_episode's env.reset()
        row = {
            'condition': str(getattr(cfg, 'eval_condition', 'policy')),
            'ep_idx':    ep_idx,
            'scene':     scene,
            'target':    target,
            'budget_mb': float(cfg.memory_budget_bytes) / 1e6,
            'goal_row':  gr,
            'goal_col':  gc,
            **metrics,
            # distance between the start used and the stored start (start perturbation)
            'start_shift_m': float(getattr(env, '_start_shift_m', 0.0)),
        }
        rows.append(row)
        csv_writer.writerow(row)
        csv_f.flush()

        print(f'  success={int(metrics["success"])} ({metrics["terminated_reason"]})  '
              f'min_dtg={metrics["min_dtg"]:.2f}m  spl={metrics["spl"]:.4f}  '
              f'dtg={metrics["dtg"]:.2f}m  return={metrics["return"]:.3f}  '
              f'steps={metrics["steps"]}  mem={metrics["mem_mean_mb"]:.1f}MB '
              f'(max {metrics["mem_max_mb"]:.1f})')
        if slam_pose:
            print(f'  pose error: rms={metrics["pose_err_rmse_m"]:.3f}m  '
                  f'final={metrics["pose_err_final_m"]:.3f}m / '
                  f'{metrics["yaw_err_final_deg"]:.1f}deg  '
                  f'slam lost={metrics["slam_lost_frac"]:.1%} of steps  '
                  f'reanchors={int(metrics["slam_reanchors"])}')

        if use_wandb and run is not None:
            import wandb
            wandb.log({
                'episode/success':   float(metrics['success']),
                'episode/spl':       metrics['spl'],
                'episode/path_len_m': metrics['path_len_m'],
                'episode/dtg':       metrics['dtg'],
                'episode/return':    metrics['return'],
                'episode/steps':     metrics['steps'],
                'episode/memory_mb': metrics['mem_mean_mb'],
            }, step=i_ep)

        # Produce video for this episode
        if make_video:
            ep_no   = nav_agent.agent_helper.episode_no - 1
            ep_dir  = os.path.join(
                log_dir, 'episodes', 'thread_0', f'eps_{ep_no}')
            vid_dir = os.path.join(log_dir, 'videos')
            os.makedirs(vid_dir, exist_ok=True)
            vid_path = os.path.join(vid_dir, f'ep_{ep_idx:04d}.mp4')
            frames_to_video(ep_dir, vid_path)
            print(f'  video → {vid_path}')

        # Export the final 3D voxel map as a level-coloured mesh PLY (mirrors
        # rl_train.py): maps/eval_ep<idx>.ply, openable in MeshLab / play_ply_frames.
        # Skipped in per-step mode, where the frame sequence already covers it.
        if save_ply and not ply_per_step and getattr(env, '_global_map_3D', None) is not None:
            maps_dir = os.path.join(log_dir, 'maps')
            os.makedirs(maps_dir, exist_ok=True)
            ply_path = os.path.join(maps_dir, f'eval_ep{ep_idx:04d}.ply')
            try:
                nv, nf = export_global_grid_mesh_ply(
                    env._global_map_3D, ply_path, color_by='by_level',
                    show_pruned=bool(getattr(cfg, 'visualize_pruned', False)))
                print(f'  3D map → {ply_path} ({nv} verts, {nf} faces)')
            except Exception as exc:
                print(f'  [warn] PLY failed: {exc}')

        # +fig_dump_dir=<dir>: the final maps and the path of this episode, for the map figures.
        fig_dir = str(getattr(cfg, 'fig_dump_dir', '') or '')
        if fig_dir and getattr(env, '_global_map_3D', None) is not None:
            xy_cm = [(r['robot_x_cm'], r['robot_y_cm']) for r in step_rows
                     if r.get('ep_idx') == ep_idx and r.get('robot_x_cm') is not None]
            fig_path = os.path.join(fig_dir, f'ep{ep_idx:04d}.npz')
            print(f'  figure data -> {fig_path} ({_dump_fig_npz(env, fig_path, metrics, xy_cm)} voxels)')

    hab_env.close()
    clear_memory_tracker()
    if slam_pose:
        from sharp.slam.client import close_pose_source
        close_pose_source()

    # Summary row: mean, across all episodes, of each episode's OWN max memory
    # (mem_max_mb) — i.e. mean-of-per-episode-peaks, not the peak over the run.
    if rows:
        mean_of_max_mb = float(np.mean([r['mem_max_mb'] for r in rows]))
        csv_writer.writerow({'condition': 'MEAN', 'mem_max_mb': mean_of_max_mb})
        csv_f.flush()
    csv_f.close()
    print(f'\nCSV → {csv_path}')

    # Per-step debug CSV (LEFT/RIGHT oscillation investigation) — see
    # _STEP_DEBUG_COLS docstring above.
    debug_csv_path = os.path.join(log_dir, 'history_debug.csv')
    with open(debug_csv_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=_STEP_DEBUG_COLS)
        writer.writeheader()
        writer.writerows(step_rows)
    print(f'Per-step debug CSV → {debug_csv_path}')

    # ── Summary ───────────────────────────────────────────────────────────────
    sucs  = [r['success']     for r in rows]
    spls  = [r['spl']         for r in rows]
    dtgs  = [r['dtg']         for r in rows]
    rets  = [r['return']      for r in rows]
    mems  = [r['mem_mean_mb'] for r in rows]
    maxms = [r['mem_max_mb']  for r in rows]

    print('\n' + '='*54)
    print(f'Episodes evaluated : {len(rows)}')
    print(f'Success rate       : {np.mean(sucs):.3f}')
    print(f'Mean SPL           : {np.mean(spls):.4f}')
    print(f'Mean DTG (m)       : {np.mean(dtgs):.3f}')
    print(f'Mean return        : {np.mean(rets):.3f}')
    print(f'Mean memory (MB)   : {np.mean(mems):.1f}')
    print(f'Mean of max mem MB : {np.mean(maxms):.1f}')
    if slam_pose:
        print(f'Pose error rms (m) : {np.mean([r["pose_err_rmse_m"] for r in rows]):.3f}')
        print(f'SLAM lost (steps)  : {np.mean([r["slam_lost_frac"] for r in rows]):.1%}')
    print('='*54)

    if use_wandb and run is not None:
        import wandb
        wandb.log({
            'eval/success_rate': float(np.mean(sucs)),
            'eval/mean_spl':     float(np.mean(spls)),
            'eval/mean_dtg':     float(np.mean(dtgs)),
            'eval/mean_return':  float(np.mean(rets)),
            'eval/mean_mem_mb':  float(np.mean(mems)),
        })
        run.finish()


if __name__ == '__main__':
    main()
