# PEP 563: stringify annotations so dict[...] / list[...] subscript syntax
# works on Python 3.8 (the cluster's interpreter). Must be the first stmt.
from __future__ import annotations


from sharp.rl.module_patches import apply_module_patches
apply_module_patches()

import csv
import os
import shutil
import sys
import time

import hydra
import numpy as np
import torch
import wandb
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback
from stable_baselines3.common.save_util import load_from_zip_file
from wandb.integration.sb3 import WandbCallback

from sharp.agent.agent_helper import frames_to_video
from sharp.agent.py_mapadapt.memory_tracker import clear_memory_tracker
from sharp.agent.py_mapadapt.ply_export import export_global_grid_mesh_ply
from sharp.rl.vec_env import build_training_env, make_env


# ── CSV logging callback ──────────────────────────────────────────────────────
# Writes two CSV files to cfg.dump_location:
#   history.csv          — one row per env.step(); episode-summary columns
#                          are populated only on the last step of each episode.
#   history_blocks.csv   — one row per (step, valid block); features the policy
#                          saw + the action it sampled, joinable to history.csv
#                          via (ep_count, step). Skipped when save_block_csv=false.
#
# Assumptions:
#   - "step" is the env's internal counter, incremented BEFORE _compute_reward.
#     So the row for step=k captures: the action applied at step k, the resulting
#     memory/occupancy AFTER apply_actions, and the dtg AFTER hab_env.step.
#   - "prev_dtg" is the dtg known at step entry; "cur_dtg" is the new dtg AFTER
#     hab_env.step. The reward term `w_dist` uses (prev_dtg - cur_dtg)/init_dist.
#   - "mem_used_bytes" is the sparse-grid size at reward-computation time —
#     this is exactly the value the budget reward terms see.
#   - "mem_tracker_last_bytes" is the most recent EpisodeMemoryTracker sample,
#     which is recorded during the *next* splat inside agent.update_maps. The
#     two values intentionally differ; both are logged so the analyst can
#     compare them when chasing memory accounting bugs.
#   - Block features in history_blocks.csv are the values the policy saw to
#     produce the action on that row, NOT the post-action features.
#   - Episode summary columns: `episode_*`. Filled only on the last step row of
#     each episode (done OR truncated). NaN/empty elsewhere.

_STEP_COLS = [
    'env_id', 'ep_count', 'step', 'global_step',
    'nav_action',
    'reward', 'r_total',
    'r_dist', 'r_fmm', 'r_dtg',
    'r_over', 'r_slack', 'r_recov', 'r_budget_zone', 'r_fine',
    'r_budget_linear', 'r_mem', 'r_mem_dist', 'r_dpath', 'r_unreach',
    'r_score_alloc', 'raw_score_alloc', 'r_budget_exact', 'raw_budget_exact',
    'r_clear', 'raw_clear', 'raw_clear_before', 'raw_clear_after',
    'r_refuse', 'raw_refuse_lost', 'raw_refuse_new_value',
    'r_refuse_all', 'raw_refuse_all', 'r_success', 'r_step',
    'r_headroom', 'raw_near', 'raw_route_dist_m',
    'r_found', 'raw_goal_switch',
    'raw_dpath', 'planned_dpath', 'thr_c1', 'thr_c2',
    # Two-axis action: the two fractions, the list sizes, what was cut and
    # what that asked the budget for.
    'ax_q_m', 'ax_q_s', 'ax_n_merge_list', 'ax_n_split_list',
    'ax_n_merge', 'ax_n_split', 'ax_n_both',
    'ax_bytes_ask_free', 'ax_bytes_ask_spend',
    'refuse_ema', 'admit_rate_norm', 'splits_refused_frac', 'churn_cols',
    'oob_voxels', 'oob_bytes', 'oob_frac', 'n_goal_value_cols',
    'obs_goal_col_frac', 'obs_goal_refused_frac',
    'stg_row', 'stg_col', 'relative_angle', 'raw_turn_action', 'untrapped',
    'collided', 'ahead_obstacle', 'ahead_world_r', 'ahead_world_c',
    'reversal_blocked',
    'raw_dist_progress', 'raw_fmm_mean_m', 'raw_dtg_m',
    'raw_mem_used_bytes', 'raw_mem_over_frac', 'raw_mem_slack_frac',
    'raw_mem_before_frac', 'raw_mem_after_frac',
    'raw_frac_split', 'raw_frac_merge', 'budget_zone',
    'prev_dtg', 'cur_dtg', 'min_dtg', 'goal_dh_m',
    'mem_used_bytes', 'mem_budget_bytes', 'start_shift_m', 'mem_tracker_last_bytes',
    # Pruning / refinement effect of this step's actions.
    'mem_before_bytes', 'mem_after_bytes',
    'mem_delta_bytes', 'mem_freed_bytes', 'mem_added_bytes',
    'occ_before_l0', 'occ_before_l1', 'occ_before_l2',
    'occ_delta_l0', 'occ_delta_l1', 'occ_delta_l2',
    'voxels_collapsed', 'voxels_added',
    'free_samples_replayed', 'voxels_pruned_step',
    'occ_l0', 'occ_l1', 'occ_l2',
    # Per-step profiling (only populated when cfg.profile=true; else absent →
    # extrasaction='ignore' leaves the cells blank). Phase wall times (s),
    # map-op sub-breakdown, and GPU snapshot.
    't_hab_step', 't_plan_step', 't_update_maps', 't_block_ops', 't_fmm',
    't_map_insert', 't_map_free_sample', 't_map_encode', 't_map_free_count',
    't_map_record', 't_map_prune',
    'gpu_torch_mem_mb', 'gpu_torch_reserved_mb', 'gpu_torch_max_mem_mb',
    'gpu_proc_mem_mb', 'gpu_nontorch_mem_mb', 'gpu_mem_used_mb', 'gpu_util_pct',
    'robot_x_cm', 'robot_y_cm', 'proc_rss_mb',
    'n_blocks_total', 'n_valid',
    'n_split', 'n_keep', 'n_merge',
    'guard_state', 'n_split_gated', 'n_merge_forced',
    'n_voxels_admitted', 'n_voxels_refused', 'n_frames_cut', 'n_fc_refused',
    'n_splits_admitted', 'n_splits_refused', 'n_splits_requested',
    'n_merges_applied', 'bytes_merged', 'bytes_split',
    'frac_split', 'frac_keep', 'frac_merge',
    # SB3-supplied policy scalars (free).
    'value_pred', 'log_prob_sum',
    'done', 'truncated',
    # Episode-summary columns (filled only on the last step of each episode).
    'episode_success', 'episode_spl',
    'episode_dtg_initial', 'episode_dtg_final', 'episode_dtg_min', 'episode_goal_dh_m',
    'episode_path_len_m',
    'episode_steps', 'episode_return',
    'episode_mem_mean_bytes', 'episode_mem_last_bytes', 'episode_mem_max_bytes',
    'episode_n_split', 'episode_n_keep', 'episode_n_merge',
    'episode_frac_split', 'episode_frac_keep', 'episode_frac_merge',
    'episode_objectgoal_id', 'episode_scene_id',
    'episode_terminated_reason',
]

# Fixed prefix / suffix for history_blocks.csv. The per-feature columns are
# discovered at runtime from block_feats.shape[1] and inserted between these,
# so any change to the obs builder's feature set is picked up automatically.
_BLOCK_PREFIX = [
    'env_id', 'ep_count', 'step', 'block_idx',
    'bx', 'by', 'bz',
    'valid', 'action',
]
_BLOCK_SUFFIX = ['n_l2_children']

# history_blocks.csv schema for threshold (action_mode=threshold) mode. The obs
# is a global summary, but the env scores every occupied super-block, so we log
# the score decomposition + the action the thresholds assigned. Used by the
# policy diagnostics (per-frame task-importance vs memory maps).
#   shortcut   ∈[0,1]  task value (high = on the FMM path to the goal)
#   coarseness ∈[0,1]  SPLIT headroom = 0.5*frac_medium + 1.0*frac_coarse
#   score              0.9*shortcut + 0.1*coarseness (what the bands cut on)
#   action             0=SPLIT 1=KEEP 2=MERGE assigned by (thr_c1, thr_c2)
#   thr_c1/thr_c2      this step's score-band cut points (same for all blocks)
_THR_BLOCK_COLS = [
    'env_id', 'ep_count', 'step', 'block_idx', 'bx', 'by', 'bz', 'action',
    'shortcut', 'coarseness', 'score',
    'task_score', 'memory_impact', 'combined',
    'frac_fine', 'frac_medium', 'frac_coarse', 'n_l2_children',
    'thr_c1', 'thr_c2', 'on_path',
    # Two-axis mode: the column's value, its two costs (voxels) and where it
    # sits on each list (0 = first to be cut, blank = not a candidate).
    'value', 'split_cost', 'merge_gain', 'split_pos', 'merge_pos',
]


# Single source of truth for column documentation. Update this whenever a
# column is added/renamed; the per-run README is built straight from it.
# Keys not present in the actual CSV header are ignored at write time.
_STEP_COL_DOCS: dict[str, str] = {
    'env_id':      'Parallel rollout worker id (0-based). Join key with ep_count/step; 0 when num_envs=1.',
    'ep_count':    'Episode index within this training run (0-based, PER env_id).',
    'step':        'Step index within the current episode (0-based, matches env._ep_step).',
    'global_step': 'Cumulative env.step() count across the whole run.',
    'nav_action':  'Planner action: 0=STOP, 1=FORWARD, 2=LEFT, 3=RIGHT.',
    'reward':      'Scalar reward returned to PPO this step (== r_total).',
    'r_total':     'Sum of all weighted reward terms below.',
    'r_dist':      'Weighted dist_progress contribution (w_dist * raw_dist_progress).',
    'r_fmm':       'Weighted FMM contribution (w_fmm * raw_fmm_mean_m).',
    'r_dtg':       'Weighted -distance_to_goal contribution.',
    'r_over':      'Weighted budget-overflow penalty (-w_over * raw_mem_over_frac).',
    'r_slack':     'Weighted budget-slack reward (w_slack * raw_mem_slack_frac).',
    'r_recov':     'Weighted recovery reward (paid when MERGEing while over budget).',
    'r_budget_zone': 'Weighted step-function budget reward (one of r_zone_over/under/ok).',
    'r_fine':      'Weighted fine-resolution shaping reward ((w_fine+w_split_all)*frac_split).',
    'r_budget_linear': 'Weighted linear budget reward (w_budget_linear * (1 - mem_used/budget)).',
    'r_mem':       'Symmetric memory reward: w_mem * (frac_split - frac_merge) * clip(1 - mem_before/budget, -3, +1).',
    'r_mem_dist':  'Potential-based memory-distance reward: w_mem_dist * (|f_before - target| - |f_after - target|), f=used/budget.',
    'r_dpath':     'Path-fidelity penalty: -w_dpath * clip(Δplanned_path, 0, dpath_cap); Δ=inf (route blocked) → cap. Drives w_dpath.',
    'r_unreach':   'Dense reachability penalty: -w_unreach each step the goal is unreachable on the post-action map (route broken).',
    'r_success':   'Terminal task reward: w_success on the step the episode succeeds (arrival rule or challenge rule), 0 otherwise.',
    'r_score_alloc':   'Score-allocation reward: w_score_alloc * (mean(score*fineness) - mean((1-score)*fineness)); rewards resolution on high-score blocks. raw in [-1,1].',
    'raw_score_alloc': 'Unweighted score-allocation scalar in [-1,1] (1=perfectly fine-on-path/coarse-off, -1=opposite).',
    'r_budget_exact':  'Exact-budget reward: w_budget_exact * clip(1-|f-1|/tol, -1, 1), f=used/budget; symmetric tent peaking AT budget. raw in [-1,1].',
    'raw_budget_exact':'Unweighted exact-budget scalar in [-1,1] (1 exactly at budget, falls off symmetrically under/over).',
    'raw_dpath':   'Within-step Δ planned FMM route length to goal caused by this step\'s SPLIT/MERGE (cap if route blocked).',
    'planned_dpath': 'Same Δpath as raw_dpath, straight from env telemetry (inf if the action made the goal unreachable).',
    'thr_c1':      'Lower score-band cut point (threshold mode): blocks with score < c1 → MERGE.',
    'thr_c2':      'Upper score-band cut point (threshold mode): blocks with score ≥ c2 → SPLIT.',
    'stg_row':     'Short-term-goal row (window pixels) chosen by FMM this step (agent_helper._get_stg).',
    'stg_col':     'Short-term-goal col (window pixels) chosen by FMM this step (agent_helper._get_stg).',
    'relative_angle': 'STG-vs-heading angle (deg) feeding the ±turn_angle/2 threshold in agent_helper._plan. '
                      'nan when the angle branch did not run (STOP). Debug field for the '
                      'LEFT/RIGHT oscillation investigation: hovering near ±turn_angle/2 across steps = threshold '
                      'chatter; large sign swings = the FMM route itself alternating sides of an obstacle.',
    'raw_turn_action': 'Turn decision BEFORE the untrap override (0=STOP 1=FORWARD 2=LEFT 3=RIGHT, -1=not computed).',
    'untrapped':   'True when this step\'s action was overridden by UnTrapHelper (collision-triggered recovery).',
    'collided':    'Ground truth: True if the PREVIOUS forward action failed to move the agent in the physics sim '
                  '(dist < collision_threshold). Not fooled by the map — use to tell a real obstacle from a spurious one.',
    'ahead_obstacle': 'Raw (pre-dilation) obstacle occupancy (0/1) ~40cm ahead of the agent along its current '
                      'heading, sampled from map_pred. Compare across steps at the same (ahead_world_r, '
                      'ahead_world_c) to spot a flickering (spurious/churn) obstacle vs a stable (real) one.',
    'ahead_world_r': 'World-frame row (global_map_2D pixel) of the ahead_obstacle sample point. Stable across '
                     'steps even as the local planning window re-centers, unlike a window-local coordinate.',
    'ahead_world_c': 'World-frame col (global_map_2D pixel) of the ahead_obstacle sample point.',
    'reversal_blocked': 'True when this step\'s raw turn decision was an immediate LEFT<->RIGHT reversal from the '
                        'previous step and was debounced into FORWARD instead (oscillating_planner.md Solution 1).',
    'raw_dist_progress':  '(prev_dtg - cur_dtg) / init_dtg. Drives w_dist.',
    'raw_fmm_mean_m':     '-mean FMM distance over reachable cells (m). Drives w_fmm.',
    'raw_dtg_m':          'Current distance-to-goal in metres.',
    'raw_mem_used_bytes': 'Sparse-grid size at reward-computation time (bytes).',
    'raw_mem_over_frac':  'max(0, used-budget)/budget.',
    'raw_mem_slack_frac': 'max(0, budget-used)/budget.',
    'raw_mem_before_frac': 'mem_before / budget. The state-side input to r_mem (= f).',
    'raw_mem_after_frac':  'mem_after / budget (post-_apply_actions). The f_after term in r_mem_dist.',
    'raw_frac_split':     'Fraction of VALID blocks that received SPLIT this step.',
    'raw_frac_merge':     'Fraction of VALID blocks that received MERGE this step.',
    'budget_zone':        'Zone label: "over" | "under" | "ok" | "" (when budget==0).',
    'prev_dtg':           'Goal distance at step entry (m). Point mode: straight-line agent->target from habitat sim positions.',
    'cur_dtg':            'Goal distance AFTER hab_env.step (m). This is what the success check tests.',
    'min_dtg':            'Closest the robot has come to the goal so far this episode (m). success <=> min_dtg < success_distance.',
    'goal_dh_m':          'Height gap |agent - goal| (m). NOT part of the success test (distances are horizontal, the '
                          'agent plans on a single-floor BEV); >1m means the goal is on another storey and the episode '
                          'was won by standing under it.',
    'mem_used_bytes':     'Alias of raw_mem_used_bytes (post-_apply_actions snapshot).',
    'mem_budget_bytes':   'Memory budget the row was collected under. Constant '
                          'per run UNLESS budget_choices_bytes is set, in which '
                          'case it is resampled per episode (per env_id).',
    'start_shift_m':      'Straight-line distance (m) between the start pose used for this '
                          'episode and the dataset start; 0 without start_perturb_radius_m '
                          'or when no perturbed start passed the checks.',
    'mem_tracker_last_bytes': 'Most recent splat-time bytes from EpisodeMemoryTracker.',
    'mem_before_bytes':   'Sparse-grid size BEFORE _apply_actions.',
    'mem_after_bytes':    'Sparse-grid size AFTER _apply_actions (== mem_used_bytes).',
    'mem_delta_bytes':    'mem_after - mem_before. Negative => memory freed by MERGE.',
    'mem_freed_bytes':    'max(0, -mem_delta_bytes). Bytes returned this step.',
    'mem_added_bytes':    'max(0,  mem_delta_bytes). Bytes consumed this step (SPLIT).',
    'occ_before_l0':      'L0 (finest, 5cm) voxel count BEFORE _apply_actions.',
    'occ_before_l1':      'L1 (10cm) voxel count BEFORE _apply_actions.',
    'occ_before_l2':      'L2 (20cm) voxel count BEFORE _apply_actions.',
    'occ_delta_l0':       'L0 voxel count change due to this step (after - before).',
    'occ_delta_l1':       'L1 voxel count change due to this step (after - before).',
    'occ_delta_l2':       'L2 voxel count change due to this step (after - before).',
    'voxels_collapsed':   'max(0, total_before - total_after). MERGE-dominant => >0.',
    'voxels_added':       'max(0, total_after - total_before). SPLIT-dominant => >0.',
    'free_samples_replayed': 'Pruning cache: cached free-sample frames replayed against this step\'s SPLIT children. >0 ⇒ raycast-replay active.',
    'voxels_pruned_step':    'Pruning cache: voxels removed by prune_by_free_count after the replay this step. >0 ⇒ cache is thinning over-thick obstacles.',
    # Profiling (cfg.profile=true only). Wall-clock seconds for each step phase.
    't_hab_step':         'PROFILE: seconds in hab_env.step() (simulator render+physics) this step.',
    't_plan_step':        'PROFILE: seconds in plan_step (FMM navigation planner) this step.',
    't_update_maps':      'PROFILE: seconds in update_maps (segmentation + 3D map splat) this step.',
    't_block_ops':        'PROFILE: seconds in _apply_actions (SPLIT/MERGE + replay/prune + 2D project) this step.',
    't_fmm':              'PROFILE: seconds in the counterfactual _planned_dist_now FMM solves (dpath measurement) this step.',
    't_map_insert':       'PROFILE: map-op sub-time — voxel insert (subset of t_update_maps).',
    't_map_free_sample':  'PROFILE: map-op sub-time — free-space ray sampling.',
    't_map_encode':       'PROFILE: map-op sub-time — encode_free_sample_keys, the snap/encode/dedup shared by free_count and record.',
    't_map_free_count':   'PROFILE: map-op sub-time — free-count increment.',
    't_map_record':       'PROFILE: map-op sub-time — record_free_samples (replay-cache key caching).',
    't_map_prune':        'PROFILE: map-op sub-time — prune_by_free_count.',
    'gpu_torch_mem_mb':   'PROFILE: torch.cuda.memory_allocated (MB) — live seg/pred model tensors.',
    'gpu_torch_reserved_mb':'PROFILE: torch.cuda.memory_reserved (MB) — torch caching pool = the MODELS.',
    'gpu_torch_max_mem_mb':'PROFILE: torch.cuda.max_memory_allocated peak (MB).',
    'gpu_proc_mem_mb':    'PROFILE: THIS worker process\'s total GPU memory via NVML per-PID (MB).',
    'gpu_nontorch_mem_mb':'PROFILE: gpu_proc - gpu_torch_reserved (MB) ≈ Habitat renderer + CUDA context.',
    'gpu_mem_used_mb':    'PROFILE: whole-GPU memory used via NVML (MB; nan if pynvml missing) — all processes.',
    'gpu_util_pct':       'PROFILE: whole-GPU utilization %% via NVML (nan if pynvml missing).',
    'occ_l0':             'L0 voxel count AFTER _apply_actions.',
    'occ_l1':             'L1 voxel count AFTER _apply_actions.',
    'occ_l2':             'L2 voxel count AFTER _apply_actions.',
    'robot_x_cm':         'Robot world X position (cm).',
    'robot_y_cm':         'Robot world Y position (cm).',
    'n_blocks_total':     'cfg.num_blocks (constant; includes invalid/padding slots).',
    'n_valid':            'Number of VALID (non-padded) blocks this step.',
    'n_split':            'Count of SPLIT actions among VALID blocks this step.',
    'n_keep':             'Count of KEEP actions among VALID blocks this step.',
    'n_merge':            'Count of MERGE actions among VALID blocks this step.',
    'guard_state':        'Budget guardrail tier this step: 0=inactive, '
                          '1=split-stop (f>=guard_f_stop, every SPLIT demoted to KEEP), '
                          '2=panic (also forced MERGE on the lowest-scoring unprotected blocks).',
    'n_split_gated':      'SPLIT actions the guardrail demoted to KEEP this step.',
    'n_merge_forced':     'KEEP/SPLIT actions the guardrail promoted to MERGE this step (panic tier).',
    'n_voxels_admitted':  'New voxels this step\'s frame was allowed to create (guard_admit).',
    'n_voxels_refused':   'New voxels dropped for lack of room; >0 means the frame was cut part-way.',
    'n_frames_cut':       'Frames this step that hit the budget before they were fully inserted.',
    'n_fc_refused':       'Free-count entries dropped for lack of room.',
    'n_splits_admitted':  'SPLIT actions whose children fitted the remaining budget.',
    'n_splits_refused':   'SPLIT actions skipped because the map was full (guard_admit).',
    'proc_rss_mb':        'Resident memory (MB) of the worker process that ran this step.',
    'n_splits_requested': 'L2 cells the policy asked to SPLIT this step, before the guard (same unit as n_splits_refused).',
    'n_merges_applied':   'MERGE actions that moved at least one voxel.',
    'bytes_merged':       'Bytes freed by this step\'s MERGEs.',
    'bytes_split':        'Bytes added by this step\'s SPLITs.',
    'r_clear':            'Weighted route-clearance change (w_clear * raw_clear).',
    'raw_clear':          'Change in the mean free margin along the planned route (robot radii) caused by this step\'s actions.',
    'raw_clear_before':   'Mean route clearance before the actions (robot radii, capped).',
    'raw_clear_after':    'Mean route clearance after the actions.',
    'r_refuse':           'Weighted task value lost to the admission guard (-w_refuse * clip(raw_refuse_lost / refuse_ref, 0, 1)).',
    'raw_refuse_lost':    'Sum of route value over the voxels the guard refused from this step\'s frame.',
    'raw_refuse_new_value': 'Sum of route value over every new voxel of this step\'s frame, admitted or refused (what refuse_ref is read from).',
    'r_found':            'First-detection bonus: w_found on the step found_goal first goes 0 -> 1 in the episode, else 0.',
    'raw_goal_switch':    '1 when PEANUT moved its long-term goal before detection; r_dpath / r_unreach are zeroed then under mask_route_on_goal_switch.',
    'ax_q_m':             'Two-axis action: fraction of the merge list cut (MERGE from the cheap end).',
    'ax_q_s':             'Two-axis action: fraction of the split list cut (SPLIT from the best end).',
    'ax_n_merge_list':    'Columns on the merge list (merge_gain > 0).',
    'ax_n_split_list':    'Columns on the split list (split_cost > 0).',
    'ax_n_merge':         'Columns the merge cut selected (before conflict resolution).',
    'ax_n_split':         'Columns the split cut selected (before conflict resolution).',
    'ax_n_both':          'Columns selected by both cuts, turned into KEEP.',
    'ax_bytes_ask_free':  'Bytes the merge cut asked to free (merge_gain of the cut, times bytes/voxel).',
    'ax_bytes_ask_spend': 'Bytes the split cut asked to spend (split_cost of the cut, times bytes/voxel).',
    'refuse_ema':         'EMA of the per-frame refused fraction (obs).',
    'admit_rate_norm':    'EMA of new voxels per step over admit_rate_ref, clipped to 1 (obs).',
    'splits_refused_frac': 'Refused / requested SPLITs on this step\'s action (obs on the next step).',
    'churn_cols':         'Columns merged earlier in the episode and split again, cumulative.',
    'oob_voxels':         'Voxels outside the height band (pinned at L2), as of the obs the policy acted on.',
    'oob_bytes':          'Approximate bytes those voxels hold (count times bytes per voxel).',
    'oob_frac':           'oob_bytes / budget.',
    'n_goal_value_cols':  'Columns given value 1 for goal-class evidence (goal_class_value), as of the obs the policy acted on; 0 when off.',
    'obs_goal_col_frac':  'obs_goal_feats: fraction of columns holding the goal category, as of the obs the policy acted on (0 when off).',
    'obs_goal_refused_frac': 'obs_goal_feats: goal-class share of the voxels the guard refused on the step before that obs (0 when off).',
    'frac_split':         'n_split / n_valid (0 if n_valid==0).',
    'frac_keep':          'n_keep  / n_valid.',
    'frac_merge':         'n_merge / n_valid.',
    'value_pred':         'Critic V(s) for this step (from SB3 self.locals[\"values\"]).',
    'log_prob_sum':       'Sum of per-block log-probs of sampled actions (SB3-computed).',
    'done':               'True on terminal step (STOP was emitted).',
    'truncated':          'True when env reached max_episode_length.',
    'episode_success':           '[last step only] 1.0 if the robot came within success_distance of the goal (ground-truth sim positions).',
    'episode_spl':               '[last step only] SPL: success * init_dtg / max(path_len, init_dtg).',
    'episode_dtg_initial':       '[last step only] distance_to_goal at reset (m).',
    'episode_dtg_final':         '[last step only] goal distance at episode end (m).',
    'episode_goal_dh_m':         '[last step only] height gap to the goal (m). >1m => the goal was on another floor.',
    'episode_dtg_min':           '[last step only] closest approach to the goal over the whole episode (m). '
                                 'A failure with episode_dtg_min just above success_distance is a near miss; '
                                 'one with a large value never arrived.',
    'episode_path_len_m':        '[last step only] metres actually walked, the SPL denominator. Against '
                                 'episode_dtg_initial: >> means a detour, ~0 with a large final dtg means '
                                 'the agent never moved.',
    'episode_steps':             '[last step only] number of env.step() calls in episode.',
    'episode_return':            '[last step only] sum of `reward` over the episode.',
    'episode_mem_mean_bytes':    '[last step only] EpisodeMemoryTracker.mean_bytes().',
    'episode_mem_last_bytes':    '[last step only] EpisodeMemoryTracker.last_bytes().',
    'episode_mem_max_bytes':     '[last step only] EpisodeMemoryTracker.max_bytes().',
    'episode_n_split':           '[last step only] total SPLIT actions over the episode (valid blocks only).',
    'episode_n_keep':            '[last step only] total KEEP actions over the episode (valid blocks only).',
    'episode_n_merge':           '[last step only] total MERGE actions over the episode (valid blocks only).',
    'episode_frac_split':        '[last step only] episode_n_split / (n_split+n_keep+n_merge).',
    'episode_frac_keep':         '[last step only] episode_n_keep  / total.',
    'episode_frac_merge':        '[last step only] episode_n_merge / total.',
    'episode_objectgoal_id':     '[last step only] HM3D object goal id (e.g. 3=toilet).',
    'episode_scene_id':          '[last step only] basename of the scene file.',
    'episode_terminated_reason': '[last step only] success (came within success_distance) | max_steps (ran out of steps trying) | stop (object goal only: STOP outside the success radius).',
}

_BLOCK_COL_DOCS: dict[str, str] = {
    'env_id':        'Parallel rollout worker id. Joins to history.csv on (env_id, ep_count, step).',
    'ep_count':      'Episode index (per env_id). Joins to history.csv on (env_id, ep_count, step).',
    'step':          'Step index within the episode. Joins to history.csv.',
    'block_idx':     'Position 0..N-1 of this block within the policy obs vector.',
    'bx':            'Super-block index along world X (L2 cells, right-shifted by block_group_shift).',
    'by':            'Super-block index along world Y.',
    'bz':            'Super-block index along world Z.',
    'valid':         'Always 1 (padded blocks are skipped).',
    'action':        'Sampled action: 0=SPLIT, 1=KEEP, 2=MERGE.',
    'n_l2_children': 'Number of L2 voxels actually contained in this super-block.',
    'on_path':       '1 if the block lay on the planned route corridor (pessimistic '
                     'FMM, robot→goal) and so was protected from MERGE this step; 0 '
                     'otherwise. Only meaningful when protect_path_corridor=true.',
}


class LinearLR:
    """Learning rate that falls linearly to zero over the run. SB3 calls it with
    the fraction of steps still to go, 1 at the start and 0 at the target, so a
    resumed run continues the same line."""

    def __init__(self, lr0: float) -> None:
        self.lr0 = float(lr0)

    def __call__(self, progress_remaining: float) -> float:
        return self.lr0 * float(progress_remaining)


def _write_run_readme(
    log_dir: str, obs_kind: str, n_blocks: int, block_group_shift: int,
    budget: float, max_ep_steps: int, num_envs: int,
    block_cols: list[str], block_feat_dim: int,
    budget_choices: list | None = None,
) -> None:
    """Per-run README explaining every column of every CSV in the run dir.

    Built straight from _STEP_COL_DOCS / _BLOCK_COL_DOCS so the docs stay in
    lock-step with the writer's actual fieldnames.
    """
    path = os.path.join(log_dir, 'README.md')
    with open(path, 'w') as f:
        f.write('# Training-run telemetry\n\n')
        f.write('Auto-generated by `CsvLoggerCallback` in `sharp/rl_train.py`.\n\n')
        f.write(f'- **obs_kind**: `{obs_kind}` (from `cfg.obs.kind`)\n')
        f.write(f'- **num_envs (parallel workers)**: `{num_envs}` '
                '(rows are tagged with `env_id`)\n')
        f.write(f'- **per-block feature dim**: `{block_feat_dim}`\n')
        f.write(f'- **num_blocks (N)**: `{n_blocks}` (cfg.num_blocks)\n')
        f.write(f'- **block_group_shift**: `{block_group_shift}` '
                '(0=20cm super-blocks, 1=40cm, 2=80cm)\n')
        f.write(f'- **mem_budget_bytes**: `{budget}`\n')
        if budget_choices:
            f.write(f'- **budget_choices_bytes**: `{list(budget_choices)}` — the '
                    'budget is RESAMPLED from this set at every reset, so '
                    '`mem_budget_bytes` varies per episode (read it per row, not '
                    'from this header) and the policy is budget-CONDITIONED.\n')
        f.write(f'- **max_episode_length**: `{max_ep_steps}`\n\n')

        f.write('## Files in this directory\n\n')
        f.write('- `history.csv` — one row per `env.step()`. Episode-summary '
                'columns (prefixed `episode_*`) appear only on the LAST step '
                'of each episode (done OR truncated). NaN/empty elsewhere.\n')
        if block_cols:
            f.write('- `history_blocks.csv` — one row per VALID block per step. '
                    'Joinable to `history.csv` via `(env_id, ep_count, step)`.\n')
        else:
            f.write('- `history_blocks.csv` — NOT written (`save_block_csv=false`).\n')
        f.write('\n')

        f.write('## Capture-time invariants (read before analysing)\n\n')
        f.write('1. **`step` is incremented BEFORE `_compute_reward`.** Row `step=k` '
                'captures: the actions applied at step k, the resulting memory/'
                'occupancy AFTER `_apply_actions`, and the dtg AFTER `hab_env.step`.\n')
        f.write('2. **`prev_dtg` is the dtg at step entry**; `cur_dtg` is AFTER `hab_env.step`. '
                'The `w_dist` reward uses `(prev_dtg - cur_dtg) / episode_dtg_initial`.\n')
        f.write('3. **Pruning/refinement attribution.** `mem_before_bytes` & `occ_before_*` '
                'are sampled BEFORE `_apply_actions`. `mem_after_bytes` / `occ_l*` are AFTER. '
                'The next splat (which adds sensor data) only happens during the NEXT step\'s '
                '`update_maps`, so `mem_delta_bytes` is purely the effect of THIS step\'s actions.\n')
        f.write('4. **`mem_tracker_last_bytes` differs from `mem_used_bytes` on purpose** — '
                'the former is sampled inside the splat (one step lagged); the latter is the '
                'value the budget reward actually sees.\n')
        f.write('5. **`r_*` columns are WEIGHTED contributions** (so 0 when the weight is 0). '
                '`raw_*` columns are the underlying scalars regardless of weight — use them to '
                'distinguish "weight=0" from "env broken".\n')
        f.write('6. **Per-block features in `history_blocks.csv` are the features the policy '
                'SAW** to produce the action on that row — NOT post-action features.\n')
        f.write('7. **Padded (invalid) blocks are SKIPPED** in `history_blocks.csv`. To get '
                'the total N including padding, use `n_blocks_total` in `history.csv`.\n')
        f.write('8. **Files are flushed at every episode end.** A killed job loses at most the '
                'in-flight episode\'s tail.\n\n')

        f.write('## `history.csv` columns\n\n')
        f.write('| column | description |\n|---|---|\n')
        for c in _STEP_COLS:
            doc = _STEP_COL_DOCS.get(c, '(undocumented)')
            f.write(f'| `{c}` | {doc} |\n')
        f.write('\n')

        if block_cols:
            f.write('## `history_blocks.csv` columns\n\n')
            f.write('Feature columns below are derived from '
                    '`rl.obs_builders.OBS_FEATURE_NAMES[obs_kind]` at startup.\n\n')
            f.write('| column | description |\n|---|---|\n')
        for c in block_cols:
            if c in _BLOCK_COL_DOCS:
                doc = _BLOCK_COL_DOCS[c]
            elif c.startswith('feat_'):
                doc = (f'Per-block feature `{c[5:]}` as produced by the obs builder '
                       f'`{obs_kind}`. See `sharp/rl/block_features.py` for the formula.')
            else:
                doc = '(undocumented)'
            f.write(f'| `{c}` | {doc} |\n')
        f.write('\n')

        f.write('## Action codes\n\n')
        f.write('Across both files: `0 = SPLIT` (refine), `1 = KEEP` (no change), '
                '`2 = MERGE` (collapse). Padded blocks are forced to KEEP by the env.\n')


def _last_csv_counters(history_path: str) -> tuple:
    """Return (start_ep_counts, last_global_step) from an existing history.csv so a
    resumed run continues episode/step numbering instead of restarting at 0.

    start_ep_counts is a dict {env_id: next_ep_count} — the next episode index for
    each parallel worker. The last logged episode of each worker is usually
    incomplete (the job was killed mid-episode), so we start it at last_ep + 1 so
    new rows never mix with the orphaned partial episode. Reads only the file's tail
    (cheap on a multi-GB history.csv), so a worker whose last episode fell outside
    the tail window resumes from the highest ep_count still visible — an acceptable
    approximation, same as the pre-vec behaviour. Returns ({}, 0) if missing/empty.
    Column order is fixed by _STEP_COLS: env_id=0, ep_count=1, step=2, global_step=3.
    """
    if not os.path.isfile(history_path):
        return {}, 0
    start_eps: dict = {}
    last_global = 0
    try:
        with open(history_path, 'rb') as f:
            f.seek(0, os.SEEK_END)
            size = f.tell()
            chunk = min(size, 65536)
            f.seek(size - chunk)
            tail = f.read().decode('utf-8', 'replace').splitlines()
        for line in tail:
            line = line.strip()
            if not line or line.startswith('env_id'):
                continue
            parts = line.split(',')
            if len(parts) < 4:
                continue
            env_id = int(float(parts[0]))
            ep     = int(float(parts[1]))
            gstep  = int(float(parts[3]))
            start_eps[env_id] = max(start_eps.get(env_id, -1), ep)
            last_global = max(last_global, gstep)
        start_eps = {k: v + 1 for k, v in start_eps.items()}
    except Exception as e:
        print('[resume] could not parse history tail (%s); starting counters '
              'at 0' % e)
        return {}, 0
    return start_eps, last_global


def _vec_attr(env, name, default=None):
    """Read a scalar attribute from env-0 whether `env` is a VecEnv (get_attr) or a
    raw single env (the eval path passes a bare GOAREnv)."""
    if hasattr(env, 'get_attr'):
        try:
            return env.get_attr(name)[0]
        except Exception:
            return default
    return getattr(env, name, default)


class CsvLoggerCallback(BaseCallback):
    """Stream per-step and per-block telemetry to CSV files, across N parallel
    workers. Every row carries an `env_id`; per-worker state (episode counters,
    running sums) is kept in length-N lists. Telemetry is read from each step's
    `info['telemetry']` (emitted by GOAREnv.step), so this works transparently
    over a SubprocVecEnv process boundary."""

    _SPLIT, _KEEP, _MERGE = 0, 1, 2

    def __init__(self, env, log_dir: str, verbose: int = 0,
                 resume: bool = False, start_ep_counts: dict | None = None,
                 start_global: int = 0, ply_per_step: bool = False,
                 ply_show_pruned: bool = False, save_block_csv: bool = True):
        super().__init__(verbose)
        self.env = env
        self.num_envs = int(getattr(env, 'num_envs', 1))
        self.log_dir = log_dir
        os.makedirs(log_dir, exist_ok=True)
        # Per-step PLY export (diagnostic, gated): when on, write one level-
        # coloured mesh PLY per step into maps/ep<N>_frames/step_XXXX.ply, a
        # sequence playable in scripts/play_ply_frames.py. Off → no PLYs here.
        # It needs the live 3D grid each step, only cheaply reachable in-process,
        # so it is restricted to worker 0 of a single-env run (num_envs == 1).
        self._ply_per_step    = bool(ply_per_step) and self.num_envs == 1
        self._ply_show_pruned = bool(ply_show_pruned)
        self._ply_dir = None  # set per episode in _on_step
        self._ply_robot_path: list = []  # (x,y,z) metres, accumulated per episode
        self._cam_height_cm = float(_vec_attr(env, '_cam_height_cm', 88.0))

        # threshold mode's obs is a global summary (no per-block obs features),
        # but the env still computes a per-block task score + level composition
        # every step. We log THOSE under a dedicated schema so the diagnostics
        # diagnostics can show, per frame, which blocks are task-important
        # (shortcut) vs memory-coarse, and what action the thresholds assigned.
        self._obs_kind    = str(_vec_attr(env, 'obs_kind', 'full'))
        self._action_mode = str(_vec_attr(env, '_action_mode', 'per_block'))
        # cfg.save_block_csv=false skips history_blocks.csv entirely (it is only
        # read by the diagnostics and is the bulk of the CSV volume).
        self._block_csv   = bool(save_block_csv)
        self._per_block   = self._action_mode != 'threshold' and self._block_csv
        self._thr_block   = self._action_mode == 'threshold' and self._block_csv

        if self._action_mode == 'threshold':
            self._block_feat_cols = []
            self._block_feat_dim  = 0
            block_cols = list(_THR_BLOCK_COLS)
        else:
            # Resolve the per-block feature schema from the obs builder chosen by
            # cfg.obs.kind. Raises at startup (good) if the kind hasn't been
            # registered in OBS_FEATURE_NAMES.
            from sharp.rl.obs_builders import get_obs_feature_names
            feat_names = get_obs_feature_names(self._obs_kind)
            self._block_feat_cols = [f'feat_{n}' for n in feat_names]
            self._block_feat_dim  = len(feat_names)
            block_cols = list(_BLOCK_PREFIX) + self._block_feat_cols + list(_BLOCK_SUFFIX)

        step_path  = os.path.join(log_dir, 'history.csv')
        block_path = os.path.join(log_dir, 'history_blocks.csv')
        # Resume: append to the existing CSVs (NEVER truncate — these files can be
        # gigabytes of prior telemetry) and skip the header. Only honour resume
        # when history.csv actually exists; otherwise fall back to a fresh write.
        append = bool(resume) and os.path.isfile(step_path)
        mode = 'a' if append else 'w'
        # On resume the rows must match the header already in the file, which
        # may predate columns added since: write the file's own columns, and
        # leave any newer field out rather than shift every row after it.
        step_cols = list(_STEP_COLS)
        if append:
            with open(step_path, newline='') as f:
                first = f.readline().strip()
            if first:
                step_cols = first.split(',')
        self._step_fp  = open(step_path,  mode, newline='', buffering=1)
        self._step_writer  = csv.DictWriter(self._step_fp,  fieldnames=step_cols,
                                            extrasaction='ignore', restval='')
        if not append:
            self._step_writer.writeheader()
        self._block_fp = self._block_writer = None
        if self._block_csv:
            self._block_fp = open(block_path, mode, newline='', buffering=1)
            self._block_writer = csv.DictWriter(self._block_fp, fieldnames=block_cols,
                                                extrasaction='ignore')
            if not append:
                self._block_writer.writeheader()

        # Human-readable README describing every CSV column for this run.
        # The README includes obs_kind / feat_dim / column order so we no
        # longer write a separate schema sidecar.
        _write_run_readme(
            log_dir, self._obs_kind,
            int(_vec_attr(env, '_n_blocks', 0)),
            int(_vec_attr(env, '_block_group_shift', 0)),
            float(_vec_attr(env, '_budget', 0.0)),
            int(_vec_attr(env, '_max_ep_steps', 0)),
            self.num_envs, block_cols if self._block_csv else [],
            self._block_feat_dim,
            budget_choices=_vec_attr(env, '_budget_choices', []))

        # Per-worker state (length num_envs). ep_count is per env_id; global_step
        # is a single cumulative row counter across all workers.
        start_ep_counts = start_ep_counts or {}
        self.ep_counts   = [int(start_ep_counts.get(i, 0)) for i in range(self.num_envs)]
        self._global     = int(start_global)
        self._ep_return  = [0.0] * self.num_envs
        self._ep_steps   = [0]   * self.num_envs
        self._ep_n_split = [0]   * self.num_envs
        self._ep_n_keep  = [0]   * self.num_envs
        self._ep_n_merge = [0]   * self.num_envs

    # -- helpers ----------------------------------------------------------------

    def _close(self) -> None:
        for fp in (self._step_fp, self._block_fp):
            if fp is None:
                continue
            try:
                fp.close()
            except Exception:
                pass

    def _live_map(self):
        """The single env's live 3D grid (in-process only; None otherwise)."""
        return _vec_attr(self.env, '_global_map_3D', None)

    def _save_step_ply(self, step: int) -> None:
        """Export the current 3D grid as a level-coloured mesh PLY for this step
        (no-op unless per-step PLY export is enabled)."""
        if not self._ply_per_step or self._ply_dir is None:
            return
        gm = self._live_map()
        if gm is None:
            return
        try:
            os.makedirs(self._ply_dir, exist_ok=True)
            export_global_grid_mesh_ply(
                gm, os.path.join(self._ply_dir, f'step_{step:04d}.ply'),
                color_by='by_level', show_pruned=self._ply_show_pruned)
        except Exception as exc:
            print(f'  [warn] step PLY {step} failed: {exc}')

    def _on_training_end(self) -> None:
        self._close()

    def __del__(self):
        self._close()

    # -- main hook --------------------------------------------------------------

    def _on_step(self) -> bool:
        dones = self.locals.get('dones', [])
        infos = self.locals.get('infos', [])
        # SB3 stores per-env value/log-prob tensors of shape (num_envs,) during
        # rollout collection; ravel once and index by env below.
        values_arr  = self.locals.get('values')
        logprob_arr = self.locals.get('log_probs')
        try:
            values_np = values_arr.detach().cpu().numpy().ravel() \
                if values_arr is not None else None
        except Exception:
            values_np = None
        try:
            logprob_np = logprob_arr.detach().cpu().numpy().ravel() \
                if logprob_arr is not None else None
        except Exception:
            logprob_np = None

        for i in range(len(infos)):
            info = infos[i] or {}
            tel  = info.get('telemetry')
            if tel is None:
                continue  # env produced no step telemetry (e.g. just reset)
            self._write_env_step(i, info, tel, bool(dones[i]) if i < len(dones) else False,
                                 values_np, logprob_np)
        return True

    def _write_env_step(self, i, info, tel, done, values_np, logprob_np):
        truncated = bool(tel.get('truncated', False))
        ep_count  = self.ep_counts[i]

        self._global      += 1
        self._ep_steps[i] += 1
        self._ep_return[i] += float(tel['reward'])
        self._ep_n_split[i] += int(tel['n_split'])
        self._ep_n_keep[i]  += int(tel['n_keep'])
        self._ep_n_merge[i] += int(tel['n_merge'])

        # Per-step PLY export (gated; worker 0 of a single-env run only). Set the
        # frame dir at the first step, reset the robot trail, dump the initial map
        # (step 0), then dump this step and append the robot position (metres,
        # world-frame — same frame as the PLY voxels) to robot_path.txt's buffer.
        if self._ply_per_step and i == 0:
            if self._ep_steps[i] == 1:
                self._ply_dir = os.path.join(
                    self.log_dir, 'maps', f'ep{ep_count:04d}_frames')
                self._ply_robot_path = []
                self._save_step_ply(0)
            self._save_step_ply(self._ep_steps[i])
            self._ply_robot_path.append((
                float(tel.get('robot_x_cm', 0.0)) / 100.0,
                float(tel.get('robot_y_cm', 0.0)) / 100.0,
                self._cam_height_cm / 100.0))

        n_valid = max(1, int(tel['n_valid']))
        value_pred = float(values_np[i]) if (values_np is not None
                                             and i < len(values_np)) else float('nan')
        log_prob_sum = float(logprob_np[i]) if (logprob_np is not None
                                                and i < len(logprob_np)) else float('nan')

        row = {
            'env_id':      i,
            'ep_count':    ep_count,
            'global_step': self._global,
            'frac_split':  tel['n_split'] / n_valid,
            'frac_keep':   tel['n_keep']  / n_valid,
            'frac_merge':  tel['n_merge'] / n_valid,
            'value_pred':  value_pred,
            'log_prob_sum': log_prob_sum,
        }
        for k in _STEP_COLS:
            if k in tel:
                row[k] = tel[k]

        if done or truncated:
            # success and terminated_reason are decided once, in GOAREnv.step
            # (against the goal the agent actually navigated to).
            success = bool(info.get('success', False))
            reason  = str(info.get('terminated_reason', ''))

            ep_total = max(1, self._ep_n_split[i] + self._ep_n_keep[i] + self._ep_n_merge[i])
            row.update({
                'episode_success':        float(success),
                'episode_spl':            float(info.get('spl', 0.0) or 0.0),
                'episode_dtg_initial':    float(info.get('initial_distance_to_goal',
                                                        float('nan'))),
                'episode_dtg_final':      float(info.get('distance_to_goal',
                                                        float('nan')) or float('nan')),
                'episode_dtg_min':        float(info.get('min_distance_to_goal',
                                                        float('nan'))),
                'episode_goal_dh_m':      float(info.get('goal_height_gap',
                                                        float('nan'))),
                'episode_path_len_m':     float(info.get('path_length', 0.0) or 0.0),
                'episode_steps':          self._ep_steps[i],
                'episode_return':         self._ep_return[i],
                'episode_mem_mean_bytes': float(info.get('mem_mean_bytes', 0.0)),
                'episode_mem_last_bytes': float(info.get('mem_last_bytes', 0.0)),
                'episode_mem_max_bytes':  float(info.get('mem_max_bytes',  0.0)),
                'episode_n_split':        self._ep_n_split[i],
                'episode_n_keep':         self._ep_n_keep[i],
                'episode_n_merge':        self._ep_n_merge[i],
                'episode_frac_split':     self._ep_n_split[i] / ep_total,
                'episode_frac_keep':      self._ep_n_keep[i]  / ep_total,
                'episode_frac_merge':     self._ep_n_merge[i] / ep_total,
                'episode_objectgoal_id':  int(info.get('objectgoal_id', -1)),
                'episode_scene_id':       os.path.basename(str(info.get('scene_id', ''))),
                'episode_terminated_reason': reason,
            })

        self._step_writer.writerow(row)

        # -- per-block rows -----------------------------------------------------
        ixs   = tel.get('prev_block_ixs')
        vm    = tel.get('prev_valid_mask')
        feats = tel.get('prev_block_feats')
        acts  = tel.get('actions_np')
        sizes = tel.get('super_to_l2_sizes') or {}
        if self._per_block and ixs is not None and vm is not None \
                and feats is not None and acts is not None:
            if int(feats.shape[1]) != self._block_feat_dim:
                raise RuntimeError(
                    f'block_feats has {feats.shape[1]} features but obs_kind='
                    f'{self._obs_kind!r} registered {self._block_feat_dim} in '
                    f'OBS_FEATURE_NAMES; update the registry to match the builder.')
            feat_cols = self._block_feat_cols
            N = ixs.shape[0]
            for b in range(N):
                if not bool(vm[b]):
                    continue  # skip padding blocks
                sb = (int(ixs[b, 0]), int(ixs[b, 1]), int(ixs[b, 2]))
                block_row = {
                    'env_id':        i,
                    'ep_count':      ep_count,
                    'step':          tel['step'],
                    'block_idx':     b,
                    'bx':            sb[0], 'by': sb[1], 'bz': sb[2],
                    'valid':         1,
                    'action':        int(acts[b]),
                    'n_l2_children': int(sizes.get(sb, 0)),
                }
                for j, col in enumerate(feat_cols):
                    block_row[col] = float(feats[b, j])
                self._block_writer.writerow(block_row)

        # -- threshold-mode per-block score rows --------------------------------
        thr_scores = tel.get('prev_th_scores')
        thr_shortcut = tel.get('prev_th_shortcut')
        thr_comp   = tel.get('prev_th_comp')
        thr_onpath = tel.get('prev_th_onpath')
        thr_task     = tel.get('prev_th_task')
        thr_memimp   = tel.get('prev_th_memimpact')
        thr_combined = tel.get('prev_th_combined')
        ax_cols = {k: tel.get('prev_ax_' + k) for k in
                   ('value', 'split_cost', 'merge_gain', 'split_pos', 'merge_pos')}
        if self._thr_block and ixs is not None and acts is not None \
                and thr_scores is not None and thr_comp is not None \
                and len(thr_scores) == ixs.shape[0]:
            c1, c2 = float(tel.get('thr_c1', 0.0)), float(tel.get('thr_c2', 1.0))
            for b in range(ixs.shape[0]):
                sb = (int(ixs[b, 0]), int(ixs[b, 1]), int(ixs[b, 2]))
                ff, fm, fc = (float(thr_comp[b, 0]), float(thr_comp[b, 1]),
                              float(thr_comp[b, 2]))
                coarseness = 0.5 * fm + 1.0 * fc
                score = float(thr_scores[b])
                # Prefer the real task value when plumbed; else recover it from
                # score = 0.9*shortcut + 0.1*coarseness (older runs).
                if thr_shortcut is not None and len(thr_shortcut) == ixs.shape[0]:
                    shortcut = float(thr_shortcut[b])
                else:
                    shortcut = float(np.clip((score - 0.1 * coarseness) / 0.9, 0.0, 1.0))
                self._block_writer.writerow({
                    'env_id': i, 'ep_count': ep_count, 'step': tel['step'], 'block_idx': b,
                    'bx': sb[0], 'by': sb[1], 'bz': sb[2], 'action': int(acts[b]),
                    'shortcut': shortcut, 'coarseness': coarseness, 'score': score,
                    'task_score': (float(thr_task[b]) if thr_task is not None
                                   and len(thr_task) == ixs.shape[0] else ''),
                    'memory_impact': (float(thr_memimp[b]) if thr_memimp is not None
                                      and len(thr_memimp) == ixs.shape[0] else ''),
                    'combined': (float(thr_combined[b]) if thr_combined is not None
                                 and len(thr_combined) == ixs.shape[0] else ''),
                    'frac_fine': ff, 'frac_medium': fm, 'frac_coarse': fc,
                    'n_l2_children': int(sizes.get(sb, 0)),
                    'thr_c1': c1, 'thr_c2': c2,
                    'on_path': (int(thr_onpath[b]) if thr_onpath is not None
                                and len(thr_onpath) == ixs.shape[0] else 0),
                    **{k: (float(v[b]) if (v is not None and len(v) == ixs.shape[0]
                                           and np.isfinite(v[b])) else '')
                       for k, v in ax_cols.items()},
                })

        if done or truncated:
            self._step_fp.flush()
            if self._block_fp is not None:
                self._block_fp.flush()
            # BEV backgrounds: the pinned episode is the same scene across workers,
            # so worker 0's payload is representative — save it (keeps the flat
            # bev/ep_<N>.npz naming the diagnostics expect).
            bev = tel.get('bev')
            if bev is not None and i == 0:
                from sharp.rl.bev_export import save_bev_payload
                save_bev_payload(self.log_dir, ep_count, bev)
            # Robot trail sidecar for play_ply_frames.py (magenta marker + trail).
            if self._ply_per_step and i == 0 and self._ply_dir is not None \
                    and self._ply_robot_path:
                try:
                    os.makedirs(self._ply_dir, exist_ok=True)
                    np.savetxt(os.path.join(self._ply_dir, 'robot_path.txt'),
                               np.asarray(self._ply_robot_path, dtype=np.float64),
                               fmt='%.4f')
                except Exception as exc:
                    print(f'  [warn] robot_path.txt failed: {exc}')
            self.ep_counts[i]  += 1
            self._ep_steps[i]   = 0
            self._ep_return[i]  = 0.0
            self._ep_n_split[i] = 0
            self._ep_n_keep[i]  = 0
            self._ep_n_merge[i] = 0


# ── W&B logging that never stops training ────────────────────────────────────
# The W&B client talks to a local service process; when that connection drops
# (it did once, 50k steps before the end of a 1M-step run) wandb.log raises
# inside the SB3 callback and kills the run. Here a failure skips the record,
# warns once, and the next call tries again, so logging resumes by itself once
# the service answers. The CSVs on disk are unaffected either way.
_wandb_down_since = None   # monotonic time of the first failed call, None while logging works


def _wandb_log(data: dict) -> None:
    global _wandb_down_since
    try:
        wandb.log(data)
    except Exception as exc:
        if _wandb_down_since is None:
            _wandb_down_since = time.monotonic()
            print(f'[wandb] logging failed, training continues: {exc!r}', flush=True)
        return
    if _wandb_down_since is not None:
        print(f'[wandb] logging works again after '
              f'{time.monotonic() - _wandb_down_since:.0f} s', flush=True)
        _wandb_down_since = None


# ── Episode logging callback ──────────────────────────────────────────────────
# SB3 calls _on_step() after every env.step().  When done=True the episode has
# ended and the info dict contains Habitat's final metrics (success, SPL, dtg).
# We log these to wandb under the "episode/" prefix.

class EpisodeWandbCallback(BaseCallback):
    """Log per-step and per-episode metrics to W&B across N parallel workers.

    All data is read from each step's info['telemetry'] (emitted by GOAREnv.step),
    so nothing touches worker-process state. Step-level metrics are logged from
    worker 0 only (many workers at the same num_timesteps would collide on the W&B
    x-axis); episode-level metrics are logged for every finished worker, tagged
    with episode/env_id. Rolling success/SPL windows span all workers."""

    _SPLIT, _KEEP, _MERGE = 0, 1, 2

    def __init__(self, env, verbose: int = 1, start_ep_counts: dict | None = None,
                 log_dir: str = '', video_every_steps: int = 0):
        super().__init__(verbose)
        self.env       = env
        self.num_envs  = int(getattr(env, 'num_envs', 1))
        self.log_dir   = str(log_dir)
        # Periodic training video, scheduled on GLOBAL env steps (num_timesteps,
        # summed over all workers) and recorded by worker 0 only. Crossing a
        # multiple of N arms worker 0, which records its next full episode; the
        # frame dir comes back in telemetry['vis_ep_dir'] at that episode's end.
        self._video_every   = int(video_every_steps or 0)
        self._next_video_at = self._video_every
        start_ep_counts = start_ep_counts or {}
        self.ep_counts = [int(start_ep_counts.get(i, 0)) for i in range(self.num_envs)]
        # Rolling window (last N episodes across all workers) rather than a
        # cumulative list: the cumulative mean restarted from empty on every 1h
        # resume, so avg_success / avg_spl jumped after each chain link. A
        # fixed-size deque gives a resume-independent moving average.
        from collections import deque
        self.sucs = deque(maxlen=50)
        self.spls = deque(maxlen=50)
        self._ep_reward = [0.0] * self.num_envs
        self._ep_steps  = [0]   * self.num_envs
        # Per-worker SPLIT/KEEP/MERGE counts over valid blocks (from telemetry).
        self._ep_action_counts = np.zeros((self.num_envs, 3), dtype=np.int64)
        # Throughput tracking
        self._last_sps_time  = None
        self._last_sps_steps = None

    def _on_step(self) -> bool:
        infos = self.locals.get('infos', [])
        dones = self.locals.get('dones', [])
        for i in range(len(infos)):
            info = infos[i] or {}
            tel  = info.get('telemetry')
            if tel is None:
                continue
            self._log_env_step(i, info, tel,
                               bool(dones[i]) if i < len(dones) else False)

        # Arm worker 0 once per video_every_steps of GLOBAL progress. num_timesteps
        # advances by num_envs per vec step, so it can jump over the exact multiple
        # — hence >= plus a stride bump rather than a modulo test.
        if self._video_every > 0 and self.num_timesteps >= self._next_video_at:
            self._next_video_at += self._video_every
            try:
                self.env.env_method('arm_video', indices=[0])
                if self.verbose >= 1:
                    print(f'[video] armed worker 0 at global_step='
                          f'{self.num_timesteps}', flush=True)
            except Exception as exc:
                print(f'  [warn] arm_video failed: {exc}')
        return True

    def _log_env_step(self, i, info, tel, done):
        step_r = float(tel.get('reward', 0.0))
        self._ep_reward[i] += step_r
        self._ep_steps[i]  += 1
        self._ep_action_counts[i, self._SPLIT] += int(tel.get('n_split', 0))
        self._ep_action_counts[i, self._KEEP]  += int(tel.get('n_keep', 0))
        self._ep_action_counts[i, self._MERGE] += int(tel.get('n_merge', 0))

        # Step-level charts from worker 0 only (avoid same-step W&B collisions).
        if i == 0:
            log = {
                # global_step (= SB3 num_timesteps: total env steps across ALL
                # workers) is the x-axis for every step/* metric, bound via
                # wandb.define_metric() in main(). Logged as a plain VALUE (not the
                # wandb `step=` kwarg, which sync_tensorboard ignores).
                'global_step':      self.num_timesteps,
                'step/memory_mb':   float(tel.get('mem_tracker_last_bytes', 0.0)) / 1e6,
                'step/reward':      step_r,
                'step/voxels_l0':   int(tel.get('occ_l0', 0)),
                'step/voxels_l1':   int(tel.get('occ_l1', 0)),
                'step/voxels_l2':   int(tel.get('occ_l2', 0)),
                'step/voxels_total': int(tel.get('occ_l0', 0)) + int(tel.get('occ_l1', 0))
                                     + int(tel.get('occ_l2', 0)),
            }
            # Per-term reward breakdown + raw scalars, and profiling (t_*/gpu_*),
            # all already merged into telemetry. Push finite numeric fields only.
            for k, v in tel.items():
                if not isinstance(v, (int, float)) or isinstance(v, bool):
                    continue
                if isinstance(v, float) and not np.isfinite(v):
                    continue
                if k.startswith('r_') or k.startswith('raw_') \
                        or k.startswith('t_') or k.startswith('gpu_'):
                    log[f'step/{k}'] = float(v)
            # Total env-step throughput across all workers: num_timesteps is the
            # cumulative env.step() count over every worker, so its wall-clock
            # derivative gives steps/s. 
            now = time.monotonic()
            if self._last_sps_time is not None:
                dt = now - self._last_sps_time
                if dt > 0:
                    log['step/env_steps_per_sec'] = (
                        (self.num_timesteps - self._last_sps_steps) / dt)
            self._last_sps_time  = now
            self._last_sps_steps = self.num_timesteps
            _wandb_log(log)

        if self.verbose >= 1:
            print(f'  [env {i} step {self._ep_steps[i]:3d}] r={step_r:.4f} '
                  f'cumret={self._ep_reward[i]:.4f}', flush=True)

        if not done:
            return

        ep_count = self.ep_counts[i]
        suc = bool(info.get('success', False))
        spl = float(info.get('spl', 0.0) or 0.0)
        dtg = float(info.get('distance_to_goal', 0.0) or 0.0)
        path_len = float(info.get('path_length', 0.0) or 0.0)
        mem = float(info.get('mem_mean_bytes', 0.0)) / 1e6
        scene = os.path.basename(str(info.get('scene_id', '')))
        objgoal = int(info.get('objectgoal_id', -1))
        budget = float(tel.get('mem_budget_bytes', 0.0))
        mean_budget_frac = (float(info.get('mem_mean_bytes', 0.0)) / budget
                            if budget > 0 else 0.0)

        self.sucs.append(suc)
        self.spls.append(spl)

        counts = self._ep_action_counts[i]
        total_actions = int(counts.sum())
        if total_actions > 0:
            frac_split = counts[self._SPLIT] / total_actions
            frac_keep  = counts[self._KEEP]  / total_actions
            frac_merge = counts[self._MERGE] / total_actions
        else:
            frac_split = frac_keep = frac_merge = 0.0

        _wandb_log({
            'global_step':         self.num_timesteps,
            'episode/env_id':      i,
            'episode/ep_count':    ep_count,
            'episode/scene':       scene,
            'episode/objectgoal_id': objgoal,
            'episode/success':     float(suc),
            'episode/spl':         spl,
            'episode/dtg':         dtg,
            'episode/path_len_m':  path_len,
            'episode/memory_mb':          mem,
            'episode/mean_budget_frac':   mean_budget_frac,
            'episode/avg_success': float(np.nanmean(self.sucs)),
            'episode/avg_spl':     float(np.nanmean(self.spls)),
            'episode/reward':      self._ep_reward[i],
            'episode/steps':       self._ep_steps[i],
            'episode/frac_split':  float(frac_split),
            'episode/frac_keep':   float(frac_keep),
            'episode/frac_merge':  float(frac_merge),
        })

        if self.verbose >= 1:
            print(f'[env {i} ep {ep_count:4d}] scene={scene} goal={objgoal} '
                  f'suc={int(suc)} spl={spl:.4f} '
                  f'dtg={dtg:.2f}m mem={mem:.3f}MB '
                  f'ret={self._ep_reward[i]:.3f} steps={self._ep_steps[i]} '
                  f'a%[S/K/M]={frac_split:.2f}/{frac_keep:.2f}/{frac_merge:.2f} '
                  f'avg_suc={np.nanmean(self.sucs):.3f}')
            sys.stdout.flush()

        # Per-episode video. The worker that rendered reports its own frame dir
        # (telemetry['vis_ep_dir'], set only on the last step of a recorded
        # episode), so this works identically under DummyVecEnv and SubprocVecEnv
        # — the dir is on the shared run dir, and ffmpeg + wandb stay in the main
        # process. Under video_every_steps only worker 0 ever reports one.
        ep_dir = tel.get('vis_ep_dir')
        if ep_dir and os.path.isdir(ep_dir):
            vid_dir = os.path.join(self.log_dir, 'videos')
            os.makedirs(vid_dir, exist_ok=True)
            vid_path = os.path.join(vid_dir, 'ep_%d_step_%d.mp4'
                                    % (ep_count, self.num_timesteps))
            frames_to_video(ep_dir, vid_path)
            if os.path.isfile(vid_path):
                _wandb_log({'episode/video': wandb.Video(vid_path, fps=7, format='mp4'),
                           'global_step':   self.num_timesteps,
                           'episode/ep_count': ep_count})
            # The per-step JPGs are redundant with the mp4; drop them so episodes/
            # does not grow unbounded (it filled the scratch quota once already).
            # frames_to_video already removes them on success — this covers the
            # ffmpeg-failed path.
            shutil.rmtree(ep_dir, ignore_errors=True)

        self.ep_counts[i]      += 1
        self._ep_reward[i]      = 0.0
        self._ep_steps[i]       = 0
        self._ep_action_counts[i, :] = 0


# ── Profiling summary callback ────────────────────────────────────────────────
# Answers "which part of the step is slowest?" and "who is using GPU memory?" in a
# human-readable, periodic stdout summary — only when cfg.profile is on (the t_* /
# gpu_* telemetry is populated then). Reads everything from info['telemetry'], so
# it works per-worker across a SubprocVecEnv. Complements the per-step CSV columns
# with a ranked, windowed view you can watch live in the job log.

class ProfileSummaryCallback(BaseCallback):

    # Per-step phase timers, in pipeline order (each is wall-seconds for that phase).
    _PHASES = ['t_hab_step', 't_update_maps', 't_block_ops', 't_fmm', 't_plan_step']
    # Map-op sub-breakdown of t_update_maps/t_block_ops (only if present).
    _SUBPHASES = ['t_map_insert', 't_map_free_sample', 't_map_encode',
                  't_map_free_count', 't_map_record', 't_map_prune']

    def __init__(self, env, log_every: int = 50, verbose: int = 0):
        super().__init__(verbose)
        self.num_envs = int(getattr(env, 'num_envs', 1))
        self.log_every = max(1, int(log_every))
        from collections import defaultdict
        self._acc = [defaultdict(float) for _ in range(self.num_envs)]
        self._n   = [0] * self.num_envs
        self._gpu = [dict() for _ in range(self.num_envs)]

    def _on_step(self) -> bool:
        infos = self.locals.get('infos', [])
        for i in range(len(infos)):
            tel = (infos[i] or {}).get('telemetry')
            if tel is None:
                continue
            # Profiling fields only exist when cfg.profile=true.
            if not any(k in tel for k in self._PHASES):
                continue
            for k in self._PHASES + self._SUBPHASES:
                if k in tel:
                    self._acc[i][k] += float(tel.get(k) or 0.0)
            # Latest GPU snapshot for this worker (memory changes slowly).
            self._gpu[i] = {k: tel.get(k) for k in (
                'gpu_proc_mem_mb', 'gpu_torch_reserved_mb', 'gpu_nontorch_mem_mb',
                'gpu_torch_mem_mb', 'gpu_mem_used_mb', 'gpu_util_pct')}
            self._n[i] += 1
            if self._n[i] >= self.log_every:
                self._emit(i)
                self._acc[i].clear()
                self._n[i] = 0
        return True

    @staticmethod
    def _mb(v):
        return f'{v:.0f}MB' if isinstance(v, (int, float)) and np.isfinite(v) else '   ?'

    def _emit(self, i: int) -> None:
        n = self._n[i]
        means = {k: self._acc[i].get(k, 0.0) / n for k in self._PHASES}
        total = sum(means.values())
        if total <= 0:
            return
        # Rank phases by share of the step; drop empty ones.
        ranked = sorted(means.items(), key=lambda kv: kv[1], reverse=True)
        parts = '  '.join(f'{k[2:]} {100 * v / total:4.1f}% ({1e3 * v:6.1f}ms)'
                          for k, v in ranked if v > 0)
        print(f'[profile w{i}] mean over {n} steps: {total:.3f}s/step  |  {parts}',
              flush=True)
        # Map-op sub-breakdown: which part of update_maps/block_ops the time is in.
        subs = {k: self._acc[i].get(k, 0.0) / n for k in self._SUBPHASES}
        if any(v > 0 for v in subs.values()):
            sub_ranked = sorted(subs.items(), key=lambda kv: kv[1], reverse=True)
            sub_parts = '  '.join(f'{k[6:]} {1e3 * v:6.1f}ms'
                                  for k, v in sub_ranked if v > 0)
            print(f'[profile w{i}]   map ops: {sub_parts}', flush=True)
        g = self._gpu[i]
        proc = g.get('gpu_proc_mem_mb')
        torch_res = g.get('gpu_torch_reserved_mb')
        nontorch = g.get('gpu_nontorch_mem_mb')
        util = g.get('gpu_util_pct')
        util_s = f'{util:.0f}%' if isinstance(util, (int, float)) and np.isfinite(util) else '?'
        print(f'[profile w{i}] GPU mem: proc {self._mb(proc)} = models(torch) '
              f'{self._mb(torch_res)} + habitat/ctx {self._mb(nontorch)}  |  '
              f'whole-GPU {self._mb(g.get("gpu_mem_used_mb"))} util {util_s}',
              flush=True)


def _git_info() -> dict:
    """Best-effort git commit / branch / dirty flag of the repo, logged to the
    W&B run config so a result can be reproduced from the exact source state.
    Returns None fields if git is unavailable (e.g. a detached export)."""
    import subprocess
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # sharp/.. = repo root

    def _run(args):
        try:
            return subprocess.check_output(
                args, cwd=repo, stderr=subprocess.DEVNULL).decode().strip()
        except Exception:
            return None

    commit = _run(['git', 'rev-parse', 'HEAD'])
    branch = _run(['git', 'rev-parse', '--abbrev-ref', 'HEAD'])
    dirty = None
    if commit is not None:
        try:
            dirty = subprocess.call(['git', 'diff', '--quiet'], cwd=repo,
                                    stdout=subprocess.DEVNULL,
                                    stderr=subprocess.DEVNULL) != 0
        except Exception:
            dirty = None
    return {'commit': commit, 'branch': branch, 'dirty': dirty}


# ── Entry point ───────────────────────────────────────────────────────────────

@hydra.main(version_base=None, config_path="../configs", config_name="config")
def main(cfg: DictConfig):
    OmegaConf.set_struct(cfg, False)
    cfg.cuda          = (not cfg.no_cuda) and torch.cuda.is_available()
    cfg.dump_location = HydraConfig.get().runtime.output_dir
    cfg.only_explore  = 0
    cfg.use_mapadapt  = True
    OmegaConf.set_struct(cfg, True)

    # ── Environment(s) ───────────────────────────────────────────────────────
    # Training collects rollouts from cfg.num_envs parallel workers (a VecEnv);
    # num_envs=1 stays in-process (DummyVecEnv).
    # Eval drives one raw GOAREnv by hand, so build a single env for that branch.
    # Episode pinning, per-episode prints, and the Habitat/PEANUT construction all
    # live in rl.vec_env.make_env now (shared by both paths).
    if cfg.eval_only:
        env = make_env(cfg, rank=0)
    else:
        env = build_training_env(cfg)

    # ── Resume bookkeeping ───────────────────────────────────────────────────
    # resume_from points at a checkpoint (without .zip). When set, we continue the
    # SAME W&B run (wandb_run_id) and append to the SAME CSVs in this run dir.
    resume_from   = str(getattr(cfg, 'resume_from', '') or '')
    resuming      = bool(resume_from)
    wandb_run_id  = str(getattr(cfg, 'wandb_run_id', '') or '')

    # ── Weights & Biases ─────────────────────────────────────────────────────
    # Repro bundle in the run config: the FULL resolved Hydra config + the git
    # commit/branch/dirty state. Together with the uploaded .hydra/ files below,
    # a run can be reproduced exactly from its W&B page.
    wandb_config = OmegaConf.to_container(cfg, resolve=True, throw_on_missing=False)
    wandb_config['git'] = _git_info()
    # Tags for filtering/grouping runs in the W&B UI. User-supplied cfg.wandb_tags
    # (e.g. wandb_tags=[ablation,v2]) PLUS a few auto-derived from the key knobs, so
    # runs are always filterable even if you forget to pass any.
    try:
        _choices = dict(HydraConfig.get().runtime.choices)
    except Exception:
        _choices = {}
    wandb_tags = list(getattr(cfg, 'wandb_tags', None) or [])
    wandb_tags += [
        f"reward:{_choices.get('reward', '?')}",
        f"obs:{_choices.get('obs', '?')}",
        f"action:{getattr(cfg, 'action_mode', 'per_block')}",
        f"ep{int(getattr(cfg, 'episode_idx', 0))}",
        f"nenvs{int(getattr(cfg, 'num_envs', 1))}",
    ]
    if getattr(cfg, 'eval_only', False):
        wandb_tags.append('eval')
    if resuming:
        wandb_tags.append('resume')
    run = wandb.init(
        entity=getattr(cfg, 'wandb_entity', None),
        project=getattr(cfg, 'wandb_project', 'sharp'),
        name='%s_%s' % (cfg.run.name, cfg.exp.tag),
        tags=wandb_tags,
        id=wandb_run_id or None,
        resume='allow' if wandb_run_id else None,
        config=wandb_config,
        sync_tensorboard=True,
    )
    # Upload the EXACT composed Hydra config (CLI overrides + defaults)
    _hydra_dir = os.path.join(cfg.dump_location, '.hydra')
    if os.path.isdir(_hydra_dir):
        try:
            wandb.save(os.path.join(_hydra_dir, '*.yaml'), base_path=cfg.dump_location)
        except Exception as exc:
            print('[wandb] could not upload .hydra config:', exc)
    # Make `global_step` (= SB3 num_timesteps: total env steps summed across all
    # workers) the x-axis for every step-/episode-level metric. 
    wandb.define_metric('global_step')
    wandb.define_metric('step/*',    step_metric='global_step')
    wandb.define_metric('episode/*', step_metric='global_step')
    if resuming:
        print('RESUME: from=%s  wandb_id=%s  run_dir=%s'
              % (resume_from, wandb_run_id or '(new)', cfg.dump_location))

    log_dir = cfg.dump_location
    os.makedirs(log_dir, exist_ok=True)

    # ── SB3 PPO model ────────────────────────────────────────────────────────
    n_steps    = int(getattr(cfg, 'sb3_n_steps',   500))
    batch_size = int(getattr(cfg, 'sb3_batch_size',  64))

    obs_kind = str(getattr(getattr(cfg, 'obs', None), 'kind', 'full'))
    action_mode = str(getattr(cfg, 'action_mode', 'per_block'))
    # threshold mode + memory_scalar use a flat Box obs → MlpPolicy; the per-block
    # Dict obs uses MultiInputPolicy. threshold also has a continuous Box action,
    # which SB3 PPO handles with a diagonal-Gaussian head out of the box.
    flat_obs = obs_kind == 'memory_scalar' or action_mode == 'threshold'
    sb3_policy = 'MlpPolicy' if flat_obs else 'MultiInputPolicy'

    # Policy compute device. The flat-obs MLP policy is tiny and the habitat
    # rollout is the real bottleneck, so by default we keep it on the CPU: sharing
    # the single training GPU with the segmentation model + simulator leaves no
    # contiguous room for the first backward's cuBLAS workspace, which surfaces as
    # CUBLAS_STATUS_ALLOC_FAILED at loss.backward() (a GPU-side alloc failure, not
    # a real OOM — the map is only tens of MB). 'auto' → CPU for the MLP path,
    # GPU for the larger MultiInputPolicy. Force with policy_device=cuda|cpu.
    policy_device = str(getattr(cfg, 'policy_device', 'auto'))
    if policy_device == 'auto':
        policy_device = 'cpu' if flat_obs else ('cuda' if cfg.cuda else 'cpu')
    elif policy_device == 'cuda' and not cfg.cuda:
        policy_device = 'cpu'
    print('PPO policy=%s  device=%s' % (sb3_policy, policy_device))

    # target_kl early-stops PPO epochs when the joint policy KL spikes; with
    # MultiDiscrete([3]*N) the per-step log-prob is summed over N heads, so the
    # importance ratio amplifies per-head shifts by N and routinely lands
    # outside the clip range. Capping at 0.02 keeps each update small.
    learning_rate = (LinearLR(float(cfg.rl_lr)) if bool(getattr(cfg, 'rl_lr_decay', False))
                     else float(cfg.rl_lr))
    model = PPO(
        sb3_policy, env,
        n_steps=n_steps,
        batch_size=batch_size,
        n_epochs=int(cfg.ppo_epochs),
        gamma=float(cfg.gamma),
        gae_lambda=float(cfg.gae_lambda),
        clip_range=float(cfg.ppo_clip_eps),
        ent_coef=float(cfg.c_ent),
        vf_coef=float(cfg.c_val),
        max_grad_norm=float(cfg.max_grad_norm),
        learning_rate=learning_rate,
        target_kl=float(getattr(cfg, 'target_kl', 0.02)),
        policy_kwargs=dict(net_arch=dict(pi=[256, 128], vf=[256, 128])),
        device=policy_device,
        verbose=1,
        tensorboard_log=os.path.join(log_dir, 'tb'),
    )

    # The final model always saves to policy_sb3_latest in the run dir; load from
    # resume_from when resuming (so the checkpoint we resume from is left intact),
    # else from policy_save_path / the default latest path.
    save_path = cfg.policy_save_path or os.path.join(log_dir, 'policy_sb3_latest')
    load_path = resume_from or save_path
    if resuming and not os.path.isfile(load_path + '.zip'):
        raise FileNotFoundError(
            'resume_from set but checkpoint not found: %s.zip' % load_path)
    zip_data = zip_params = None
    if os.path.isfile(load_path + '.zip'):
        zip_data, zip_params, _ = load_from_zip_file(load_path, device=model.device)
    zip_shape = None if zip_data is None else zip_data['observation_space'].shape
    if zip_shape is not None and zip_shape != env.observation_space.shape:
        # A widened observation (obs_goal_feats on a 24-input checkpoint):
        # keep the fresh model and its optimizer, load the zip's weights with
        # zero input columns appended to the first layer of both nets, so the
        # new inputs start with no effect.
        old_dim, new_dim = zip_shape[0], env.observation_space.shape[0]
        sd = zip_params['policy']
        for k in ('mlp_extractor.policy_net.0.weight', 'mlp_extractor.value_net.0.weight'):
            w = sd[k]
            sd[k] = torch.cat([w, w.new_zeros(w.shape[0], new_dim - old_dim)], dim=1)
        model.policy.load_state_dict(sd)
        model.num_timesteps = int(zip_data['num_timesteps'])
        model._num_timesteps_at_start = model.num_timesteps
        print('Loaded checkpoint: %s with the first layer widened %d -> %d inputs '
              '(new columns zero, fresh optimizer, lr=%g from config)'
              % (load_path, old_dim, new_dim, float(cfg.rl_lr)))
    elif zip_data is not None:
        # The zip carries its own hyper-parameters and tensorboard path; the
        # current config wins for everything a fine-tune may want to change
        # (the learning rate as a constant or the rl_lr_decay schedule).
        model = PPO.load(load_path, env=env, device=model.device, custom_objects={
            'learning_rate': learning_rate,
            'tensorboard_log': os.path.join(log_dir, 'tb'),
            'n_steps': n_steps,
            'batch_size': batch_size,
            'ent_coef': float(cfg.c_ent),
            'target_kl': float(getattr(cfg, 'target_kl', 0.02)),
        })
        print('Loaded checkpoint:', load_path, '(lr=%g from config)' % float(cfg.rl_lr))
    else:
        # Fresh init: optionally bias action logits toward SPLIT (index 0).
        # SB3 lays out MultiDiscrete logits as a single (sum(nvec),) bias
        # vector, concatenated per action dim; here every dim has size 3
        # so reshape to (N, 3) and bump column 0.
        split_bias = float(getattr(cfg, 'init_split_bias', 0.0))
        if split_bias != 0.0:
            nvec = env.action_space.nvec
            assert (nvec == 3).all(), \
                f'init_split_bias expects MultiDiscrete([3]*N), got nvec={nvec}'
            N_acts = int(nvec.size)
            with torch.no_grad():
                model.policy.action_net.bias.data.view(N_acts, 3)[:, 0] += split_bias
            print(f'Applied init_split_bias={split_bias} to {N_acts} action heads')

    if not cfg.eval_only:
        # Periodic checkpoints so an infra kill (GPU/node fault) is recoverable;
        # save_freq is in vectorised steps, so convert from episodes via n_steps
        # and the worker count. Set
        # ckpt_freq_episodes<=0 to disable. Files land in log_dir/checkpoints as
        # ckpt_<timesteps>_steps.zip; resume by pointing policy_save_path at one.
        # Continue per-env episode/step numbering from the existing history.csv on
        # resume so both CSV rows and the W&B episode charts pick up where they left
        # off. start_eps maps env_id -> next ep_count.
        start_eps, start_global = (
            _last_csv_counters(os.path.join(log_dir, 'history.csv'))
            if resuming else ({}, 0))
        if resuming:
            print('RESUME: continuing at ep_counts=%s global_step=%d'
                  % (start_eps, start_global))
        callbacks = [
            WandbCallback(gradient_save_freq=0, verbose=0),
            EpisodeWandbCallback(env, verbose=1, start_ep_counts=start_eps,
                                 log_dir=log_dir,
                                 video_every_steps=int(
                                     getattr(cfg, 'video_every_steps', 0) or 0)),
            CsvLoggerCallback(env, log_dir=log_dir, verbose=0,
                              resume=resuming, start_ep_counts=start_eps,
                              start_global=start_global,
                              ply_per_step=bool(getattr(cfg, 'save_ply', False))
                                           and bool(getattr(cfg, 'ply_per_step', False)),
                              ply_show_pruned=bool(getattr(cfg, 'visualize_pruned', False)),
                              save_block_csv=bool(getattr(cfg, 'save_block_csv', True))),
        ]
        # Live per-step timing + GPU-memory attribution summary (cfg.profile only).
        if bool(getattr(cfg, 'profile', False)):
            callbacks.append(ProfileSummaryCallback(
                env, log_every=int(getattr(cfg, 'profile_log_every', 50))))
        ckpt_freq_eps = int(getattr(cfg, 'ckpt_freq_episodes', 0))
        if ckpt_freq_eps > 0:
            # CheckpointCallback counts vectorised steps (one per num_envs env
            # steps), so divide, or a 10-worker run saves ten times too rarely.
            n_workers = max(1, int(getattr(env, 'num_envs', 1)))
            callbacks.append(CheckpointCallback(
                save_freq=max(1, ckpt_freq_eps * n_steps // n_workers),
                save_path=os.path.join(log_dir, 'checkpoints'),
                name_prefix='ckpt',
                verbose=1,
            ))
        # num_train_episodes * n_steps is the ABSOLUTE step target of the run.
        # On resume the restored num_timesteps is kept (continuous tb/wandb
        # x-axis) and, since SB3 adds the steps it is given on top of the
        # restored count, only the remaining steps are requested. Fresh runs
        # start from 0.
        # NB: SB3 collects n_steps * num_envs samples per update, and total_timesteps
        # counts env steps across ALL workers — with num_envs>1 the run reaches the
        # target in fewer wall-clock rounds. sb3_batch_size must divide n_steps*num_envs.
        target_steps = int(cfg.num_train_episodes) * n_steps
        remaining = max(0, target_steps - int(model.num_timesteps)) if resuming else target_steps
        if resuming:
            print('RESUME: at %d steps, target %d, training %d more'
                  % (model.num_timesteps, target_steps, remaining))
        model.learn(
            total_timesteps=remaining,
            callback=callbacks,
            reset_num_timesteps=not resuming,
        )
        model.save(save_path)
        print('Saved:', save_path + '.zip')
    else:
        # Drive the SAME logger as training so eval also writes history.csv /
        # history_blocks.csv / bev/ for the diagnostics. CsvLoggerCallback
        # only reads env telemetry (no SB3 training loop), so we can step it by hand.
        logger = CsvLoggerCallback(
            env, log_dir=log_dir,
            ply_per_step=bool(getattr(cfg, 'save_ply', False))
                         and bool(getattr(cfg, 'ply_per_step', False)),
            ply_show_pruned=bool(getattr(cfg, 'visualize_pruned', False)),
            save_block_csv=bool(getattr(cfg, 'save_block_csv', True)))
        logger.locals = {}
        n_eval = max(1, int(getattr(cfg, 'num_train_episodes', 1)))
        for ep in range(n_eval):
            obs, _ = env.reset()
            done = False
            ep_ret = 0.0
            while not done:
                action, _ = model.predict(obs, deterministic=True)
                obs, r, terminated, truncated, info = env.step(action)
                done = terminated or truncated
                # _on_step() pulls done/info from self.locals (SB3 normally fills it
                # during model.learn); supply it so the episode-end row + bev save fire.
                logger.locals = {'dones': [done], 'infos': [info]}
                logger._on_step()
                ep_ret += r
            print('Eval ep %d: success=%s spl=%.4f return=%.4f' % (
                ep, info.get('success'), info.get('spl'), ep_ret))

            # Produce the SAME artifacts as the baselines for side-by-side compare:
            # the per-episode video (visualize on) and the final 3D voxel map as a
            # PLY coloured by resolution level (save_ply on). Frames live under
            # episodes/thread_<rank>/eps_<n>; drop them after the mp4 so they don't
            # pile up (the visualize=3 frames once filled the scratch quota).
            ah = env._nav_agent.agent_helper
            ep_no = ah.episode_no - 1
            rank  = int(getattr(ah, 'rank', 0))
            if int(getattr(cfg, 'visualize', 0)):
                ep_dir  = os.path.join(log_dir, 'episodes', f'thread_{rank}', f'eps_{ep_no}')
                vid_dir = os.path.join(log_dir, 'videos')
                os.makedirs(vid_dir, exist_ok=True)
                vid_path = os.path.join(vid_dir, f'eval_ep{ep_no}.mp4')
                try:
                    frames_to_video(ep_dir, vid_path)
                    print('  video →', vid_path)
                    shutil.rmtree(ep_dir, ignore_errors=True)
                except Exception as exc:
                    print('  [warn] video failed:', exc)
            if bool(getattr(cfg, 'save_ply', False)) and getattr(env, '_global_map_3D', None) is not None:
                maps_dir = os.path.join(log_dir, 'maps')
                os.makedirs(maps_dir, exist_ok=True)
                ply_path = os.path.join(maps_dir, f'eval_ep{ep_no}.ply')
                try:
                    # Mesh (voxel cubes sized per level), NOT a point cloud — so
                    # fine/medium/coarse blocks are visibly different sizes in the
                    # viewer (L0 red, L1 green, L2 blue).
                    nv, nf = export_global_grid_mesh_ply(
                        env._global_map_3D, ply_path, color_by='by_level',
                        show_pruned=bool(getattr(cfg, 'visualize_pruned', False)))
                    print('  3D map →', ply_path, '(%d verts, %d faces)' % (nv, nf))
                except Exception as exc:
                    print('  [warn] PLY failed:', exc)
        logger._close()

    clear_memory_tracker()
    run.finish()


if __name__ == '__main__':
    main()
