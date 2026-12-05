"""Winnability under resolution: every episode of a split on a map frozen at the
coarsest level (L2, 20 cm) and at the finest (L0, 5 cm), no SPLIT, no MERGE, no
budget, so resolution is the only difference between the two rollouts.

Goal and success rule come from cfg.goal_mode: 'semantic' is PEANUT's own
object-nav scored by the Habitat challenge rule, 'point' the point goal scored
within cfg.success_distance (sharp/rl/goar_env.py). Verdict per episode:

    sensitive   fails at L2, succeeds at L0 -> resolution decides the outcome;
                the index is appended to winnable_episodes.txt
    neither     fails at both
    coarse_ok   succeeds at L2, L0 not run        (levels=l2_then_l0)
    both        succeeds at both                  (levels=both)
    inverted    succeeds at L2 only               (levels=both)

Knobs (Hydra, all optional):
    +levels=l2_then_l0 (default) | both   run L0 only after an L2 failure, or always
    +videos=sensitive (default) | all | none   which rollouts' mp4s to keep
    episode_indices='3,7,9', or +shard=k +n_shards=N for contiguous slice k of
    the whole split (dataset order is scene-major, so a shard reloads few meshes)

Output (hydra run dir): winnability_results.csv (one row per episode, both
levels' success, termination reason, steps, SPL, final / closest / initial
distance, path length, height gap), winnable_episodes.txt, videos/.

    python sharp/winnability_sweep.py run=rl_baseline goal_mode=point \\
        +levels=both +videos=all +shard=0 +n_shards=40 \\
        hydra.run.dir=$SHARP_RUNS/winnability/<stamp>/shard_00

cluster/winnability_sweep.sbatch runs the shards as a SLURM array and
scripts/winnability_sweep_report.py merges them.
"""
from sharp.rl.module_patches import apply_module_patches
apply_module_patches()

import csv
import os
import shutil

import habitat
import hydra
import numpy as np
import torch
from habitat.core.env import Env
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf

from sharp.agent.peanut_agent import PEANUT_Agent
from sharp.agent.agent_helper import frames_to_video
from sharp.agent.py_mapadapt.memory_tracker import clear_memory_tracker
from sharp.hydra_utils import flatten_habitat_opts
from sharp.rl.episode_factory import clone_with_overrides
from sharp.rl.goar_env import GOAREnv
from sharp.rl.rl_policy_ppo import KEEP

STATS = ['success', 'reason', 'steps', 'spl', 'dtg_m', 'min_dtg_m', 'init_dtg_m',
         'path_len_m', 'goal_dh_m']
COLS = (['ep_idx', 'scene', 'target', 'verdict']
        + [f'l2_{s}' for s in STATS] + [f'l0_{s}' for s in STATS]
        + ['video_l2', 'video_l0'])


def _rollout(hab_env, nav_agent, cfg, episode, level: int) -> tuple:
    """One rendered episode on a map frozen at `level`. Returns (metrics, frame dir)."""
    cfg.default_map_level = level
    env = GOAREnv(hab_env, nav_agent, cfg, episode=episode,
                  budget_bytes=float(cfg.memory_budget_bytes))
    env.reset()
    keep = np.full(env.action_space.shape[0], KEEP, dtype=np.int64)
    done, steps, info = False, 0, {}
    while not done:
        _, _, terminated, truncated, info = env.step(keep)
        done = terminated or truncated
        steps += 1
    ah = nav_agent.agent_helper
    frames = os.path.join(cfg.dump_location, 'episodes', 'thread_%d' % int(ah.rank),
                          'eps_%d' % (ah.episode_no - 1))
    f = lambda k: float(info.get(k, float('nan')) if info.get(k) is not None else float('nan'))
    return {
        'success':    int(float(info.get('success', 0.0) or 0.0)),
        'reason':     str(info.get('terminated_reason', '')),
        'steps':      steps,
        'spl':        float(info.get('spl', 0.0) or 0.0),
        'dtg_m':      f('distance_to_goal'),
        'min_dtg_m':  f('min_distance_to_goal'),
        'init_dtg_m': f('initial_distance_to_goal'),
        'path_len_m': f('path_length'),
        'goal_dh_m':  f('goal_height_gap'),
    }, frames


@hydra.main(version_base=None, config_path='../configs', config_name='config')
def main(cfg: DictConfig):
    OmegaConf.set_struct(cfg, False)
    cfg.cuda          = (not cfg.no_cuda) and torch.cuda.is_available()
    cfg.dump_location = HydraConfig.get().runtime.output_dir
    cfg.only_explore  = 0
    cfg.use_mapadapt  = True
    cfg.visualize     = 3
    OmegaConf.set_struct(cfg, True)
    log_dir = cfg.dump_location
    levels = str(getattr(cfg, 'levels', 'l2_then_l0'))
    videos = str(getattr(cfg, 'videos', 'sensitive'))
    assert levels in ('l2_then_l0', 'both') and videos in ('sensitive', 'all', 'none')

    config = habitat.get_config(opts=flatten_habitat_opts(cfg.habitat))
    config.defrost()
    config.SEED = 100
    config.SIMULATOR.HABITAT_SIM_V0.GPU_DEVICE_ID = cfg.sem_gpu_id
    config.ENVIRONMENT.ITERATOR_OPTIONS.SHUFFLE                   = False
    config.ENVIRONMENT.ITERATOR_OPTIONS.MAX_SCENE_REPEAT_STEPS    = -1
    config.ENVIRONMENT.ITERATOR_OPTIONS.MAX_SCENE_REPEAT_EPISODES = -1
    config.DATASET.SPLIT = str(getattr(cfg, 'dataset_split', 'val'))
    config.freeze()

    hab_env   = Env(config=config)
    nav_agent = PEANUT_Agent(args=cfg, task_config=config)

    # Snapshot before the first reset: GOAREnv pins one episode into the dataset.
    all_episodes = list(hab_env._dataset.episodes)
    n_total = len(all_episodes)
    ep_raw = getattr(cfg, 'episode_indices', None)
    if ep_raw not in (None, ''):
        parts = ep_raw.split(',') if isinstance(ep_raw, str) else list(ep_raw)
        indices = [int(x) % n_total for x in parts]
    else:
        k, n = int(getattr(cfg, 'shard', 0)), int(getattr(cfg, 'n_shards', 1))
        size = -(-n_total // n)
        indices = list(range(k * size, min((k + 1) * size, n_total)))
    print(f'split={config.DATASET.SPLIT}  goal_mode={cfg.goal_mode}  levels={levels}  '
          f'videos={videos}  episodes {len(indices)} of {n_total}: '
          f'{indices[:3]}..{indices[-3:]}' if indices else 'no episodes in this shard')

    vid_dir   = os.path.join(log_dir, 'videos')
    csv_path  = os.path.join(log_dir, 'winnability_results.csv')
    list_path = os.path.join(log_dir, 'winnable_episodes.txt')
    counts: dict = {}

    def finish(frames: str, keep: bool, name: str) -> str:
        """Encode the rollout's frames to videos/<name>.mp4, or drop them."""
        if keep and videos != 'none':
            path = os.path.join(vid_dir, name)
            frames_to_video(frames, path)   # deletes the frames
            return path
        shutil.rmtree(frames, ignore_errors=True)
        return ''

    with open(csv_path, 'w', newline='') as fh:
        writer = csv.DictWriter(fh, fieldnames=COLS)
        writer.writeheader()
        for ep_idx in indices:
            episode = clone_with_overrides(all_episodes[ep_idx])
            row = {'ep_idx': ep_idx,
                   'scene':  os.path.basename(str(episode.scene_id)),
                   'target': getattr(episode, 'object_category', '?'),
                   'video_l2': '', 'video_l0': ''}
            print(f'\n══ ep {ep_idx}  scene={row["scene"]}  target={row["target"]} ══')

            l2, frames_l2 = _rollout(hab_env, nav_agent, cfg, episode, level=2)
            row.update({'l2_' + k: v for k, v in l2.items()})
            print(f'  [L2] success={l2["success"]} {l2["reason"]} steps={l2["steps"]}')
            l0 = None
            if not l2['success'] or levels == 'both':
                l0, frames_l0 = _rollout(hab_env, nav_agent, cfg, episode, level=0)
                row.update({'l0_' + k: v for k, v in l0.items()})
                print(f'  [L0] success={l0["success"]} {l0["reason"]} steps={l0["steps"]}')

            if l0 is None:
                verdict = 'coarse_ok'
            elif l0['success'] and not l2['success']:
                verdict = 'sensitive'
            elif l0['success']:
                verdict = 'both'
            elif l2['success']:
                verdict = 'inverted'
            else:
                verdict = 'neither'
            row['verdict'] = verdict
            keep = videos == 'all' or verdict == 'sensitive'
            tag = lambda m: 'ok' if m['success'] else 'fail'
            row['video_l2'] = finish(frames_l2, keep, f'ep_{ep_idx:04d}_l2_{tag(l2)}.mp4')
            if l0 is not None:
                row['video_l0'] = finish(frames_l0, keep, f'ep_{ep_idx:04d}_l0_{tag(l0)}.mp4')
            if verdict == 'sensitive':
                with open(list_path, 'a') as lf:
                    lf.write(f'{ep_idx}\n')
            counts[verdict] = counts.get(verdict, 0) + 1
            print(f'  -> {verdict}   tally {counts}')
            writer.writerow({c: row.get(c, '') for c in COLS})
            fh.flush()

    hab_env.close()
    clear_memory_tracker()
    print(f'\n{counts}\nCSV -> {csv_path}')


if __name__ == '__main__':
    main()
