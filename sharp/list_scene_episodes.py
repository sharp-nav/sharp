# --------------- VERSION PATCHES ----------------
from habitat.datasets.object_nav.object_nav_dataset import ObjectGoalNavEpisode
import inspect

_orig_init = ObjectGoalNavEpisode.__init__
_valid_params = set(inspect.signature(_orig_init).parameters.keys())
def _patched_init(self, *args, **kwargs):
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
"""List one episode index per distinct scene (default split: val).

The episode list is grouped by scene (many consecutive episodes share one
scene_id), so a contiguous episode_start..episode_start+n_eval-1 range can
land entirely inside a single scene. This script finds, in
dataset order, the first episode index for each distinct scene and prints a
ready-to-paste comma-separated episode_indices list, so an eval sweep of N
episodes exercises N different scenes instead of N episodes in one scene.

Each picked episode keeps its own default start_position and object-goal
position — goal_mode stays 'point' (the goal view point nearest the start,
resolved per episode by sharp/rl/goal_resolve.py), not full semantic object-goal,
so scenes where the target category is hard to detect/reach don't turn into
spurious failures unrelated to what's being measured.

Usage:
    python sharp/list_scene_episodes.py run=rl_baseline exp.tag=list_scene_episodes +n_scenes=50

    # the printed list is what EPISODE_INDICES of the evaluation launchers takes.
    # Train split instead of val (for TRAIN_EPISODE_INDICES of the training launcher):
    python sharp/list_scene_episodes.py run=rl_baseline exp.tag=list_scene_episodes +n_scenes=10 dataset_split=train
"""
import os

import habitat
import hydra
from habitat.core.env import Env
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf

from sharp.hydra_utils import flatten_habitat_opts


@hydra.main(version_base=None, config_path='../configs', config_name='config')
def main(cfg: DictConfig):
    OmegaConf.set_struct(cfg, False)
    cfg.dump_location = HydraConfig.get().runtime.output_dir
    OmegaConf.set_struct(cfg, True)

    config = habitat.get_config(opts=flatten_habitat_opts(cfg.habitat))
    config.defrost()
    config.SEED = 100
    config.SIMULATOR.HABITAT_SIM_V0.GPU_DEVICE_ID = cfg.sem_gpu_id
    # Same iterator settings as rl_eval_policy.py,
    # so the episode ordering/indices this script sees match what the real
    # eval scripts will see for the same run= config.
    config.ENVIRONMENT.ITERATOR_OPTIONS.SHUFFLE = bool(
        getattr(cfg, 'shuffle_episodes', False))
    config.ENVIRONMENT.ITERATOR_OPTIONS.MAX_SCENE_REPEAT_STEPS = -1
    config.ENVIRONMENT.ITERATOR_OPTIONS.MAX_SCENE_REPEAT_EPISODES = -1
    split = str(getattr(cfg, 'dataset_split', 'val'))
    config.DATASET.SPLIT = split
    config.freeze()

    hab_env = Env(config=config)
    episodes = list(hab_env._dataset.episodes)
    hab_env.close()

    n_scenes = int(getattr(cfg, 'n_scenes', 20))
    # Scenes of these episode indices are never picked, so a training pool can
    # be drawn from the same split as an eval set and still share no scene
    # with it. Pass as +exclude_episode_indices='0,99,198'.
    excl_raw = str(getattr(cfg, 'exclude_episode_indices', '') or '')
    excl_idx = {int(v) for v in excl_raw.replace(' ', '').split(',') if v}
    seen: set = {os.path.basename(episodes[i].scene_id)
                 for i in excl_idx if i < len(episodes)}
    if seen:
        print(f'Excluding {len(seen)} scenes of episodes {sorted(excl_idx)}.')
    picked: list = []
    for i, ep in enumerate(episodes):
        scene = os.path.basename(ep.scene_id)
        if scene in seen:
            continue
        seen.add(scene)
        picked.append((i, scene, getattr(ep, 'object_category', '?')))
        if len(picked) >= n_scenes:
            break

    total_unique = len({os.path.basename(e.scene_id) for e in episodes})
    print(f'{split} split: {len(episodes)} episodes, {total_unique} distinct scenes.')
    print(f'Picked {len(picked)} episodes, one per scene (first-encountered order):')
    for i, scene, target in picked:
        print(f'  ep_idx={i:5d}  scene={scene:30s}  target={target}')

    idx_list = ','.join(str(i) for i, _, _ in picked)
    print('\nepisode_indices:')
    print(idx_list)


if __name__ == '__main__':
    main()
