"""Parallel rollout environments for PPO training.

A single GOAREnv drives the Habitat simulator + segmentation model + FMM planner
serially, so the GPU sits idle waiting on one worker and training is slow. This
module builds N GOAREnv instances that collect rollouts in parallel.

Because GOAREnv relies on a process-global memory-tracker singleton
(agent.py_mapadapt.memory_tracker.set_memory_tracker) and each Habitat sim owns a
GL/EGL context, the workers must run in SEPARATE PROCESSES — hence SubprocVecEnv
(not DummyVecEnv) whenever num_envs > 1. num_envs == 1 stays in-process
(DummyVecEnv), byte-for-byte equivalent to the old single-env path.

Per-step telemetry flows out of each worker through the Gym `info` dict
(GOAREnv.step attaches info['telemetry'] / info['env_id']), so the trainer's
callbacks never need to touch worker-process state.
"""
from __future__ import annotations

import copy
import functools

from omegaconf import OmegaConf


def _gpu_for_rank(cfg, rank: int) -> int:
    """GPU id for a worker: round-robin over cfg.env_gpu_ids, else cfg.sem_gpu_id."""
    ids = list(getattr(cfg, 'env_gpu_ids', None) or [])
    if not ids:
        return int(cfg.sem_gpu_id)
    return int(ids[rank % len(ids)])


def make_env(cfg, rank: int = 0, gpu_id: int | None = None):
    """Construct one GOAREnv on the given GPU. Module-level + picklable so it can
    be shipped to a SubprocVecEnv worker. Mirrors the construction previously
    inlined in rl_train.main()."""
    # Re-apply module patches: a spawned/forkserver worker re-imports
    from sharp.rl.module_patches import apply_module_patches
    apply_module_patches()

    import habitat
    from habitat.core.env import Env

    from sharp.agent.peanut_agent import PEANUT_Agent
    from sharp.hydra_utils import flatten_habitat_opts, apply_depth_noise
    from sharp.rl.goar_env import GOAREnv
    from sharp.rl.episode_factory import clone_with_overrides

    # Per-worker cfg copy so the seg model lands on the same GPU as the simulator
    gpu_id = int(cfg.sem_gpu_id if gpu_id is None else gpu_id)
    cfg = copy.deepcopy(cfg)
    OmegaConf.set_struct(cfg, False)
    cfg.sem_gpu_id = gpu_id
    # Periodic training video: ONE renderer, on rank 0. Rank 0 is built with
    # visualize=3 so agent_helper allocates the legend / vis buffers, then GOAREnv
    # turns rendering off until the trainer arms it (arm_video); every other rank
    # gets visualize=0 and never pays the per-step render + JPG write.
    if int(getattr(cfg, 'video_every_steps', 0) or 0) > 0:
        cfg.visualize = 3 if rank == 0 else 0
    OmegaConf.set_struct(cfg, True)

    episode_idx = int(getattr(cfg, 'episode_idx', 0))
    # Fixed pool of training episodes to cycle/reshuffle through instead of a single
    # pinned episode_idx: comma-separated indices, e.g. train_episode_indices=0,99,198.
    # Takes priority over episode_idx when set. Same syntax as rl_eval_policy's
    # episode_indices.
    pool_indices_raw = getattr(cfg, 'train_episode_indices', None)
    pool_indices = ([int(x) for x in str(pool_indices_raw).split(',')]
                    if pool_indices_raw else None)

    config = habitat.get_config(opts=flatten_habitat_opts(cfg.habitat))
    config.defrost()
    apply_depth_noise(config, cfg)
    # Distinct sim seed per worker so PPO rollouts diverge across workers.
    config.SEED = 100 + rank
    config.SIMULATOR.HABITAT_SIM_V0.GPU_DEVICE_ID = gpu_id
    # Env() builds an EpisodeIterator that permutes _dataset.episodes IN PLACE
    # under config.SEED (= per-rank), so with SHUFFLE on, the `all_episodes[i]`
    # lookup below would resolve the same pool_indices to different episodes in
    # every worker. Pool mode does its own shuffling in _pin_episode_pool, so
    # keep the dataset order untouched here.
    config.ENVIRONMENT.ITERATOR_OPTIONS.SHUFFLE                   = bool(
        getattr(cfg, 'shuffle_episodes', False)) and pool_indices is None
    config.ENVIRONMENT.ITERATOR_OPTIONS.MAX_SCENE_REPEAT_STEPS    = -1
    config.ENVIRONMENT.ITERATOR_OPTIONS.MAX_SCENE_REPEAT_EPISODES = 1
    config.DATASET.SPLIT = str(getattr(cfg, 'dataset_split', 'val'))
    config.freeze()

    hab_env   = Env(config=config)
    nav_agent = PEANUT_Agent(args=cfg, task_config=config)
    # Distinct per-thread output dirs (episodes/thread_<rank>/...)
    nav_agent.agent_helper.rank = rank

    import os
    all_episodes = hab_env._dataset.episodes
    if pool_indices is not None:
        episode_pool = [clone_with_overrides(all_episodes[i % len(all_episodes)])
                        for i in pool_indices]
        episode = None
        # Print every worker's pool so a launch log confirms all workers share the
        # same fixed set of scenes (they must, now that selection is seed-independent).
        print('[rank %d] train_episode_indices=%s  scenes=%s'
              % (rank, pool_indices,
                 [os.path.basename(e.scene_id) for e in episode_pool]))
    else:
        episode_pool = None
        episode_idx = min(episode_idx, len(all_episodes) - 1)
        base_ep     = all_episodes[episode_idx]
        episode     = clone_with_overrides(base_ep)
        # Print every worker's pinned scene so a launch log confirms all workers share
        # the same episode (they must, now that selection is seed-independent).
        print('[rank %d] episode_idx=%d  scene=%s  episode_id=%s'
              % (rank, episode_idx, os.path.basename(episode.scene_id),
                 getattr(episode, 'episode_id', '?')))
    if rank == 0:
        print('Obs kind: %s  |  num_blocks=%d  block_group_shift=%d  budget=%.2f MB'
              '  goal_mode=%s  success_distance=%.2f m'
              % (cfg.obs.kind, cfg.num_blocks, cfg.block_group_shift,
                 float(cfg.memory_budget_bytes) / 1e6,
                 cfg.goal_mode, float(cfg.success_distance)))

    env = GOAREnv(
        hab_env, nav_agent, cfg,
        episode=episode,
        episode_pool=episode_pool,
        budget_bytes=float(cfg.memory_budget_bytes),
    )
    # Every worker process shares cfg.seed, so without this they would all draw the SAME budget every episode.
    env.set_env_id(rank)
    return env


def build_training_env(cfg):
    """Return a VecEnv of cfg.num_envs GOAREnv workers.

    num_envs == 1 → DummyVecEnv (in-process, identical to the legacy single env).
    num_envs  > 1 → SubprocVecEnv (one OS process per worker; true parallel rollout).
    """
    from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

    if str(getattr(cfg, 'pose_source', 'gt') or 'gt') != 'gt':
        raise ValueError('pose_source=%s is an evaluation setting (one SLAM sidecar per '
                         'process); training runs with pose_source=gt' % cfg.pose_source)
    if float(getattr(cfg, 'actuation_noise_mult', 0.0) or 0.0) > 0:
        raise ValueError('actuation_noise_mult is an evaluation setting; the training '
                         'envs do not apply it')
    num_envs = int(getattr(cfg, 'num_envs', 1))
    env_fns = [
        functools.partial(make_env, cfg, rank, _gpu_for_rank(cfg, rank))
        for rank in range(num_envs)
    ]
    if num_envs <= 1:
        return DummyVecEnv(env_fns)
    # forkserver/spawn are CUDA-safe (the parent has already initialised CUDA, so a
    # plain fork would be unsafe). forkserver has the lighter startup cost.
    start_method = str(getattr(cfg, 'vec_start_method', 'forkserver'))
    print('Building SubprocVecEnv: num_envs=%d start_method=%s gpu_ids=%s'
          % (num_envs, start_method,
             [_gpu_for_rank(cfg, r) for r in range(num_envs)]))
    return SubprocVecEnv(env_fns, start_method=start_method)
