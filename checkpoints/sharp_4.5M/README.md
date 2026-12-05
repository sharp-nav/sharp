# SHARP policy, 4.5M steps

The policy of the paper, used for every SHARP result in it.

- Stable-Baselines3 2.3.2 PPO checkpoint (`policy.zip`): 24 observations, 2 actions.
- Trained on 17 HM3D point-goal episodes with the admission guard on, in three
  stages (`train_stages.tsv`: episode target per stage, budgets in bytes,
  episode indices, overrides):
  1. to 1.0M steps on the 10 base episodes, budgets 4 to 64 MB, allocation weight 0.3;
  2. to 3.2M steps on the same episodes, budgets 2 to 16 MB, allocation weight 0.1;
  3. to 5.0M steps on all 17 episodes, budgets 2 to 32 MB.
- The refused-value reference of the refusal reward is 300 (`refuse_ref=300`).
- The checkpoint at 4.5M steps is the one selected on the HM3D validation
  episodes (15 scenes, 4 episodes each). It is `ckpt_4500000_steps.zip` of the
  training run `stg_rw_refuse_ref300`.

The file is the training checkpoint with two changes that do not touch the
weights: the TensorBoard folder and the source-file names stored with the
learning-rate and clip-range schedules were removed.

Evaluate it, for example at five budgets on the default episode list:

    CKPT_ON=$PWD/checkpoints/sharp_4.5M/policy.zip ARMS=0 BUDGETS_MB="1 2 4 8 64" \
      sbatch --array=0-4 cluster/rl_eval_two_axes.sbatch visualize=0
