#!/bin/bash
#SBATCH --job-name=two_axes
#SBATCH --output=cluster/logs/rl_train_two_axes_%j.log
#SBATCH --gpus=rtx_2080:2
#SBATCH --nodes=1
#SBATCH --cpus-per-task=20
#SBATCH --mem-per-cpu=6G
#SBATCH --time=120:00:00

# Two-axis training: one policy, all five budgets, columns, admission guard on
# or off. 10 rollout workers on 2 GPUs. Each
# worker holds 9 to 12 GB resident (sim, segmenter, map), hence 6 GB per CPU.
#
# The policy emits two fractions per step: how much of the merge list to MERGE
# (value / merge_gain, cheapest value lost per byte freed first) and how much
# of the split list to SPLIT (value / split_cost, most value bought per byte
# spent first). Value is exp(-d / 100cm) from the column footprint to the
# planned route. Voxels outside the height band are pinned at L2 and never
# touched. The budget is resampled per episode from BUDGET_CHOICES and fed to
# the policy as budget_norm.
#
# GUARD=on   reward=guard_admit      the map holds the budget itself; the
#                                    reward pays for the route, the clearance,
#                                    the refused task value and the allocation
# GUARD=off  reward=axes_band_path   the budget tent teaches the budget
#
# Scenes. The val objectnav set holds 20 scenes as contiguous episode blocks,
# one block per scene, each starting at the index the 20-episode eval set uses
# (0, 99, 198, ...). Five single-floor scenes are for training, the other 15
# for eval, so the two never share a scene:
#   train scenes  4ok3usBNeis (0)  Dd4bFSTQ8gi (396)  cvZr5TUy5C5 (990)
#                 q3zU7Yy5E5s (1386)  ziup5kvtCCR (1782), six episodes each
#   eval episodes 99,198,297,495,594,693,792,891,1089,1188,1287,1485,1584,1683,1881
# The train split's meshes are not on disk; once they are, generate a list with
#   N_SCENES=30 DATASET_SPLIT=train sbatch cluster/list_scene_episodes.sbatch
# and pass DATASET_SPLIT=train.
#
# Usage:
#   GUARD=on  sbatch cluster/rl_train_two_axes.sbatch
#   GUARD=off sbatch cluster/rl_train_two_axes.sbatch
#   # another pool:
#   TRAIN_EPISODE_INDICES=<list> DATASET_SPLIT=train sbatch cluster/rl_train_two_axes.sbatch
#   # extra Hydra overrides are forwarded via "$@":
#   TRAIN_EPISODE_INDICES=<list> sbatch cluster/rl_train_two_axes.sbatch rl_lr=1e-4
#
# Length: NUM_EPS * N_STEPS env steps summed over the workers. 2000 * 500 = 1M
# steps, about 2000 episodes of 500 steps, so each (episode, budget) pair is
# seen around 13 times with 30 episodes and 5 budgets.

: "${SHARP_RUNS:?set SHARP_RUNS (see README.md, Setup)}"
set -uo pipefail

GUARD="${GUARD:-on}"
case "$GUARD" in
  on)  REWARD="${REWARD:-guard_admit}" ;;
  off) REWARD="${REWARD:-axes_band_path}" ;;
  *)   echo "ERROR: GUARD must be on or off (got '$GUARD')" >&2; exit 1 ;;
esac

TRAIN_EPISODE_INDICES="${TRAIN_EPISODE_INDICES:-10,25,40,55,70,85,406,421,436,451,466,481,1000,1015,1030,1045,1060,1075,1396,1411,1426,1441,1456,1471,1792,1807,1822,1837,1852,1867}"
DATASET_SPLIT="${DATASET_SPLIT:-val}"
BUDGET_CHOICES="${BUDGET_CHOICES:-[4e6,8e6,16e6,32e6,64e6]}"
MAX_EP_LEN="${MAX_EP_LEN:-500}"
NUM_EPS="${NUM_EPS:-2000}"
N_STEPS="${N_STEPS:-500}"
NUM_ENVS="${NUM_ENVS:-10}"
GPU_IDS="${GPU_IDS:-[0,1]}"
SB3_BATCH="${SB3_BATCH:-64}"
SEED="${SEED:-1}"
OBS="${OBS:-nearest_levels}"
DEFAULT_LEVEL="${DEFAULT_LEVEL:-0}"
CKPT_FREQ="${CKPT_FREQ:-100}"
VIDEO_EVERY="${VIDEO_EVERY:-0}"
VISUALIZE="${VISUALIZE:-0}"
TAG_SUFFIX="${TAG_SUFFIX:-}"
EXP_TAG="${EXP_TAG:-two_axes_guard_${GUARD}_multibudget_l${DEFAULT_LEVEL}_${DATASET_SPLIT}${TAG_SUFFIX}}"

# ── Environment ──────────────────────────────────────────────────────────────
if [[ -z "${CONDA_SH:-}" ]]; then
  for cand in \
      "$(command -v conda >/dev/null 2>&1 && conda info --base 2>/dev/null)/etc/profile.d/conda.sh" \
      "$HOME/miniforge3/etc/profile.d/conda.sh" \
      "$HOME/miniconda3/etc/profile.d/conda.sh"; do
    if [[ -f "$cand" ]]; then CONDA_SH="$cand"; break; fi
  done
fi
CONDA_SH="${CONDA_SH:-}"
CONDA_ENV="${CONDA_ENV:-sharp}"
if [[ -n "$CONDA_SH" && -f "$CONDA_SH" ]]; then
  source "$CONDA_SH"
  conda activate "$CONDA_ENV" || {
    echo "ERROR: 'conda activate $CONDA_ENV' failed (CONDA_SH=$CONDA_SH)." >&2; exit 1; }
elif ! command -v python >/dev/null 2>&1; then
  echo "ERROR: no conda profile found, and no python on PATH." >&2
  exit 1
fi
cd "${SHARP_REPO:-${SLURM_SUBMIT_DIR:-$PWD}}"

export CUDA_VISIBLE_DEVICES=0,1
export OMP_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2
export MKL_NUM_THREADS=2
export NUMEXPR_NUM_THREADS=2
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128
export LD_LIBRARY_PATH="/usr/local/cuda/compat:${LD_LIBRARY_PATH:-}"
export MPLBACKEND=Agg
export PYTHONUNBUFFERED=1
# Standard 5 / 10 / 20 cm levels: drop a GLOBAL_MAP_BASE_RES_CM left in the
# submitting shell.
unset GLOBAL_MAP_BASE_RES_CM
# W&B keeps a local copy of every run; the home quota is small, so it lives on scratch.
export WANDB_DIR="$SHARP_RUNS/wandb"
mkdir -p "$WANDB_DIR"

echo "=== submission ==="
echo "  sbatch $0 $*"
echo "  GUARD=$GUARD  REWARD=$REWARD  EXP_TAG=$EXP_TAG"
echo "  TRAIN_EPISODE_INDICES=$TRAIN_EPISODE_INDICES  DATASET_SPLIT=$DATASET_SPLIT"
echo "  BUDGET_CHOICES=$BUDGET_CHOICES"
echo "  MAX_EP_LEN=$MAX_EP_LEN  NUM_EPS=$NUM_EPS  N_STEPS=$N_STEPS  NUM_ENVS=$NUM_ENVS"
echo "  GPU_IDS=$GPU_IDS  SB3_BATCH=$SB3_BATCH  SEED=$SEED  CKPT_FREQ=$CKPT_FREQ"
echo "  python=$(command -v python)  env=${CONDA_DEFAULT_ENV:-<none>}"
echo "  SLURMD_NODENAME=${SLURMD_NODENAME:-}  SLURM_JOB_GPUS=${SLURM_JOB_GPUS:-}"
echo "==================="
nvidia-smi || echo "  nvidia-smi FAILED"

python sharp/rl_train.py run=rl_train \
    exp.tag="$EXP_TAG" \
    reward="$REWARD" \
    obs="$OBS" \
    action_mode=threshold \
    two_axes=true \
    column_blocks=true \
    block_group_shift=0 \
    pin_out_of_band=true \
    score_per_byte=false \
    route_in_score=false \
    protect_path_corridor=false \
    onpath_merge_tau=0 \
    dualpath_use_memimpact=false \
    shuffle_episodes=true \
    "+train_episode_indices='$TRAIN_EPISODE_INDICES'" \
    dataset_split="$DATASET_SPLIT" \
    "budget_choices_bytes=$BUDGET_CHOICES" \
    max_episode_length="$MAX_EP_LEN" \
    num_train_episodes="$NUM_EPS" \
    sb3_n_steps="$N_STEPS" \
    num_envs="$NUM_ENVS" \
    env_gpu_ids="$GPU_IDS" \
    sb3_batch_size="$SB3_BATCH" \
    default_map_level="$DEFAULT_LEVEL" \
    ckpt_freq_episodes="$CKPT_FREQ" \
    save_block_csv=false \
    video_every_steps="$VIDEO_EVERY" \
    visualize="$VISUALIZE" \
    seed="$SEED" \
    "$@"
