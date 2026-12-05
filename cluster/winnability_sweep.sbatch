#!/bin/bash
#SBATCH --job-name=winnability
#SBATCH --output=cluster/logs/winnability_%A_%a.log
#SBATCH --gpus=rtx_2080:1
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=4G
#SBATCH --time=23:59:00
#SBATCH --array=0-19%10

# Winnability sweep (sharp/winnability_sweep.py): every episode of a split on a
# map frozen all-coarse (L2) and all-fine (L0), no policy, no budget. An episode
# that fails at L2 and succeeds at L0 is resolution-sensitive. 500 steps.
#
# Knobs:
#   GOAL_MODE      semantic (default, PEANUT object-nav, challenge rule) | point
#   LEVELS         l2_then_l0 (default, L0 only after an L2 failure) | both
#   VIDEOS         sensitive (default) | all | none
#   DATASET_SPLIT  val (default) | train
#   N_SHARDS       contiguous slices of the split, one array task each; the
#                  array size must equal N_SHARDS (default 20)
#   EPISODE_INDICES  explicit comma list instead of the shard slice
#   STAMP / ROOT   output location, default
#                  $SHARP_RUNS/winnability/<array job id>
# All tasks write <ROOT>/shard_<k>/{winnability_results.csv, winnable_episodes.txt, videos/}.
#
# Usage:
#   sbatch cluster/winnability_sweep.sbatch                          # objnav, val, 20 shards
#   # point goal, both levels on every episode, every video, 40 shards:
#   export GOAL_MODE=point LEVELS=both VIDEOS=all N_SHARDS=40
#   STAMP=pointgoal_val sbatch --array=0-39%10 cluster/winnability_sweep.sbatch
#   EPISODE_INDICES=0,99,198 sbatch --array=0 cluster/winnability_sweep.sbatch
# Then merge:
#   python scripts/winnability_sweep_report.py <ROOT>

: "${SHARP_RUNS:?set SHARP_RUNS (see README.md, Setup)}"
set -uo pipefail

GOAL_MODE="${GOAL_MODE:-semantic}"
LEVELS="${LEVELS:-l2_then_l0}"
VIDEOS="${VIDEOS:-sensitive}"
N_SHARDS="${N_SHARDS:-20}"
DATASET_SPLIT="${DATASET_SPLIT:-val}"
EPISODE_INDICES="${EPISODE_INDICES:-}"
# The array job id, not the date: tasks starting after midnight must share ROOT.
STAMP="${STAMP:-${SLURM_ARRAY_JOB_ID:-local}}"
ROOT="${ROOT:-$SHARP_RUNS/winnability/$STAMP}"
# The clone sbatch was run from (several clones may coexist on the cluster).
REPO_ROOT="${REPO_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
SHARD="${SLURM_ARRAY_TASK_ID:-0}"

# Find the conda profile rather than assuming one location (see rl_eval_one.sh).
if [[ -z "${CONDA_SH:-}" ]]; then
  for cand in \
      "$(command -v conda >/dev/null 2>&1 && conda info --base 2>/dev/null)/etc/profile.d/conda.sh" \
      "$HOME/miniforge3/etc/profile.d/conda.sh" \
      "$HOME/miniconda3/etc/profile.d/conda.sh"; do
    if [[ -f "$cand" ]]; then CONDA_SH="$cand"; break; fi
  done
fi
if [[ -n "${CONDA_SH:-}" && -f "$CONDA_SH" ]]; then
  source "$CONDA_SH"
  conda activate "${CONDA_ENV:-sharp}" || { echo "ERROR: conda activate failed" >&2; exit 1; }
fi
command -v python >/dev/null 2>&1 || { echo "ERROR: no python on PATH" >&2; exit 1; }
cd "$REPO_ROOT" || { echo "ERROR: REPO_ROOT=$REPO_ROOT does not exist." >&2; exit 1; }

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
export LD_LIBRARY_PATH="/usr/local/cuda/compat:${LD_LIBRARY_PATH:-}"
export MPLBACKEND=Agg
export PYTHONUNBUFFERED=1
# Standard 5 / 10 / 20 cm levels: drop a GLOBAL_MAP_BASE_RES_CM left in the
# submitting shell.
unset GLOBAL_MAP_BASE_RES_CM

if [[ -n "$EPISODE_INDICES" ]]; then
  EP_ARGS=("episode_indices='$EPISODE_INDICES'")
else
  EP_ARGS=(+shard="$SHARD" +n_shards="$N_SHARDS")
fi
OUT_DIR="$ROOT/shard_$(printf '%02d' "$SHARD")"

echo "=== winnability: goal_mode=$GOAL_MODE levels=$LEVELS videos=$VIDEOS split=$DATASET_SPLIT shard=$SHARD/$N_SHARDS -> $OUT_DIR ==="
echo "  episodes=${EPISODE_INDICES:-<shard slice>}  overrides: $*"
nvidia-smi || echo "  nvidia-smi FAILED"

# num_blocks=8: the map is frozen, so the per-block obs only costs time.
python sharp/winnability_sweep.py run=rl_baseline \
    hydra.run.dir="$OUT_DIR" \
    exp.tag="winnability_$STAMP" \
    goal_mode="$GOAL_MODE" \
    +levels="$LEVELS" \
    +videos="$VIDEOS" \
    dataset_split="$DATASET_SPLIT" \
    "${EP_ARGS[@]}" \
    max_episode_length=500 \
    num_blocks=8 \
    memory_budget_bytes=1e9 \
    save_ply=false \
    "$@"
STATUS=$?
echo "=== DONE shard=$SHARD status=$STATUS ==="
exit $STATUS
