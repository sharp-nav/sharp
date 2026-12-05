#!/bin/bash
#SBATCH --job-name=list_scene_episodes
#SBATCH --output=cluster/logs/list_scene_episodes_%j.log
#SBATCH --gpus=rtx_2080:1
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=4G
#SBATCH --time=00:15:00

# One-off: prints an episode_indices list with one episode per distinct scene
# (sharp/list_scene_episodes.py). Needs a GPU allocation only because Habitat's
# Env() loads the simulator/scene on construction, same as every other eval
# entry point — this run does nothing with it beyond reading episode metadata,
# so it's a short job.
#
# Usage:
#   N_SCENES=50 sbatch cluster/list_scene_episodes.sbatch
#
# The printed "episode_indices:" line (in the log) is what EPISODE_INDICES of
# the evaluation launchers and TRAIN_EPISODE_INDICES of the training launcher take.
# Indices do not carry over between splits; for the train split:
#   N_SCENES=10 DATASET_SPLIT=train sbatch cluster/list_scene_episodes.sbatch

set -uo pipefail

N_SCENES="${N_SCENES:-20}"
DATASET_SPLIT="${DATASET_SPLIT:-val}"

# Find the conda profile rather than assuming one location (see rl_eval_one.sh).
if [[ -z "${CONDA_SH:-}" ]]; then
  for cand in \
      "$(command -v conda >/dev/null 2>&1 && conda info --base 2>/dev/null)/etc/profile.d/conda.sh" \
      "$HOME/miniforge3/etc/profile.d/conda.sh" \
      "$HOME/miniconda3/etc/profile.d/conda.sh"; do
    if [[ -f "$cand" ]]; then CONDA_SH="$cand"; break; fi
  done
fi
source "$CONDA_SH" || { echo "ERROR: no conda profile found" >&2; exit 1; }
conda activate "${CONDA_ENV:-sharp}" || { echo "ERROR: conda activate failed" >&2; exit 1; }
# The clone sbatch was run from (several clones may coexist on the cluster).
cd "${REPO_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}" || exit 1

export CUDA_VISIBLE_DEVICES=0
export LD_LIBRARY_PATH="/usr/local/cuda/compat:${LD_LIBRARY_PATH:-}"
export MPLBACKEND=Agg
export PYTHONUNBUFFERED=1

echo "=== submission ==="
echo "  N_SCENES=$N_SCENES  DATASET_SPLIT=$DATASET_SPLIT"
echo "==================="

python sharp/list_scene_episodes.py run=rl_baseline exp.tag=list_scene_episodes \
    +n_scenes="$N_SCENES" dataset_split="$DATASET_SPLIT" "$@"
