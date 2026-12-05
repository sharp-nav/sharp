#!/bin/bash
#SBATCH --job-name=height_study
#SBATCH --output=cluster/logs/height_study_%A_%a.log
#SBATCH --gpus=rtx_2080:1
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=4G
#SBATCH --time=03:59:00
#SBATCH --array=0-4
# Navmesh study of the agent height (sharp/height_study.py): one array task per
# episode set, the training mix and the four evaluation sets (0-4); tasks 5-15
# scan the whole validation splits and a sample of the HM3D train split.
#   OUT      output folder, default $SHARP_RUNS/height_study
#   HEIGHTS  comma list, default 0.3 to 1.8 m in steps of 0.1 (0.88 always included)
#   EPISODES override the episode list of every task (smoke tests)
: "${SHARP_RUNS:?set SHARP_RUNS (see README.md, Setup)}"
set -uo pipefail
OUT="${OUT:-$SHARP_RUNS/height_study}"
HEIGHTS="${HEIGHTS:-0.3,0.4,0.5,0.6,0.7,0.8,0.88,1.0,1.1,1.2,1.3,1.4,1.5,1.6,1.8}"
case "${SLURM_ARRAY_TASK_ID:-0}" in
  0) SET=train17; HAB=rl;     SPLIT=train; EPS=cluster/train_episodes_mix17.txt ;;
  1) SET=val20;   HAB=rl;     SPLIT=val;   EPS=cluster/eval_episodes_val20_samefloor.txt ;;
  2) SET=sens9;   HAB=rl;     SPLIT=val;   EPS=cluster/eval_episodes_val_sensitive9.txt ;;
  3) SET=mp3d45;  HAB=mp3d;   SPLIT=val;   EPS=cluster/eval_episodes_mp3d_sensitive45.txt ;;
  4) SET=gib147;  HAB=gibson; SPLIT=val;   EPS=cluster/eval_episodes_gibson_sensitive147.txt ;;
  # whole splits, to find the episodes where the height matters: HM3D val in
  # four shards, MP3D val, Gibson val in two shards, HM3D train every 500th episode in four shards
  5|6|7|8)   SET=hm3d_val_$((SLURM_ARRAY_TASK_ID-5));    HAB=rl;     SPLIT=val;   EPS=all; SHARD="$((SLURM_ARRAY_TASK_ID-5))/4" ;;
  9)         SET=mp3d_val;                                HAB=mp3d;   SPLIT=val;   EPS=all; SHARD=0/1 ;;
  10|11)     SET=gib_val_$((SLURM_ARRAY_TASK_ID-10));     HAB=gibson; SPLIT=val;   EPS=all; SHARD="$((SLURM_ARRAY_TASK_ID-10))/2" ;;
  12|13|14|15) SET=hm3d_train_$((SLURM_ARRAY_TASK_ID-12)); HAB=rl;    SPLIT=train; EPS=all; SHARD="$((SLURM_ARRAY_TASK_ID-12))/4"; STRIDE=500 ;;
esac
EPS="${EPISODES:-$EPS}"
SHARD="${SHARD:-0/1}"; STRIDE="${STRIDE:-1}"
source "${CONDA_SH:-$(conda info --base)/etc/profile.d/conda.sh}"
conda activate "${CONDA_ENV:-sharp}"
export MAGNUM_LOG=quiet HABITAT_SIM_LOG=quiet
cd "${SHARP_REPO:-${SLURM_SUBMIT_DIR:-$PWD}}"
mkdir -p "$OUT"
python sharp/height_study.py --habitat "$HAB" --split "$SPLIT" --episodes "$EPS" --heights "$HEIGHTS" \
    --set "$SET" --out "$OUT/height_${SET}.csv" --shard "$SHARD" --stride "$STRIDE"
