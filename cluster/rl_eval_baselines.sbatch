#!/bin/bash
#SBATCH --job-name=baseline_eval
#SBATCH --output=cluster/logs/baseline_eval_%A_%a.log
#SBATCH --gpus=1   # any card of the gpu partitions (2080 Ti, Titan RTX, Quadro RTX 6000, all Turing): results are identical across them
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=2500M
#SBATCH --time=05:59:00

# One array task per line of a task table written by cluster/launch_baselines.sh
# (path in TASKS). Each line is
#   <arm> <budget MB> <episode list> <result root> <set name> <run suffix> <result csv> <hydra overrides...>
# and the task runs that one (arm, budget) through cluster/rl_eval_two_axes.sbatch
# as a plain script, so the arm table and the env knobs live there only.
# Results: <result root>/<set name>/<arm dir>/mem<B>mb.csv
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}" || exit 1
TASKS="${TASKS:?set TASKS to the task table}"
line=$(sed -n "$(( ${SLURM_ARRAY_TASK_ID:-0} + 1 ))p" "$TASKS")
[[ -n "$line" ]] || { echo "no task line $SLURM_ARRAY_TASK_ID in $TASKS" >&2; exit 1; }
read -r arm mb eps root set suffix csv overrides <<< "$line"
echo "=== baseline task ${SLURM_ARRAY_JOB_ID:-}_${SLURM_ARRAY_TASK_ID:-0}: arm $arm, $mb MB, set $set, overrides: ${overrides:-none} ==="
set -f   # Hydra list overrides look like [a,b]
# shellcheck disable=SC2086  # the override string is a word list on purpose
SLURM_ARRAY_TASK_ID=0 ARMS="$arm" BUDGETS_MB="$mb" EPISODE_INDICES="$eps" \
  CSV_ROOT="$root/$set" RUN_SUFFIX="$suffix" \
  bash cluster/rl_eval_two_axes.sbatch visualize=0 $overrides
