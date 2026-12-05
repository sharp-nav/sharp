#!/bin/bash
#SBATCH --job-name=baseline_pool
#SBATCH --output=cluster/logs/baseline_pool_%j.log
#SBATCH --gpus=4
#SBATCH --nodes=1
#SBATCH --cpus-per-task=32
#SBATCH --mem-per-cpu=2500M
#SBATCH --time=03:59:00

# A worker pool over a task table (cluster/launch_baselines.sh, MODE=pool):
# one worker per allocated GPU, on one node, each taking the next unclaimed
# task from the table until none is left or the job's remaining time is below
# POOL_MARGIN_MIN minutes. Claims are recorded in <table>.claims under a lock, so any
# number of pool jobs can share one table. A task whose result CSV already
# exists is skipped, so a pool can be resubmitted to finish a table.
#
# Short jobs (under 4 h) start within the hour on this cluster while a 24 h or
# 48 h job waits for days, so the pool runs in the 4 h partition and, with
# RESUBMIT=1, submits itself again at the end while unclaimed tasks remain:
# the same table, GPUs (POOL_GPUS), account, nice and time limit.
#
# Each worker runs its task with sem_gpu_id=<worker index>: the simulator and
# the agent's map tensors of that task live on that GPU. Every task has its
# own run directory and result path, so workers never touch the same file.
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}" || exit 1
TASKS="${TASKS:?set TASKS to the task table}"
POOL_MARGIN_MIN="${POOL_MARGIN_MIN:-90}"   # stop claiming tasks with less than this left, minutes (a 1 MB task on val20 takes up to 80)
RESUBMIT="${RESUBMIT:-0}"
POOL_GPUS="${POOL_GPUS:-${SLURM_GPUS_ON_NODE:-1}}"
ACCOUNT="${ACCOUNT:-${SBATCH_ACCOUNT:-}}"
NICE="${NICE:-2000}"
G="${SLURM_GPUS_ON_NODE:-1}"
CPUS_PER_WORKER=$(( ${SLURM_CPUS_PER_TASK:-8} / G ))
CLAIMS="$TASKS.claims"
touch "$CLAIMS"
NTASK=$(wc -l < "$TASKS")
END=$(scontrol show job "$SLURM_JOB_ID" | grep -o 'EndTime=[^ ]*' | cut -d= -f2)
END_S=$(date -d "$END" +%s)
echo "pool job $SLURM_JOB_ID: $G workers, $NTASK tasks in $TASKS, ends $END, margin ${POOL_MARGIN_MIN} min"

claim() {   # prints the index of the next task to run, or nothing
  flock -x 9
  local i line csv
  for (( i = 0; i < NTASK; i++ )); do
    grep -qx "$i" "$CLAIMS" && continue
    line=$(sed -n "$(( i + 1 ))p" "$TASKS")
    csv=$(awk '{print $7}' <<< "$line")
    if [[ -f "$csv" ]]; then echo "$i" >> "$CLAIMS"; continue; fi
    echo "$i" >> "$CLAIMS"
    echo "$i"
    return
  done
} 9>> "$CLAIMS.lock"

worker() {
  local w=$1 i line arm mb eps root set suffix csv overrides log
  while :; do
    if (( END_S - $(date +%s) < POOL_MARGIN_MIN * 60 )); then
      echo "worker $w: less than ${POOL_MARGIN_MIN} min left, stopping"; return
    fi
    i=$(claim)
    [[ -n "$i" ]] || { echo "worker $w: no task left"; return; }
    line=$(sed -n "$(( i + 1 ))p" "$TASKS")
    read -r arm mb eps root set suffix csv overrides <<< "$line"
    log="cluster/logs/baseline_pool_${SLURM_JOB_ID}_w${w}_t${i}.log"
    echo "$(date '+%F %T') worker $w: task $i (arm $arm, $mb MB, $set) -> $log"
    set -f
    # shellcheck disable=SC2086
    SLURM_ARRAY_TASK_ID=0 ARMS="$arm" BUDGETS_MB="$mb" EPISODE_INDICES="$eps" \
      CSV_ROOT="$root/$set" RUN_SUFFIX="$suffix" \
      OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 \
      bash cluster/rl_eval_two_axes.sbatch visualize=0 sem_gpu_id="$w" $overrides > "$log" 2>&1
    set +f
    echo "$(date '+%F %T') worker $w: task $i done (exit $?)$( [[ -f "$csv" ]] || echo ', NO RESULT')"
  done
}

for (( w = 0; w < G; w++ )); do worker "$w" & done
wait
echo "pool job $SLURM_JOB_ID finished: $(wc -l < "$CLAIMS") of $NTASK tasks claimed"
if (( RESUBMIT )) && (( $(wc -l < "$CLAIMS") < NTASK )); then
  tlim=$(squeue -h -j "$SLURM_JOB_ID" -o %l)
  next=$(TASKS="$TASKS" POOL_MARGIN_MIN="$POOL_MARGIN_MIN" RESUBMIT=1 POOL_GPUS="$POOL_GPUS" ACCOUNT="$ACCOUNT" NICE="$NICE" \
    sbatch --parsable ${ACCOUNT:+--account="$ACCOUNT"} --nice="$NICE" --time="$tlim" \
      --gpus="$POOL_GPUS" --cpus-per-task=$(( 8 * POOL_GPUS )) \
      "$SLURM_SUBMIT_DIR/cluster/rl_eval_baselines_pool.sbatch")
  echo "tasks remain: continuing as job $next"
fi
