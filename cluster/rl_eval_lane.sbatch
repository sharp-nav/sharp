#!/bin/bash
#SBATCH --job-name=randact
#SBATCH --output=cluster/logs/lane_%j.log
#SBATCH --gpus=1   # any card of the gpu partitions (2080 Ti, Titan RTX, Quadro RTX 6000, all Turing): results are identical across them
#SBATCH --exclude=eu-lo-g3-034,eu-lo-g2-033,eu-lo-g2-035   # GPUs that gave silently different results
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=2500M
#SBATCH --time=03:59:00

# One GPU working through a task table, one task after the other in table
# order. A task is taken only if its expected duration (first column, in
# minutes) fits in the time the job has left, so a 4 h job is filled with
# as many tasks as fit. At start the job queues its successor (afterany), so
# the lane goes on after the time limit, also when a task was cut by it. A
# task claimed by a job that is no longer running is free again, and a task
# is given up after MAX_TRIES claims. A job that finds no open task ends
# without a successor, so the lanes stop by themselves when the table is done.
#
# Table line:
#   <minutes> <arm> <budget MB> <episode list> <result root> <set name> <run suffix> <result csv> <hydra overrides...>
# Each task runs one (arm, budget, episode list) through cluster/rl_eval_two_axes.sbatch.
# Durations of the finished tasks are appended to <table>.times.
#
# SKIP_ROOT: a second result root, e.g. the one of a colleague working on the
#   same tasks; a task whose CSV exists there, at the same path under the root,
#   counts as done.
# ACCOUNT: Slurm account of the successors (default: the one of this script).
# QOS: QoS the successors are moved to; empty keeps the default QoS.
set -uo pipefail
REPO="${REPO:?set REPO to the checkout to run}"
cd "$REPO" || exit 1
TASKS="${TASKS:?set TASKS to the task table}"
QOS="${QOS-}"
MARGIN_MIN="${MARGIN_MIN:-8}"
MAX_TRIES="${MAX_TRIES:-3}"
SKIP_ROOT="${SKIP_ROOT:-}"
ACCOUNT="${ACCOUNT:-}"
CLAIMS="$TASKS.claims"
touch "$CLAIMS" "$TASKS.times"
mkdir -p "$TASKS.locks"
END_S=$(date -d "$(scontrol show job "$SLURM_JOB_ID" | grep -o 'EndTime=[^ ]*' | cut -d= -f2)" +%s)

alive_jobs() {   # " id id ... " of my jobs in the queue; empty if squeue fails
  local a k
  for k in 1 2 3 4 5; do
    a=" $(squeue -u "$USER" -h -o %A 2>/dev/null | tr '\n' ' ') "
    [[ "$a" == *" $SLURM_JOB_ID "* ]] && { echo "$a"; return; }
    sleep 20
  done
}

# scan <mode> [minutes left]: mode open -> number of tasks without a result,
# under MAX_TRIES and not held by a running job; mode claim -> claims the
# first such task that fits in the minutes left and prints its line number
scan() {
  flock -x 9
  local mode=$1 left=${2:-0} alive i=0 n=0 est root csv tries holder
  alive=$(alive_jobs)
  [[ -n "$alive" ]] || { [[ $mode == open ]] && echo 1; return; }
  while read -r est _ _ _ root _ _ csv _; do
    i=$((i + 1))
    [[ -z "$est" || -f "$csv" ]] && continue
    [[ -n "$SKIP_ROOT" && -f "$SKIP_ROOT/${csv#"$root"/}" ]] && continue
    tries=$(awk -v i="$i" '$1 == i' "$CLAIMS" | wc -l)
    holder=$(awk -v i="$i" '$1 == i {j = $2} END {print j}' "$CLAIMS")
    [[ -n "$holder" && "$alive" == *" $holder "* ]] && continue
    (( tries >= MAX_TRIES )) && continue
    if [[ $mode == open ]]; then n=$((n + 1)); continue; fi
    (( ${est%.*} + MARGIN_MIN <= left )) || continue
    # second guard next to the lock: mkdir is atomic on the NFS server, so
    # only one job can take attempt k of task i
    mkdir "$TASKS.locks/$i.$((tries + 1))" 2>/dev/null || continue
    echo "$i $SLURM_JOB_ID" >> "$CLAIMS"
    echo "$i"
    return
  done < "$TASKS"
  [[ $mode == open ]] && echo "$n"
} 9>> "$CLAIMS.lock"

open=$(scan open)
echo "lane job $SLURM_JOB_ID on $(hostname): $open open tasks in $TASKS, ends $(date -d "@$END_S" '+%F %T')"
(( open > 0 )) || exit 0
SUCC=$(sbatch --parsable --hold --dependency=afterany:"$SLURM_JOB_ID" ${ACCOUNT:+${ACCOUNT:+--account="$ACCOUNT"}} \
         --export=ALL,REPO="$REPO",TASKS="$TASKS",QOS="$QOS",MARGIN_MIN="$MARGIN_MIN",MAX_TRIES="$MAX_TRIES",SKIP_ROOT="$SKIP_ROOT",ACCOUNT="$ACCOUNT" \
         cluster/rl_eval_lane.sbatch 2>&1 | grep -o '^[0-9]*')
if [[ -n "$SUCC" ]]; then
  [[ -n "$QOS" ]] && { scontrol update JobId="$SUCC" QOS="$QOS" >/dev/null 2>&1 || echo "could not set QOS on $SUCC"; }
  scontrol release "$SUCC" >/dev/null 2>&1
  echo "successor $SUCC"
else
  echo "could not submit a successor"
fi

quick_fails=0
while :; do
  left=$(( (END_S - $(date +%s)) / 60 ))
  i=$(scan claim "$left")
  [[ -n "$i" ]] || { echo "$(date '+%F %T') no open task fits in $left min"; break; }
  read -r est arm mb eps root set suffix csv overrides <<< "$(sed -n "${i}p" "$TASKS")"
  log="cluster/logs/lane_${SLURM_JOB_ID}_t${i}.log"
  echo "$(date '+%F %T') task $i: $mb MB, $set, expected $est min -> $log"
  t0=$(date +%s)
  set -f
  # shellcheck disable=SC2086  # the override string is a word list on purpose
  SLURM_ARRAY_TASK_ID=0 ARMS="$arm" BUDGETS_MB="$mb" EPISODE_INDICES="$eps" \
    CSV_ROOT="$root/$set" RUN_SUFFIX="$suffix" REPO_ROOT="$REPO" \
    bash cluster/rl_eval_two_axes.sbatch visualize=0 $overrides > "$log" 2>&1
  set +f
  dt=$(( $(date +%s) - t0 ))
  ok=fail; [[ -f "$csv" ]] && ok=ok
  # appends from several nodes are not atomic on NFS, so write under the lock
  ( flock -x 9; printf '%s\t%s\t%s\t%s\t%s\t%s\n' "$i" "$mb" "$set" "$dt" "$ok" "$SLURM_JOB_ID" >> "$TASKS.times" ) 9>> "$CLAIMS.lock"
  echo "$(date '+%F %T') task $i $ok after $(( dt / 60 )) min"
  if [[ $ok == fail ]] && (( dt < 600 )); then
    quick_fails=$((quick_fails + 1))
    if (( quick_fails >= 2 )); then
      echo "two tasks failed within 10 min, stopping this lane"
      [[ -n "$SUCC" ]] && scancel "$SUCC"
      exit 1
    fi
  else
    quick_fails=0
  fi
done
if [[ -n "$SUCC" && "$(scan open)" == 0 ]]; then
  # the only open tasks left, if any, are held by running jobs with their own successors
  scancel "$SUCC" && echo "nothing left to take, cancelled successor $SUCC"
fi
