#!/bin/bash
# Worker over a shared task table: keeps its GPU and runs lines back to back. Each line is claimed
# with an atomic mkdir (the lowest unclaimed one, so lines start in table order across every
# worker of every account), run through cluster/rl_eval_baselines.sbatch, and marked done. A new
# line is claimed only while at least MARGIN_MIN minutes of the job's LIMIT_MIN remain; the worker
# exits when time is short or the table is exhausted.
#   TASKS      task table (cluster/rl_eval_baselines.sbatch format)
#   CLAIMS     claim folder: <line>/who (worker, account, node, start), <line>/done (exit code, end)
#   LIMIT_MIN  the job's --time in minutes (default 239)   MARGIN_MIN  default 60
# Submit from the repo clone (rl_eval_baselines.sbatch cd's to SLURM_SUBMIT_DIR).
set -u
TASKS="${TASKS:?set TASKS}"; CLAIMS="${CLAIMS:?set CLAIMS}"
LIMIT_MIN="${LIMIT_MIN:-239}"; MARGIN_MIN="${MARGIN_MIN:-60}"
N=$(grep -c . "$TASKS")
W="${SLURM_ARRAY_JOB_ID:-}_${SLURM_ARRAY_TASK_ID:-}"
ran=0
while (( SECONDS < (LIMIT_MIN - MARGIN_MIN) * 60 )); do
  # claimed lines are always a prefix 0..i-1, so the count is the lowest free line
  i=$(find "$CLAIMS" -mindepth 1 -maxdepth 1 -type d | wc -l)
  got=""
  while (( i < N )); do
    if mkdir "$CLAIMS/$i" 2>/dev/null; then got=$i; break; fi
    i=$((i + 1))
  done
  [[ -n "$got" ]] || { echo "worker $W: no line left ($N claimed), ran $ran"; exit 0; }
  echo "$W ${SLURM_JOB_ACCOUNT:-?} $(hostname) $(date +%F_%T)" > "$CLAIMS/$got/who"
  echo "=== worker $W: line $got of $N, $(( SECONDS / 60 )) min into the job ==="
  ( SLURM_ARRAY_TASK_ID=$got bash cluster/rl_eval_baselines.sbatch )
  rc=$?
  echo "$rc $(date +%F_%T)" > "$CLAIMS/$got/done"
  ran=$((ran + 1))
done
echo "worker $W: stopping, under ${MARGIN_MIN} min left; ran $ran"
