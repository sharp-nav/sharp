#!/bin/bash
# One CPU job that watches several training runs: one cluster/ckpt_eval_watch.sh
# per line of a spec file, all inside this job. Spec file, tab separated:
#   <training tag>  <target steps>  <EVAL_ARM>  <EVAL_OVERRIDES>
# Shared settings come from the environment (EVAL_EVERY, SETS, BUDGETS, POLL,
# STALL_H). The job resubmits itself before its 120 h limit (REQUEUE_H) with
# the same spec file; the per-tag state files keep an evaluation from being
# submitted twice.
#
#   sbatch --job-name=ckpt_eval_many --output=cluster/logs/ckpt_eval_many_%j.log \
#     --account=<account> --cpus-per-task=1 --mem-per-cpu=2G --time=120:00:00 \
#     --wrap="cd <repo> && EVAL_EVERY=500000 SETS='val20 sens9 mp3d45 gib147' \
#             BUDGETS='1 2 3 4 6 8 64' bash cluster/ckpt_eval_watch_many.sh cluster/logs/ablation_eval_specs.tsv"
set -u
REPO="${SHARP_REPO:-${SLURM_SUBMIT_DIR:-$PWD}}"
cd "$REPO" || exit 1
SPECS="${1:?spec file}"
REQUEUE_H="${REQUEUE_H:-116}"
export EVAL_EVERY="${EVAL_EVERY:-500000}"
export SETS="${SETS:-val20 sens9 mp3d45 gib147}"
export BUDGETS="${BUDGETS:-1 2 3 4 6 8 64}"
export POLL="${POLL:-600}" STALL_H="${STALL_H:-36}"
# account of the evaluation jobs, and job name and account of this watcher
export EVAL_ACCOUNT="${EVAL_ACCOUNT:-${SBATCH_ACCOUNT:-}}"
WATCH_NAME="${WATCH_NAME:-ckpt_eval_many}"
WATCH_ACCOUNT="${WATCH_ACCOUNT:-${SBATCH_ACCOUNT:-}}"
START=$(date +%s)
pids=()
while IFS=$'\t' read -r tag target arm overrides; do
  [[ -z "$tag" || "$tag" == \#* ]] && continue
  EVAL_ARM="$arm" EVAL_OVERRIDES="$overrides" REQUEUE_H=100000 \
    bash cluster/ckpt_eval_watch.sh "$tag" "$tag" "$target" 2>&1 | sed -u "s/^/[$tag] /" &
  pids+=($!)
  echo "$(date '+%F %T') watching $tag (target $target, arm $arm, overrides: ${overrides:-none})"
done < "$SPECS"
echo "$(date '+%F %T') ${#pids[@]} watchers, every $EVAL_EVERY steps, sets: $SETS, budgets: $BUDGETS MB"

while :; do
  alive=0
  for p in "${pids[@]}"; do kill -0 "$p" 2>/dev/null && alive=$((alive + 1)); done
  (( alive == 0 )) && { echo "$(date '+%F %T') every watcher finished"; exit 0; }
  if (( $(date +%s) - START > REQUEUE_H * 3600 )); then
    out=$(sbatch --parsable --job-name="$WATCH_NAME" --output="cluster/logs/${WATCH_NAME}_%j.log" \
          ${WATCH_ACCOUNT:+--account="$WATCH_ACCOUNT"} --cpus-per-task=1 --mem-per-cpu=2G --time=120:00:00 \
          --wrap="cd $REPO && EVAL_EVERY=$EVAL_EVERY SETS=$(printf %q "$SETS") BUDGETS=$(printf %q "$BUDGETS") POLL=$POLL STALL_H=$STALL_H EVAL_ACCOUNT=$EVAL_ACCOUNT WATCH_NAME=$WATCH_NAME WATCH_ACCOUNT=$WATCH_ACCOUNT bash cluster/ckpt_eval_watch_many.sh $(printf %q "$SPECS")" 2>&1)
    echo "$(date '+%F %T') time limit near, continuing as job $out"
    kill "${pids[@]}" 2>/dev/null
    exit 0
  fi
  sleep 300
done
