#!/bin/bash
# Random actions baseline (arm 14: SPLIT, KEEP or MERGE drawn at random for
# every column every step, guard on) on the three test sets and the HM3D
# validation set, through LANES single-GPU lanes (cluster/rl_eval_lane.sbatch)
# that work through one task table in order. The table holds one task per
# (episode chunk, budget), the test sets first, then the validation set, each
# grouped by budget in the order of BUDGET_ORDER, so every chunk of one budget
# is taken before the next budget starts; inside a budget the longest chunks
# go first. Results:
#   $ROOT/<chunk>/randact_guard_on/mem<B>mb.csv
# with the chunk names of the other baselines (htest84_c0-2, mp3d45_c0-1,
# gib147_c0-2, val20, sens9, hval60_c0-1), here holding only the episodes of
# the test lists (84, 38, 121) and of the validation list (60, 4 x 15).
#
#   bash cluster/launch_randact.sh              # write the table and submit the lanes
#   DRY_RUN=1 bash cluster/launch_randact.sh    # write the table only
#   TASKS=<table> LANES=2 bash cluster/launch_randact.sh --more   # more lanes on an existing table
#
# REVERSE=1 reverses the order inside the test part and inside the validation
# part, the test sets staying first, for a second person working through the
# same tasks from the other end of each part. SKIP_ROOT=<result root of the
# other person> makes the lanes skip the tasks already done there.
# ACCOUNT sets the Slurm account (default: the one in rl_eval_lane.sbatch);
# QOS="" keeps the default QoS of the account.
: "${SHARP_RUNS:?set SHARP_RUNS (see README.md, Setup)}"
set -uo pipefail
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)" || exit 1
REPO=$PWD
DRY_RUN="${DRY_RUN:-0}"
LANES="${LANES:-8}"
QOS="${QOS-}"
ACCOUNT="${ACCOUNT:-}"
SKIP_ROOT="${SKIP_ROOT:-}"
REVERSE="${REVERSE:-0}"
BUDGET_ORDER="${BUDGET_ORDER:-2 4 8 64 1 16 32 128 3 5 6}"
ROOT="${ROOT:-$SHARP_RUNS/eval_baselines}/randact/seed1"
ARM=14; ARM_DIR=randact_guard_on
mkdir -p cluster/logs

submit_lanes() {
  local k j
  for (( k = 0; k < LANES; k++ )); do
    j=$(sbatch --parsable --hold ${ACCOUNT:+${ACCOUNT:+--account="$ACCOUNT"}} \
          --export=ALL,REPO="$REPO",TASKS="$TASKS",QOS="$QOS",SKIP_ROOT="$SKIP_ROOT",ACCOUNT="$ACCOUNT" \
          cluster/rl_eval_lane.sbatch | grep -o '^[0-9]*')
    if [[ -n "$j" ]]; then
      [[ -n "$QOS" ]] && scontrol update JobId="$j" QOS="$QOS" >/dev/null 2>&1
      scontrol release "$j" >/dev/null 2>&1
    fi
    echo "lane $k -> ${j:-FAILED}"
    printf '%s\t%s\t%s\n' "$(date '+%F %T')" "${j:-x}" "$TASKS" >> cluster/logs/randact_jobs.tsv
  done
}
if [[ "${1:-}" == --more ]]; then TASKS="${TASKS:?}"; submit_lanes; exit; fi

# expected minutes per episode by budget, and a factor per dataset (measured
# on the first runs of this baseline); the lanes read them only to decide
# whether a task fits in the time a job has left, and a task cut by the time
# limit goes on from where it stopped, so they need not be exact
declare -A PER_EP=([1]=1.6 [2]=1.6 [3]=1.7 [4]=1.8 [5]=1.9 [6]=2.0 [8]=2.2 [16]=3.0 [32]=6.0 [64]=7.0 [128]=7.5 [1024]=7.5)
declare -A DS_F=([htest84]=1.0 [mp3d45]=1.2 [gib147]=0.75 [val]=1.0)
declare -A LIST=([htest84]=cluster/eval_episodes_hm3d_test84.txt [mp3d45]=cluster/eval_episodes_mp3d_test38.txt
                 [gib147]=cluster/eval_episodes_gibson_test121.txt [val]=cluster/eval_episodes_hm3d_val60.txt)
declare -A NCH=([htest84]=3 [mp3d45]=2 [gib147]=3 [val]=4)
declare -A OVR=([htest84]="" [mp3d45]="habitat=mp3d dataset_split=val" [gib147]="habitat=gibson dataset_split=val" [val]="")
VAL_NAMES=(val20 sens9 hval60_c0 hval60_c1)   # the chunk folders the paper tables read for the validation set

chunks() {   # chunks <budget> <set>...: one task line per chunk of the sets at this budget
  local mb=$1 s all per c eps n est name; shift
  for s in "$@"; do
    all=$(tr ',' '\n' < "${LIST[$s]}" | grep -c .); per=$(( (all + NCH[$s] - 1) / NCH[$s] ))
    for (( c = 0; c < NCH[$s]; c++ )); do
      eps=$(tr ',' '\n' < "${LIST[$s]}" | grep . | sed -n "$(( c * per + 1 )),$(( (c + 1) * per ))p" | paste -sd,)
      n=$(tr ',' '\n' <<< "$eps" | grep -c .)
      est=$(awk -v n="$n" -v p="${PER_EP[$mb]}" -v f="${DS_F[$s]}" 'BEGIN { e = n * p * f + 5; if (e > 225) e = 225; printf "%d", e }')
      if [[ $s == val ]]; then name=${VAL_NAMES[$c]}; else name=${s}_c$c; fi
      printf '%s %s %s %s %s %s %s %s %s\n' "$est" "$ARM" "$mb" "$eps" "$ROOT" "$name" "_bl_randact_seed1_$name" \
        "$ROOT/$name/$ARM_DIR/mem${mb}mb.csv" "${OVR[$s]}"
    done
  done
}

TASKS="$REPO/cluster/logs/randact_tasks_$(date +%Y%m%d_%H%M%S).txt"
flip() { if (( REVERSE )); then tac; else cat; fi; }
{ for mb in $BUDGET_ORDER; do chunks "$mb" htest84 mp3d45 gib147 | sort -k1,1nr; done | flip
  for mb in $BUDGET_ORDER; do chunks "$mb" val; done | flip; } > "$TASKS"
echo "table $TASKS: $(wc -l < "$TASKS") tasks, $(awk '{s += $1} END {printf "%.0f", s / 60}' "$TASKS") GPU-h expected"
(( DRY_RUN )) && { awk '{print $1, $3, $6, gsub(",", ",", $4) + 1 " eps"}' "$TASKS" | head -12; exit; }
submit_lanes
