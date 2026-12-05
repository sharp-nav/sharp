#!/bin/bash
# Evaluate a training run's checkpoints at a fixed step interval while it
# trains: every EVAL_EVERY steps (from START_STEPS on) the first checkpoint at
# or past the mark is run on the episode sets in SETS at the budgets in
# BUDGETS, with the admission guard on (EVAL_ARM=0) or, for a policy trained
# without the guard, with the guard off (EVAL_ARM=1).
#
#   bash cluster/ckpt_eval_watch.sh <run dir | training tag> <tag> <target steps>
#
# The first argument is the run directory, or the training tag when the run
# has not started yet: the newest directory under runs/rl_train/<tag>/ is then
# used as soon as it exists.
#
# Sets (SETS, space separated; default "sens9 gib12"):
#   sens9   9 resolution-sensitive HM3D val episodes
#   gib12   12 resolution-sensitive Gibson val episodes
#   val20   one same-floor HM3D val episode per scene (20)
#   mp3d45  45 MP3D val episodes, two array jobs of 23 and 22
#   gib147  147 Gibson val episodes, three array jobs of 49
#   hval60  60 resolution-sensitive HM3D val episodes of the validation scenes, two array jobs of 30
#   htest84 84 resolution-sensitive HM3D val episodes of the test scenes, three array jobs of 28
#   mp3d45_c0, mp3d45_c1, gib147_c0, gib147_c1, gib147_c2, hval60_c0, hval60_c1, htest84_c0, htest84_c1, htest84_c2
#           one chunk of a chunked set, alone (results in the same _c<k> folder)
#   held10  10 object-goal train episodes held out of the fine-tune pool
#   sens20  20 resolution-sensitive object-goal val episodes
#   sens100 the stratified 100 (5 per scene) of the 334, five array jobs of 20
# Results: runs/eval_two_axes/ckpt_eval_<tag>_<steps>_<set>/ (chunked sets get
# a _c0, _c1, ... suffix) and a table in cluster/logs/ckpt_eval_<tag>_summary.md,
# refreshed every poll (scripts/ckpt_eval_summary.py prints it on demand).
#
# Runs on a CPU node:
#   sbatch --job-name=ckpt_eval --output=cluster/logs/ckpt_eval_%j.log \
#     --account=<account> --cpus-per-task=1 --mem-per-cpu=1G --time=120:00:00 \
#     --wrap="cd <repo> && bash cluster/ckpt_eval_watch.sh <run dir> <tag> <target steps>"
# A training run outlives one 120 h job, so the watcher resubmits itself
# shortly before its own time limit (REQUEUE_H) with the same arguments and
# settings. It stops once the checkpoint at or past the target has been
# evaluated, or when no new checkpoint appeared for STALL_H hours.
: "${SHARP_RUNS:?set SHARP_RUNS (see README.md, Setup)}"
set -u
REPO="${REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
LOGS=$REPO/cluster/logs
EVAL_EVERY="${EVAL_EVERY:-500000}"
EVAL_ACCOUNT="${EVAL_ACCOUNT:-${SBATCH_ACCOUNT:-}}"
# QOS_BASE (e.g. <account>/gpu): when set, each job is submitted held, moved to the QoS
# $QOS_BASE/4 (under 4 h) or $QOS_BASE/24 and then released. Needed on clusters whose submit
# plugin assigns a restrictive default QoS and ignores --qos. Empty keeps the default QoS.
QOS_BASE="${QOS_BASE:-}"
# Hydra overrides every evaluation gets, e.g. the sensor noise a run trains with
EVAL_OVERRIDES="${EVAL_OVERRIDES:-}"
# 0: policy with the guard on (guard_admit reward); 1: guard-off policy, guard off
EVAL_ARM="${EVAL_ARM:-0}"
SETS="${SETS:-sens9 gib12}"
BUDGETS="${BUDGETS:-2 4 16}"
POLL="${POLL:-600}"
STALL_H="${STALL_H:-36}"
REQUEUE_H="${REQUEUE_H:-116}"
# a resumed run: marks at or below its starting step count are skipped
START_STEPS="${START_STEPS:-0}"
cd "$REPO" || exit 1
RUN_ARG="${1%/}"; TAG="$2"; TARGET="${3:-0}"
STATE=$LOGS/ckpt_eval_${TAG}.tsv
touch "$STATE"
n_budgets=$(wc -w <<< "$BUDGETS")
WATCH_START=$(date +%s)
case "$EVAL_ARM" in
  0) ARM_DIR=policy_guard_on ;;
  1) ARM_DIR=policy_guard_off ;;
  *) echo "EVAL_ARM must be 0 or 1 (got $EVAL_ARM)" >&2; exit 1 ;;
esac

# set name -> "<episode list file>|<chunks>|<time limit>|<hydra overrides>[|<only this chunk>]"
declare -A SET_DEF=(
  [sens9]="cluster/eval_episodes_val_sensitive9.txt|1|03:59:00|"
  [gib12]="cluster/eval_episodes_gibson_sensitive12.txt|1|03:59:00|habitat=gibson dataset_split=val"
  [val20]="cluster/eval_episodes_val20_samefloor.txt|1|03:59:00|"
  [mp3d45]="cluster/eval_episodes_mp3d_sensitive45.txt|2|05:59:00|habitat=mp3d dataset_split=val"
  [gib147]="cluster/eval_episodes_gibson_sensitive147.txt|3|09:59:00|habitat=gibson dataset_split=val"
  [hval60]="cluster/eval_episodes_hm3d_val_sensitive60.txt|2|03:59:00|"
  [htest84]="cluster/eval_episodes_hm3d_test84.txt|3|03:59:00|"
  # object goal (challenge rule): the train-split held-out 10 and the first 20
  # resolution-sensitive val episodes
  [held10]="cluster/eval_episodes_objnav_train_heldout10.txt|1|03:59:00|goal_mode=semantic dataset_split=train"
  [sens20]="cluster/eval_episodes_objnav_sensitive_first20.txt|1|03:59:00|goal_mode=semantic"
  [sens100]="cluster/eval_episodes_objnav_sensitive100.txt|5|05:59:00|goal_mode=semantic"
)
for c in 0 1; do SET_DEF[mp3d45_c$c]="${SET_DEF[mp3d45]}|$c"; done
for c in 0 1; do SET_DEF[hval60_c$c]="${SET_DEF[hval60]}|$c"; done
for c in 0 1 2; do SET_DEF[htest84_c$c]="${SET_DEF[htest84]}|$c"; done
for c in 0 1 2; do SET_DEF[gib147_c$c]="${SET_DEF[gib147]}|$c"; done
for s in $SETS; do
  [[ -n "${SET_DEF[$s]:-}" ]] || { echo "unknown set '$s' (known: ${!SET_DEF[*]})" >&2; exit 1; }
done

chunk_episodes() {   # chunk_episodes <list file> <n chunks> <chunk index> -> comma list
  local all n i
  all=$(tr ',' '\n' < "$1" | grep -c .)
  n=$2; i=$3
  local per=$(( (all + n - 1) / n ))
  tr ',' '\n' < "$1" | grep . | sed -n "$(( i * per + 1 )),$(( (i + 1) * per ))p" | paste -sd,
}

submit() {   # submit <steps> <ckpt zip>
  local steps=$1 ckpt=$2 s def file nchunks tlim ovr only c eps name j q jobs=() hold=""
  [[ -n "$QOS_BASE" ]] && hold=--hold
  for s in $SETS; do
    def=${SET_DEF[$s]}
    IFS='|' read -r file nchunks tlim ovr only <<< "$def"
    for (( c = 0; c < nchunks; c++ )); do
      [[ -n "$only" && "$c" != "$only" ]] && continue
      if (( nchunks == 1 )); then name=$s; eps=$(tr -d '\n' < "$file")
      else name=${s%_c[0-9]}_c$c; eps=$(chunk_episodes "$file" "$nchunks" "$c"); fi
      # shellcheck disable=SC2086  # the override strings are word lists on purpose
      set -f   # no globbing: Hydra list overrides look like [a,b]
      j=$(CKPT_ON="$ckpt" CKPT_OFF="$ckpt" ARMS="$EVAL_ARM" BUDGETS_MB="$BUDGETS" \
          EPISODE_INDICES="$eps" \
          STAMP="ckpt_eval_${TAG}_${steps}_${name}" RUN_SUFFIX="_ce_${TAG}_${steps}_${name}" \
          sbatch --parsable ${EVAL_ACCOUNT:+--account="$EVAL_ACCOUNT"} ${hold} --array=0-$((n_budgets - 1)) --time="$tlim" \
            cluster/rl_eval_two_axes.sbatch visualize=0 $ovr $EVAL_OVERRIDES 2>&1 | grep -o '^[0-9]*')
      set +f
      if [[ -n "$hold" && -n "$j" ]]; then
        # with QOS_BASE the submit plugin of the cluster ignores --qos; an update on the
        # held job sticks (it prints "Access/permission
        # denied" and applies the change all the same)
        if (( 10#${tlim%%:*} < 4 )); then q=$QOS_BASE/4; else q=$QOS_BASE/24; fi
        scontrol update JobId="$j" QOS="$q" 2>/dev/null || true
        scontrol release "$j"
      fi
      jobs+=("${j:-x}")
      echo "$(date '+%F %T') steps $steps: ${ckpt##*/} -> $name job ${j:-FAILED}"
    done
  done
  printf '%s\t%s\t%s\n' "$steps" "$ckpt" "$(IFS=,; echo "${jobs[*]}")" >> "$STATE"
}

summary() {
  python3 scripts/ckpt_eval_summary.py "$TAG" --sets "$SETS" --budgets "$BUDGETS" --arm "$ARM_DIR" \
    > "$LOGS/ckpt_eval_${TAG}_summary.md" 2>/dev/null
}

requeue_self() {
  # The settings travel inside the wrapped command line, shell-quoted, so the
  # continuation sees exactly this watcher's configuration.
  local env="EVAL_EVERY=$EVAL_EVERY EVAL_ACCOUNT=$EVAL_ACCOUNT QOS_BASE=$QOS_BASE EVAL_ARM=$EVAL_ARM POLL=$POLL"
  env+=" STALL_H=$STALL_H REQUEUE_H=$REQUEUE_H START_STEPS=$START_STEPS"
  env+=" SETS=$(printf %q "$SETS") BUDGETS=$(printf %q "$BUDGETS") EVAL_OVERRIDES=$(printf %q "$EVAL_OVERRIDES")"
  local out
  out=$(sbatch --parsable --job-name=ckpt_eval --output="$LOGS/ckpt_eval_%j.log" ${EVAL_ACCOUNT:+--account="$EVAL_ACCOUNT"} \
        --cpus-per-task=1 --mem-per-cpu=1G --time=120:00:00 \
        --wrap="cd $REPO && $env bash cluster/ckpt_eval_watch.sh $(printf %q "$RUN_ARG") $(printf %q "$TAG") $TARGET" 2>&1)
  echo "$(date '+%F %T') time limit near, continuing as job $out"
}

# The run directory: given, or the newest one of the training tag once it exists.
RUN=""
while :; do
  if [[ -d "$RUN_ARG" ]]; then
    RUN=$RUN_ARG
  else
    RUN=$(ls -d "$SHARP_RUNS/rl_train/$RUN_ARG"/*/ 2>/dev/null | sort | tail -1)
    RUN=${RUN%/}
  fi
  [[ -n "$RUN" ]] && break
  if (( $(date +%s) - WATCH_START > STALL_H * 3600 )); then
    echo "$(date '+%F %T') no run directory for $RUN_ARG after ${STALL_H}h, stopping"; exit 0
  fi
  if (( $(date +%s) - WATCH_START > REQUEUE_H * 3600 )); then requeue_self; exit 0; fi
  sleep "$POLL"
done
echo "$(date '+%F %T') watching $RUN (tag $TAG, every $EVAL_EVERY steps, sets: $SETS, budgets: $BUDGETS MB, arm $ARM_DIR, overrides: ${EVAL_OVERRIDES:-none})"

last_new=$(date +%s)
seen=0
while true; do
  mapfile -t ckpts < <(ls -1 "$RUN"/checkpoints/ckpt_*_steps.zip 2>/dev/null \
    | awk -F'ckpt_' '{split($NF, a, "_"); print a[1], $0}' | sort -n)
  if (( ${#ckpts[@]} != seen )); then seen=${#ckpts[@]}; last_new=$(date +%s); fi
  k=$(( START_STEPS / EVAL_EVERY + 1 ))
  while :; do
    thr=$(( k * EVAL_EVERY ))
    if grep -q "^${thr}	" "$STATE"; then k=$((k + 1)); continue; fi
    pick=""
    for line in "${ckpts[@]}"; do
      s=${line%% *}; f=${line#* }
      if (( s >= thr )); then pick=$f; break; fi
    done
    [[ -z "$pick" ]] && break
    submit "$thr" "$pick"
    k=$((k + 1))
  done
  summary
  if (( TARGET > 0 )); then
    last_thr=$(( (TARGET / EVAL_EVERY) * EVAL_EVERY ))
    if grep -q "^${last_thr}	" "$STATE"; then
      pending=$(awk -F'\t' '{print $3}' "$STATE" | tr ',' '\n' | grep -v '^x$' \
                | while read -r j; do squeue -h -j "$j" -o %i 2>/dev/null; done | wc -l)
      if (( pending == 0 )); then
        summary
        echo "$(date '+%F %T') all checkpoints up to $last_thr evaluated"; exit 0
      fi
    fi
  fi
  if (( $(date +%s) - last_new > STALL_H * 3600 )); then
    echo "$(date '+%F %T') no new checkpoint for ${STALL_H}h, stopping"; exit 0
  fi
  if (( $(date +%s) - WATCH_START > REQUEUE_H * 3600 )); then requeue_self; exit 0; fi
  sleep "$POLL"
done
