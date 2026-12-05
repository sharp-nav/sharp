#!/bin/bash
# Test evaluation of an ablation: for every run, the checkpoint with the most
# episodes solved on the HM3D validation episodes (scripts/select_ckpt.py) is
# evaluated on the test sets (the HM3D test scenes, MP3D and Gibson), with the
# same evaluation overrides the watcher used. Evaluations whose result folder is complete are
# skipped, so the script can be rerun once more checkpoints are in.
#
#   bash cluster/ablation_select_test.sh cluster/logs/r3_eval_specs.tsv [extra tag ...]
#   DRY_RUN=1 bash cluster/ablation_select_test.sh cluster/logs/r3_eval_specs.tsv stg_rw_refuse_ref300
#
# Extra tags (runs not in the spec file, such as the seed-1 base run) are
# evaluated without overrides. MAX_STEPS caps the checkpoints considered.
: "${SHARP_RUNS:?set SHARP_RUNS (see README.md, Setup)}"
set -u
cd "${SHARP_REPO:-${SLURM_SUBMIT_DIR:-$PWD}}" || exit 1
SPECS="${1:?spec file}"; shift
DRY_RUN="${DRY_RUN:-0}"
SEL_SETS="${SEL_SETS:-val20 sens9 hval60_c0 hval60_c1}"
SEL_EPISODES="${SEL_EPISODES-cluster/eval_episodes_hm3d_val60.txt}"   # only these episodes of the selection sets count (empty: all)
TEST_SETS="${TEST_SETS:-htest84_c0 htest84_c1 htest84_c2 mp3d45_c0 mp3d45_c1 gib147_c0 gib147_c1 gib147_c2}"
BUDGETS="${BUDGETS:-1 2 3 4 6 8 64}"
MAX_STEPS="${MAX_STEPS:-}"
ACCOUNT="${ACCOUNT:-${SBATCH_ACCOUNT:-}}"
# QOS_BASE (e.g. <account>/gpu): when set, each job is submitted held, moved to the QoS
# $QOS_BASE/4 (under 4 h) or $QOS_BASE/24 and then released. Needed on clusters whose submit
# plugin assigns a restrictive default QoS and ignores --qos. Empty keeps the default QoS.
QOS_BASE="${QOS_BASE:-}"
PY="${PY:-python}"
EVALS="$SHARP_RUNS/eval_two_axes"
declare -A SET_DEF=(
  [htest84]="cluster/eval_episodes_hm3d_test84.txt|3|03:59:00|"
  [mp3d45]="cluster/eval_episodes_mp3d_sensitive45.txt|2|05:59:00|habitat=mp3d dataset_split=val"
  [gib147]="cluster/eval_episodes_gibson_sensitive147.txt|3|09:59:00|habitat=gibson dataset_split=val"
)
nb=$(wc -w <<< "$BUDGETS")

lines=$(grep -v '^#' "$SPECS" | awk -F'\t' 'NF' )
for t in "$@"; do lines+=$'\n'"$t"$'\t'"0"$'\t'"0"$'\t'; done
while IFS=$'\t' read -r tag _target _arm overrides; do
  [[ -z "$tag" ]] && continue
  steps=$("$PY" scripts/select_ckpt.py "$tag" --sets "$SEL_SETS" --budgets "$BUDGETS" ${SEL_EPISODES:+--episodes $SEL_EPISODES} ${MAX_STEPS:+--max-steps $MAX_STEPS} 2>&1) \
    || { echo "$tag: $steps"; continue; }
  ckpt=$(awk -F'\t' -v s="$steps" '$1 == s {print $2; exit}' "cluster/logs/ckpt_eval_${tag}.tsv" 2>/dev/null)
  [[ -n "$ckpt" && -f "$ckpt" ]] || { echo "$tag: no checkpoint file for $steps steps"; continue; }
  echo "== $tag: best on $SEL_SETS${SEL_EPISODES:+ ($SEL_EPISODES)} at $steps steps (overrides: ${overrides:-none})"
  for name in $TEST_SETS; do
    stamp="ckpt_eval_${tag}_${steps}_${name}"
    have=$(ls "$EVALS/$stamp/policy_guard_on"/mem*mb.csv 2>/dev/null | wc -l)
    if (( have >= nb )); then echo "  $name: done"; continue; fi
    s=${name%_c*}; c=0; [[ "$name" == *_c* ]] && c=${name##*_c}
    IFS='|' read -r file nchunks tlim ovr <<< "${SET_DEF[$s]}"
    all=$(tr ',' '\n' < "$file" | grep -c .); per=$(( (all + nchunks - 1) / nchunks ))
    eps=$(tr ',' '\n' < "$file" | grep . | sed -n "$(( c * per + 1 )),$(( (c + 1) * per ))p" | paste -sd,)
    if (( DRY_RUN )); then echo "  $name: would submit $nb budgets ($tlim)"; continue; fi
    set -f
    # shellcheck disable=SC2086  # override strings are word lists on purpose
    j=$(CKPT_ON="$ckpt" CKPT_OFF="$ckpt" ARMS=0 BUDGETS_MB="$BUDGETS" EPISODE_INDICES="$eps" \
        STAMP="$stamp" RUN_SUFFIX="_ce_${tag}_${steps}_${name}" \
        sbatch --parsable ${ACCOUNT:+--account="$ACCOUNT"} --hold --array=0-$((nb - 1)) --time="$tlim" \
          cluster/rl_eval_two_axes.sbatch visualize=0 $ovr $overrides 2>&1 | grep -o '^[0-9]*')
    set +f
    [[ -n "$j" ]] || { echo "  $name: sbatch failed"; continue; }
    q=""
    if [[ -n "$QOS_BASE" ]]; then
      if (( 10#${tlim%%:*} < 4 )); then q=$QOS_BASE/4; else q=$QOS_BASE/24; fi
      scontrol update JobId="$j" QOS="$q" 2>/dev/null || true
    fi
    scontrol release "$j"
    echo "  $name: job $j (${q:-default qos})"
  done
done <<< "$lines"
