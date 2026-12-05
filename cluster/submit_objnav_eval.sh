#!/bin/bash
# Object-goal evaluation of the two-axis arms on an episode list, in slices.
#
# Every slice is its own submission with its own STAMP / RUN_SUFFIX, because
# rl_eval_one.sh collects one CSV per (STAMP, arm, budget) and slices sharing a
# STAMP would overwrite each other. Merge afterwards with
#   python scripts/aggregate_eval_two_axes.py <scratch> '<STAMP>_s*' out.csv --long out_long.csv
#
# Knobs (env): LIST (episode file, default the 334 sensitive val episodes),
# SLICE (episodes per task, 20), STAMP (base name), ARMS ("0 2"), BUDGETS_MB,
# CKPT_ON (arm 0's checkpoint), SEED (1), FLAGS (Hydra overrides forwarded to
# every task, default: the shared map fixes on), VISUALIZE (0), THROTTLE (at
# most this many tasks on the GPU at once, over all slices: each array is
# capped and the slices run one after another; unset = no limit), FIRST_SLICE
# (skip the slices before this one, to resume a cancelled chain under the
# same STAMP; 0).
# Extra arguments go to sbatch (e.g. --account=<account>).
#
#   STAMP=objnav334_s1 CKPT_ON=checkpoints/sharp_4.5M/policy.zip bash cluster/submit_objnav_eval.sh
#   STAMP=objnav100_s2 SEED=2 LIST=cluster/eval_episodes_objnav_sensitive100.txt \
#     BUDGETS_MB="2 8 32" bash cluster/submit_objnav_eval.sh
#   STAMP=objnav334_ref ARMS="3 4" BUDGETS_MB="16 32 64" bash cluster/submit_objnav_eval.sh
#   STAMP=objnav334_nocap ARMS=5 BUDGETS_MB=64 bash cluster/submit_objnav_eval.sh
set -euo pipefail
[[ -f cluster/rl_eval_two_axes.sbatch ]] || { echo "run from the repo root" >&2; exit 1; }
LIST="${LIST:-cluster/eval_episodes_objnav_sensitive334.txt}"
SLICE="${SLICE:-20}"
FIRST_SLICE="${FIRST_SLICE:-0}"
: "${STAMP:?set STAMP (base name of this evaluation)}"
export GOAL_MODE=semantic VISUALIZE="${VISUALIZE:-0}" MAX_EP_LEN=500 SEED="${SEED:-1}"
export ARMS="${ARMS:-0 2}" BUDGETS_MB="${BUDGETS_MB:-1 2 4 8 16 32 64}"
export CKPT_ON="${CKPT_ON:-}"
FLAGS="${FLAGS:-prune_keep_semantic=true frame_reserve_mult=1.5 protect_goal_class_admit=true}"
THROTTLE="${THROTTLE:-}"
NA=$(wc -w <<< "$ARMS"); NB=$(wc -w <<< "$BUDGETS_MB"); LAST=$(( NA * NB - 1 ))
# here-string, not process substitution: read fails at EOF without a newline
IFS=',' read -r -a EPS <<< "$(tr -d '[:space:]' < "$LIST")"
n=${#EPS[@]}; k=$FIRST_SLICE; dep=""
for (( i = FIRST_SLICE * SLICE; i < n; i += SLICE )); do
  export EPISODE_INDICES="$(IFS=,; echo "${EPS[*]:i:SLICE}")"
  export RUN_SUFFIX="_${STAMP}_sl$(printf '%02d' $k)"
  args=(--array=0-$LAST${THROTTLE:+%$THROTTLE})
  [[ -n "$dep" ]] && args+=(--dependency=afterany:$dep)
  jid=$(STAMP="${STAMP}_s$(printf '%02d' $k)" sbatch --parsable "$@" "${args[@]}" cluster/rl_eval_two_axes.sbatch $FLAGS) || exit 1
  jid=${jid%%;*}; echo "Submitted batch job $jid (slice $k)"
  [[ -n "$THROTTLE" ]] && dep=$jid
  k=$((k + 1))
done
echo "submitted $((k - FIRST_SLICE)) slices of up to $SLICE episodes, $((LAST + 1)) tasks each, arms [$ARMS] budgets [$BUDGETS_MB]"
