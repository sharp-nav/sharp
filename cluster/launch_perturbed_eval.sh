#!/bin/bash
# Perturbed evaluation: the stored-start evaluation run again from perturbed
# starts, to put a band around every number.
#
# For each perturbation seed every episode starts at a random navigable point
# within RADIUS of its stored start, with a random heading, under the same rules
# as the start perturbation in training (same floor, clear of obstacles, goal
# distance within 30% of the original). The point is drawn from the seed and the
# episode alone (start_perturb_per_episode), so every method and every budget
# sees the same starts for one seed. The seed also seeds the navigator.
#
# Methods: the policies in POLICIES (by default the packaged paper policy), and
# with BASELINES=1 also the budget cut and the two fixed resolutions with the
# guard on at every budget and the two fixed resolutions without cap at one
# budget. Sets: the HM3D test episodes, MP3D (45) and Gibson (147), chunked as
# the checkpoint evaluations are. One array task per (arm, budget).
#
#   bash cluster/launch_perturbed_eval.sh                        # seeds 1 to 10, paper policy
#   SEEDS="11 12" bash cluster/launch_perturbed_eval.sh          # more seeds later
#   SETS="mp3d45 gib147" bash cluster/launch_perturbed_eval.sh   # a subset of the sets
#   POLICIES="sharp=checkpoints/sharp_4.5M/policy.zip other=/path/ckpt.zip" ...
#   BASELINES=1 ...                                              # the rule and fixed baselines too
#   DRY_RUN=1 bash cluster/launch_perturbed_eval.sh              # print, submit nothing
#
# Runs from any checkout and any account (results on the submitting user's
# scratch). With QOS_BASE the QoS is set from the time limit.
# Results: $SHARP_RUNS/eval_two_axes/pert<RADIUS>_s<seed>_<method>_<set>/<arm dir>/mem<B>mb.csv
# Jobs:    cluster/logs/perturbed_eval_jobs.tsv
# A (seed, method, set) whose result folder already exists is skipped.
: "${SHARP_RUNS:?set SHARP_RUNS (see README.md, Setup)}"
set -u
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)" || exit 1
SEEDS="${SEEDS:-1 2 3 4 5 6 7 8 9 10}"
RADIUS="${RADIUS:-2.5}"
BUDGETS="${BUDGETS:-1 2 3 4 5 6 8 16 32 64}"
ACCOUNT="${ACCOUNT:-${SBATCH_ACCOUNT:-}}"
# QOS_BASE (e.g. <account>/gpu): when set, each job is submitted held, moved to the QoS
# $QOS_BASE/4 (under 4 h) or $QOS_BASE/24 and then released. Needed on clusters whose submit
# plugin assigns a restrictive default QoS and ignores --qos. Empty keeps the default QoS.
QOS_BASE="${QOS_BASE:-}"
NICE="${NICE:-0}"
DRY_RUN="${DRY_RUN:-0}"
BASELINES="${BASELINES:-0}"
EVALS=$SHARP_RUNS/eval_two_axes
TSV=cluster/logs/perturbed_eval_jobs.tsv

# method label -> policy checkpoint (arm 0, guard on), "label=path ..." in POLICIES
declare -A POLICIES
for kv in ${POLICIES:-sharp=checkpoints/sharp_4.5M/policy.zip}; do
  POLICIES[${kv%%=*}]="${kv#*=}"
done
for k in "${!POLICIES[@]}"; do
  [[ -f "${POLICIES[$k]}" ]] || { echo "missing checkpoint for $k: ${POLICIES[$k]}" >&2; exit 1; }
  [[ "${POLICIES[$k]}" == /* ]] || POLICIES[$k]="$PWD/${POLICIES[$k]}"
done

# set name -> "<episode list file>|<chunks>|<time limit>|<hydra overrides>" (as cluster/ckpt_eval_watch.sh)
declare -A SET_DEF=(
  [htest84]="cluster/eval_episodes_hm3d_test84.txt|3|03:59:00|"
  [val20]="cluster/eval_episodes_val20_samefloor.txt|1|03:59:00|"
  [sens9]="cluster/eval_episodes_val_sensitive9.txt|1|03:59:00|"
  [mp3d45]="cluster/eval_episodes_mp3d_sensitive45.txt|2|03:59:00|habitat=mp3d dataset_split=val"
  [gib147]="cluster/eval_episodes_gibson_sensitive147.txt|3|03:59:00|habitat=gibson dataset_split=val"
)
SETS="${SETS:-htest84 mp3d45 gib147}"

chunk_episodes() {   # chunk_episodes <list file> <n chunks> <chunk index> -> comma list
  local all per
  all=$(tr ',' '\n' < "$1" | grep -c .)
  per=$(( ($all + $2 - 1) / $2 ))
  tr ',' '\n' < "$1" | grep . | sed -n "$(( $3 * per + 1 )),$(( ($3 + 1) * per ))p" | paste -sd,
}

submit() {   # submit <stamp> <time limit> <arms> <budgets> <ckpt or empty> <episodes> <overrides...>
  local stamp=$1 tlim=$2 arms=$3 budgets=$4 ckpt=$5 eps=$6; shift 6
  local n=$(( $(wc -w <<< "$arms") * $(wc -w <<< "$budgets") )) j q
  if [[ -d "$EVALS/$stamp" ]]; then echo "skip $stamp (exists)"; return; fi
  if (( DRY_RUN )); then echo "would submit $stamp: arms $arms, budgets $budgets, $n tasks, $tlim"; return; fi
  set -f
  j=$(CKPT_ON="${ckpt:-x}" CKPT_OFF=x ARMS="$arms" BUDGETS_MB="$budgets" EPISODE_INDICES="$eps" \
      SEED="$seed" STAMP="$stamp" RUN_SUFFIX="_$stamp" \
      sbatch --parsable ${ACCOUNT:+--account="$ACCOUNT"} --hold --nice="$NICE" --array=0-$((n - 1)) --time="$tlim" \
        cluster/rl_eval_two_axes.sbatch visualize=0 "start_perturb_radius_m=$RADIUS" start_perturb_per_episode=true "$@" \
        2>&1 | grep -o '^[0-9]*')
  set +f
  [[ -n "$j" ]] || { echo "sbatch failed for $stamp" >&2; return; }
  q=""
  if [[ -n "$QOS_BASE" ]]; then
    if (( 10#${tlim%%:*} < 4 )); then q=$QOS_BASE/4; else q=$QOS_BASE/24; fi
    scontrol update JobId="$j" QOS="$q" >/dev/null 2>&1 || true
  fi
  scontrol release "$j" >/dev/null 2>&1 || true
  printf '%s\t%s\t%s\t%s\t%s\n' "$(date '+%F %T')" "$seed" "$stamp" "$n" "$j" >> "$TSV"
  echo "$stamp: $n tasks -> job $j (${q:-default qos})"
}

for seed in $SEEDS; do
  for s in $SETS; do
    IFS='|' read -r file nchunks tlim ovr <<< "${SET_DEF[$s]}"
    for (( c = 0; c < nchunks; c++ )); do
      if (( nchunks == 1 )); then name=$s; eps=$(tr -d '\n' < "$file")
      else name=${s}_c$c; eps=$(chunk_episodes "$file" "$nchunks" "$c"); fi
      pre="pert${RADIUS}_s${seed}"
      # shellcheck disable=SC2086  # $ovr is a word list on purpose
      for p in "${!POLICIES[@]}"; do
        submit "${pre}_${p}_${name}" "$tlim" 0 "$BUDGETS" "${POLICIES[$p]}" "$eps" $ovr
      done
      if (( BASELINES )); then
        submit "${pre}_baselines_${name}" "$tlim" "2 3 4" "$BUDGETS" "" "$eps" $ovr
        submit "${pre}_nocap_${name}" 23:59:00 "5 6" 64 "" "$eps" $ovr
      fi
    done
  done
done
