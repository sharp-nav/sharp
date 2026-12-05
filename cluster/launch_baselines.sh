#!/bin/bash
# Launch the non-learned baselines on the evaluation sets at the ten budgets.
# Every task is one (baseline, parameter, episode set, budget) evaluation of
# cluster/rl_eval_two_axes.sbatch, run through a worker pool (MODE=pool, the
# default) or one job array per baseline (MODE=array), at a lower priority
# than the training jobs (--nice). Nothing here touches the result folders of
# the policy evaluations: every result goes under
#   $SHARP_RUNS/eval_baselines/<baseline>/<param>/<set>/<arm dir>/mem<B>mb.csv
# and the submitted jobs are listed in cluster/logs/baselines_jobs.tsv.
# The full recipe, and what to change for another task, is in
# cluster/README_baselines.md.
#
# Reproduce the final comparison (every baseline at the parameter chosen per
# budget, cluster/baselines_best_params.tsv) on every set:
#   MODE=pool POOL_JOBS=12 POOL_GPUS=1 BEST_FROM=cluster/baselines_best_params.tsv \
#     bash cluster/launch_baselines.sh bcut reserve radius forget const_grid medium fine coarse
# Reproduce the parameter sweeps (HM3D validation only, then the chosen parameters on the test sets):
#   MODE=pool POOL_JOBS=12 POOL_GPUS=1 SETS="val20 sens9 hval60" \
#     bash cluster/launch_baselines.sh bcut reserve radius forget const_grid medium fine coarse
#   MODE=pool POOL_JOBS=12 POOL_GPUS=1 BEST_ON=HM3D-val SETS="htest84 mp3d45 gib147" \
#     bash cluster/launch_baselines.sh bcut reserve radius forget const_grid
#   MODE=pool POOL_JOBS=12 POOL_GPUS=1 SETS="htest84 mp3d45 gib147" bash cluster/launch_baselines.sh medium fine coarse
# The validation episodes are cluster/eval_episodes_hm3d_val60.txt: hval60 and
# the episodes of val20 and sens9 outside the HM3D test scenes.
#
# Object goal (the recipe and costs are in cluster/README_baselines.md section 7).
# Every sweep runs on the HM3D validation episodes (objnav_val60), one job per
# (baseline, parameter, budget); the HM3D test episodes (objnav_test84) run only
# the parameters chosen on point goal, as in the paper:
#   MODE=array ACCOUNT=<account> TIME=19:59:00 MAXPAR=200 NICE=0 SETS=objnav_val60 \
#     bash cluster/launch_baselines.sh bcut reserve radius forget const_grid medium fine coarse
# or in chunks of 15 episodes, every job under 4 h and in the gpu/4 QoS (CHUNKS=6 for objnav_test84):
#   CHUNKS=4 MODE=array ACCOUNT=<account> TIME=03:59:00 MAXPAR=400 NICE=0 SETS=objnav_val60 \
#     bash cluster/launch_baselines.sh bcut reserve radius forget const_grid medium fine coarse
#   ... TIME=23:59:00 BEST_FROM=cluster/baselines_best_params.tsv SETS=objnav_test84 \
#     bash cluster/launch_baselines.sh bcut reserve radius forget const_grid
#
#   bash cluster/launch_baselines.sh                  # every baseline, every set, full grids
#   bash cluster/launch_baselines.sh bcut reserve     # a subset
#   BCUT_TAUS="0.5 0.7" SETS="mp3d45 gib147" bash cluster/launch_baselines.sh bcut
#   DRY_RUN=1 bash cluster/launch_baselines.sh        # print the tasks only
#   BEST_ON=HM3D-val ... # only the parameter chosen per budget by the validation sweep results on scratch
#   BEST_FROM=<file> ... # the same, read from a saved file (cluster/baselines_best_params.tsv)
#
# Baselines and their parameter grids (override with the variable):
#   bcut         budget cut, fill target tau          BCUT_TAUS
#   reserve      reserve rule, lookahead k in steps   RESERVE_KS
#   radius       fine within r m of the robot         RADIUS_RS
#   forget       as radius, and voxels beyond r m are erased   FORGET_RS
#   medium       all voxels at 10 cm, capped (and once uncapped at 64 MB)
#   fine         all voxels at 5 cm, capped (and once uncapped at 64 MB)
#   coarse       all voxels at 20 cm, capped (and once uncapped at 64 MB)
#   const_replay the policy's mean (q_m, q_s) per budget, cluster/policy_mean_fractions.tsv
#   const_grid   constant (q_m, q_s) pairs            CONST_QMS x CONST_QSS
#
# MODE=pool packs the tasks of every requested baseline into one table and
# submits POOL_JOBS worker-pool jobs (cluster/rl_eval_baselines_pool.sbatch),
# each with POOL_GPUS GPUs on one node, that work through the table in
# POOL_TIME slices, each job resubmitting itself while tasks remain. One GPU
# per job starts fastest on this cluster. MODE=array submits one job array per baseline.
#   TASKS=cluster/logs/baseline_tasks_pool_<stamp>.txt bash cluster/launch_baselines.sh --resume 2   # more pool jobs on a table
#
# Where the submit plugin of the cluster assigns a restrictive default QoS, set
# QOS_BASE=<account>/gpu: the arrays are then submitted held and moved to
# $QOS_BASE/4 or $QOS_BASE/24, by the time limit, before release. MODE=array is
# the mode to use there; the pool resubmits itself without the QoS.
# Results and logs go to the scratch and the checkout of whoever runs this, so
# another user can run the same sweeps on their own account from a pull of
# the repository, e.g. the sweeps of the HM3D validation episodes:
#   MODE=array ACCOUNT=<account> TIME=03:59:00 MAXPAR=40 NICE=0 SETS=hval60 \
#     bash cluster/launch_baselines.sh bcut reserve radius forget const_grid medium fine coarse
: "${SHARP_RUNS:?set SHARP_RUNS (see README.md, Setup)}"
set -uo pipefail
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)" || exit 1
DRY_RUN="${DRY_RUN:-0}"
MODE="${MODE:-pool}"
POOL_JOBS="${POOL_JOBS:-12}"
POOL_GPUS="${POOL_GPUS:-1}"
POOL_TIME="${POOL_TIME:-03:59:00}"   # under 4 h: starts fast; the pool resubmits itself until the table is done
SETS="${SETS:-val20 sens9 mp3d45 gib147}"
BUDGETS="${BUDGETS:-1 2 3 4 5 6 8 16 32 64}"   # NOCAP=0 leaves out the unlimited runs of the fixed resolutions
ACCOUNT="${ACCOUNT:-${SBATCH_ACCOUNT:-}}"
NICE="${NICE:-2000}"
MAXPAR="${MAXPAR:-6}"            # running tasks per array
TIME="${TIME:-05:59:00}"
ROOT="${ROOT:-$SHARP_RUNS/eval_baselines}"
CHUNKS="${CHUNKS:-}"             # split every set of this launch into this many chunks (default: the set's own count)
QOS="${QOS-auto}"                # QoS set on the held job before release; auto: from QOS_BASE and the time limit; empty: none
QOS_BASE="${QOS_BASE:-}"         # e.g. <account>/gpu: auto gives $QOS_BASE/4 under 4 h and $QOS_BASE/24 above; empty: default QoS
qos_for() {   # qos_for <time limit> -> the QoS to set, or nothing
  if [[ "$QOS" != auto ]]; then echo "$QOS"; return; fi
  [[ -n "$QOS_BASE" ]] || return 0
  if (( 10#${1%%:*} < 4 )); then echo "$QOS_BASE/4"; else echo "$QOS_BASE/24"; fi
}
release() {   # release <job> <time limit>: move a held job to its QoS and release it
  local q; q=$(qos_for "$2")
  [[ -n "$q" ]] && { scontrol update JobId="$1" QOS="$q" >/dev/null 2>&1 || true; }
  scontrol release "$1" >/dev/null 2>&1 || true
}
BCUT_TAUS="${BCUT_TAUS:-0.3 0.4 0.5 0.6 0.7 0.8 0.9 0.95 1.0}"
RESERVE_KS="${RESERVE_KS:-1 2 5 10 20 50}"
RADIUS_RS="${RADIUS_RS:-1 2 3 5}"
FORGET_RS="${FORGET_RS:-2 3 5}"
CONST_QMS="${CONST_QMS:-0.005 0.01 0.02 0.05 0.1 0.3}"
CONST_QSS="${CONST_QSS:-0 0.1 0.5}"
REPLAY_TSV="${REPLAY_TSV:-cluster/policy_mean_fractions.tsv}"
ALL=(bcut reserve radius forget medium fine coarse const_replay const_grid)
BASELINES=("$@"); (( ${#BASELINES[@]} )) || BASELINES=("${ALL[@]}")

# set name -> "<episode list file>|<chunks>" as in cluster/ckpt_eval_watch.sh
declare -A SET_DEF=(
  [val20]="cluster/eval_episodes_val20_samefloor.txt|1"
  [sens9]="cluster/eval_episodes_val_sensitive9.txt|1"
  [gib12]="cluster/eval_episodes_gibson_sensitive12.txt|1"
  [mp3d45]="cluster/eval_episodes_mp3d_sensitive45.txt|2"
  [gib147]="cluster/eval_episodes_gibson_sensitive147.txt|3"
  [hval60]="cluster/eval_episodes_hm3d_val_sensitive60.txt|2"
  [htest84]="cluster/eval_episodes_hm3d_test84.txt|3"
  # object goal (HM3D val, resolution-sensitive episodes of the winnability sweep)
  [objnav20]="cluster/eval_episodes_objnav_sensitive_first20.txt|1"
  [objnav30]="cluster/eval_episodes_objnav_sensitive30.txt|2"   # 30 of the 100, every scene, for the sweeps
  [objnav100]="cluster/eval_episodes_objnav_sensitive100.txt|5"
  [objnav334]="cluster/eval_episodes_objnav_sensitive334.txt|17"
  # object goal on the final HM3D splits (cluster/README_splits.md): the same
  # episode indices as the point-goal sets, with their object category
  # (one chunk each: one job per baseline, parameter and budget)
  [objnav_val60]="cluster/eval_episodes_hm3d_val60.txt|1"     # validation, 4 episodes in each of 15 scenes: every choice
  [objnav_test84]="cluster/eval_episodes_hm3d_test84.txt|1"   # test, the other 5 scenes: only reported
  # the object-goal episodes of the paper (354 = 96 HM3D + 67 MP3D + 191 Gibson): the
  # resolution-sensitive episodes of the winnability sweep; HM3D is the part of the
  # 334 list in the 5 test scenes, Gibson and MP3D use configs/habitat/{gibson,mp3d}_objnav.yaml
  [objsens_hm3d96]="cluster/eval_episodes_hm3d_objnav_sensitive_test96.txt|12"
  [objsens_gib191]="cluster/eval_episodes_gibson_objnav_sensitive191.txt|16"
  [objsens_mp3d67]="cluster/eval_episodes_mp3d_objnav_sensitive67.txt|6"
  [objsens_gib_smoke]="cluster/eval_episodes_gibson_objnav_smoke3.txt|1"
  [objsens_mp3d_smoke]="cluster/eval_episodes_mp3d_objnav_smoke2.txt|1"
)
# Object goal: the task and the shared map flags every object-goal arm runs
# with (cluster/submit_objnav_eval.sh). The task line carries them as Hydra
# overrides, after the point-goal defaults of rl_eval_one.sh (the last value
# of a key wins), so a resumed pool cannot run a set in the wrong task.
OBJNAV_FLAGS="${OBJNAV_FLAGS:-prune_keep_semantic=true frame_reserve_mult=1.5 protect_goal_class_admit=true}"
set_overrides() {   # habitat dataset / task of a set
  case "$1" in objsens_gib*)  echo "habitat=gibson_objnav dataset_split=val goal_mode=semantic $OBJNAV_FLAGS" ;;
               objsens_mp3d*) echo "habitat=mp3d_objnav dataset_split=val goal_mode=semantic $OBJNAV_FLAGS" ;;
               objsens_hm3d*) echo "goal_mode=semantic $OBJNAV_FLAGS" ;;
               mp3d*)   echo "habitat=mp3d dataset_split=val" ;;
               gib*)    echo "habitat=gibson dataset_split=val" ;;
               objnav*) echo "goal_mode=semantic $OBJNAV_FLAGS" ;;
               *)       echo "" ;; esac
}
chunk_episodes() {   # chunk_episodes <list file> <n chunks> <chunk index> -> comma list
  local all n i per
  all=$(tr ',' '\n' < "$1" | grep -c .); n=$2; i=$3
  per=$(( (all + n - 1) / n ))
  tr ',' '\n' < "$1" | grep . | sed -n "$(( i * per + 1 )),$(( (i + 1) * per ))p" | paste -sd,
}
[[ "${1:-}" == "--resume" ]] || for s in $SETS; do   # a resumed table has its sets already
  [[ -n "${SET_DEF[$s]:-}" ]] || { echo "unknown set '$s' (known: ${!SET_DEF[*]})" >&2; exit 1; }
done

mkdir -p cluster/logs "$ROOT"
TSV=cluster/logs/baselines_jobs.tsv
[[ -f $TSV ]] || printf 'date\tbaseline\tparam\tset\tbudgets\tjob\ttasks\n' > "$TSV"

# arm number -> result folder name (cluster/rl_eval_two_axes.sbatch)
declare -A ARM_DIR=([2]=bcut_guard_on [3]=fine_guard_on [4]=coarse_guard_on [5]=fine_nocap [6]=coarse_nocap
                    [7]=reserve_guard_on [8]=radius_guard_on [9]=forget_guard_on
                    [10]=medium_guard_on [11]=medium_nocap [13]=const_guard_on
                    [16]=mapadapt_nocap [17]=mapadapt_guard_on)
# add_tasks <baseline> <param label> <arm> <budgets> <overrides...>: one task
# per (set chunk, budget) into the current table
TASKFILE=""
add_tasks() {
  local b=$1 p=$2 arm=$3 budgets=$4; shift 4
  local ovr="$*" s def file nchunks c name eps mb
  for s in $SETS; do
    def=${SET_DEF[$s]}; IFS='|' read -r file nchunks <<< "$def"
    [[ -n "$CHUNKS" ]] && nchunks=$CHUNKS
    for (( c = 0; c < nchunks; c++ )); do
      if (( nchunks == 1 )); then name=$s; eps=$(tr -d '\n' < "$file")
      else name=${s}_c$c; eps=$(chunk_episodes "$file" "$nchunks" "$c"); fi
      for mb in $budgets; do
        printf '%s %s %s %s %s %s %s %s\n' "$arm" "$mb" "$eps" "$ROOT/$b/$p" "$name" \
          "_bl_${b}_${p}_${name}" "$ROOT/$b/$p/$name/${ARM_DIR[$arm]}/mem${mb}mb.csv" \
          "$(set_overrides "$s") $ovr" >> "$TASKFILE"
      done
    done
  done
}
submit() {   # submit <baseline> <param summary>: the current table as one array
  local b=$1 p=$2 n j
  n=$(wc -l < "$TASKFILE")
  (( n > 0 )) || { echo "  $b: no tasks"; return; }
  if [[ "$MODE" == pool ]]; then echo "  $b ($p): added to the pool table"; return; fi
  if (( DRY_RUN )); then
    echo "  $b ($p): $n tasks -> $TASKFILE"; head -3 "$TASKFILE" | cut -c1-160; return
  fi
  j=$(TASKS="$PWD/$TASKFILE" sbatch --parsable ${ACCOUNT:+--account="$ACCOUNT"} --nice="$NICE" --time="$TIME" --hold \
        --job-name="bl_$b" --array=0-$((n - 1))%"$MAXPAR" cluster/rl_eval_baselines.sbatch | grep -o '^[0-9]*')
  [[ -n "$j" ]] && release "$j" "$TIME"
  echo "  $b ($p): $n tasks -> job ${j:-FAILED} ($(qos_for "$TIME"))  ($TASKFILE)"
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$(date '+%F %T')" "$b" "$p" "$SETS" "$BUDGETS" "${j:-x}" "$TASKFILE" >> "$TSV"
}
new_table() {
  if [[ "$MODE" == pool && -n "$TASKFILE" ]]; then return; fi   # one table for every baseline
  local name=$1; [[ "$MODE" == pool ]] && name=pool
  TASKFILE="cluster/logs/baseline_tasks_${name}_$(date +%Y%m%d_%H%M%S).txt"; : > "$TASKFILE"
}
submit_pool() {   # the current table as POOL_JOBS pool jobs
  local n j k
  n=$(wc -l < "$TASKFILE")
  (( n > 0 )) || { echo "pool: no tasks"; return; }
  echo "pool: $n tasks in $TASKFILE, $POOL_JOBS jobs x $POOL_GPUS GPUs for $POOL_TIME"
  (( DRY_RUN )) && return
  for (( k = 0; k < POOL_JOBS; k++ )); do
    j=$(TASKS="$PWD/$TASKFILE" RESUBMIT=1 POOL_GPUS="$POOL_GPUS" ACCOUNT="$ACCOUNT" NICE="$NICE" \
          sbatch --parsable ${ACCOUNT:+--account="$ACCOUNT"} --nice="$NICE" --time="$POOL_TIME" --hold \
          --gpus="$POOL_GPUS" --cpus-per-task=$(( 8 * POOL_GPUS )) \
          cluster/rl_eval_baselines_pool.sbatch | grep -o '^[0-9]*')
    [[ -n "$j" ]] && release "$j" "$POOL_TIME"
    echo "  pool job $k -> ${j:-FAILED}"
    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$(date '+%F %T')" "pool" "${BASELINES[*]}" "$SETS" "$BUDGETS" "${j:-x}" "$TASKFILE" >> "$TSV"
  done
}
if [[ "${1:-}" == "--resume" ]]; then   # more pool jobs on an existing table
  TASKFILE="${TASKS:?set TASKS to the table to resume}"; POOL_JOBS="${2:-1}"; BASELINES=(resume)
  submit_pool; exit
fi

BEST_ON="${BEST_ON:-}"       # choose the parameter per budget from the sweep results on scratch
BEST_FROM="${BEST_FROM:-}"   # or read the chosen parameters from a file (cluster/baselines_best_params.tsv)
PY="${PY:-python}"   # has pandas
declare -A ARM_OF=([bcut]=2 [reserve]=7 [radius]=8 [forget]=9 [const_grid]=13)
chosen_params() {   # lines "<baseline> <budget MB> <param label> <overrides...>"
  if [[ -n "$BEST_FROM" ]]; then grep -v '^#' "$BEST_FROM"; else "$PY" scripts/baselines_tex.py --chosen "$BEST_ON"; fi
}
for b in "${BASELINES[@]}"; do
  echo "== $b"
  new_table "$b"
  if [[ -n "$BEST_ON$BEST_FROM" && -n "${ARM_OF[$b]:-}" ]]; then
    # one task per budget, with the parameter chosen there
    while read -r name mb p ovr; do
      [[ "$name" == "$b" ]] || continue
      [[ " $BUDGETS " == *" $mb "* ]] || continue
      add_tasks "$b" "$p" "${ARM_OF[$b]}" "$mb" "$ovr"
    done < <(chosen_params)
    submit "$b" "best (${BEST_FROM:-$BEST_ON})"
    continue
  fi
  case "$b" in
    bcut)    for t in $BCUT_TAUS;  do add_tasks bcut    "tau$t" 2 "$BUDGETS" "bcut.f_target=$t"; done
             submit bcut "tau $BCUT_TAUS" ;;
    reserve) for k in $RESERVE_KS; do add_tasks reserve "k$k"   7 "$BUDGETS" "reserve.k_steps=$k"; done
             submit reserve "k $RESERVE_KS" ;;
    radius)  for r in $RADIUS_RS;  do add_tasks radius  "r$r"   8 "$BUDGETS" "value_radius_m=$r"; done
             submit radius "r $RADIUS_RS" ;;
    forget)  for r in $FORGET_RS;  do add_tasks forget  "r$r"   9 "$BUDGETS" "value_radius_m=$r forget_radius_m=$r"; done
             submit forget "r $FORGET_RS" ;;
    medium)  add_tasks medium cap   10 "$BUDGETS"
             [[ "${NOCAP:-1}" == 1 ]] && add_tasks medium nocap 11 "64"
             submit medium "cap, nocap" ;;
    fine)    add_tasks fine   cap   3  "$BUDGETS"
             [[ "${NOCAP:-1}" == 1 ]] && add_tasks fine   nocap 5  "64"
             submit fine "cap, nocap" ;;
    coarse)  add_tasks coarse cap   4  "$BUDGETS"
             [[ "${NOCAP:-1}" == 1 ]] && add_tasks coarse nocap 6  "64"
             submit coarse "cap, nocap" ;;
    mapadapt) add_tasks mapadapt cap   17 "$BUDGETS"
             [[ "${MAPADAPT_NOCAP:-1}" == 1 ]] && add_tasks mapadapt nocap 16 "64"
             submit mapadapt "cap, nocap" ;;
    const_replay)
             [[ -f "$REPLAY_TSV" ]] || { echo "  no $REPLAY_TSV (scripts/policy_mean_fractions.py)" >&2; continue; }
             for mb in $BUDGETS; do
               read -r qm qs < <(awk -F'\t' -v b="$mb" 'NR>1 && $1==b {print $3, $4}' "$REPLAY_TSV")
               [[ -n "${qm:-}" ]] || { echo "  no replay fractions for $mb MB" >&2; continue; }
               add_tasks const_replay replay 13 "$mb" "const_q_m=$qm const_q_s=$qs"
             done
             submit const_replay "policy means" ;;
    const_grid)
             for qm in $CONST_QMS; do for qs in $CONST_QSS; do
               add_tasks const_grid "qm${qm}_qs${qs}" 13 "$BUDGETS" "const_q_m=$qm const_q_s=$qs"
             done; done
             submit const_grid "qm $CONST_QMS x qs $CONST_QSS" ;;
    *) echo "unknown baseline '$b' (known: ${ALL[*]})" >&2; exit 1 ;;
  esac
done
[[ "$MODE" == pool ]] && submit_pool

