#!/bin/bash
#SBATCH --job-name=two_axes_eval
#SBATCH --output=cluster/logs/rl_eval_two_axes_%A_%a.log
#SBATCH --gpus=1   # any card of the gpu partitions (2080 Ti, Titan RTX, Quadro RTX 6000, all Turing): results are identical across them
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=2500M
#SBATCH --time=05:59:00
#SBATCH --array=0-14

# Eval of the two-axis arms on the 15 held-out val episodes (the scenes the
# policies never trained on), one array task per (arm, budget):
#   task = arm * 5 + budget      budget: 0->4mb 1->8mb 2->16mb 3->32mb 4->64mb
#   arm 0  guard-on policy,  guard on   (its training condition)
#   arm 1  guard-off policy, guard off  (its training condition)
#   arm 2  budget_cut on the two lists, guard on   (the control)
#   arm 3  all fine: everything at 5 cm, in-band or not (no height-band pin),
#          never merges (const 0/1), guard on
#   arm 4  all coarse: coarse-initialised map, never splits (const 1/0), guard on
#   arm 5  all fine,   no cap: as arm 3 with the guard off (memory unbounded)
#   arm 6  all coarse, no cap: as arm 4 with the guard off
#   Arms 5 and 6 ignore the budget, so one budget is enough for them.
#   arm 7  reserve rule: the budget cut with a fill target that keeps room for
#          the next reserve.k_steps frames, guard on
#   arm 8  fine within value_radius_m of the robot, coarse beyond, guard on
#   arm 9  as arm 8, and every voxel beyond forget_radius_m is erased
#   arm 10 all medium: everything at L1 (10 cm), never split or merged, guard on
#   arm 11 all medium, no cap
#   arm 13 constant fractions const_q_m / const_q_s every step, guard on
#   arm 14 SPLIT, KEEP or MERGE drawn at random for every column every step, guard on
#   arm 15 as arm 14 with the guard off
#   arm 16 MAP-ADAPT mapper, no cap (memory unbounded, logged three ways)
#   arm 17 MAP-ADAPT mapper, guard on its own byte count (whole frames refused)
# Each task calls cluster/rl_eval_one.sh, which owns the python call, writes
# eval_results.csv and, with VISUALIZE=3 (its default), one mp4 per episode
# under <run>/videos/. Results are also collected under CSV_ROOT/<arm>/.
#
# Checkpoints default to the newest ckpt_*_steps.zip of each training run's
# latest run dir (tags TAG_ON / TAG_OFF); override with CKPT_ON / CKPT_OFF.
# With --dependency=afterany:<train job> the default picks that run's final
# checkpoint once it has ended.
#
# Usage:
#   sbatch cluster/rl_eval_two_axes.sbatch
#   sbatch --array=0-9 cluster/rl_eval_two_axes.sbatch        # policies only
#   CKPT_ON=<zip> CKPT_OFF=<zip> sbatch cluster/rl_eval_two_axes.sbatch
#   # final checkpoint of a training job, as soon as it ends:
#   TAG_ON=two_axes_guard_on_multibudget_l0_train ARMS=0 sbatch --array=0-9 \
#       --dependency=afterany:<jobid> cluster/rl_eval_two_axes.sbatch
#   sbatch cluster/rl_eval_two_axes.sbatch visualize=0        # no videos
#   # other budgets / arms: the array must have arms * budgets tasks
#   BUDGETS_MB="1 2 3 5 6 7" ARMS="0 2" sbatch --array=0-11 cluster/rl_eval_two_axes.sbatch
#   # the two reference arms (all fine / all coarse), no videos:
#   ARMS="3 4" sbatch --array=0-19 cluster/rl_eval_two_axes.sbatch visualize=0
#   # a repeat with another seed (the navigator's recovery turns are the random part):
#   SEED=3 RUN_SUFFIX=_s3 STAMP=<stamp>_s3 sbatch cluster/rl_eval_two_axes.sbatch
#   # the same two without the cap (one budget is enough):
#   ARMS="5 6" BUDGETS_MB=64 sbatch --array=0-1 cluster/rl_eval_two_axes.sbatch visualize=0

: "${SHARP_RUNS:?set SHARP_RUNS (see README.md, Setup)}"
set -uo pipefail
# The clone sbatch was run from (several clones may coexist on the cluster).
REPO_ROOT="${REPO_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
cd "$REPO_ROOT" || exit 1
R=$SHARP_RUNS/rl_train

latest_ckpt() {   # newest run dir of a training tag -> its highest-step checkpoint
  local d
  d=$(ls -td "$R/$1"/*/ 2>/dev/null | head -1)
  ls -1 "$d"checkpoints/ckpt_*_steps.zip 2>/dev/null \
    | awk -F'ckpt_' '{split($NF, a, "_"); print a[1], $0}' | sort -n | tail -1 | cut -d' ' -f2-
}
TAG_ON="${TAG_ON:-two_axes_guard_on_multibudget_l0_val}"
TAG_OFF="${TAG_OFF:-two_axes_guard_off_multibudget_l0_val}"
CKPT_ON="${CKPT_ON:-$(latest_ckpt "$TAG_ON")}"
CKPT_OFF="${CKPT_OFF:-$(latest_ckpt "$TAG_OFF")}"

# Budgets (MB) and arms to run; the array size must be arms * budgets.
BUDGETS_MB="${BUDGETS_MB:-4 8 16 32 64}"
ARMS="${ARMS:-0 1 2}"
BUDGETS=(); LABELS=()
for _mb in $BUDGETS_MB; do
  BUDGETS+=("$(awk -v m="$_mb" 'BEGIN{printf "%g", m*1e6}')"); LABELS+=("${_mb}mb")
done
ARM_LIST=($ARMS)
NB=${#BUDGETS[@]}
TASK="${SLURM_ARRAY_TASK_ID:-0}"
ARM=${ARM_LIST[$(( TASK / NB ))]}
B=$(( TASK % NB ))
export MEM_BUDGET="${BUDGETS[$B]}"
export RUN_LABEL="${LABELS[$B]}"

case "$ARM" in
  0) export CONTROLLER=policy     CKPT="$CKPT_ON"  GUARD_ADMIT=true  REWARD=guard_admit    ARM_NAME=policy_guard_on ;;
  1) export CONTROLLER=policy     CKPT="$CKPT_OFF" GUARD_ADMIT=false REWARD=axes_band_path ARM_NAME=policy_guard_off ;;
  2) export CONTROLLER=budget_cut CKPT=""          GUARD_ADMIT=true  REWARD=guard_admit    ARM_NAME=bcut_guard_on ;;
  3) export CONTROLLER=const      CKPT=""          GUARD_ADMIT=true  REWARD=guard_admit    ARM_NAME=fine_guard_on
     EXTRA=(const_q_m=0 const_q_s=1 pin_out_of_band=false); LEVEL=0 ;;
  4) export CONTROLLER=const      CKPT=""          GUARD_ADMIT=true  REWARD=guard_admit    ARM_NAME=coarse_guard_on
     EXTRA=(const_q_m=1 const_q_s=0); LEVEL=2 ;;
  5) export CONTROLLER=const      CKPT=""          GUARD_ADMIT=false REWARD=axes_band_path ARM_NAME=fine_nocap
     EXTRA=(const_q_m=0 const_q_s=1 pin_out_of_band=false); LEVEL=0 ;;
  6) export CONTROLLER=const      CKPT=""          GUARD_ADMIT=false REWARD=axes_band_path ARM_NAME=coarse_nocap
     EXTRA=(const_q_m=1 const_q_s=0); LEVEL=2 ;;
  # Baseline arms (cluster/launch_baselines.sh). Their parameter comes in as a
  # Hydra override: bcut.f_target, reserve.k_steps, value_radius_m,
  # forget_radius_m, const_q_m / const_q_s.
  7) export CONTROLLER=reserve    CKPT=""          GUARD_ADMIT=true  REWARD=guard_admit    ARM_NAME=reserve_guard_on ;;
  8) export CONTROLLER=radius     CKPT=""          GUARD_ADMIT=true  REWARD=guard_admit    ARM_NAME=radius_guard_on
     EXTRA=(value_mode=radius) ;;
  9) export CONTROLLER=radius     CKPT=""          GUARD_ADMIT=true  REWARD=guard_admit    ARM_NAME=forget_guard_on
     EXTRA=(value_mode=radius) ;;
  10) export CONTROLLER=const     CKPT=""          GUARD_ADMIT=true  REWARD=guard_admit    ARM_NAME=medium_guard_on
     EXTRA=(const_q_m=0 const_q_s=0 pin_out_of_band=false); LEVEL=1 ;;
  11) export CONTROLLER=const     CKPT=""          GUARD_ADMIT=false REWARD=axes_band_path ARM_NAME=medium_nocap
     EXTRA=(const_q_m=0 const_q_s=0 pin_out_of_band=false); LEVEL=1 ;;
  13) export CONTROLLER=const     CKPT=""          GUARD_ADMIT=true  REWARD=guard_admit    ARM_NAME=const_guard_on ;;
  14) export CONTROLLER=random_actions CKPT=""      GUARD_ADMIT=true  REWARD=guard_admit    ARM_NAME=randact_guard_on ;;
  15) export CONTROLLER=random_actions CKPT=""      GUARD_ADMIT=false REWARD=axes_band_path ARM_NAME=randact_nocap ;;
  # MAP-ADAPT (original C++ mapper through the mapadapt_py binding) builds the
  # map; our grid stays empty, so the two fractions act on nothing. No cap.
  16) export CONTROLLER=const     CKPT=""          GUARD_ADMIT=false REWARD=axes_band_path ARM_NAME=mapadapt_nocap
     EXTRA=(const_q_m=0 const_q_s=0 mapper=mapadapt_cpp); LEVEL=2 ;;
  # MAP-ADAPT with the admission guard on its own byte count: a frame that
  # does not fit in the budget is refused as a whole.
  17) export CONTROLLER=const     CKPT=""          GUARD_ADMIT=true  REWARD=guard_admit    ARM_NAME=mapadapt_guard_on
     EXTRA=(const_q_m=0 const_q_s=0 mapper=mapadapt_cpp); LEVEL=2 ;;
  *) echo "bad task $TASK" >&2; exit 1 ;;
esac
LEVEL="${LEVEL:-0}"

# Default eval set: one same-floor episode per val scene (20), from
# cluster/eval_episodes_val20_samefloor.txt. For the policies trained on the 5
# val scenes use the 15 held-out ones instead:
#   EPISODE_INDICES=99,198,297,495,594,693,792,891,1089,1188,1287,1485,1584,1683,1881
export EPISODE_INDICES="${EPISODE_INDICES:-$(cat "$REPO_ROOT/cluster/eval_episodes_val20_samefloor.txt")}"
export MAX_EP_LEN="${MAX_EP_LEN:-500}"
# point (default) | semantic — object-goal runs must say so explicitly.
export GOAL_MODE="${GOAL_MODE:-point}"
export OBS=nearest_levels ACTION_MODE=threshold NUM_BLOCKS=8 BLOCK_SHIFT=0 DEFAULT_LEVEL="$LEVEL"
export ROUTE_IN_SCORE=false ROUTE_SCORE_W=0.8 SCORE_PER_BYTE=false COLUMN_BLOCKS=true
export VISUALIZE="${VISUALIZE:-3}"
STAMP="${STAMP:-$(date +%Y-%m-%d)}"
export CSV_DIR="${CSV_ROOT:-$SHARP_RUNS/eval_two_axes/$STAMP}/$ARM_NAME"
# RUN_SUFFIX keeps rounds that share an arm and a budget in separate run
# directories (episode set, seed), e.g. RUN_SUFFIX=_sens9_s3 with SEED=3.
export TAG_SUFFIX="_two_axes_${ARM_NAME}${RUN_SUFFIX:-}"
mkdir -p "$CSV_DIR"

echo "=== eval task $TASK: arm=$ARM_NAME budget=$RUN_LABEL ckpt=${CKPT:-<none>} ==="
bash cluster/rl_eval_one.sh \
    two_axes=true pin_out_of_band=true dualpath_use_memimpact=false \
    ${EXTRA[@]+"${EXTRA[@]}"} "$@"
