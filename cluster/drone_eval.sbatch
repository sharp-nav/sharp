#!/bin/bash
#SBATCH --job-name=drone_eval
#SBATCH --output=cluster/logs/drone_eval_%A_%a.log
#SBATCH --gpus=rtx_2080:1
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=2500M
#SBATCH --time=07:59:00
#SBATCH --array=0-9
# The trained policy evaluated as a hovering agent (sharp/rl/drone_mode.py), one
# array task per arm. The ground robot runs on the same mesh-derived free space
# with its own band (arm 0), so only the height changes between arms. The
# height-change arms move the drone to a second height half way to the goal
# and compare the three things a map can do at the change.
#
#   CKPT         policy checkpoint (default: the paper policy under checkpoints/)
#   MEM_BUDGET   bytes, default 8e6
#   EPISODE_INDICES, MAX_EP_LEN, VISUALIZE, CSV_ROOT, RUN_SUFFIX as in rl_eval_two_axes.sbatch
#   ARMS         space-separated arm indices to run instead of the array index
: "${SHARP_RUNS:?set SHARP_RUNS (see README.md, Setup)}"
set -uo pipefail
REPO_ROOT="${REPO_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
cd "$REPO_ROOT" || exit 1
#        name          h1    h2   body1        body2        change mode
ARMS_TABLE=(
  "ground_mesh   0.88  -    -0.63,0.01   -            -"
  "fly1.2        1.2   -    -0.15,0.15   -            -"
  "fly1.4        1.4   -    -0.15,0.15   -            -"
  "fly1.6        1.6   -    -0.15,0.15   -            -"
  "up_reslice    0.88  1.4  -0.63,0.01   -0.15,0.15   reslice"
  "up_restart    0.88  1.4  -0.63,0.01   -0.15,0.15   restart"
  "up_keep       0.88  1.4  -0.63,0.01   -0.15,0.15   keep"
  "down_reslice  1.4   0.88 -0.15,0.15   -0.63,0.01   reslice"
  "down_restart  1.4   0.88 -0.15,0.15   -0.63,0.01   restart"
  "down_keep     1.4   0.88 -0.15,0.15   -0.63,0.01   keep"
)
TASK="${SLURM_ARRAY_TASK_ID:-0}"
if [[ -n "${ARMS:-}" ]]; then
  ARM_LIST=($ARMS); TASK=${ARM_LIST[$TASK]}
fi
read -r ARM_NAME H1 H2 BODY1 BODY2 MODE <<< "${ARMS_TABLE[$TASK]}"
OVR=(drone_height="$H1" camera_height="$H1" "drone_body_1=[$BODY1]")
if [[ "$H2" != "-" ]]; then
  OVR+=(drone_height_2="$H2" "drone_body_2=[$BODY2]" drone_change_mode="$MODE")
fi

export CONTROLLER=policy GUARD_ADMIT=true REWARD=guard_admit
export CKPT="${CKPT:-$REPO_ROOT/checkpoints/sharp_4.5M/policy.zip}"
export MEM_BUDGET="${MEM_BUDGET:-8e6}"
export RUN_LABEL="${RUN_LABEL:-$(awk -v b="$MEM_BUDGET" 'BEGIN{printf "%gmb", b/1e6}')}"
export EPISODE_INDICES="${EPISODE_INDICES:-$(cat "$REPO_ROOT/cluster/eval_episodes_val20_samefloor.txt")}"
export MAX_EP_LEN="${MAX_EP_LEN:-500}"
export OBS=nearest_levels ACTION_MODE=threshold NUM_BLOCKS=8 BLOCK_SHIFT=0 DEFAULT_LEVEL=0
export ROUTE_IN_SCORE=false ROUTE_SCORE_W=0.8 SCORE_PER_BYTE=false COLUMN_BLOCKS=true
export VISUALIZE="${VISUALIZE:-0}"
STAMP="${STAMP:-$(date +%Y-%m-%d)}"
export CSV_DIR="${CSV_ROOT:-$SHARP_RUNS/eval_drone/$STAMP}/$ARM_NAME"
export TAG_SUFFIX="_drone_${ARM_NAME}${RUN_SUFFIX:-}"
export EVAL_CONDITION="drone_${ARM_NAME}"
mkdir -p "$CSV_DIR"
echo "=== drone eval task $TASK: arm=$ARM_NAME h1=$H1 h2=$H2 mode=$MODE ckpt=$CKPT ==="
bash cluster/rl_eval_one.sh \
    two_axes=true pin_out_of_band=true dualpath_use_memimpact=false \
    "${OVR[@]}" "$@"
