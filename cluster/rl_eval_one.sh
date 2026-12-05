#!/bin/bash
# Evaluate ONE trained policy over a fixed episode set.
#
# The evaluation launchers call it once per task. It also runs on its own,
# interactively or under srun, and owns every evaluation default, so "how one
# policy is evaluated" lives in one place.
#
# Required:
#   MEM_BUDGET  memory_budget_bytes for this eval (e.g. 8e6).
#   CKPT        full path to the checkpoint .zip (not needed with
#               CONTROLLER=budget_cut, which does not load one).
#
# Optional:
#   CONTROLLER  policy (default, the trained checkpoint) | budget_cut (the
#               non-learned budget cut, sharp/rl/budget_cut.py) | const (fixed
#               merge/split fractions const_q_m / const_q_s, passed as overrides).
#
# Naming / output:
#   RUN_LABEL   short name for this policy in tags and CSV names. Default is
#               derived from MEM_BUDGET (8e6 -> 8mb).
#   TAG_SUFFIX  appended to the default EVAL_TAG, to keep a variant sweep (e.g.
#               guardrail on) beside the baseline instead of over it.
#   EVAL_TAG    exp.tag / run dir name. Default eval_${RUN_LABEL}${TAG_SUFFIX}.
#   CSV_DIR     if set, eval_results.csv is copied to $CSV_DIR/mem${RUN_LABEL}.csv
#               so several runs can be diffed side by side.
#   RESUME      1 (default, used only with CSV_DIR): episodes that an earlier run
#               of the same EVAL_TAG finished keep their rows and are not run
#               again, so a run cut by a time limit goes on where it stopped.
#               The episodes left draw their random actions from a fresh stream.
#
# Env knobs — these MUST MIRROR the run that produced the checkpoint, or the
# obs/action spaces won't match and PPO.load fails:
#   MAX_EP_LEN REWARD OBS ACTION_MODE NUM_BLOCKS BLOCK_SHIFT DEFAULT_LEVEL
#   ROUTE_IN_SCORE ROUTE_SCORE_W SCORE_PER_BYTE GOAL_MODE SEED
# Guardrail knob (safe to flip without retraining, it only constrains the map):
#   GUARD_ADMIT    true enforces the byte budget at every allocation
#   COLUMN_BLOCKS  true makes each block an (x, y) column (pair with BLOCK_SHIFT=0)
# Rollout knobs: EPISODE_INDICES DETERMINISTIC VISUALIZE SAVE_PLY
# EVAL_ENTRY  the Python entry point (default sharp/rl_eval_policy.py);
#             sharp/timing_eval.py runs the same eval with per-phase step timers.
#
# Any extra arguments are forwarded verbatim as Hydra overrides:
#   CKPT=/scratch/ckpts/8mb/policy_sb3_latest.zip MEM_BUDGET=8e6 \
#     bash cluster/rl_eval_one.sh \
#     guard_f_stop=0.95 guard_f_panic=1.0

: "${SHARP_RUNS:?set SHARP_RUNS (see README.md, Setup)}"
set -uo pipefail

: "${MEM_BUDGET:?set MEM_BUDGET (memory_budget_bytes), e.g. 8e6}"
CONTROLLER="${CONTROLLER:-policy}"
if [[ "$CONTROLLER" == "policy" ]]; then
  : "${CKPT:?set CKPT to the full path of the checkpoint .zip}"
  [[ -f "$CKPT" ]] || { echo "ERROR: no such checkpoint: '$CKPT'" >&2; exit 1; }
else
  CKPT="${CKPT:-}"   # non-learned controller: no checkpoint to load
fi

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

RUN_LABEL="${RUN_LABEL:-$(awk -v b="$MEM_BUDGET" 'BEGIN{printf "%gmb", b/1e6}')}"
TAG_SUFFIX="${TAG_SUFFIX:-}"
EVAL_TAG="${EVAL_TAG:-eval_${RUN_LABEL}${TAG_SUFFIX}}"
EVAL_CONDITION="${EVAL_CONDITION:-${CONTROLLER}_mem${RUN_LABEL}}"
RUNS_ROOT="${RUNS_ROOT:-$SHARP_RUNS}"
CSV_DIR="${CSV_DIR:-}"

EPISODE_INDICES="${EPISODE_INDICES:-0,99,198,297,396,495,594,693,792,891,990,1089,1188,1287,1386,1485,1584,1683,1782,1881}"

DETERMINISTIC="${DETERMINISTIC:-true}"
GOAL_MODE="${GOAL_MODE:-point}"

MAX_EP_LEN="${MAX_EP_LEN:-250}"
REWARD="${REWARD:-budget_band_path}"
OBS="${OBS:-nearest_levels}"
ACTION_MODE="${ACTION_MODE:-threshold}"
NUM_BLOCKS="${NUM_BLOCKS:-8}"
BLOCK_SHIFT="${BLOCK_SHIFT:-2}"
DEFAULT_LEVEL="${DEFAULT_LEVEL:-0}"   # L0 = fine 5cm init
ROUTE_IN_SCORE="${ROUTE_IN_SCORE:-true}"
ROUTE_SCORE_W="${ROUTE_SCORE_W:-0.8}"
SCORE_PER_BYTE="${SCORE_PER_BYTE:-false}"   # true → cut on value-per-byte
SEED="${SEED:-1}"
# Admission guard: enforce memory_budget_bytes at the moment of every
# allocation, so the map fills to the byte and then stops accepting. Applies to
# a trained checkpoint and to CONTROLLER=budget_cut alike, since it lives in the
# map rather than in the decision maker.
GUARD_ADMIT="${GUARD_ADMIT:-false}"
# Column blocks: one block is the whole vertical extent of an (x, y) footprint,
# scored only on the BEV obstacle band. Needs BLOCK_SHIFT=0, so that one column
# is a single L2 footprint rather than a 4x4 group of them.
COLUMN_BLOCKS="${COLUMN_BLOCKS:-false}"

VISUALIZE="${VISUALIZE:-3}"
SAVE_PLY="${SAVE_PLY:-false}"

# ── Environment ──────────────────────────────────────────────────────────────
# Find the conda profile rather than assuming one location: the install differs
# per account, and a wrong hardcoded path only shows up as an exit-127 much
# later. CONDA_SH wins if set, then whatever `conda` is already on PATH, then
# the two layouts used on this cluster.
if [[ -z "${CONDA_SH:-}" ]]; then
  for cand in \
      "$(command -v conda >/dev/null 2>&1 && conda info --base 2>/dev/null)/etc/profile.d/conda.sh" \
      "$HOME/miniforge3/etc/profile.d/conda.sh" \
      "$HOME/miniconda3/etc/profile.d/conda.sh"; do
    if [[ -f "$cand" ]]; then CONDA_SH="$cand"; break; fi
  done
fi
CONDA_SH="${CONDA_SH:-}"
CONDA_ENV="${CONDA_ENV:-sharp}"
# Activation must be loud: a silently skipped conda leaves the script running to
# the python call with no interpreter (exit 127, hundreds of lines later).
if [[ -n "$CONDA_SH" && -f "$CONDA_SH" ]]; then
  source "$CONDA_SH"
  conda activate "$CONDA_ENV" || {
    echo "ERROR: 'conda activate $CONDA_ENV' failed (CONDA_SH=$CONDA_SH)." >&2; exit 1; }
elif ! command -v python >/dev/null 2>&1; then
  echo "ERROR: no conda profile found, and no python on PATH." >&2
  echo "       Point CONDA_SH at <base>/etc/profile.d/conda.sh ('conda info --base')." >&2
  exit 1
fi
command -v python >/dev/null 2>&1 || {
  echo "ERROR: '$CONDA_ENV' is active but python is not on PATH." >&2; exit 1; }
cd "$REPO_ROOT"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-2}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-2}"
export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-2}"
# :- guard: set -u would abort here on a node where LD_LIBRARY_PATH is unset.
export LD_LIBRARY_PATH="/usr/local/cuda/compat:${LD_LIBRARY_PATH:-}"
export MPLBACKEND=Agg
export PYTHONUNBUFFERED=1
# Standard 5 / 10 / 20 cm levels: drop a GLOBAL_MAP_BASE_RES_CM left in the
# submitting shell.
unset GLOBAL_MAP_BASE_RES_CM

# One run directory per call, with the job id in its name, so that two runs
# of the same tag started in the same second cannot share it and the CSV
# collected below is the one this call wrote.
RUN_DIR="$RUNS_ROOT/rl_eval/$EVAL_TAG/$(date +%Y-%m-%d_%H-%M-%S)_${SLURM_JOB_ID:-$$}"

# The evaluation streams one row per finished episode to its eval_results.csv,
# so a run of this tag cut by a time limit keeps the episodes it finished.
# Those rows are kept, only the other episodes are run, and the CSV collected
# at the end joins both.
RESUME="${RESUME:-1}"
ALL_EPISODES="$EPISODE_INDICES"
KEPT=""
if [[ "$RESUME" == 1 && -n "$CSV_DIR" ]]; then
  mkdir -p "$RUN_DIR"
  KEPT="$RUN_DIR/kept_rows.csv"
  EPISODE_INDICES=$(python "$REPO_ROOT/cluster/eval_resume.py" collect \
                      "$RUNS_ROOT/rl_eval/$EVAL_TAG" "$ALL_EPISODES" "$KEPT") || {
    echo "ERROR: could not read the earlier runs of $EVAL_TAG" >&2; exit 1; }
fi

echo "=== eval: $RUN_LABEL ==="
echo "  CONTROLLER=$CONTROLLER  CKPT=${CKPT:-<none>}"
echo "  MEM_BUDGET=$MEM_BUDGET  EVAL_TAG=$EVAL_TAG  CONDITION=$EVAL_CONDITION"
echo "  CSV_DIR=${CSV_DIR:-<none>}  RUNS_ROOT=$RUNS_ROOT"
echo "  EPISODES=$EPISODE_INDICES  DETERMINISTIC=$DETERMINISTIC"
echo "  MAX_EP_LEN=$MAX_EP_LEN  REWARD=$REWARD  OBS=$OBS  ACTION_MODE=$ACTION_MODE"
echo "  NUM_BLOCKS=$NUM_BLOCKS  BLOCK_SHIFT=$BLOCK_SHIFT  DEFAULT_LEVEL=$DEFAULT_LEVEL"
echo "  ROUTE_IN_SCORE=$ROUTE_IN_SCORE  ROUTE_SCORE_W=$ROUTE_SCORE_W  SEED=$SEED"
echo "  SCORE_PER_BYTE=$SCORE_PER_BYTE  GUARD_ADMIT=$GUARD_ADMIT  COLUMN_BLOCKS=$COLUMN_BLOCKS"
echo "  GOAL_MODE=$GOAL_MODE  VISUALIZE=$VISUALIZE  SAVE_PLY=$SAVE_PLY"
echo "  hydra overrides: $*"
echo "  python=$(command -v python)  env=${CONDA_DEFAULT_ENV:-<none>}"
echo "  node=$(hostname)  CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
echo "========================"
nvidia-smi || echo "  nvidia-smi FAILED"

if [[ -z "$EPISODE_INDICES" ]]; then
  echo "every episode has a row from an earlier run of $EVAL_TAG"
  STATUS=0
else
# Quoted for Hydra: a bare comma-separated value is ambiguous (list vs string)
# and Hydra's CLI parser rejects it outright; rl_eval_policy.py's
# episode_indices handling expects a plain string, so force that reading.
python "${EVAL_ENTRY:-sharp/rl_eval_policy.py}" run=rl_eval \
    hydra.run.dir="$RUN_DIR" \
    exp.tag="$EVAL_TAG" \
    controller="$CONTROLLER" \
    policy_save_path="${CKPT:-null}" \
    +eval_condition="$EVAL_CONDITION" \
    +episode_indices="'$EPISODE_INDICES'" \
    +deterministic="$DETERMINISTIC" \
    shuffle_episodes=false \
    reward="$REWARD" \
    obs="$OBS" \
    action_mode="$ACTION_MODE" \
    max_episode_length="$MAX_EP_LEN" \
    num_blocks="$NUM_BLOCKS" \
    block_group_shift="$BLOCK_SHIFT" \
    default_map_level="$DEFAULT_LEVEL" \
    memory_budget_bytes="$MEM_BUDGET" \
    route_in_score="$ROUTE_IN_SCORE" \
    route_score_w="$ROUTE_SCORE_W" \
    score_per_byte="$SCORE_PER_BYTE" \
    guard_admit="$GUARD_ADMIT" \
    column_blocks="$COLUMN_BLOCKS" \
    protect_path_corridor=false \
    corridor_pessimistic=false \
    onpath_merge_tau=0 \
    goal_mode="$GOAL_MODE" \
    save_ply="$SAVE_PLY" \
    visualize="$VISUALIZE" \
    seed="$SEED" \
    "$@"
STATUS=$?
fi

# Collect this policy's CSV so several runs can be compared side by side.
if [[ $STATUS -eq 0 && -n "$KEPT" ]]; then
  mkdir -p "$CSV_DIR"
  if python "$REPO_ROOT/cluster/eval_resume.py" merge "$KEPT" "$RUN_DIR/eval_results.csv" \
       "$ALL_EPISODES" "$CSV_DIR/mem${RUN_LABEL}.csv"; then
    echo "run dir   -> $RUN_DIR"
    echo "eval CSV  -> $CSV_DIR/mem${RUN_LABEL}.csv"
  else
    STATUS=1
  fi
elif [[ $STATUS -eq 0 ]]; then
  SRC="$RUN_DIR/eval_results.csv"
  [[ -f "$SRC" ]] || SRC=$(ls -t "$RUNS_ROOT/rl_eval/$EVAL_TAG"/*/eval_results.csv 2>/dev/null | head -1)
  if [[ -n "$SRC" ]]; then
    RUN_OUT=$(dirname "$SRC")
    echo "run dir   -> $RUN_OUT"
    echo "videos    -> $RUN_OUT/videos/  ($(ls "$RUN_OUT"/videos/*.mp4 2>/dev/null | wc -l) mp4)"
    if [[ -n "$CSV_DIR" ]]; then
      mkdir -p "$CSV_DIR"
      cp "$SRC" "$CSV_DIR/mem${RUN_LABEL}.csv"
      echo "eval CSV  -> $CSV_DIR/mem${RUN_LABEL}.csv"
    fi
  else
    echo "  [warn] no eval_results.csv under $RUNS_ROOT/rl_eval/$EVAL_TAG/"
  fi
fi

echo "=== DONE  $RUN_LABEL  status=$STATUS ==="
exit $STATUS
