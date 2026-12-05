#!/bin/bash
#SBATCH --job-name=resume_chain
#SBATCH --output=cluster/logs/resume_chain_%j.log
#SBATCH --cpus-per-task=1
#SBATCH --mem-per-cpu=1G
#SBATCH --time=00:15:00
# Continue a two-axis training run after the job training it has ended, for
# whatever reason (time limit, out of memory, node failure): resume from the
# newest checkpoint into the same run directory and W&B run, and queue another
# copy of this job behind the new training job. The chain stops by itself
# once the step target is reached. Submit it right after the training job:
#
#   TRAIN_JOB=<jobid> sbatch --dependency=afterany:<jobid> cluster/resume_chain.sbatch
#
# Everything about the run (arm, split, episode pool, budgets, step target,
# extra Hydra overrides, run directory, W&B id) is read back from the training
# job's own slurm log, so any job started by cluster/rl_train_two_axes.sbatch
# works. HOP counts the resumes so far; after MAX_HOPS the chain gives up.
#
# Staged runs: when cluster/logs/staged/<tag>.stages exists, a run that reached
# the step target of its stage goes on with the next stage of that plan, from
# the newest checkpoint into the same run directory and W&B run. Plan lines are
# tab separated: <NUM_EPS> <BUDGET_CHOICES> <TRAIN_EPISODE_INDICES> <Hydra
# overrides>, one per stage in order; a stage ends at NUM_EPS * N_STEPS steps.
: "${SHARP_RUNS:?set SHARP_RUNS (see README.md, Setup)}"
set -u
cd "${SHARP_REPO:-${SLURM_SUBMIT_DIR:-$PWD}}" || exit 1
: "${TRAIN_JOB:?set TRAIN_JOB=<jobid of the training job this follows>}"
HOP="${HOP:-0}"
MAX_HOPS="${MAX_HOPS:-6}"
MEM_RESUME="${MEM_RESUME:-8G}"
TRAIN_TIME="${TRAIN_TIME:-120:00:00}"
# the account of the training job, kept for every resume (sacct prints it as <partition>/<account>)
TRAIN_ACCOUNT="${TRAIN_ACCOUNT:-$(sacct -j "$TRAIN_JOB" -o Account%40 -n -X 2>/dev/null | head -1 | xargs | sed 's#.*/##')}"
TRAIN_ACCOUNT="${TRAIN_ACCOUNT:-${SBATCH_ACCOUNT:-}}"
TRAIN_QOS="${TRAIN_QOS:-$(sacct -j "$TRAIN_JOB" -o QOS%60 -n -X 2>/dev/null | head -1 | xargs)}"
LOGS=cluster/logs
log=$LOGS/rl_train_two_axes_$TRAIN_JOB.log

field() { grep -o -m1 "$1" "$log" 2>/dev/null | head -1 | cut -d= -f2-; }

st=$(sacct -j "$TRAIN_JOB" -n -X -o State 2>/dev/null | head -1 | tr -d ' ')
echo "$(date '+%F %T') training job $TRAIN_JOB ended with ${st:-?} (hop $HOP of $MAX_HOPS)"
[[ -f "$log" ]] || { echo "no log $log, cannot resume"; exit 1; }
case "$st" in
  CANCELLED*)
    # RESUME_ON_CANCEL=1 resumes anyway, for a training job that may be cancelled by
    # the system (e.g. its account closing); it holds for this hop only
    if [[ "${RESUME_ON_CANCEL:-0}" != 1 ]]; then
      echo "the training job was cancelled, so the chain stops here (resubmit the chain to continue)"; exit 0
    fi
    echo "the training job was cancelled, resuming anyway (RESUME_ON_CANCEL=1)" ;;
esac

guard=$(field 'GUARD=[a-z]*')
reward=$(field 'REWARD=[^ ]*')
split=$(field 'DATASET_SPLIT=[a-z]*')
idx=$(field 'TRAIN_EPISODE_INDICES=[0-9,]*')
tag=$(field 'EXP_TAG=[^ ]*')
budgets=$(field 'BUDGET_CHOICES=[^ ]*')
num_eps=$(field 'NUM_EPS=[0-9]*')
n_steps=$(field 'N_STEPS=[0-9]*')
seed=$(field 'SEED=[0-9]*')
ckpt_freq=$(field 'CKPT_FREQ=[0-9]*')
extra=$(grep -m1 '^  sbatch ' "$log" | sed 's/^  sbatch [^ ]* *//' | tr ' ' '\n' \
        | grep -v '^resume_from=\|^hydra.run.dir=\|^wandb_run_id=\|^$' | tr '\n' ' ')
wandb=$(grep -o 'wandb.ai/[^ ]*/runs/[a-z0-9]*' "$log" | tail -1 | sed 's#.*/##')
run=$(grep -o 'hydra.run.dir=[^ ]*' "$log" | head -1 | cut -d= -f2)
[[ -z "$run" ]] && run=$(grep -o "$SHARP_RUNS/rl_train/$tag/[0-9_-]*" "$log" | head -1)
run=${run%/}
ckpt=$(ls -1 "$run"/checkpoints/ckpt_*_steps.zip 2>/dev/null \
  | awk -F'ckpt_' '{split($NF, a, "_"); print a[1], $0}' | sort -n | tail -1 | cut -d' ' -f2-)
target=$(( ${num_eps:-2000} * ${n_steps:-500} ))

if [[ -z "$guard" || -z "$run" || -z "$ckpt" || -z "$wandb" ]]; then
  echo "cannot resume: guard=$guard run=$run ckpt=$ckpt wandb=$wandb"; exit 1
fi
steps=$(basename "$ckpt" | sed 's/ckpt_//; s/_steps.zip//')
plan=$LOGS/staged/$tag.stages
if [[ -f "$plan" ]] && { (( steps >= target )) || [[ "$st" == COMPLETED ]]; }; then
  # the first stage of the plan that ends past the newest checkpoint
  next=$(awk -F'\t' -v s="$steps" -v n="${n_steps:-500}" '$1 * n > s { print; exit }' "$plan")
  if [[ -z "$next" ]]; then
    echo "$tag reached $steps steps, the end of its last stage, nothing to do"; exit 0
  fi
  IFS=$'\t' read -r num_eps budgets idx extra <<< "$next"
  target=$(( num_eps * ${n_steps:-500} ))
  echo "$tag reached $steps steps, next stage: NUM_EPS=$num_eps BUDGET_CHOICES=$budgets episodes=$idx overrides: $extra"
elif (( steps >= target )); then
  echo "$tag reached $steps of $target steps, nothing to do"; exit 0
elif [[ "$st" == COMPLETED ]] && [[ -f "$run/policy_sb3_latest.zip" || -n "$(ls "$run"/*.zip 2>/dev/null)" ]]; then
  echo "$tag completed at $steps steps (target $target), nothing to do"; exit 0
fi
if (( HOP >= MAX_HOPS )); then
  echo "resume limit reached ($MAX_HOPS), giving up at $steps steps"; exit 1
fi

echo "resuming $tag from ${ckpt##*/} (target $target) into $run, W&B $wandb, extra: $extra"
# shellcheck disable=SC2086  # $extra is a word list on purpose
set -f   # no globbing: Hydra list overrides look like [a,b]
new=$(GUARD="$guard" REWARD="${reward:-guard_admit}" DATASET_SPLIT="$split" TRAIN_EPISODE_INDICES="$idx" EXP_TAG="$tag" \
      BUDGET_CHOICES="${budgets:-[4e6,8e6,16e6,32e6,64e6]}" NUM_EPS="${num_eps:-2000}" \
      N_STEPS="${n_steps:-500}" SEED="${seed:-1}" CKPT_FREQ="${ckpt_freq:-100}" \
      sbatch --parsable ${TRAIN_ACCOUNT:+--account="$TRAIN_ACCOUNT"} ${TRAIN_QOS:+--hold} --mem-per-cpu="$MEM_RESUME" --time="$TRAIN_TIME" cluster/rl_train_two_axes.sbatch \
        "resume_from=${ckpt%.zip}" "hydra.run.dir=$run" "wandb_run_id=$wandb" $extra 2>&1 | grep -o '^[0-9]*')
set +f
[[ -n "$new" ]] || { echo "sbatch of the resume failed"; exit 1; }
if [[ -n "$TRAIN_QOS" ]]; then
  # the submit plugin picks the QoS itself and ignores --qos; an update on the held job sticks
  # (it prints "Access/permission denied" and applies the change all the same)
  scontrol update JobId="$new" QOS="$TRAIN_QOS" 2>/dev/null || true
  scontrol release "$new"
  echo "qos set to $(sacct -j "$new" -o QOS%60 -n -X | head -1 | xargs)"
fi
echo "training job $new"
next=$(RESUME_ON_CANCEL=0 TRAIN_JOB="$new" HOP=$((HOP + 1)) MAX_HOPS="$MAX_HOPS" MEM_RESUME="$MEM_RESUME" TRAIN_ACCOUNT="$TRAIN_ACCOUNT" TRAIN_QOS="$TRAIN_QOS" TRAIN_TIME="$TRAIN_TIME" \
       sbatch --parsable ${TRAIN_ACCOUNT:+--account="$TRAIN_ACCOUNT"} --dependency=afterany:"$new" cluster/resume_chain.sbatch 2>&1 | grep -o '^[0-9]*')
echo "next chain job $next"
