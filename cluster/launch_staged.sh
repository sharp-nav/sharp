#!/bin/bash
# Launch the staged recipe of the 4.0M policy, as a control run and as
# ablation arms that each change one thing in it. The recipe:
#   stage 1   0 -> 1.0M  the 10 base episodes, budgets 4 8 16 32 64 MB, allocation weight 0.3
#   stage 2 1.0 -> 3.2M  the 10 base episodes, budgets 2 4 6 8 16 MB,     allocation weight 0.1
#   stage 3 3.2 -> 4.0M  all 17 episodes,      budgets 2 4 6 8 16 32 MB,  allocation weight 0.1
# Seed 1, guard on, guard_admit reward, constant learning rate. Each stage
# resumes from the last checkpoint of the one before (weights, optimizer and
# step counter carry over) into the same run directory and W&B run. An arm's
# overrides hold in every stage and replace a stage value of the same key.
#
# Every run gets
#   - the stage plan cluster/logs/staged/<tag>.stages,
#   - a stage 1 training job and a resume chain (cluster/resume_chain.sbatch)
#     behind it, which resumes after a time limit or a crash and starts the
#     next stage once a stage reaches its step target,
#   - a line in cluster/logs/staged_eval_specs.tsv for the watcher job, which
#     evaluates the first checkpoint past every EVAL_EVERY steps on val20,
#     sens9, mp3d45 and gib147 at 1 2 3 4 6 8 64 MB.
# Run directories: $SHARP_RUNS/rl_train/stg_<arm>/<stamp>/
# Job ids:         cluster/logs/staged_jobs.tsv
#
#   bash cluster/launch_staged.sh base guard_off perturb      # a subset
#   TRAIN_ACCOUNT=<account> TRAIN_QOS=<account>/gpu/120 bash cluster/launch_staged.sh base
#   DRY_RUN=1 bash cluster/launch_staged.sh base              # print the commands only
#   SMOKE=1 bash cluster/launch_staged.sh base                # 5k-step stages, 1 h jobs, no watcher
#   WATCH=0 ...                                               # do not (re)submit the watcher job
#
# Ablations of the final recipe (refusal reference 300), each arm one change
# to it, checkpoints evaluated on HM3D only by their own watcher; the best
# HM3D checkpoint of each arm is then run on MP3D and Gibson with
# cluster/ablation_select_test.sh:
#   PREFIX=r3_ BASE_OVR="refuse_ref=300" EVAL_SETS="val20 sens9" \
#     EVAL_SPECS=cluster/logs/r3_eval_specs.tsv WATCH_NAME=ckpt_eval_r3 \
#     TRAIN_ACCOUNT=<account> TRAIN_QOS=<account>/gpu/120 \
#     bash cluster/launch_staged.sh base_s2 rw_no_dpath rw_no_alloc ...
#   EXTEND=1 ...   # a fourth stage with the settings of the third, up to 5.0M steps
#   TRAIN_QOS=<account>/gpu/24 TRAIN_TIME=23:59:00 MAX_HOPS=30 CKPT_FREQ=25 ...
#                  # 24 h jobs: more resumes, and a checkpoint every 12.5k steps so a
#                  # time limit loses little (training saves nothing when it is stopped)
: "${SHARP_RUNS:?set SHARP_RUNS (see README.md, Setup)}"
set -uo pipefail
set -f   # no globbing: Hydra list overrides look like [a,b]
cd "${SHARP_REPO:-${SLURM_SUBMIT_DIR:-$PWD}}" || exit 1
mkdir -p cluster/logs/staged
DRY_RUN="${DRY_RUN:-0}"
SMOKE="${SMOKE:-0}"
WATCH="${WATCH:-1}"
export TRAIN_ACCOUNT="${TRAIN_ACCOUNT:-${SBATCH_ACCOUNT:-}}"
# QoS of the training jobs; empty leaves the choice to Slurm
export TRAIN_QOS="${TRAIN_QOS:-}"
EVAL_ACCOUNT="${EVAL_ACCOUNT:-${SBATCH_ACCOUNT:-}}"
EVAL_EVERY="${EVAL_EVERY:-500000}"
EVAL_SETS="${EVAL_SETS:-val20 sens9 mp3d45 gib147}"
EVAL_BUDGETS="${EVAL_BUDGETS:-1 2 3 4 6 8 64}"
PREFIX="${PREFIX:-stg_}"
BASE_OVR="${BASE_OVR:-}"     # overrides every arm of this launch shares, e.g. refuse_ref=300
EXTEND="${EXTEND:-0}"
SPECS="${EVAL_SPECS:-cluster/logs/staged_eval_specs.tsv}"
WATCH_NAME="${WATCH_NAME:-ckpt_eval_staged}"
IDX10="0,99998,149998,241606,491605,541603,591600,641598,991598,1191598"
IDX17="$IDX10,58702,1412378,1854508,310751,715300,2127436,2773343"

# stage: NUM_EPS (absolute target / 500 steps), budgets, episodes, overrides
STAGE_EPS=(2000 6400 8000)
STAGE_BUDGETS=("[4e6,8e6,16e6,32e6,64e6]" "[2e6,4e6,6e6,8e6,16e6]" "[2e6,4e6,6e6,8e6,16e6,32e6]")
STAGE_IDX=("$IDX10" "$IDX10" "$IDX17")
STAGE_OVR=("w_score_alloc=0.3" "w_score_alloc=0.1" "w_score_alloc=0.1")
COMMON="wandb_tags=[staged] $BASE_OVR"
if (( EXTEND )); then
  STAGE_EPS+=(10000); STAGE_BUDGETS+=("${STAGE_BUDGETS[2]}"); STAGE_IDX+=("$IDX17"); STAGE_OVR+=("${STAGE_OVR[2]}")
fi
TIME="${TRAIN_TIME:-120:00:00}"       # per training job; the resume chain continues after it
CKPT_FREQ="${CKPT_FREQ:-100}"          # updates between checkpoints (100 = 50k steps)
MAX_HOPS="${MAX_HOPS:-12}"             # resumes the chain may submit
if (( SMOKE )); then
  # stages of 5k, 10k and 15k steps, a checkpoint every 5k steps
  STAGE_EPS=(10 20 30); (( EXTEND )) && STAGE_EPS+=(40); TIME=01:00:00; CKPT_FREQ=10; PREFIX="smoke_${PREFIX}"; WATCH=0
  COMMON="wandb_tags=[smoke]"
fi

ORDER=(base
       rw_no_dpath rw_no_unreach rw_no_clear rw_no_refuse rw_no_alloc rw_alloc03 rw_success
       rw_no_clear_dpath rw_no_clear_alloc rw_no_dpath_alloc rw_no_clear_dpath_alloc
       ppo_ent0 rw_refuse_ref300 rw_route_soft
       obs_no_budget obs_no_admit obs_no_prices
       vf_real_only
       guard_off
       noise_dn1 noise_pn1 noise_dn1pn1
       perturb perturb_refuse300
       base_s2 rw_success_only obs_no_values obs_no_levels obs_budget_only
       curr_no_stage1 curr_no_stage2 curr_stage3_only)
declare -A GUARD REWARD TRAIN EVAL SEEDA STAGESEL
for a in "${ORDER[@]}"; do GUARD[$a]=on; REWARD[$a]=guard_admit; TRAIN[$a]=""; EVAL[$a]=""; SEEDA[$a]=1; STAGESEL[$a]=""; done
# curriculum: the stages an arm keeps (indices into the stage arrays; empty keeps
# all). Stage targets are absolute episode counts, so a dropped stage is taken
# over by the next one and the total training stays the same.
STAGESEL[curr_no_stage1]="1 2"
STAGESEL[curr_no_stage2]="0 2"
STAGESEL[curr_stage3_only]="2"
# the base recipe with a second seed, to measure the spread between runs
SEEDA[base_s2]=2
# navigation success as the only reward, every map term off
TRAIN[rw_success_only]="w_success=1 w_dpath=0 w_unreach=0 w_unreach_recov=0 w_clear=0 w_refuse=0 w_score_alloc=0"
# reward
TRAIN[rw_no_dpath]="w_dpath=0"
TRAIN[rw_no_unreach]="w_unreach=0 w_unreach_recov=0"
TRAIN[rw_no_clear]="w_clear=0"
TRAIN[rw_no_refuse]="w_refuse=0"
TRAIN[rw_no_alloc]="w_score_alloc=0"
TRAIN[rw_alloc03]="w_score_alloc=0.3"
TRAIN[rw_success]="w_success=1"
TRAIN[rw_no_clear_dpath]="w_clear=0 w_dpath=0"
TRAIN[rw_no_clear_alloc]="w_clear=0 w_score_alloc=0"
TRAIN[rw_no_dpath_alloc]="w_dpath=0 w_score_alloc=0"
TRAIN[rw_no_clear_dpath_alloc]="w_clear=0 w_dpath=0 w_score_alloc=0"
# PPO and reward settings that may stop the late decline. The entropy weight
# is set when stage 1 builds the model and every resume keeps it.
TRAIN[ppo_ent0]="c_ent=0"
TRAIN[rw_refuse_ref300]="refuse_ref=300"
TRAIN[rw_route_soft]="w_unreach=0.1 w_unreach_recov=0.5"
# observations
TRAIN[obs_no_budget]="axes_obs_mask=[budget_norm]"
TRAIN[obs_no_admit]="axes_obs_mask=[refuse_ema,admit_rate_norm,splits_refused]"
TRAIN[obs_no_prices]="axes_obs_mask=[merge_gain_q10,merge_gain_q25,merge_gain_q50,merge_gain_q100,split_cost_q10,split_cost_q25,split_cost_q50]"
TRAIN[obs_no_values]="axes_obs_mask=[k_norm,frac_on_path,value_p5,value_p10,value_p25,value_p50,value_p75,value_p90,value_p95]"
TRAIN[obs_no_levels]="axes_obs_mask=[frac_fine,frac_med,frac_coarse]"
# everything but the budget masked: the policy can only learn fractions per budget
TRAIN[obs_budget_only]="axes_obs_mask=[f,refuse_ema,admit_rate_norm,splits_refused,k_norm,frac_on_path,value_p5,value_p10,value_p25,value_p50,value_p75,value_p90,value_p95,frac_fine,frac_med,frac_coarse,merge_gain_q10,merge_gain_q25,merge_gain_q50,merge_gain_q100,split_cost_q10,split_cost_q25,split_cost_q50]"
for a in obs_no_budget obs_no_admit obs_no_prices obs_no_values obs_no_levels obs_budget_only; do EVAL[$a]=${TRAIN[$a]}; done
# value field, trained and evaluated with the real route only
TRAIN[vf_real_only]="value_field_optimistic=false"; EVAL[vf_real_only]=${TRAIN[vf_real_only]}
# guard off during training; evaluated with the guard on, like every other run
GUARD[guard_off]=off; TRAIN[guard_off]="guard_admit=false"
# sensor noise, trained and evaluated with it
TRAIN[noise_dn1]="depth_noise_mult=1"
TRAIN[noise_pn1]="pose_noise_xy=0.02 pose_noise_th=0.005"
TRAIN[noise_dn1pn1]="depth_noise_mult=1 pose_noise_xy=0.02 pose_noise_th=0.005"
for a in noise_dn1 noise_pn1 noise_dn1pn1; do EVAL[$a]=${TRAIN[$a]}; done
# start perturbation, training only
TRAIN[perturb]="start_perturb_radius_m=2.5"
# start perturbation together with the refusal reference of rw_refuse_ref300
TRAIN[perturb_refuse300]="start_perturb_radius_m=2.5 refuse_ref=300"

ARMS=("$@"); (( ${#ARMS[@]} )) || { echo "name the arms to launch (known: ${ORDER[*]})" >&2; exit 1; }
for a in "${ARMS[@]}"; do
  [[ -n "${GUARD[$a]:-}" ]] || { echo "unknown arm '$a' (known: ${ORDER[*]})" >&2; exit 1; }
done

# the stage overrides with every key the arm sets replaced by the arm's value
merge() {
  local stage="$1" arm="$2" out="" o
  for o in $stage; do
    [[ " $arm " == *" ${o%%=*}="* ]] || out+="$o "
  done
  echo "$out$arm"
}

run() { if (( DRY_RUN )); then echo "  $*" >&2; echo 0; else "$@"; fi; }
TSV=cluster/logs/staged_jobs.tsv
[[ -f $TSV ]] || printf 'date\tarm\ttag\taccount\ttrain_job\tchain_job\n' > "$TSV"
touch "$SPECS"

for a in "${ARMS[@]}"; do
  tag="${PREFIX}${a}"
  if ls -d "$SHARP_RUNS/rl_train/$tag" >/dev/null 2>&1 && (( ! DRY_RUN )); then
    echo "run directory for $tag exists already, skipping it (move it away to relaunch)" >&2; continue
  fi
  plan=cluster/logs/staged/$tag.stages
  lines=""
  last=$(( ${#STAGE_EPS[@]} - 1 ))
  sel="${STAGESEL[$a]}"
  (( EXTEND )) && [[ -n "$sel" ]] && sel+=" 3"
  for s in ${sel:-$(seq 0 $last)}; do
    lines+="${STAGE_EPS[$s]}	${STAGE_BUDGETS[$s]}	${STAGE_IDX[$s]}	$(merge "${STAGE_OVR[$s]}" "$COMMON ${TRAIN[$a]}")"$'\n'
  done
  if (( DRY_RUN )); then
    printf '%s' "$lines" | sed "s/^/  plan $tag: /" >&2
  else
    printf '%s' "$lines" > "$plan"
    grep -v "^${tag}	" "$SPECS" > "$SPECS.tmp" || true
    printf '%s\t%s\t%s\t%s\n' "$tag" "$((STAGE_EPS[last] * 500))" 0 "${EVAL[$a]}" >> "$SPECS.tmp"
    (( SMOKE )) || mv "$SPECS.tmp" "$SPECS"
    rm -f "$SPECS.tmp"
  fi
  IFS=$'\t' read -r eps budgets idx ovr <<< "$(head -1 <<< "$lines")"
  echo "== $a  (tag $tag, stages ${sel:-all}, seed ${SEEDA[$a]}, guard ${GUARD[$a]}, base: ${BASE_OVR:-none}, arm: ${TRAIN[$a]:-none}, eval: ${EVAL[$a]:-none}, account $TRAIN_ACCOUNT)"
  # shellcheck disable=SC2086  # the override string is a word list on purpose
  j=$(GUARD="${GUARD[$a]}" REWARD="${REWARD[$a]}" DATASET_SPLIT=train SEED="${SEEDA[$a]}" TRAIN_EPISODE_INDICES="$idx" \
      EXP_TAG="$tag" BUDGET_CHOICES="$budgets" NUM_EPS="$eps" CKPT_FREQ="$CKPT_FREQ" \
      run sbatch --parsable ${TRAIN_ACCOUNT:+--account="$TRAIN_ACCOUNT"} ${TRAIN_QOS:+--hold} --mem-per-cpu=8G --time="$TIME" \
        cluster/rl_train_two_axes.sbatch $ovr | grep -o '^[0-9]*')
  [[ -n "$j" ]] || { echo "  training sbatch failed for $a" >&2; continue; }
  # the submit plugin picks the QoS itself and ignores --qos; an update on the held job sticks
  if [[ -n "$TRAIN_QOS" ]] && (( ! DRY_RUN )); then
    scontrol update JobId="$j" QOS="$TRAIN_QOS" 2>/dev/null || true
    scontrol release "$j"
  fi
  c=$(TRAIN_JOB="$j" HOP=0 MAX_HOPS="$MAX_HOPS" TRAIN_TIME="$TIME" \
      run sbatch --parsable ${TRAIN_ACCOUNT:+--account="$TRAIN_ACCOUNT"} --dependency=afterany:"$j" cluster/resume_chain.sbatch | grep -o '^[0-9]*')
  echo "  train $j  chain $c"
  (( DRY_RUN )) || printf '%s\t%s\t%s\t%s\t%s\t%s\n' "$(date '+%F %T')" "$a" "$tag" "$TRAIN_ACCOUNT" "$j" "$c" >> "$TSV"
done

# One CPU job watches every staged run in the spec file, separate from the
# watcher of the abl_* runs. A running one is replaced, so a new arm is picked up.
if (( WATCH && ! DRY_RUN )); then
  old=$(squeue -u "$USER" -h -n "$WATCH_NAME" -o %i)
  [[ -n "$old" ]] && { echo "replacing watcher job(s) $old"; scancel $old; }
  w=$(sbatch --parsable --job-name="$WATCH_NAME" --output=cluster/logs/${WATCH_NAME}_%j.log ${EVAL_ACCOUNT:+--account="$EVAL_ACCOUNT"} \
        --cpus-per-task=1 --mem-per-cpu=2G --time=120:00:00 \
        --wrap="cd $PWD && EVAL_EVERY=$EVAL_EVERY STALL_H=${STALL_H:-240} SETS=$(printf %q "$EVAL_SETS") BUDGETS=$(printf %q "$EVAL_BUDGETS") EVAL_ACCOUNT=$EVAL_ACCOUNT WATCH_NAME=$WATCH_NAME WATCH_ACCOUNT=$EVAL_ACCOUNT bash cluster/ckpt_eval_watch_many.sh $SPECS")
  echo "watcher job $w for $(wc -l < "$SPECS") runs"
fi
