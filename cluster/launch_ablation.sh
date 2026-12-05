#!/bin/bash
# Launch the training ablation: one base run and sixteen arms that each change
# one thing in the base recipe. Every arm gets
#   - a training job (two_axes, 10 workers on 2 GPUs, 120 h, 4M steps),
#   - a chain of resume jobs (cluster/resume_chain.sbatch) queued behind it, so
#     the run continues in place past the time limit until 4M steps,
#   - a line in cluster/logs/ablation_eval_specs.tsv, from which one CPU job
#     (cluster/ckpt_eval_watch_many.sh) watches every run and evaluates the
#     first checkpoint past every EVAL_EVERY steps on the full sets (val20,
#     sens9, mp3d45, gib147) at the ablation budgets.
# Run directories: $SHARP_RUNS/rl_train/abl_<arm>/<stamp>/
# Eval results:    $SHARP_RUNS/eval_two_axes/ckpt_eval_abl_<arm>_<steps>_<set>/
# Job ids:         cluster/logs/ablation_jobs.tsv
#
#   bash cluster/launch_ablation.sh              # every arm
#   bash cluster/launch_ablation.sh base rw_no_dpath   # a subset
#   DRY_RUN=1 bash cluster/launch_ablation.sh    # print the commands only
#   SPECS_ONLY=1 bash cluster/launch_ablation.sh # only (re)write the eval spec lines
#   WATCH=0 ...                                  # do not (re)submit the watcher job
set -uo pipefail
set -f   # no globbing: Hydra list overrides look like [a,b]
cd "${SHARP_REPO:-${SLURM_SUBMIT_DIR:-$PWD}}" || exit 1
mkdir -p cluster/logs
DRY_RUN="${DRY_RUN:-0}"
SPECS_ONLY="${SPECS_ONLY:-0}"
WATCH="${WATCH:-1}"
# Slurm account of the training jobs and their resumes (the per-user memory
# cap of the 120 h class is per account)
export TRAIN_ACCOUNT="${TRAIN_ACCOUNT:-${SBATCH_ACCOUNT:-}}"
# QoS of the training jobs; empty leaves the choice to Slurm
export TRAIN_QOS="${TRAIN_QOS:-}"
EVAL_EVERY="${EVAL_EVERY:-500000}"
EVAL_SETS="${EVAL_SETS:-val20 sens9 mp3d45 gib147}"
EVAL_BUDGETS="${EVAL_BUDGETS:-1 2 3 4 6 8 64}"
NUM_EPS="${NUM_EPS:-8000}"            # 8000 episodes x 500 steps = 4M steps
BUDGET_CHOICES="[1e6,2e6,3e6,4e6,5e6,6e6,8e6,16e6,32e6,64e6]"
TRAIN_IDX="$(cat cluster/train_episodes_mix17.txt)"
PREFIX="${PREFIX:-abl_}"
# Overrides every arm shares. The allocation weight is 0.1 as in every mixed run.
COMMON="w_score_alloc=0.1 wandb_tags=[ablation] ${COMMON_EXTRA:-}"

ORDER=(base
       rw_no_dpath rw_no_unreach rw_no_clear rw_no_refuse rw_no_alloc rw_alloc03 rw_success
       rw_no_clear_dpath rw_no_clear_alloc rw_no_dpath_alloc rw_no_clear_dpath_alloc
       ppo_ent0 rw_refuse_ref300 ppo_ent0_refuse300
       budgets_low rw_route_soft ppo_lr_decay
       cmb_budgets_refuse300 cmb_budgets_refuse300_ent0 cmb_budgets_refuse300_ent0_lrdecay rw_refuse300_route_soft
       obs_no_budget obs_no_admit obs_no_prices
       vf_real_only
       guard_off
       noise_dn1 noise_pn1 noise_dn1pn1
       perturb)
declare -A GUARD REWARD TRAIN EVAL ARM
for a in "${ORDER[@]}"; do GUARD[$a]=on; REWARD[$a]=guard_admit; TRAIN[$a]=""; EVAL[$a]=""; ARM[$a]=0; done
# reward
TRAIN[rw_no_dpath]="w_dpath=0"
TRAIN[rw_no_unreach]="w_unreach=0 w_unreach_recov=0"
TRAIN[rw_no_clear]="w_clear=0"
TRAIN[rw_no_refuse]="w_refuse=0"
TRAIN[rw_no_alloc]="w_score_alloc=0"
TRAIN[rw_alloc03]="w_score_alloc=0.3"
TRAIN[rw_success]="w_success=1"
# two or three of the removals together
TRAIN[rw_no_clear_dpath]="w_clear=0 w_dpath=0"
TRAIN[rw_no_clear_alloc]="w_clear=0 w_score_alloc=0"
TRAIN[rw_no_dpath_alloc]="w_dpath=0 w_score_alloc=0"
TRAIN[rw_no_clear_dpath_alloc]="w_clear=0 w_dpath=0 w_score_alloc=0"
# no entropy bonus; refusal term that saturates at three times the reference
TRAIN[ppo_ent0]="c_ent=0"
TRAIN[rw_refuse_ref300]="refuse_ref=300"
TRAIN[ppo_ent0_refuse300]="c_ent=0 refuse_ref=300"
# budgets drawn with twice the weight at 2 to 8 MB; route penalties at a fifth;
# learning rate falling to zero over the run
TRAIN[budgets_low]="budget_choices_bytes=[1e6,2e6,2e6,3e6,3e6,4e6,4e6,6e6,6e6,8e6,8e6,16e6,32e6,64e6]"
TRAIN[rw_route_soft]="w_unreach=0.1 w_unreach_recov=0.5"
TRAIN[ppo_lr_decay]="rl_lr_decay=true"
# the recipe grown one change at a time, and the pair of reward changes
TRAIN[cmb_budgets_refuse300]="${TRAIN[budgets_low]} refuse_ref=300"
TRAIN[cmb_budgets_refuse300_ent0]="${TRAIN[budgets_low]} refuse_ref=300 c_ent=0"
TRAIN[cmb_budgets_refuse300_ent0_lrdecay]="${TRAIN[budgets_low]} refuse_ref=300 c_ent=0 rl_lr_decay=true"
TRAIN[rw_refuse300_route_soft]="refuse_ref=300 w_unreach=0.1 w_unreach_recov=0.5"
# observation entries zeroed (training and evaluation)
TRAIN[obs_no_budget]="axes_obs_mask=[budget_norm]"
TRAIN[obs_no_admit]="axes_obs_mask=[refuse_ema,admit_rate_norm,splits_refused]"
TRAIN[obs_no_prices]="axes_obs_mask=[merge_gain_q10,merge_gain_q25,merge_gain_q50,merge_gain_q100,split_cost_q10,split_cost_q25,split_cost_q50]"
for a in obs_no_budget obs_no_admit obs_no_prices; do EVAL[$a]=${TRAIN[$a]}; done
# value field from the real route only
TRAIN[vf_real_only]="value_field_optimistic=false"; EVAL[vf_real_only]=${TRAIN[vf_real_only]}
# admission guard off: the base reward, with the map no longer holding the
# budget during training; evaluated with the guard on, like every other arm
GUARD[guard_off]=off; REWARD[guard_off]=guard_admit; TRAIN[guard_off]="guard_admit=false"
# sensor noise, evaluated under the same noise
TRAIN[noise_dn1]="depth_noise_mult=1"
TRAIN[noise_pn1]="pose_noise_xy=0.02 pose_noise_th=0.005"
TRAIN[noise_dn1pn1]="depth_noise_mult=1 pose_noise_xy=0.02 pose_noise_th=0.005"
for a in noise_dn1 noise_pn1 noise_dn1pn1; do EVAL[$a]=${TRAIN[$a]}; done
# start perturbation, evaluated from the stored starts
TRAIN[perturb]="start_perturb_radius_m=2.5"

ARMS=("$@"); (( ${#ARMS[@]} )) || ARMS=("${ORDER[@]}")
for a in "${ARMS[@]}"; do
  [[ -n "${GUARD[$a]:-}" ]] || { echo "unknown arm '$a' (known: ${ORDER[*]})" >&2; exit 1; }
done

run() { if (( DRY_RUN )); then echo "  $*" >&2; echo 0; else "$@"; fi; }
TSV=cluster/logs/ablation_jobs.tsv
[[ -f $TSV ]] || printf 'date\tarm\ttag\ttrain_job\tchain_job\n' > "$TSV"
SPECS=cluster/logs/ablation_eval_specs.tsv
touch "$SPECS"

for a in "${ARMS[@]}"; do
  tag="${PREFIX}${a}"
  # the eval spec line of this arm (replaces an older line for the same tag)
  if (( ! DRY_RUN )); then
    grep -v "^${tag}	" "$SPECS" > "$SPECS.tmp" || true
    printf '%s\t%s\t%s\t%s\n' "$tag" "$((NUM_EPS * 500))" "${ARM[$a]}" "${EVAL[$a]}" >> "$SPECS.tmp"
    mv "$SPECS.tmp" "$SPECS"
  fi
  (( SPECS_ONLY )) && continue
  echo "== $a  (tag $tag, guard ${GUARD[$a]}, reward ${REWARD[$a]}, train: ${TRAIN[$a]:-none}, eval: ${EVAL[$a]:-none}, arm ${ARM[$a]})"
  # shellcheck disable=SC2086  # the override strings are word lists on purpose
  j=$(GUARD="${GUARD[$a]}" REWARD="${REWARD[$a]}" DATASET_SPLIT=train SEED=1 TRAIN_EPISODE_INDICES="$TRAIN_IDX" \
      EXP_TAG="$tag" BUDGET_CHOICES="$BUDGET_CHOICES" NUM_EPS="$NUM_EPS" \
      run sbatch --parsable ${TRAIN_ACCOUNT:+--account="$TRAIN_ACCOUNT"} ${TRAIN_QOS:+--hold} --mem-per-cpu=8G --time=120:00:00 \
        cluster/rl_train_two_axes.sbatch $COMMON ${TRAIN[$a]} | grep -o '^[0-9]*')
  [[ -n "$j" ]] || { echo "  training sbatch failed for $a" >&2; continue; }
  # the submit plugin picks the QoS itself and ignores --qos; an update on the held job sticks
  # (it prints "Access/permission denied" and applies the change all the same)
  if [[ -n "$TRAIN_QOS" ]] && (( ! DRY_RUN )); then
    scontrol update JobId="$j" QOS="$TRAIN_QOS" 2>/dev/null || true
    scontrol release "$j"
  fi
  c=$(TRAIN_JOB="$j" HOP=0 run sbatch --parsable --dependency=afterany:"$j" cluster/resume_chain.sbatch | grep -o '^[0-9]*')
  echo "  train $j  chain $c"
  (( DRY_RUN )) || printf '%s\t%s\t%s\t%s\t%s\n' "$(date '+%F %T')" "$a" "$tag" "$j" "$c" >> "$TSV"
done

# One CPU job watches every run in the spec file. A running watcher job is
# replaced, so a newly launched arm is picked up.
if (( WATCH && ! DRY_RUN )); then
  old=$(squeue -u "$USER" -h -n ckpt_eval_many -o %i)
  [[ -n "$old" ]] && { echo "replacing watcher job(s) $old"; scancel $old; }
  w=$(sbatch --parsable --job-name=ckpt_eval_many --output=cluster/logs/ckpt_eval_many_%j.log ${SBATCH_ACCOUNT:+--account="$SBATCH_ACCOUNT"} \
        --cpus-per-task=1 --mem-per-cpu=2G --time=120:00:00 \
        --wrap="cd $PWD && EVAL_EVERY=$EVAL_EVERY STALL_H=${STALL_H:-240} SETS=$(printf %q "$EVAL_SETS") BUDGETS=$(printf %q "$EVAL_BUDGETS") bash cluster/ckpt_eval_watch_many.sh $SPECS")
  echo "watcher job $w for $(wc -l < "$SPECS") runs"
fi
