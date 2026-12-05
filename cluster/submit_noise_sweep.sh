#!/bin/bash
# Measurement-noise evaluation: the policy (and the budget cut) evaluated
# zero-shot under depth noise and odometry drift, point goal (arrival ends the
# episode, no STOP), 500 steps, no videos. One cluster/rl_eval_two_axes.sbatch
# array per (noise level, set chunk), one task per (arm, budget).
#
#   depth  depth_noise_mult               habitat-sim RedwoodDepthNoiseModel
#   pose   pose_noise_xy / pose_noise_th  drifting odometry in PEANUT_Agent
#                                          (scoring stays ground truth)
#   slam   pose_source=slam               pose from cuVSLAM on the RGB-D stream
#                                          (sharp/slam, README "SLAM pose"; needs the
#                                          env of cluster/install_slam_env.sh)
#   act    actuation_noise_mult           habitat-sim PyRobot noisy actuation
#                                          (LoCoBot, proportional controller)
# The slam and act levels are not in the default LEVELS.
#
# Results: $SHARP_RUNS/eval_two_axes/noise_<level>_<set chunk>/<arm>/mem<N>mb.csv
#
# Usage (from any checkout; runs on the submitting user's scratch):
#   bash cluster/submit_noise_sweep.sh                          # 6 noise levels, policy and budget cut,
#                                                               # 5 budgets, HM3D test + MP3D + Gibson
#   LEVELS="clean dn1" ARMS=0 BUDGETS_MB="2 8" SETS=mp3d45 bash cluster/submit_noise_sweep.sh
#   DRY_RUN=1 bash cluster/submit_noise_sweep.sh               # print, submit nothing
# TAG=v2 names the results noise_<level>_<set>v2..., next to an earlier round.
# Hydra overrides for every task go in OVERRIDES="...". The budget cut (arm 2)
# runs at its single parameter of cluster/baselines_best_params.tsv.
set -euo pipefail
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)" || exit 1

declare -A NOISE=(
  [clean]=""
  [dn1]="depth_noise_mult=1"
  [dn2]="depth_noise_mult=2"
  [dn4]="depth_noise_mult=4"
  [pn1]="pose_noise_xy=0.02 pose_noise_th=0.005"
  [pn2]="pose_noise_xy=0.05 pose_noise_th=0.01"
  [pn3]="pose_noise_xy=0.10 pose_noise_th=0.02"
  [dn1pn1]="depth_noise_mult=1 pose_noise_xy=0.02 pose_noise_th=0.005"
  # oracle: ground-truth pose through the SLAM plumbing, must reproduce clean.
  # slam: cuVSLAM, only gross jumps rejected. slamgate: its pose also checked
  # against the commanded motion (0.05 m, 3 deg); valid without actuation noise only.
  [oracle]="pose_source=slam slam_backend=oracle"
  [slam]="pose_source=slam slam_gate_m=0.5 slam_gate_deg=20"
  [slamgate]="pose_source=slam slam_gate_m=0.05 slam_gate_deg=3"
  # an05: the Habitat 2020 PointNav challenge actuation noise, ground-truth pose.
  [an05]="actuation_noise_mult=0.5"
  [an05slam]="actuation_noise_mult=0.5 pose_source=slam slam_gate_m=0.5 slam_gate_deg=20"
  # slamdepth: slamgate, the SLAM's depth frames with range 0.1-10 m instead of the agent's 0.5-5 m.
  [slamdepth]="pose_source=slam slam_gate_m=0.05 slam_gate_deg=3 slam_depth_min=0.1 slam_depth_max=10"
)
# set name -> "<episode list file>|<chunks>|<hydra overrides>"
declare -A SET_DEF=(
  [htest84]="cluster/eval_episodes_hm3d_test84.txt|3|"
  [hval60]="cluster/eval_episodes_hm3d_val_sensitive60.txt|2|"
  [val20]="cluster/eval_episodes_val20_samefloor.txt|1|"
  [sens9]="cluster/eval_episodes_val_sensitive9.txt|1|"
  [mp3d45]="cluster/eval_episodes_mp3d_sensitive45.txt|2|habitat=mp3d dataset_split=val"
  [gib147]="cluster/eval_episodes_gibson_sensitive147.txt|3|habitat=gibson dataset_split=val"
)
LEVELS="${LEVELS:-dn1 dn2 dn4 pn1 pn2 pn3}"
SETS="${SETS:-htest84 mp3d45 gib147}"
ACCOUNT="${ACCOUNT:-${SBATCH_ACCOUNT:-}}"
# QOS_BASE (e.g. <account>/gpu): when set, each job is submitted held, moved to the QoS
# $QOS_BASE/4 (under 4 h) or $QOS_BASE/24 and then released. Needed on clusters whose submit
# plugin assigns a restrictive default QoS and ignores --qos. Empty keeps the default QoS.
QOS_BASE="${QOS_BASE:-}"
NICE="${NICE:-0}"
TIME="${TIME:-03:59:00}"
DRY_RUN="${DRY_RUN:-0}"
export CKPT_ON="${CKPT_ON:-$PWD/checkpoints/sharp_4.5M/policy.zip}"
export CKPT_OFF="$CKPT_ON"
export ARMS="${ARMS:-0 2}" BUDGETS_MB="${BUDGETS_MB:-1 2 4 8 64}"
export GOAL_MODE=point MAX_EP_LEN=500 VISUALIZE=0
[[ -f "$CKPT_ON" ]] || { echo "no checkpoint at $CKPT_ON" >&2; exit 1; }
BCUT=$(awk '$1=="bcut"{print $4; exit}' cluster/baselines_best_params.tsv)
N=$(( $(wc -w <<<"$ARMS") * $(wc -w <<<"$BUDGETS_MB") ))

chunk_episodes() {   # <list file> <n chunks> <chunk index> -> comma list
  local all per
  all=$(tr ',' '\n' < "$1" | grep -c .); per=$(( (all + $2 - 1) / $2 ))
  tr ',' '\n' < "$1" | grep . | sed -n "$(( $3 * per + 1 )),$(( ($3 + 1) * per ))p" | paste -sd,
}
for lvl in $LEVELS; do
  [[ -v NOISE[$lvl] ]] || { echo "unknown level $lvl" >&2; exit 1; }
  for s in $SETS; do
    [[ -v SET_DEF[$s] ]] || { echo "unknown set $s" >&2; exit 1; }
    IFS='|' read -r file nchunks ovr <<< "${SET_DEF[$s]}"
    for (( c = 0; c < nchunks; c++ )); do
      if (( nchunks == 1 )); then name=$s${TAG:-}; eps=$(tr -d '\n' < "$file"); else name=${s}${TAG:-}_c$c; eps=$(chunk_episodes "$file" "$nchunks" "$c"); fi
      stamp="noise_${lvl}_${name}"
      if (( DRY_RUN )); then echo "would submit $stamp: arms $ARMS, budgets $BUDGETS_MB, $N tasks [${NOISE[$lvl]} $ovr $BCUT]"; continue; fi
      set -f
      # shellcheck disable=SC2086
      j=$(EPISODE_INDICES="$eps" STAMP="$stamp" RUN_SUFFIX="_$stamp" \
          sbatch --parsable ${ACCOUNT:+--account="$ACCOUNT"} --hold --nice="$NICE" --array=0-$((N - 1)) --time="$TIME" \
            cluster/rl_eval_two_axes.sbatch visualize=0 ${NOISE[$lvl]} $ovr $BCUT ${OVERRIDES:-} | grep -o '^[0-9]*')
      set +f
      [[ -n "$j" ]] || { echo "sbatch failed for $stamp" >&2; continue; }
      if [[ -n "$QOS_BASE" ]]; then
        if (( 10#${TIME%%:*} < 4 )); then q=$QOS_BASE/4; else q=$QOS_BASE/24; fi
        scontrol update JobId="$j" QOS="$q" >/dev/null 2>&1 || true
      fi
      scontrol release "$j" >/dev/null 2>&1 || true
      printf '%s\t%s\t%s\n' "$(date '+%F %T')" "$stamp" "$j" >> cluster/logs/noise_sweep_jobs.tsv
      echo "$stamp: $N tasks -> job $j"
    done
  done
done
