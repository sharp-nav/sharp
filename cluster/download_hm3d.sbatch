#!/bin/bash
#SBATCH --job-name=hm3d_download
#SBATCH --output=cluster/logs/hm3d_download_%j.log
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=4G
#SBATCH --time=12:00:00

# One-off: stage HM3D scene meshes for one split. The episode JSONs
# (objectgoal_hm3d/<split>/) ship separately from the meshes they name, so a
# split whose meshes are missing dies in Env() construction with
#   ESP_CHECK failed: Missing (at least) one of scene dataset attributes ...
#   for scene '.../hm3d/train/00744-1S7LAXRdDqK/1S7LAXRdDqK.basis.glb'
#
# No GPU: this only downloads and extracts.
#
# uids (habitat-sim 0.2.1, `--uids` takes a space-separated list):
#   hm3d_<split>_habitat  the .basis.glb meshes habitat actually loads — required
#   hm3d_<split>_configs  scene_dataset_config JSONs — small, keeps the dataset
#                         loadable by name rather than by raw glb path
# NOT pulled: hm3d_<split>_glb / hm3d_<split>_obj+mtl (raw source assets, far
# larger, unused by habitat) and hm3d_<split>_semantic_annots_v0.1 (this
# pipeline segments with MaskRCNN, not GT semantics — configs/habitat/rl.yaml
# has no SEMANTIC_SENSOR; add those uids if you ever set use_gt_seg=true).
# The bare `hm3d_<split>` alias would pull the semantics too.
#
# Usage:
#   # see the available uids (fast, no download, no credentials)
#   LIST_ONLY=true sbatch cluster/download_hm3d.sbatch
#
#   # download (credentials from https://matterport.com/habitat-matterport-3d-research-dataset
#   # — the Matterport API Token ID / Secret, not your account login)
#   MP_USER=<token-id> MP_PASS=<token-secret> sbatch cluster/download_hm3d.sbatch
#   SPLIT=val MP_USER=... MP_PASS=... sbatch cluster/download_hm3d.sbatch
#
#   # explicit uids (SPLIT still selects which directory gets verified):
#   SPLIT=val UIDS="hm3d_val_habitat" MP_USER=... MP_PASS=... \
#     sbatch cluster/download_hm3d.sbatch
#
# Pass the credentials as environment variables at submit time (as above), not
# by editing this file — it is checked into git.

: "${SHARP_DATA:?set SHARP_DATA (see README.md, Setup)}"
set -uo pipefail

LIST_ONLY="${LIST_ONLY:-false}"
SPLIT="${SPLIT:-train}"
UIDS="${UIDS:-hm3d_${SPLIT}_habitat hm3d_${SPLIT}_configs}"
# Must match SCENES_DIR in configs/habitat/{base,rl}.yaml minus the trailing
# scene_datasets/ — datasets_download appends that itself.
DATA_PATH="${DATA_PATH:-$SHARP_DATA/data/habitat-challenge-data/data}"

# Euler compute nodes have NO direct outbound internet — without this, curl dies
# with "Connection refused after 28 ms" on api.matterport.com. Only needed here;
# training/eval jobs never reach the network (W&B included, if offline).
module load eth_proxy || echo "  [warn] eth_proxy not available — download will fail on a compute node"

source "${CONDA_SH:-$(conda info --base)/etc/profile.d/conda.sh}"
conda activate "${CONDA_ENV:-sharp}"
cd "${SHARP_REPO:-${SLURM_SUBMIT_DIR:-$PWD}}"

export PYTHONUNBUFFERED=1

echo "=== submission ==="
echo "  LIST_ONLY=$LIST_ONLY  SPLIT=$SPLIT  UIDS=$UIDS"
echo "  DATA_PATH=$DATA_PATH"
echo "==================="

if [[ "$LIST_ONLY" == "true" ]]; then
  python -m habitat_sim.utils.datasets_download --list
  exit $?
fi

if [[ -z "${MP_USER:-}" || -z "${MP_PASS:-}" ]]; then
  echo "ERROR: set MP_USER and MP_PASS (Matterport HM3D credentials) at submit time." >&2
  exit 1
fi

df -h "$(dirname "$DATA_PATH")" || true

# $UIDS unquoted on purpose: --uids takes a space-separated list.
# Piped through sed because datasets_download builds a curl command with
# `--user <id>:<secret>` and prints it verbatim in any subprocess traceback —
# which puts the Matterport token in cleartext in this job's log.
python -m habitat_sim.utils.datasets_download \
    --username "$MP_USER" --password "$MP_PASS" \
    --uids $UIDS \
    --data-path "$DATA_PATH" 2>&1 \
  | sed -e "s|$MP_USER:$MP_PASS|<redacted>|g" -e "s|$MP_PASS|<redacted>|g"
STATUS=${PIPESTATUS[0]}

# Verify the layout habitat actually resolves against: SCENES_DIR points at
# scene_datasets/, and episodes name <NNNNN>-<SCENE>/<SCENE>.basis.glb under it.
# datasets_download sometimes nests one extra level, which fails identically to
# not having downloaded at all — catch it here rather than in a training job.
# This decides the exit status: datasets_download returns 0 even when it fails
# (e.g. "no datasource named ..."), so its own status proves nothing.
SCENES="$DATA_PATH/scene_datasets/hm3d/$SPLIT"
echo "=== verify: $SCENES ==="
N_GLB=$(ls -1 "$SCENES"/*/*.basis.glb 2>/dev/null | wc -l)
if [[ -d "$SCENES" && "$N_GLB" -gt 0 ]]; then
  echo "  scene dirs: $(ls -1 "$SCENES" | wc -l)"
  echo "  .basis.glb: $N_GLB"
  ls -1 "$SCENES" | head -3
else
  echo "  MISSING or empty — no .basis.glb under $SCENES."
  echo "  Check the log above: a wrong --uids prints 'no datasource named ...'"
  echo "  (run LIST_ONLY=true to see the uids this habitat-sim build exposes),"
  echo "  and a wrong extraction path just lands the files somewhere else."
  STATUS=1
fi

echo "=== DONE  split=$SPLIT  status=$STATUS ==="
exit $STATUS
