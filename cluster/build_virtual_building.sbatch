#!/bin/bash
#SBATCH --job-name=vbuilding_build
#SBATCH --output=cluster/logs/build_virtual_building_%j.log
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=6G
#SBATCH --time=02:00:00
# Builds the virtual building (configs/habitat/vbuilding.yaml): one large single-floor scene made of
# the largest storeys of the MP3D validation scans, its navmesh and its PointNav episodes.
# A GPU is needed because habitat_sim loads the scenes. Input: $SHARP_DATA/data/mp3d/<scan>/<scan>.glb.
# Output: $SHARP_DATA/data/vbuilding/ (mp3d/<name>/<name>.{glb,navmesh}, pointnav_<name>/val/val.json.gz,
# <name>_report.json with the config overrides, <name>_topdown.png).
#   NAME=vb01 NUM=6 COLS=3 sbatch cluster/build_virtual_building.sbatch [extra build arguments]
: "${SHARP_DATA:?set SHARP_DATA (see README.md, Setup)}"
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
for c in "$(conda info --base 2>/dev/null)/etc/profile.d/conda.sh"; do
  [[ -f "$c" ]] && { source "$c"; break; }
done
conda activate "${CONDA_ENV:-sharp}"
D=$SHARP_DATA/data
python scripts/build_virtual_building.py --scenes-dir $D/mp3d --out $D/vbuilding \
  --name "${NAME:-vb01}" --num "${NUM:-6}" --cols "${COLS:-3}" "$@"
