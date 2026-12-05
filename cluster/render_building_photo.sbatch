#!/bin/bash
#SBATCH --job-name=bphoto
#SBATCH --output=cluster/logs/bphoto_%j.log
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=6G
#SBATCH --time=00:30:00
# Picture of a virtual building from above with the textures of its source scenes (scripts/render_building_photo.py).
#   NAME=hm5 SCENES=<dir with <scan>/<scan>.glb> sbatch cluster/render_building_photo.sbatch [extra arguments]
: "${SHARP_DATA:?set SHARP_DATA (see README.md, Setup)}"
: "${SHARP_RUNS:?set SHARP_RUNS (see README.md, Setup)}"
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
for c in "$(conda info --base 2>/dev/null)/etc/profile.d/conda.sh"; do
  [[ -f "$c" ]] && { source "$c"; break; }
done
conda activate "${CONDA_ENV:-sharp}"
D=$SHARP_DATA/data/vbuilding
O=$SHARP_RUNS/fig_large/photo
mkdir -p "$O"
python scripts/render_building_photo.py --report "$D/${NAME:-hm5}_report.json" --scenes-dir "${SCENES:-$D/src_hm3d}" \
  --out "$O/${NAME:-hm5}_photo" "$@"
