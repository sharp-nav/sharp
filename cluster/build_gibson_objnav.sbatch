#!/bin/bash
#SBATCH --job-name=gibson_objnav_build
#SBATCH --output=cluster/logs/build_gibson_objnav_%j.log
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=4G
#SBATCH --time=01:00:00
# Builds the Gibson object-goal set (configs/habitat/gibson_objnav.yaml) and a
# contact sheet of its goals (cluster/logs/gibson_goal_check.png). A GPU is
# needed for the visibility test of the view points. Inputs under $SHARP_DATA/data/:
#   objectnav_gibson_v1.1/      Semantic Exploration's objectnav_gibson_v1.1.zip, unzipped
#   gibson_objnav_scenes/gibson/{Collierville,Corozal,Darden,Markleeville,Wiconisco}.{glb,navmesh}
#                               from gibson_habitat_trainval.zip (Gibson license)
# Output: $SHARP_DATA/data/objectnav_gibson_semexp/ (val/val.json.gz, val/content/, BUILD_REPORT.txt)
#   sbatch cluster/build_gibson_objnav.sbatch
: "${SHARP_DATA:?set SHARP_DATA (see README.md, Setup)}"
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
for c in "$(conda info --base 2>/dev/null)/etc/profile.d/conda.sh"; do
  [[ -f "$c" ]] && { source "$c"; break; }
done
conda activate "${CONDA_ENV:-sharp}"
D=$SHARP_DATA/data
python scripts/build_gibson_objnav.py --semexp $D/objectnav_gibson_v1.1/objectnav/gibson/v1.1 \
  --scenes $D/gibson_objnav_scenes --out $D/objectnav_gibson_semexp
python scripts/render_gibson_goal_check.py --data $D/objectnav_gibson_semexp \
  --scenes $D/gibson_objnav_scenes --out cluster/logs/gibson_goal_check.png
