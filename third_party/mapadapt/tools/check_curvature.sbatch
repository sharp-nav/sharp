#!/bin/bash
#SBATCH --job-name=curv_check
#SBATCH --output=mapadapt_curv_check_%j.log
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=4G
#SBATCH --time=1:00:00
# Submit from the repository root, in a Python env with numpy and scipy (PY overrides the interpreter).
: "${MAPADAPT_ROOT:?set MAPADAPT_ROOT to the MAP-ADAPT build folder (third_party/mapadapt/README.md)}"
P="${PY:-python}"
D=$MAPADAPT_ROOT/demo_data/demo-dataset
$P -I "${SLURM_SUBMIT_DIR:-$PWD}"/third_party/mapadapt/tools/check_curvature.py $D/collection1 0,500,1200
$P -I "${SLURM_SUBMIT_DIR:-$PWD}"/third_party/mapadapt/tools/check_curvature.py $D/collection2 300
