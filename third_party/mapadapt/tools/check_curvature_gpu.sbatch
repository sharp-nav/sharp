#!/bin/bash
#SBATCH --job-name=curv_gpu
#SBATCH --output=mapadapt_curv_gpu_%j.log
#SBATCH --gpus=1
#SBATCH --cpus-per-task=2
#SBATCH --mem-per-cpu=8G
#SBATCH --time=0:20:00
: "${MAPADAPT_ROOT:?set MAPADAPT_ROOT to the MAP-ADAPT build folder (third_party/mapadapt/README.md)}"
source "${CONDA_SH:-$(conda info --base)/etc/profile.d/conda.sh}"
conda activate "${CONDA_ENV:-sharp}"
D=$MAPADAPT_ROOT/demo_data/demo-dataset
python -I "$SLURM_SUBMIT_DIR"/third_party/mapadapt/tools/check_curvature_gpu.py $D/collection1 0,500,1200
python -I "$SLURM_SUBMIT_DIR"/third_party/mapadapt/tools/check_curvature_gpu.py $D/collection2 300
