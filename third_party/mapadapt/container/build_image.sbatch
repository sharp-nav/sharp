#!/bin/bash
#SBATCH --job-name=noetic_img
#SBATCH --output=mapadapt_build_image_%j.log
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=4G
#SBATCH --tmp=20G
#SBATCH --time=1:00:00
# Submit from the repository root.
set -euo pipefail
: "${MAPADAPT_ROOT:?set MAPADAPT_ROOT to the MAP-ADAPT build folder (third_party/mapadapt/README.md)}"
module load eth_proxy 2>/dev/null || true
export APPTAINER_TMPDIR=$TMPDIR
export APPTAINER_CACHEDIR=$MAPADAPT_ROOT/apptainer_cache
mkdir -p $APPTAINER_CACHEDIR
cd "${SLURM_SUBMIT_DIR:-$PWD}/third_party/mapadapt/container"
apptainer build --fakeroot --ignore-fakeroot-command "$MAPADAPT_ROOT/noetic.sif" noetic.def
ls -lh "$MAPADAPT_ROOT/noetic.sif"
