#!/bin/bash
#SBATCH --job-name=mapadapt_build
#SBATCH --output=mapadapt_build_ws_%j.log
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=3G
#SBATCH --time=1:30:00
# Compiles the MAP-ADAPT catkin workspace inside the ROS Noetic image.
# Submit from the repository root.
set -euo pipefail
: "${MAPADAPT_ROOT:?set MAPADAPT_ROOT to the MAP-ADAPT build folder (third_party/mapadapt/README.md)}"
module load eth_proxy 2>/dev/null || true
SIF=$MAPADAPT_ROOT/noetic.sif
WS=$MAPADAPT_ROOT/catkin_ws
# The workspace is mounted at /ws: a .catkin_tools folder in a parent directory
# would otherwise make catkin take that directory as the enclosing workspace.
apptainer exec --bind "$MAPADAPT_ROOT" --bind $WS:/ws $SIF bash -c "
  set -e
  source /opt/ros/noetic/setup.bash
  cd /ws
  [ -f .catkin_tools/profiles/default/config.yaml ] || catkin init
  catkin config --extend /opt/ros/noetic --merge-devel \
      --cmake-args -DCMAKE_BUILD_TYPE=Release -DCATKIN_ENABLE_TESTING=ON
  catkin build map_adapt_ros -j8 --no-status --summarize
"
ls -la $WS/devel/lib/map_adapt_ros/
# Python binding for the navigation pipeline: built from a copy of binding/
mkdir -p "$MAPADAPT_ROOT/mapadapt_py/build"
cp "${SLURM_SUBMIT_DIR:-$PWD}"/third_party/mapadapt/binding/* "$MAPADAPT_ROOT/mapadapt_py/"
apptainer exec --bind "$MAPADAPT_ROOT" $SIF bash -c "
  set -e
  cd $MAPADAPT_ROOT/mapadapt_py/build
  cmake .. -DPYTHON_EXECUTABLE=/usr/bin/python3 && make -j8
  ldd mapadapt_py*.so
"
