#!/bin/bash
#SBATCH --job-name=mapadapt_demo
#SBATCH --output=mapadapt_run_demo_%A_%a.log
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=16G
#SBATCH --time=6:00:00
# Runs MAP-ADAPT headless on one HSSD demo collection with one configuration.
# Usage: sbatch --array=0-N run_demo.sbatch   (the array index picks a row of CONFIGS)
set -euo pipefail
: "${MAPADAPT_ROOT:?set MAPADAPT_ROOT to the MAP-ADAPT build folder (third_party/mapadapt/README.md)}"
SIF=$MAPADAPT_ROOT/noetic.sif
WS=$MAPADAPT_ROOT/catkin_ws
DATA=$MAPADAPT_ROOT/demo_data/demo-dataset
OUT=$MAPADAPT_ROOT/demo_out
# collection  adaptive  sem_prob  geo  voxel_size  pub_rate
CONFIGS=(
  "collection1 true  true  true  0.08 20"
  "collection2 true  true  true  0.08 20"
  "collection1 true  true  false 0.08 20"
  "collection2 true  true  false 0.08 20"
  "collection1 false true  false 0.08 20"
  "collection2 false true  false 0.08 20"
  "collection1 false true  false 0.04 10"
  "collection2 false true  false 0.04 10"
  "collection1 false true  false 0.02 5"
  "collection2 false true  false 0.02 5"
)
read -r COLL ADAPT SEMP GEO VS RATE <<< "${CONFIGS[${SLURM_ARRAY_TASK_ID:-0}]}"
echo "config: $COLL adaptive=$ADAPT sem_prob=$SEMP geo=$GEO voxel=$VS rate=$RATE"
mkdir -p $OUT/$COLL
PORT=$((11311 + RANDOM % 20000))
export ROS_MASTER_URI=http://localhost:$PORT
# ROS files on a path the container sees ($TMPDIR is not mounted inside it)
RD=$MAPADAPT_ROOT/ros/${SLURM_ARRAY_JOB_ID:-0}_${SLURM_ARRAY_TASK_ID:-0}
mkdir -p $RD/home $RD/log
export ROS_HOME=$RD/home ROS_LOG_DIR=$RD/log
/usr/bin/time -v apptainer exec --bind "$MAPADAPT_ROOT" --bind $WS:/ws $SIF bash -c "
  source /opt/ros/noetic/setup.bash
  source /ws/devel/setup.bash
  roslaunch -p $PORT map_adapt_ros run_hssd.launch \
      adaptive_mapping:=$ADAPT load_semantic_probability:=$SEMP \
      load_geo_complexity:=$GEO voxel_size:=$VS truncation_distance:=0.2 \
      pc_pub_rate:=$RATE use_gt_semantic:=false collection_name:=$COLL \
      data_dir:=$DATA/$COLL/ output_dir:=$OUT/
"
ls -la $OUT/$COLL
