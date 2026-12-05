# MAP-ADAPT as a mapper

MAP-ADAPT (Zheng et al., ECCV 2024, https://github.com/GradientSpaces/MAP-ADAPT) is a ROS1 package
built on a modified Voxblox TSDF. Our cluster has no ROS, so it is compiled inside a ROS Noetic Apptainer
image, and a small Python binding exposes its integrator to the navigation pipeline
(`sharp/agent/py_mapadapt/cpp_mapper.py`, selected with `mapper=mapadapt_cpp`).

This folder holds only our code: the binding (`binding/`), the container recipe and build scripts
(`container/`) and the curvature checks (`tools/`), under the licence of this repository. MAP-ADAPT
itself is not included; the build clones it from its repository, under its own licence.

Running an evaluation needs only the compiled binding: `cpp_mapper.py` loads it from the folder named
by `MAPADAPT_PY_DIR`.

The build scripts keep everything under one folder, `MAPADAPT_ROOT`, which you choose and export
before submitting them from the repository root.

| What | Path |
|---|---|
| catkin workspace (MAP-ADAPT and its dependencies) | `$MAPADAPT_ROOT/catkin_ws` |
| binding source and build | `$MAPADAPT_ROOT/mapadapt_py` (copy of `binding/`, made by `build_ws.sbatch`) |
| ROS Noetic image | `$MAPADAPT_ROOT/noetic.sif` |
| HSSD demo data | `$MAPADAPT_ROOT/demo_data/demo-dataset` |

## Build

1. Workspace: clone MAP-ADAPT into `catkin_ws/src`, then the repositories of its
   `dep_https.rosinstall` next to it, except `catkin_grpc` (optional for `protobuf_catkin`, and it needs
   `rsync`, which the image lacks). In `map_adapt_ros/CMakeLists.txt` replace
   `find_package(OpenCV 3.4.15 REQUIRED)` by `find_package(OpenCV REQUIRED)`; Noetic ships OpenCV 4.2.
2. Image: `sbatch container/build_image.sbatch`. The build needs
   `--fakeroot --ignore-fakeroot-command`, because the host `faked` needs a newer glibc than Ubuntu 20.04.
3. Workspace and binding: `sbatch container/build_ws.sbatch`. The workspace is mounted at `/ws` inside the
   container, since a `.catkin_tools` folder in a parent directory would otherwise be taken as the enclosing
   workspace. Testing stays enabled, which `eigen_checks` requires.
4. Libraries for the host: the binding links libraries that exist only in the image. Copy them next to the
   binding and point every library at its own folder:

   ```bash
   D=$MAPADAPT_ROOT/mapadapt_py/build/lib; mkdir -p $D
   apptainer exec --bind "$MAPADAPT_ROOT" "$MAPADAPT_ROOT/noetic.sif" bash -c \
     "for l in libglog.so.0 libprotobuf.so.17 libgflags.so.2.2 libunwind.so.8; do cp -L /lib/x86_64-linux-gnu/\$l $D/; done"
   cp $MAPADAPT_ROOT/catkin_ws/devel/lib/libvoxblox.so $D/
   pip install patchelf   # any Python env
   for f in $D/*.so*; do patchelf --set-rpath '$ORIGIN' $f; done
   patchelf --set-rpath '$ORIGIN/lib' $D/../mapadapt_py*.so
   ```

   Check in the `sharp` env: `python -c "import sys; sys.path.insert(0, '<build dir>'); import mapadapt_py"`.
5. Copy the build folder (the `.so` and `lib/`) to a place the evaluation jobs can read and set
   `MAPADAPT_PY_DIR` to it in the shell that submits them (`sbatch` passes the environment on).

## Reproduce the HSSD demo

`sbatch --array=0-9 container/run_demo.sbatch` runs the released launch file headless on the two demo
collections: adaptive with semantics and curvature, adaptive with semantics only, and fixed 8, 4 and 2 cm.
Each run writes the mesh and `*_time_memory.txt`, the memory and timing report of MAP-ADAPT, to
`$MAPADAPT_ROOT/demo_out/<collection>/`.

## Curvature

The curvature images of MAP-ADAPT are precomputed and their code is not released. `tools/check_curvature.py`
scores variants of the paper's definition against the shipped images; the one that reproduces them takes
the neighbours within 10 cm from the stride-2 cloud of the full frame. `tools/check_curvature_gpu.py` checks
the GPU version used in the pipeline against the same images and times it.

## Evaluation

Arm 16 of `cluster/rl_eval_two_axes.sbatch` (`mapadapt_nocap`) runs MAP-ADAPT without a cap. Arm 17
(`mapadapt_guard_on`) bounds the memory count of MAP-ADAPT (count a) by the episode budget. Close to the
budget the binding keeps a copy of the TSDF layer before each frame; if the frame pushes the count over
the budget, the copy is restored and the whole frame is refused. `bash cluster/launch_baselines.sh
mapadapt` builds one task per set chunk and budget for arm 17, plus the uncapped tasks of arm 16
(`MAPADAPT_NOCAP=0` skips them). The result CSVs add the three memory counts of `cpp_mapper.py`
(`mem_a_*`, `mem_b_*`, `mem_c_*`) and the refused frames (`frames_refused`), which `scripts/baselines_tex.py` reports in the
MAP-ADAPT table of `paper/baselines.tex`.

MAP-ADAPT receives the Mask R-CNN scores of every point, also in point-goal mode, since its resolution
follows the classes: our nine classes are labels 2 to 10 and label 1 is background (class to level
mapping at the top of `cpp_mapper.py`). A pixel without a detection gets label 0, the MAP-ADAPT code for
no semantic information (`mapadapt_undetected=none`, the default): the voxel keeps its geometry and the
curvature rule can still subdivide it. `mapadapt_undetected=background` gives such pixels label 1 with
probability 1. The point-goal MAP-ADAPT results of the paper use `background` and an earlier binding
that counted the capacity of the label vectors instead of their size; the size is what the MAP-ADAPT
server counts.

With an object goal the semantic channels of the 2D map are painted from the most likely label of every
surface voxel, the label the MAP-ADAPT mesher colours it with. With `protect_goal_class_admit=true` (part
of the object-goal flags of the launcher) a frame refused by the guard is integrated again with its
goal-class points alone, kept if they fit, and the CSV counts these frames in `frames_goal_admitted`.

## Running on another episode set

1. Write the episode indices, comma separated, to a file in `cluster/`. The indices point into the
   dataset of the task: the HM3D object-goal episodes (`configs/habitat/base.yaml`, used by the HM3D
   point-goal sets too) or the MP3D and Gibson point-goal episodes (`configs/habitat/mp3d.yaml`,
   `gibson.yaml`). Each job reads the data from `$SHARP_DATA/data`.
2. Add the set to `SET_DEF` in `cluster/launch_baselines.sh` as `[<name>]="<list file>|<chunks>"`. The
   name prefix selects the task and dataset in `set_overrides`: `objnav*` object goal on HM3D, `mp3d*` and
   `gib*` point goal on MP3D and Gibson, any other name point goal on HM3D. A MAP-ADAPT task of 14
   object-goal episodes took 80 minutes on average and up to 2 hours, so chunks of 14 episodes keep every
   job under the 4-hour limit of the `gpu/4` QoS.
3. Print the tasks, then submit:

   ```bash
   DRY_RUN=1 MODE=array SETS=<name> bash cluster/launch_baselines.sh mapadapt
   MODE=array ACCOUNT=<account> TIME=03:59:00 MAXPAR=400 NICE=0 GPUS=1 SETS=<name> \
     bash cluster/launch_baselines.sh mapadapt
   ```

   `BUDGETS` sets the budgets of arm 17 (default `1 2 3 4 5 6 8 16 32 64`); the uncapped arm 16 runs once
   per chunk and is filed under `mem64mb.csv`.
4. Results: `$SHARP_RUNS/eval_baselines/mapadapt/{cap,nocap}/<set>[_c<k>]/mapadapt_{guard_on,nocap}/mem<B>mb.csv`,
   one row per episode and a final `MEAN` row with an empty `ep_idx`. A task that fails or hits the
   time limit writes no CSV. The task table in `cluster/logs/` holds one line per array index, so the
   missing indices run again with `TASKS=$PWD/<table> sbatch --account=<account> --time=03:59:00
   --gpus=1 --array=<indices> cluster/rl_eval_baselines.sbatch` from the repository root (where
   `QOS_BASE` is needed, submit it with `--hold`, move it to the QoS with `scontrol update`, then
   release it, as the launcher does).
