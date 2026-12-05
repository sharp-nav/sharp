# SHARP: Sparse Hierarchical Adaptive Resolution Policy

Marco De Negri\*, Vassili De Palma\*, Lorenzo Baggi, Alessio Salvatore, Daniel Barath, Jelena Trisovic (ETH Zurich; \* equal contribution)

[Project page](https://sharp-nav.github.io)

SHARP is an online 3D mapping pipeline for robots with a hard memory budget. A
reinforcement learning policy decides, at every navigation step, which parts of
a sparse three-level voxel map (5, 10 and 20 cm) to refine and which to
coarsen, ranked by their value for the planned route per byte. An admission
guard enforces the budget on every write. One policy, trained on 17 HM3D
point-goal episodes, serves point-goal and object-goal navigation at budgets
from 1 to 128 MB and transfers to unseen HM3D, MP3D and Gibson scenes.

This repository holds the code, the policy checkpoint of the paper and the
launchers that produced its tables and figures.

## Repository layout

| Path | Content |
|---|---|
| `sharp/` | The Python package. `rl/` is the environment, observation, reward, admission guard and baselines; `agent/` is the navigation agent (from PEANUT) and `agent/py_mapadapt/`, the multi-resolution voxel map; `slam/` takes the pose from cuVSLAM; `tests/` are the unit tests. |
| `sharp/rl_train.py`, `sharp/rl_eval_policy.py` | Entry points for training and for evaluation (SHARP and every baseline, chosen with `controller=`). |
| `configs/` | Hydra configuration: run profiles, reward and observation groups, PPO settings, one Habitat config per dataset. |
| `checkpoints/sharp_4.5M/` | The policy of the paper (Stable-Baselines3 PPO, 4.5M steps). |
| `cluster/` | SLURM launchers and the episode lists of every training, validation and test set. `README_splits.md` documents the sets, `README_baselines.md` the baseline recipes. |
| `scripts/` | Table and figure writers of the paper, dataset builders and analysis tools. |
| `prediction/` | The patched MMSegmentation package shipped with PEANUT, used for object-goal map prediction. |
| `third_party/mapadapt/` | Our Python binding and build scripts for the MAP-ADAPT baseline. MAP-ADAPT itself is not included. |

## Setup

### Environment

The code runs on Python 3.8 with PyTorch 1.10 (CUDA 11.1), habitat-sim 0.2.2
and habitat-lab 0.2.1. Create the conda environment, then install the packages
that are not on PyPI **in this order**:

```bash
mamba env create -f environment.yml        # creates the env "sharp"
conda activate sharp

pip install torch==1.10.0+cu111 torchvision==0.11.0+cu111 torchaudio==0.10.0 \
  -f https://download.pytorch.org/whl/torch_stable.html
# --no-deps keeps Stable-Baselines3 from replacing the pinned torch
pip install "gymnasium==0.29.1" "stable-baselines3==2.3.2" --no-deps
pip install "setuptools==59.5.0"
pip install -r requirements.txt
pip install mmcv-full==1.6.0 \
  -f https://download.openmmlab.com/mmcv/dist/cu111/torch1.10/index.html
pip install detectron2==0.6 \
  -f https://dl.fbaipublicfiles.com/detectron2/wheels/cu111/torch1.10/index.html
# the patched mmseg of this repository; do not install the stock mmsegmentation
pip install -e prediction/ --no-deps
pip install "git+https://github.com/facebookresearch/habitat-lab.git@v0.2.1"
# this package
pip install -e . --no-deps
# pin setuptools again, last: newer versions break torch.utils.tensorboard
pip install "setuptools==59.5.0"
```

Check the result:

```bash
python -c "import torch, habitat, stable_baselines3, mmcv, detectron2, mmseg, sharp; \
           print(torch.__version__, stable_baselines3.__version__)"   # 1.10.0+cu111 2.3.2
```

### Paths

Two environment variables tell the code where data and results are. Export
them in the shell that runs or submits jobs.

| Variable | Meaning |
|---|---|
| `SHARP_DATA` | Data root, with the datasets under `data/` and the model weights under `weights/` (layout below). |
| `SHARP_RUNS` | Output root. Every run writes its folder, CSVs and videos here. |

```
$SHARP_DATA/
  data/habitat-challenge-data/objectgoal_hm3d/{train,val}/     HM3D object-goal episodes
  data/habitat-challenge-data/data/scene_datasets/             HM3D scenes
  data/pointnav_mp3d_v1/, data/mp3d/                           MP3D point-goal episodes and scenes
  data/pointnav_gibson_v2/, data/gibson_scene_datasets/        Gibson point-goal episodes and scenes
  data/objectnav_mp3d_6cat/, data/objectnav_gibson_semexp/     object-goal sets built by scripts/build_*_objnav.py
  data/vbuilding/                                              multi-scene buildings (scripts/build_virtual_building.py)
  weights/peanut/mask_rcnn_R_101_cat9.pth
  weights/peanut/pred_model_wts.pth
  weights/peanut/pred_model_cfg.py                             a copy of sharp/pred_model_cfg.py
```

### Data and weights

The scenes are not redistributed here. Each dataset has its own terms of use,
which you accept when you request it:

- **HM3D**: scenes from [Matterport](https://matterport.com/habitat-matterport-3d-research-dataset), episodes from the Habitat ObjectNav challenge data. `cluster/download_hm3d.sbatch` downloads one split with your Matterport API token (`MP_USER`, `MP_PASS`).
- **Matterport3D** and **Gibson**: scenes and PointNav episodes as described in the [habitat-lab dataset notes](https://github.com/facebookresearch/habitat-lab/blob/main/DATASETS.md).
- **Segmentation and prediction weights**: the two `.pth` files come from [PEANUT](https://github.com/ajzhai/PEANUT). They are needed for object-goal navigation and for the MAP-ADAPT baseline.

`cluster/README_splits.md` describes how the training, validation and test
episodes of the paper are chosen from these datasets, and how the MP3D and
Gibson object-goal sets are built.

### SLURM settings

The launchers in `cluster/` are the ones we ran on our SLURM cluster. Run them
from the repository root. They read these optional variables:

| Variable | Meaning |
|---|---|
| `SBATCH_ACCOUNT` | SLURM account, if your cluster needs one (standard `sbatch` variable). |
| `CONDA_SH`, `CONDA_ENV` | Path of `conda.sh` and name of the environment, if `conda` is not on the `PATH` of the job or the environment is not called `sharp`. |
| `QOS_BASE` | Only for clusters whose submit plugin overrides `--qos`; see `cluster/launch_baselines.sh`. |

Several launchers request a GPU type by name (`--gpus=rtx_2080:1`). Change
that line for your cluster. We ran every evaluation on one GPU family, because
results can differ in a few episodes between GPU types.

Training logs to Weights & Biases (`wandb login` once, or
`export WANDB_MODE=offline`). The project name is `wandb_project=sharp`.

## Quick start: evaluate the paper policy

This runs SHARP with an 8 MB budget on the 20 default HM3D validation episodes
(point goal, 500 steps). Without SLURM it runs as a plain script:

```bash
export SHARP_DATA=/path/to/sharp_data SHARP_RUNS=/path/to/runs
CKPT_ON=$PWD/checkpoints/sharp_4.5M/policy.zip ARMS=0 BUDGETS_MB=8 \
  bash cluster/rl_eval_two_axes.sbatch visualize=0
```

With SLURM, one array task per (method, budget):

```bash
CKPT_ON=$PWD/checkpoints/sharp_4.5M/policy.zip ARMS=0 BUDGETS_MB="1 2 4 8 64" \
  sbatch --array=0-4 cluster/rl_eval_two_axes.sbatch visualize=0
```

Results go to `$SHARP_RUNS/eval_two_axes/<date>/policy_guard_on/mem<B>mb.csv`,
one row per episode. `ARMS` selects the method: 0 is SHARP, 2 Budget cut, 3 to 6
All fine and All coarse with and without the guard, 7 the Reserve rule, 8 and 9
the two Fine-near rules, 10 and 11 All medium, 14 Random actions, 16 and 17
MAP-ADAPT. The header of `cluster/rl_eval_two_axes.sbatch` lists them all.
`EPISODE_INDICES` takes another episode list, for example
`EPISODE_INDICES=$(cat cluster/eval_episodes_hm3d_test84.txt)`; MP3D and Gibson
also need `habitat=mp3d dataset_split=val` or `habitat=gibson dataset_split=val`.

## Reproducing the paper

| Paper | Launcher | Notes |
|---|---|---|
| Training (Sec. 3.5, Tab. S3) | `cluster/launch_staged.sh` | The three-stage curriculum, with resume chain and checkpoint evaluation. |
| Point goal, SHARP (Tab. 3, S7 to S9) | `cluster/rl_eval_two_axes.sbatch`, `cluster/make_tasks_fullset.py` | Test lists: `eval_episodes_hm3d_test84.txt`, `_mp3d_test38.txt`, `_gibson_test121.txt`; the other test episodes are in the `_other*` lists. |
| Baselines (Tab. 2, Fig. 3, S5, S6, S10 to S14) | `cluster/launch_baselines.sh`, `cluster/launch_randact.sh` | Recipe in `cluster/README_baselines.md`; chosen parameters in `cluster/baselines_best_params.tsv`. |
| MAP-ADAPT | `cluster/launch_baselines.sh mapadapt` | Needs the binding of `third_party/mapadapt/` and `MAPADAPT_PY_DIR`. |
| Ablations (Tab. 4, S16 to S20) | `cluster/launch_staged.sh`, `cluster/launch_ablation.sh`, `cluster/ablation_select_test.sh` | One arm per changed component. |
| Perturbed starts (Tab. S15) | `cluster/launch_perturbed_eval.sh` | 10 seeds. |
| Object goal (Tab. 5, S21, S22) | `cluster/submit_objnav_eval.sh`, `cluster/launch_baselines.sh` | `GOAL_MODE=semantic`; MP3D and Gibson sets from `scripts/build_mp3d_objnav.py` and `scripts/build_gibson_objnav.py`. |
| Depth and pose noise (Tab. S23) | `cluster/submit_noise_sweep.sh` | |
| SLAM and actuation noise (Tab. 6, S24, S25) | `cluster/submit_noise_sweep.sh` with the `slam` and `act` levels | Needs the cuVSLAM environment of `cluster/install_slam_env.sh`. |
| Memory accounting and ray cache (Tab. S1, S2) | `sharp/memory_eval.py` | Same arguments as `sharp/rl_eval_policy.py`. |
| Changing height (Sec. 10, Fig. S1) | `cluster/drone_eval.sbatch`, `sharp/drone_space.py`, `scripts/fig_height.py` | |
| Large buildings (Sec. 11, Tab. S26, Fig. S2) | `cluster/prepare_src_hm3d.sh`, `cluster/build_hm_buildings.sh`, `cluster/make_tasks_vbuilding.py`, `scripts/vbuilding_table.py` | |
| Runtime (Tab. S27) | `sharp/timing_eval.py` | |
| Tables and figures | `scripts/paper_data.py`, `scripts/baselines_tex.py`, `scripts/paper_appendix_tex.py`, `scripts/ablation_*_tex.py`, `scripts/fig_*.py` | Read the result CSVs under `$SHARP_RUNS`. |

Every launcher documents its options in its header, and most accept `DRY_RUN=1`
to print the jobs without submitting them.

## Tests

The unit tests cover the map, the admission guard, the column lists and the
pose source. They need no simulator and run on a CPU:

```bash
for t in sharp/tests/test_*.py; do python "$t" || echo "FAILED $t"; done
```

`test_planner_prefetch.py` needs detectron2.

## Further documentation

- `sharp/rl/README.md`: the environment, observation, actions and rewards in detail.
- `sharp/agent/py_mapadapt/README.md`: the multi-resolution voxel map.
- `MAPFRAMES.md`: the format of recorded map frames, for replaying how a map was built.
- `third_party/mapadapt/README.md`: building and running the MAP-ADAPT baseline.

## Citation

```bibtex
@misc{denegri2026sharp,
  title  = {{SHARP}: Sparse Hierarchical Adaptive Resolution Policy},
  author = {De Negri, Marco and De Palma, Vassili and Baggi, Lorenzo and
            Salvatore, Alessio and Barath, Daniel and Trisovic, Jelena},
  year   = {2026}
}
```

## License and acknowledgments

The code is released under the MIT License (`LICENSE`). It is built on
[PEANUT](https://github.com/ajzhai/PEANUT), which in turn builds on
[Stubborn](https://github.com/Improbable-AI/Stubborn),
[Semantic Exploration](https://github.com/devendrachaplot/Object-Goal-Navigation)
and [MMSegmentation](https://github.com/open-mmlab/mmsegmentation). The
MAP-ADAPT baseline uses [MAP-ADAPT](https://github.com/GradientSpaces/MAP-ADAPT)
and the SLAM experiments use NVIDIA cuVSLAM. `THIRD_PARTY.md` lists what is
included here and under which licence.
