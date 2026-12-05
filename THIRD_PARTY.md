# Third-party code and models

SHARP is released under the MIT License (`LICENSE`). It builds on, or ships
copies of, the following work. Each keeps its own licence.

| Component | Where | Licence |
|---|---|---|
| [PEANUT](https://github.com/ajzhai/PEANUT) (Zhai and Wang, ICCV 2023): the navigation agent, 2D map, planner and goal predictor that `sharp/agent/` started from | `sharp/agent/`, `sharp/pred_model_cfg.py` | MIT, copyright notice kept in `LICENSE` |
| [MMSegmentation](https://github.com/open-mmlab/mmsegmentation), the patched copy shipped with PEANUT | `prediction/` | Apache License 2.0 (`prediction/LICENSE`, `prediction/LICENSES.md`) |
| TensorFlow depth and rotation utilities | `sharp/agent/utils/depth_utils.py`, `sharp/agent/utils/rotation_utils.py` | Apache License 2.0 (file headers) |
| [Stubborn](https://github.com/Improbable-AI/Stubborn) and [Semantic Exploration](https://github.com/devendrachaplot/Object-Goal-Navigation), which PEANUT builds on | parts of `sharp/agent/` | see their repositories |

Not included, and to be obtained from their authors under their own terms:

- **MAP-ADAPT** (Zheng et al., ECCV 2024). `third_party/mapadapt/` holds only
  our Python binding and build scripts; the build clones MAP-ADAPT itself.
- **cuVSLAM** (NVIDIA). `cluster/install_slam_env.sh` installs NVIDIA's wheel
  into its own environment.
- **PEANUT model weights** (Mask R-CNN segmentation and PSPNet map prediction).
- **Datasets**: HM3D, Matterport3D and Gibson scenes and their episode files.
  The episode index lists in `cluster/` only refer to episodes of those datasets.
