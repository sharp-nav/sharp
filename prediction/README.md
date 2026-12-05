# MMSegmentation (patched copy used by PEANUT)

This directory holds the `mmseg` Python package as shipped with
[PEANUT](https://github.com/ajzhai/PEANUT), which is a patched copy of
[MMSegmentation](https://github.com/open-mmlab/mmsegmentation) (OpenMMLab,
Apache License 2.0, see `LICENSE` and `LICENSES.md`). SHARP uses it only in
object-goal navigation, to run PEANUT's map-prediction network (PSPNet).

Only the package and its install files are kept here. The model zoo configs,
documentation, demos, tests and tools of upstream MMSegmentation were removed;
get them from the upstream repository if you need them.

Install it after `mmcv-full`, and do not install the stock `mmsegmentation`
package next to it:

    pip install -e prediction

`train_prediction_model.py` is PEANUT's script for training the prediction
network. It is kept for reference and is not used by SHARP.
