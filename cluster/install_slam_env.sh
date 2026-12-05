#!/bin/bash
# Creates the conda env the SLAM sidecar runs in (pose_source=slam, sharp/slam).
#
# cuVSLAM cannot go into the main 'sharp' env: its wheels need CPython 3.10+ and
# glibc >= 2.35, the nav stack is Python 3.8. So it gets its own env, 'cuvslam',
# next to 'sharp'; sharp/slam/client.py finds it there. Nothing is added to
# 'sharp'.
#
# The wheel bundles only the CUDA runtime core (libcudart 12.6). It also links
# against cuBLAS, cuSOLVER and cuSPARSE of CUDA 12, which are not on Euler's
# library path, so they are installed from conda-forge into the env's lib/. The
# env's python looks there by itself (its RPATH), no LD_LIBRARY_PATH needed.
#
# Run on a LOGIN node (it downloads ~110 MB plus ~1 GB of CUDA libraries):
#   bash cluster/install_slam_env.sh
# then check it on a GPU node:
#   srun --gpus=rtx_2080:1 --mem-per-cpu=8G --time=00:10:00 \
#     <env>/bin/python sharp/slam/server.py --selftest
# (the script prints the exact command at the end).
#
# SLAM_ENV names the env (default cuvslam); CONDA_SH points at conda.sh if conda
# is not on PATH; CUVSLAM_WHEEL is a local wheel file to install instead of
# downloading.
set -euo pipefail
[[ -f sharp/slam/server.py ]] || { echo "run this from the repo root" >&2; exit 1; }

VERSION=17.0.1      # sharp/slam/server.py is written against this release's API
CUDA=12.6           # the CUDA release this wheel was built against
WHEEL="cuvslam-${VERSION}+cu12-cp310-cp310-manylinux_2_35_x86_64.whl"
URL="https://github.com/nvidia-isaac/cuVSLAM/releases/download/v${VERSION}/${WHEEL}"
ENV_NAME="${SLAM_ENV:-cuvslam}"

GLIBC="$(ldd --version | awk 'NR==1 {print $NF}')"
if [[ "$(printf '%s\n' 2.35 "$GLIBC" | sort -V | awk 'NR==1')" != 2.35 ]]; then
  echo "ERROR: glibc $GLIBC here; the cuVSLAM wheel needs >= 2.35 (Ubuntu 22.04 or newer)." >&2
  exit 1
fi

if ! command -v conda >/dev/null 2>&1; then
  CONDA_SH="${CONDA_SH:-$(conda info --base)/etc/profile.d/conda.sh}"
  [[ -f "$CONDA_SH" ]] || { echo "ERROR: no conda on PATH; set CONDA_SH=<base>/etc/profile.d/conda.sh" >&2; exit 1; }
  source "$CONDA_SH"
fi
ENV_DIR="$(conda info --base)/envs/$ENV_NAME"
PY="$ENV_DIR/bin/python"
if [[ ! -x "$PY" ]]; then
  conda create -y -p "$ENV_DIR" -c conda-forge python=3.10 pip
fi
# Runs on an existing env too, so a re-run repairs one made without these.
conda install -y -p "$ENV_DIR" -c conda-forge "cuda-version=$CUDA" libcublas libcusolver libcusparse

if "$PY" -m pip show cuvslam 2>/dev/null | grep -q "^Version: $VERSION"; then
  echo "cuvslam $VERSION is already installed in $ENV_DIR"
else
  TMP="$(mktemp -d)"; trap 'rm -rf "$TMP"' EXIT
  if [[ -n "${CUVSLAM_WHEEL:-}" ]]; then
    cp "$CUVSLAM_WHEEL" "$TMP/$WHEEL"
  else
    curl -fL --retry 3 -o "$TMP/$WHEEL" "$URL"
  fi
  "$PY" -m pip install --upgrade pip
  "$PY" -m pip install numpy "$TMP/$WHEEL"
fi
"$PY" -c "import cuvslam, numpy; print('cuvslam', getattr(cuvslam, '__version__', '?'), '| numpy', numpy.__version__)"

echo
echo "Installed in $ENV_DIR. Now check it on a GPU node:"
echo "  srun --gpus=rtx_2080:1 --mem-per-cpu=8G --time=00:10:00 $PY sharp/slam/server.py --selftest"
if [[ ! -d "$(dirname "$ENV_DIR")/${CONDA_ENV:-sharp}" ]]; then
  echo
  echo "NOTE: there is no '${CONDA_ENV:-sharp}' env next to it, so the navigation code will not find this"
  echo "env by itself. Launch SLAM runs with SLAM_PYTHON=$PY"
fi
