#!/usr/bin/env bash
# Source scans of the HM3D buildings of supp. Sec. 11 (hm2 .. hm5, Tab. S26), in the layout
# scripts/build_virtual_building.py reads (<scan>/<scan>.glb and .navmesh, as MP3D ships them):
# one folder per HM3D test scene with symlinks to its .basis.glb and .basis.navmesh.
#
#   bash cluster/prepare_src_hm3d.sh [HM3D val folder] [out folder]
#
# Defaults: the HM3D val scenes of the habitat challenge data and <data>/vbuilding/src_hm3d.
: "${SHARP_DATA:?set SHARP_DATA (see README.md, Setup)}"
set -euo pipefail
D=$SHARP_DATA/data
HM3D_VAL="${1:-$D/habitat-challenge-data/data/scene_datasets/hm3d/val}"
OUT="${2:-$D/vbuilding/src_hm3d}"
cd "$(dirname "$0")/.."
mkdir -p "$OUT"
while read -r scan; do
  [[ -n "$scan" ]] || continue
  src=$(ls -d "$HM3D_VAL"/*-"$scan" 2>/dev/null | head -1)
  [[ -n "$src" ]] || { echo "scene $scan not found under $HM3D_VAL" >&2; exit 1; }
  mkdir -p "$OUT/$scan"
  ln -sfn "$src/$scan.basis.glb" "$OUT/$scan/$scan.glb"
  ln -sfn "$src/$scan.basis.navmesh" "$OUT/$scan/$scan.navmesh"
  echo "$scan -> $src"
done < cluster/hm3d_test_scenes.txt
