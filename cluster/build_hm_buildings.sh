#!/usr/bin/env bash
# The four HM3D buildings of supp. Sec. 11 (hm2 .. hm5, Tab. S26): building hmN joins the N largest
# storeys of the five HM3D test scenes in one row. 25 PointNav episodes each, kept only when the route
# is at least the 0.75 quantile of random cross-scan routes (and at least 15 m).
#
#   bash cluster/prepare_src_hm3d.sh            # once: src_hm3d/<scan>/<scan>.glb links
#   bash cluster/build_hm_buildings.sh          # submits hm2 .. hm5 (cluster/build_virtual_building.sbatch)
#   bash cluster/build_hm_buildings.sh --check  # prints scans, grid and extent of existing reports
#
# Then, per building: python cluster/make_tasks_vbuilding.py hmN (prints the sbatch commands), and
# python scripts/vbuilding_table.py hm2 hm3 hm4 hm5 for the table.
: "${SHARP_DATA:?set SHARP_DATA (see README.md, Setup)}"
set -euo pipefail
cd "$(dirname "$0")/.."
D=$SHARP_DATA/data
SCANS=$(paste -sd, cluster/hm3d_test_scenes.txt)
if [[ "${1:-}" == --check ]]; then
  for n in 2 3 4 5; do
    python3 - "$D/vbuilding/hm${n}_report.json" <<'PY'
import json, sys
r = json.load(open(sys.argv[1]))
print('%s: %d scans %s, grid %s, extent %.1f x %.1f m, %d episodes, geodesic %.1f / %.1f / %.1f m' % (
    r['name'], len(r['scans']), [s['scan'] for s in r['scans']], [s['grid'] for s in r['scans']],
    *r['extent_m'], r['episodes'], *r['geodesic_m']))
PY
  done
  exit 0
fi
for n in 2 3 4 5; do
  NAME=hm$n NUM=$n COLS=$n sbatch --job-name=hm${n}_build cluster/build_virtual_building.sbatch \
    --scenes-dir "$D/vbuilding/src_hm3d" --scans "$SCANS" --episodes 25 --min-geodesic 15 \
    --min-geodesic-q 0.75 --max-reach 110 --seed 5
done
