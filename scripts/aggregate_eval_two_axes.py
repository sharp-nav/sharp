#!/usr/bin/env python3
"""Merge the per-task CSVs of rl_eval_two_axes.sbatch runs into one table per
arm x budget, plus (optionally) the per-episode long table.

Reads both the collected copies, <scratch>/<user>/runs/eval_two_axes/<stamp>/<arm>/mem<N>mb.csv,
and the run directories, <scratch>/<user>/runs/rl_eval/eval_<N>mb_two_axes_<arm><suffix>/<ts>/eval_results.csv,
so partial runs count too; the newest row per (arm, budget, episode) wins.

    python scripts/aggregate_eval_two_axes.py $SHARP_RUNS 'objnav334_s1_s*' summary.csv --long long.csv
    python scripts/aggregate_eval_two_axes.py $SHARP_RUNS 'mp3d_test_challenge_s*' summary.csv

The second argument is a glob over stamp names; the matching run directories
are found through their RUN_SUFFIX, which the submitters derive from the stamp.
"""
import argparse
import csv
import fnmatch
import glob
import math
import os
import re


def load(path):
    try:
        rd = csv.reader(open(path))
        hdr = [h.strip() for h in next(rd)]
    except Exception:
        return []
    rows = [dict(zip(hdr, [c.strip() for c in r])) for r in rd]
    return [r for r in rows if r.get('ep_idx', '').isdigit() and r.get('condition') != 'MEAN']


def spl(r):
    try:
        v = float(r['spl'])
        return 0.0 if math.isnan(v) else v
    except Exception:
        return 0.0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('scratch', help='scratch root holding <user>/runs')
    ap.add_argument('stamp_glob', help="glob over eval_two_axes stamp names, e.g. 'objnav334_s1_s*'")
    ap.add_argument('out', help='summary CSV: one row per arm x budget')
    ap.add_argument('--long', default=None, help='per-episode CSV')
    a = ap.parse_args()

    data = {}   # (arm, mb) -> {ep: (mtime, row)}

    def add(arm, mb, rows, mtime):
        d = data.setdefault((arm, float(mb)), {})
        for r in rows:
            e = int(r['ep_idx'])
            if e not in d or d[e][0] < mtime:
                d[e] = (mtime, r)

    for p in glob.glob(os.path.join(a.scratch, '*', 'runs', 'eval_two_axes', a.stamp_glob, '*', 'mem*mb.csv')):
        m = re.search(r'/([^/]+)/mem([\d.]+)mb\.csv$', p)
        add(m.group(1), m.group(2), load(p), os.path.getmtime(p))
    # run dirs: the suffix contains the stamp base (submitters set RUN_SUFFIX=_<stamp>_sl<k>)
    base = a.stamp_glob.rstrip('*').rstrip('_s')
    for p in glob.glob(os.path.join(a.scratch, '*', 'runs', 'rl_eval', 'eval_*mb_two_axes_*', '*', 'eval_results.csv')):
        m = re.search(r'eval_([\d.]+)mb_two_axes_(policy_guard_on|policy_guard_off|bcut_guard_on|fine_guard_on|coarse_guard_on|fine_nocap|coarse_nocap)(.*)/[^/]+/eval_results\.csv$', p)
        if not m or base not in m.group(3):
            continue
        add(m.group(2), m.group(1), load(p), os.path.getmtime(p))

    with open(a.out, 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['arm', 'budget_mb', 'n', 'success_rate', 'spl', 'stop_frac', 'max_steps_frac',
                    'near_miss_frac', 'mean_steps', 'mean_mem_max_mb', 'mean_frac_steps_refusing'])
        for (arm, mb), d in sorted(data.items()):
            R = [r for _, r in d.values()]
            n = len(R)
            f = lambda k: sum(float(r.get(k) or 0) for r in R) / n
            w.writerow([arm, mb, n, round(f('success'), 4), round(sum(spl(r) for r in R) / n, 4),
                        round(sum(r['terminated_reason'] == 'stop' for r in R) / n, 4),
                        round(sum(r['terminated_reason'] == 'max_steps' for r in R) / n, 4),
                        round(sum(float(r['success']) == 0 and float(r.get('min_dtg') or 9) < 0.5 for r in R) / n, 4),
                        round(f('steps'), 1), round(f('mem_max_mb'), 2),
                        round(f('adm_frac_steps_refusing'), 3)])
    print('wrote', a.out, 'arm x budget cells:', len(data), 'rows:', sum(len(d) for d in data.values()))

    if a.long:
        cols = ['arm', 'budget_mb', 'ep_idx', 'scene', 'target', 'success', 'spl', 'steps', 'min_dtg',
                'dtg', 'terminated_reason', 'mem_max_mb', 'adm_frac_steps_refusing', 'adm_voxels_refused']
        with open(a.long, 'w', newline='') as fh:
            w = csv.writer(fh)
            w.writerow(cols)
            for (arm, mb), d in sorted(data.items()):
                for e in sorted(d):
                    r = d[e][1]
                    w.writerow([arm, mb] + [r.get(c, '') for c in cols[2:]])
        print('wrote', a.long)


if __name__ == '__main__':
    main()
