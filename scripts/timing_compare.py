"""Step-by-step comparison of two timing runs of the same episodes.

Two code versions behave the same when every step of every episode has the
same robot pose, action, short-term goal, map size and per-step hashes of the
observation, value field and 2D map, and the per-episode eval results agree.
Timers are ignored. Columns missing from one side (older runs have no
fingerprint) are skipped and listed.

Usage:
    python scripts/timing_compare.py <run dir A> <run dir B>

Each run dir holds <config>.csv from sharp/timing_eval.py and the per-episode
results under evalcsv/<arm>/<budget>.csv. Exit status 1 on any difference.
"""
from __future__ import annotations

import glob
import os
import sys

import pandas as pd

KEYS = ['ep', 'step']
COLS = ['rx', 'ry', 'ro', 'act', 'stg', 'fp_obs', 'fp_value', 'fp_map2d', 'fp_grid',
        'mem_bytes', 'n_voxels', 'n_columns', 'ax_n_merge', 'ax_n_split',
        'budget_mb', 'success', 'reward', 'dpath']


def compare_steps(fa: str, fb: str) -> bool:
    a = pd.read_csv(fa, dtype=str, keep_default_na=False)
    b = pd.read_csv(fb, dtype=str, keep_default_na=False)
    name = os.path.basename(fa)
    cols = [c for c in COLS if c in a and c in b]
    skipped = [c for c in COLS if c not in cols]
    m = a[KEYS + cols].merge(b[KEYS + cols], on=KEYS, how='outer',
                             suffixes=('_a', '_b'), indicator=True)
    only = m[m['_merge'] != 'both']
    both = m[m['_merge'] == 'both']
    bad = {c: both[both[c + '_a'] != both[c + '_b']] for c in cols}
    n_bad_steps = int(sum((both[c + '_a'] != both[c + '_b']) for c in cols).astype(bool).sum())
    ok = len(only) == 0 and n_bad_steps == 0
    print(f'{name}: {len(both)} steps in both, {len(only)} only on one side, '
          f'{n_bad_steps} steps differ'
          + (f' (not compared: {", ".join(skipped)})' if skipped else ''))
    for c, d in bad.items():
        if len(d):
            r = d.iloc[0]
            print(f'    {c}: {len(d)} steps differ, first at ep={r["ep"]} step={r["step"]}: '
                  f'{r[c + "_a"]!r} vs {r[c + "_b"]!r}')
    if len(only):
        r = only.iloc[0]
        print(f'    first unmatched row ep={r["ep"]} step={r["step"]} ({r["_merge"]})')
    return ok


def compare_episodes(da: str, db: str) -> bool:
    ok = True
    for fa in sorted(glob.glob(os.path.join(da, 'evalcsv', '*', '*.csv'))):
        rel = os.path.relpath(fa, da)
        fb = os.path.join(db, rel)
        if not os.path.exists(fb):
            continue
        a = pd.read_csv(fa, dtype=str, keep_default_na=False)
        b = pd.read_csv(fb, dtype=str, keep_default_na=False)
        same = list(a.columns) == list(b.columns) and a.equals(b)
        print(f'{rel}: {len(a)} episodes, ' + ('identical' if same else 'DIFFER'))
        if not same and list(a.columns) == list(b.columns) and len(a) == len(b):
            for c in a.columns:
                diff = a[c] != b[c]
                if diff.any():
                    i = diff.idxmax()
                    print(f'    {c}: {int(diff.sum())} episodes differ, e.g. ep {a.loc[i, "ep_idx"]}: '
                          f'{a.loc[i, c]!r} vs {b.loc[i, c]!r}')
        ok &= same
    return ok


def main() -> None:
    da, db = sys.argv[1], sys.argv[2]
    ok = True
    for fa in sorted(glob.glob(os.path.join(da, '*.csv'))):
        fb = os.path.join(db, os.path.basename(fa))
        if os.path.exists(fb):
            ok &= compare_steps(fa, fb)
    ok &= compare_episodes(da, db)
    print('SAME' if ok else 'DIFFERENT')
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
