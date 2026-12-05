"""Merge the shards of one cluster/winnability_sweep.sbatch run.

Reads <root>/shard_*/winnability_results.csv and writes, next to them:
    <root>/winnability_results.csv   every episode, one row, sorted by index
    <root>/episodes_sensitive.txt    comma list of the resolution-sensitive ones
    <root>/videos/<scene>_ep<idx>_l{2,0}_{ok,fail}.mp4
                                     the sensitive episodes' videos, copied from
                                     the shards (every episode's stay in shard_*/videos/)

Usage:
    python scripts/winnability_sweep_report.py $SHARP_RUNS/winnability/<stamp>
"""
import glob
import os
import re
import shutil
import sys

import pandas as pd


def main(root: str) -> None:
    paths = sorted(glob.glob(os.path.join(root, 'shard_*', 'winnability_results.csv')))
    if not paths:
        raise SystemExit(f'no shard_*/winnability_results.csv under {root}')
    df = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
    df = df.drop_duplicates(subset='ep_idx', keep='last').sort_values('ep_idx')
    df.to_csv(os.path.join(root, 'winnability_results.csv'), index=False)

    counts = df['verdict'].value_counts()
    print(f'{len(df)} episodes from {len(paths)} shards')
    for v in ('sensitive', 'both', 'coarse_ok', 'inverted', 'neither'):
        if v in counts:
            print(f'  {v:<10} {int(counts[v]):5d}  ({100 * counts[v] / len(df):.1f}%)')
    for lvl in ('l2', 'l0'):
        col = f'{lvl}_success'
        if df[col].notna().any():
            print(f'  {lvl} success rate over the episodes it ran on: '
                  f'{df[col].mean():.3f}  (n={int(df[col].notna().sum())})')

    sens = df[df['verdict'] == 'sensitive']
    idx = ','.join(str(int(i)) for i in sens['ep_idx'])
    with open(os.path.join(root, 'episodes_sensitive.txt'), 'w') as f:
        f.write(idx + '\n')
    print(f'\nsensitive episode_indices:\n{idx}')

    vid_dir = os.path.join(root, 'videos')
    os.makedirs(vid_dir, exist_ok=True)
    copied = missing = 0
    for _, r in sens.iterrows():
        scene = re.sub(r'(\.basis)?\.glb$', '', str(r['scene']))
        for col in ('video_l2', 'video_l0'):
            src = str(r[col])
            if not os.path.exists(src):
                missing += 1
                continue
            shutil.copy2(src, os.path.join(
                vid_dir, f'{scene}_ep{int(r["ep_idx"]):04d}_{os.path.basename(src)[8:]}'))
            copied += 1
    print(f'\nvideos -> {vid_dir}  ({copied} copied, {missing} missing)')


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else '.')
