"""Tables and figure from the per-step timing CSVs of sharp/timing_eval.py.

A step of the deployed system is everything a robot has to run between two
camera frames: the map update, the value field and ranked lists, the decision,
the resolution actions and the navigation planner. The simulator (the camera,
in a deployment) and the reward and logging work that only training and
evaluation need are reported separately and left out of the deployed time.

Usage:
    python scripts/timing_report.py <dir with <config>.csv files> [--fig out.pdf]
"""
from __future__ import annotations

import argparse
import glob
import os

import numpy as np
import pandas as pd

# Top level of a step. These calls do not nest in each other, so their
# inclusive times add up.
DEPLOY = {
    'map update':        ['i_update_maps'],
    'planner prefetch':  ['i_prefetch_planner_fmm'],
    'value + lists':     ['i_build_obs', '-i_early_plan'],
    'decision':          ['i_decide'],
    'actions':           ['i_apply_actions'],
    'planner':           ['i_plan_step', 'x_early_plan'],
}
OTHER = {
    'simulator':         ['i_sim_step'],
    'reward (train)':    ['i_planned_dist_now', 'i_route_clearance_now',
                          'i_compute_reward', 'i_add_frame_terms'],
    'logging (eval)':    ['x_env_step'],
}
# Breakdown inside each deployed phase (inclusive times of the inner calls,
# the remainder is what the phase does itself).
DETAIL = {
    'map update': {
        'depth preprocessing':  ['i_preprocess_inputs'],
        'back-projection':      ['i_backproject', '-i_map3d_update'],
        'voxel insertion':      ['i_grid_insert'],
        'free-space rays':      ['i_free_sample', 'i_grid_encode_free_sample_keys',
                                 'x_free_sample_keys',
                                 'i_grid_increment_free_count',
                                 'i_grid_record_free_samples'],
        'pruning':              ['i_grid_prune_by_free_count'],
        '2D window + goal':     ['i_map2d_window', 'i_update_goal_map'],
    },
    'value + lists': {
        'value field':          ['i_update_value_field', 'i_value_field_begin',
                                 'i_value_field_end'],
        'column membership':    ['i_super_block_membership'],
        'legacy block features': ['i_compute_block_features'],
        'level counts':         ['i_compute_level_counts'],
        'column values':        ['i_column_values'],
        'split cost / merge gain': ['i_compute_axis_costs'],
        'sort lists':           ['i_build_axes'],
        'observation vector':   ['i_axis_prices', 'i_build_axes_obs', 'i_value_rank'],
    },
    'actions': {
        'split / merge':        ['i_grid_apply_block_actions'],
        'free-space replay':    ['i_replay_and_prune_after_split'],
    },
    'planner': {
        'FMM + short-term goal': ['i_nav_fmm'],
    },
}
DETAIL['value + lists']['  of which route FMM'] = ['i_route_fmm']
DETAIL['value + lists']['  of which distance transform'] = ['i_edt']
DETAIL['value + lists']['  of which confidence map'] = ['i_grid_confidence_map_2D']
DETAIL['value + lists']['  of which helper wait'] = ['i_pool_wait', '-i_nav_pool_wait']
DETAIL['planner']['  of which helper wait'] = ['i_nav_pool_wait']
DETAIL['map update']['  of which ray kernel'] = ['i_free_sample_keys']


def _sum(df: pd.DataFrame, cols) -> pd.Series:
    out = pd.Series(0.0, index=df.index)
    for c in cols:
        sign = -1.0 if c.startswith('-') else 1.0
        c = c.lstrip('-')
        if c in df:
            out = out + sign * df[c].fillna(0.0)
    return out


def load(d: str) -> dict:
    runs = {}
    for f in sorted(glob.glob(os.path.join(d, '*.csv'))):
        name = os.path.splitext(os.path.basename(f))[0]
        df = pd.read_csv(f)
        df = df[df['step'] >= 0].reset_index(drop=True)
        if len(df) == 0:
            continue
        for k, cols in {**DEPLOY, **OTHER}.items():
            df[k] = _sum(df, cols) * 1e3
        df['deployed'] = df[list(DEPLOY)].sum(axis=1)
        df['full step'] = df['deployed'] + df[list(OTHER)].sum(axis=1)
        runs[name] = df
    return runs


def summary(runs: dict) -> pd.DataFrame:
    rows = []
    for name, df in runs.items():
        dep = df['deployed']
        r = {'config': name, 'steps': len(df), 'eps': df['ep'].nunique(),
             'columns (mean)': df['n_columns'].mean(),
             'map MB (mean)': df['mem_bytes'].mean() / 1e6}
        for k in list(DEPLOY) + ['deployed'] + list(OTHER) + ['full step']:
            r[k] = df[k].mean()
        r['deployed p50'] = dep.median()
        r['deployed p95'] = dep.quantile(0.95)
        r['deployed max'] = dep.max()
        r['FPS (mean)'] = 1e3 / dep.mean()
        r['steps under 200 ms'] = float((dep <= 200.0).mean())
        rows.append(r)
    return pd.DataFrame(rows).set_index('config')


def detail(runs: dict) -> pd.DataFrame:
    rows = []
    for name, df in runs.items():
        r = {'config': name}
        for phase, parts in DETAIL.items():
            covered = 0.0
            for k, cols in parts.items():
                v = (_sum(df, cols) * 1e3).mean()
                r[f'{phase} / {k}'] = v
                if not k.startswith(' '):
                    covered += v
            r[f'{phase} / rest'] = df[phase].mean() - covered
        rows.append(r)
    return pd.DataFrame(rows).set_index('config').T


def by_columns(runs: dict, edges=(0, 1000, 2500, 5000, 10000, 20000, 1e9)) -> pd.DataFrame:
    rows = []
    for name, df in runs.items():
        b = pd.cut(df['n_columns'], edges, right=False)
        g = df.groupby(b, observed=True)
        t = g[['deployed', 'map update', 'value + lists', 'actions', 'planner']].mean()
        t['steps'] = g.size()
        t.insert(0, 'config', name)
        rows.append(t)
    return pd.concat(rows)


def figure(runs: dict, path: str) -> None:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    names = list(runs)
    parts = list(DEPLOY)
    means = np.array([[runs[n][p].mean() for p in parts] for n in names])
    fig, ax = plt.subplots(figsize=(7, 0.45 * len(names) + 1.8))
    left = np.zeros(len(names))
    colors = plt.cm.tab10(np.arange(len(parts)))
    for j, p in enumerate(parts):
        ax.barh(names, means[:, j], left=left, color=colors[j], label=p)
        left += means[:, j]
    ax.axvline(200, color='k', ls='--', lw=1)
    ax.text(203, len(names) - 0.6, '5 FPS', fontsize=8)
    ax.set_xlabel('mean time per step of the deployed loop (ms)')
    ax.invert_yaxis()
    ax.legend(fontsize=8, loc='upper center', bbox_to_anchor=(0.5, -0.12 * 10 / (len(names) + 4)),
              ncol=len(parts), frameon=False)
    fig.tight_layout()
    fig.savefig(path)
    fig.savefig(os.path.splitext(path)[0] + '.png', dpi=150)
    print(f'figure -> {path}')


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('dir')
    ap.add_argument('--fig', default=None)
    a = ap.parse_args()
    runs = load(a.dir)
    pd.set_option('display.width', 200)
    pd.set_option('display.max_columns', 40)
    pd.set_option('display.max_rows', 200)
    pd.set_option('display.float_format', lambda v: f'{v:.1f}')
    print('## Mean ms per step\n')
    print(summary(runs).to_markdown(floatfmt='.1f'))
    print('\n## Inside the deployed phases (mean ms per step)\n')
    print(detail(runs).to_markdown(floatfmt='.1f'))
    print('\n## Deployed time against the number of columns (mean ms per step)\n')
    print(by_columns(runs).to_markdown(floatfmt='.1f'))
    if a.fig:
        figure(runs, a.fig)


if __name__ == '__main__':
    main()
