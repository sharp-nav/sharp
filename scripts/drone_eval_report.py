#!/usr/bin/env python3
"""Summarise the hovering-agent evaluations (cluster/drone_eval.sbatch).

    python scripts/drone_eval_report.py [$SHARP_RUNS/eval_drone/<date>]

One row per arm, over the episodes that are feasible in every arm of the
folder (so the arms are compared on the same episodes):
    n        episodes compared (feasible everywhere)
    feas     episodes feasible in this arm, out of all evaluated
    succ     success rate
    spl      mean SPL
    steps    mean steps
    mem      mean of the per-episode mean memory, MB
    coll     mean collisions after the height change (change arms)
    chg      episodes where the change happened, and the mean step of the change
    after    mean steps from the change to the end of the episode
    leg1     return protocol: episodes whose first leg reached the goal, and its mean steps
    leg2     return protocol: mean steps of the way back
"""
import glob
import os
import sys

import pandas as pd


def main():
    root = sys.argv[1] if len(sys.argv) > 1 else sorted(glob.glob(
        f"{os.environ.get('SHARP_RUNS', 'runs')}/eval_drone/*"))[-1]
    arms = {}
    for f in sorted(glob.glob(os.path.join(root, '*', '*.csv'))):
        d = pd.read_csv(f)
        d = d[d.condition != 'MEAN']
        if len(d):
            arms[os.path.basename(os.path.dirname(f))] = d.set_index('ep_idx')
    if not arms:
        sys.exit(f'no eval csv under {root}')
    feasible = None
    for d in arms.values():
        f = set(d.index[d.drone_feasible.fillna(1) == 1])
        feasible = f if feasible is None else feasible & f
    print(f'{root}\n{len(feasible)} episodes feasible in all {len(arms)} arms\n')
    rows = []
    for name, d in arms.items():
        c = d.loc[sorted(feasible & set(d.index))]
        changed = c[c.drone_change_step.fillna(-1) >= 0] if 'drone_change_step' in c else c.iloc[0:0]
        # return protocol: the first leg reached the goal, the episode is scored on the way back
        legs = c[c.drone_leg1_steps.fillna(-1) >= 0] if 'drone_leg1_steps' in c else c.iloc[0:0]
        rows.append(dict(
            arm=name, n=len(c), feas=f"{int((d.drone_feasible.fillna(1) == 1).sum())}/{len(d)}",
            succ=c.success.mean(), spl=c.spl.mean(), steps=c.steps.mean(), mem=c.mem_mean_mb.mean(),
            coll=changed.drone_collisions_after.mean() if len(changed) else float('nan'),
            chg=f"{len(changed)} @ {changed.drone_change_step.mean():.0f}" if len(changed) else '-',
            after=changed.drone_steps_after.mean() if len(changed) else float('nan'),
            leg1=f"{len(legs)} @ {legs.drone_leg1_steps.mean():.0f}" if len(legs) else '-',
            leg2=(legs.steps - legs.drone_leg1_steps).mean() if len(legs) else float('nan'),
            seen=legs.drone_leg2_seen_frac.mean() if len(legs) and 'drone_leg2_seen_frac' in legs else float('nan')))
    t = pd.DataFrame(rows)
    pd.set_option('display.width', 200)
    print(t.to_string(index=False, float_format=lambda x: f'{x:.2f}'))
    infeasible = {name: d[d.drone_feasible.fillna(1) != 1].drone_infeasible_reason.value_counts().to_dict()
                  for name, d in arms.items()}
    infeasible = {k: v for k, v in infeasible.items() if v}
    if infeasible:
        print('\ninfeasible episodes by reason:')
        for k, v in infeasible.items():
            print(f'  {k}: {v}')


if __name__ == '__main__':
    main()
