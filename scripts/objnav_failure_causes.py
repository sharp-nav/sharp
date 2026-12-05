#!/usr/bin/env python3
"""Attribute every failed object-goal episode of an eval run to one cause, from
the per-step diagnostics in history_debug.csv (sharp/rl_eval_policy.py).

    python scripts/objnav_failure_causes.py <run dir> [<run dir> ...]

Causes, checked in this order, first match wins:
    admission    goal-class points were refused by the guard and the goal never
                 became a blob PEANUT's erosions let through (absent or fragments)
    not_seen     never in the map and nothing refused: never segmented (exploration)
    erosion      in the map with nothing refused, but the blob never survived the
                 erosions: coarsened (20 cm cells) or a small object
    exclusion    survived erosion, but another object class always overlapped it
    pruned       the goal evidence appeared, then vanished right after goal voxels were pruned
    no_stop      found_goal was 1 within 1 m, the planner never proposed STOP
    false_stop   the planner stopped outside the success radius
    other        none of the above
"""
import csv
import os
import sys
from collections import Counter, defaultdict


def classify(steps):
    """steps: this episode's rows, in order."""
    f = lambda r, k: float(r.get(k) or 0)
    raw = [i for i, r in enumerate(steps) if f(r, 'goal_px_raw') > 0]
    if not raw:
        refused = sum(f(r, 'n_goal_refused') for r in steps)
        return 'admission' if refused > 0 else 'not_seen'
    eroded = [i for i, r in enumerate(steps) if f(r, 'goal_px_eroded') > 0]
    if not eroded:
        # In the map but never a blob the erosions let through: fragments of a
        # cut frame when goal points were refused, otherwise a coarse / small blob.
        return 'admission' if sum(f(r, 'n_goal_refused') for r in steps) > 0 else 'erosion'
    excl = [i for i, r in enumerate(steps) if f(r, 'goal_px_excl') > 0]
    if not excl:
        return 'exclusion'
    for i in raw:
        if i + 1 < len(steps) and f(steps[i + 1], 'goal_px_raw') == 0 and f(steps[i], 'n_goal_pruned') > 0:
            return 'pruned'
    found_near = [r for r in steps if f(r, 'found_goal') == 1 and f(r, 'cur_dtg') < 1.0]
    if found_near and not any(f(r, 'planner_stop') == 1 for r in found_near):
        return 'no_stop'
    if any(f(r, 'planner_stop') == 1 and f(r, 'cur_dtg') > 0.1 for r in steps):
        return 'false_stop'
    return 'other'


def main(run_dirs):
    for d in run_dirs:
        res = {r['ep_idx']: r for r in csv.DictReader(open(os.path.join(d, 'eval_results.csv')))
               if r.get('ep_idx', '').isdigit()}
        by_ep = defaultdict(list)
        for r in csv.DictReader(open(os.path.join(d, 'history_debug.csv'))):
            by_ep[r['ep_idx']].append(r)
        causes = Counter()
        print(f'== {d}')
        for ep, r in sorted(res.items(), key=lambda kv: int(kv[0])):
            if float(r['success']) == 1:
                continue
            c = classify(by_ep.get(ep, []))
            causes[c] += 1
            print(f'  ep {ep:>5} {r["target"]:<10} min_dtg {float(r["min_dtg"]):5.2f}  {r["terminated_reason"]:<9} -> {c}')
        print('  failures by cause:', dict(causes), f'(successes: {sum(float(r["success"]) == 1 for r in res.values())}/{len(res)})')


if __name__ == '__main__':
    main(sys.argv[1:])
