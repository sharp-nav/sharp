#!/usr/bin/env python3
"""Best checkpoint of a training run on a selection set.

Reads the checkpoint evaluations written by cluster/ckpt_eval_watch.sh
(runs/eval_two_axes/ckpt_eval_<tag>_<steps>_<set>/<arm>/mem<B>mb.csv) and
prints the step count of the checkpoint with the most episodes solved on the
given sets and budgets, ties broken by the mean SPL and then by the earlier
checkpoint. Only checkpoints with every set and budget present count.
--episodes restricts the count to the episodes of a list file, which is how
the HM3D validation set leaves out the episodes of the test scenes.

    python scripts/select_ckpt.py <tag> [--sets "val20 sens9"]
        [--budgets "1 2 3 4 6 8 64"] [--max-steps 4000000] [--verbose]
    # HM3D validation (81 episodes):
    python scripts/select_ckpt.py <tag> --sets "val20 sens9 hval60_c0 hval60_c1" \
        --episodes cluster/eval_episodes_hm3d_val60.txt
"""
import argparse
import csv
import glob
import os
import re

ROOT = os.environ.get("EVAL_ROOT") or f"{os.environ.get('SHARP_RUNS', 'runs')}/eval_two_axes"


def score(tag, steps, sets, budgets, arm, keep=None):
    solved = spl = n = 0
    for s in sets:
        for b in budgets:
            p = f"{ROOT}/ckpt_eval_{tag}_{steps}_{s}/{arm}/mem{b}mb.csv"
            if not os.path.exists(p):
                return None
            for r in csv.DictReader(open(p)):
                if not r["ep_idx"].isdigit():
                    continue
                if keep is not None and int(r["ep_idx"]) not in keep:
                    continue
                solved += float(r["success"])
                spl += float(r["spl"])
                n += 1
    return solved, spl / max(n, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tag")
    ap.add_argument("--sets", default="val20 sens9")
    ap.add_argument("--budgets", default="1 2 3 4 6 8 64")
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--arm", default="policy_guard_on")
    ap.add_argument("--episodes", default=None, help="comma list file: only these episodes count")
    ap.add_argument("--verbose", action="store_true")
    a = ap.parse_args()
    keep = None
    if a.episodes:
        keep = {int(x) for x in open(a.episodes).read().replace("\n", "").split(",") if x}
    sets, budgets = a.sets.split(), a.budgets.split()
    first = sets[0]
    steps = sorted({int(m.group(1)) for d in glob.glob(f"{ROOT}/ckpt_eval_{a.tag}_*_{first}")
                    if (m := re.search(rf"ckpt_eval_{re.escape(a.tag)}_(\d+)_{re.escape(first)}$", d))})
    if a.max_steps:
        steps = [s for s in steps if s <= a.max_steps]
    scored = [(s, score(a.tag, s, sets, budgets, a.arm, keep)) for s in steps]
    scored = [(s, v) for s, v in scored if v is not None]
    if not scored:
        raise SystemExit(f"no complete evaluation for {a.tag} on {a.sets}")
    if a.verbose:
        for s, (k, spl) in scored:
            print(f"# {a.tag} {s}: {k:.0f} solved, SPL {spl:.4f}")
    best = max(scored, key=lambda t: (t[1][0], t[1][1], -t[0]))
    print(best[0])


if __name__ == "__main__":
    main()
