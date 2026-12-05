#!/usr/bin/env python3
"""One table over all ablation arms: solved episode-budget pairs of every
evaluated checkpoint, one row per arm and one column per step mark.

    python scripts/ablation_summary.py [--prefix abl_] [--sets "val20 sens9 mp3d45 gib147"]
        [--budgets "1 2 3 4 6 8 64"] [--per-set]

Every arm, the guard-off one included, is evaluated with the guard on.
"""
import argparse
import glob
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ckpt_eval_summary import ROOT, table  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefix", default="abl_")
    ap.add_argument("--sets", default="val20 sens9 mp3d45 gib147")
    ap.add_argument("--budgets", default="1 2 3 4 6 8 64")
    ap.add_argument("--per-set", action="store_true",
                    help="one table per set instead of the totals")
    a = ap.parse_args()
    sets = a.sets.split()
    budgets = [int(b) for b in a.budgets.split()]
    tags = sorted({m.group(1) for d in glob.glob(f"{ROOT}/ckpt_eval_{a.prefix}*")
                   if (m := re.search(rf"ckpt_eval_({re.escape(a.prefix)}[A-Za-z0-9_]+?)_\d+_[a-z]", d))})
    groups = [(None, sets)] if not a.per_set else [(s, [s]) for s in sets]
    for name, group in groups:
        rows = {}
        marks = set()
        for tag in tags:
            _, out = table(tag, group, budgets, "policy_guard_on")
            rows[tag] = {int(r[0]): r[-1] for r in out}
            marks |= set(rows[tag])
        marks = sorted(marks)
        if name:
            print(f"\n### {name}\n")
        hdr = ["arm"] + [f"{m / 1e6:g}M" for m in marks]
        print("| " + " | ".join(hdr) + " |")
        print("|" + "---|" * len(hdr))
        for tag in tags:
            print("| " + " | ".join([tag[len(a.prefix):]] + [rows[tag].get(m, "-") for m in marks]) + " |")


if __name__ == "__main__":
    main()
