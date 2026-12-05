#!/usr/bin/env python3
"""Table of the periodic checkpoint evaluations of one training run.

Each evaluated checkpoint has result folders
    runs/eval_two_axes/ckpt_eval_<tag>_<steps>_<set>/<arm>/mem<B>mb.csv
written by cluster/ckpt_eval_watch.sh; a set evaluated in chunks has one
folder per chunk (<set>_c0, <set>_c1, ...). One row per checkpoint: solved
episode-budget pairs per set and budget, and the total.

    python scripts/ckpt_eval_summary.py <tag> [--sets "sens9 gib12"]
        [--budgets "2 4 16"] [--arm policy_guard_on] [--tsv out.tsv]
"""
import argparse
import csv
import glob
import os
import re

ROOT = os.environ.get("EVAL_ROOT") or f"{os.environ.get('SHARP_RUNS', 'runs')}/eval_two_axes"
# set name -> (episodes, chunks)
SET_INFO = {
    "sens9": (9, 1), "gib12": (12, 1), "val20": (20, 1),
    "mp3d45": (45, 2), "gib147": (147, 3),
    # one chunk of a chunked set on its own
    "mp3d45_c0": (23, 1), "mp3d45_c1": (22, 1),
    "gib147_c0": (49, 1), "gib147_c1": (49, 1), "gib147_c2": (49, 1),
    # HM3D val scenes split into validation and test scenes: new sensitive episodes of each
    "hval60": (60, 2), "htest84": (84, 3),
    "hval60_c0": (30, 1), "hval60_c1": (30, 1), "htest84_c0": (28, 1), "htest84_c1": (28, 1), "htest84_c2": (28, 1),
    "held10": (10, 1), "sens20": (20, 1), "sens100": (100, 5),
}


def solved(path):
    rows = [r for r in csv.DictReader(open(path)) if r["ep_idx"].isdigit()]
    return sum(float(r["success"]) for r in rows), len(rows)


def set_dirs(name):
    n, chunks = SET_INFO[name]
    return [name] if chunks == 1 else [f"{name}_c{c}" for c in range(chunks)]


def table(tag, sets, budgets, arm):
    """(header, rows) for one training tag. Each row: steps, one 'k/n' per
    (set, budget), total. A total is marked partial when files are missing."""
    steps = sorted({int(m.group(1)) for d in glob.glob(f"{ROOT}/ckpt_eval_{tag}_*_*")
                    if (m := re.search(rf"ckpt_eval_{re.escape(tag)}_(\d+)_", d))})
    hdr = ["steps"] + [f"{s} {b}MB" for s in sets for b in budgets] + ["total"]
    out = []
    n_expected = sum(SET_INFO[s][0] for s in sets) * len(budgets)
    for st in steps:
        row = [str(st)]
        tot = n_tot = 0
        for s in sets:
            for b in budgets:
                k = m = 0
                found = False
                for d in set_dirs(s):
                    f = f"{ROOT}/ckpt_eval_{tag}_{st}_{d}/{arm}/mem{b}mb.csv"
                    if os.path.exists(f):
                        kk, mm = solved(f)
                        k += kk
                        m += mm
                        found = True
                row.append(f"{int(k)}/{m}" if found else "-")
                tot += k
                n_tot += m
        row.append(f"{int(tot)}/{n_tot}" + ("" if n_tot == n_expected else " (partial)"))
        out.append(row)
    return hdr, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tag")
    ap.add_argument("--sets", default="sens9 gib12")
    ap.add_argument("--budgets", default="2 4 16")
    ap.add_argument("--arm", default="policy_guard_on")
    ap.add_argument("--tsv", default=None)
    a = ap.parse_args()
    sets = a.sets.split()
    budgets = [int(b) for b in a.budgets.split()]
    hdr, out = table(a.tag, sets, budgets, a.arm)
    print("| " + " | ".join(hdr) + " |")
    print("|" + "---|" * len(hdr))
    for row in out:
        print("| " + " | ".join(row) + " |")
    if a.tsv:
        with open(a.tsv, "w") as f:
            f.write("\t".join(hdr) + "\n")
            for row in out:
                f.write("\t".join(row) + "\n")


if __name__ == "__main__":
    main()
