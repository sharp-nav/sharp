#!/usr/bin/env python3
"""Mean merge and split fractions the policy emitted per budget, from the
per-step logs of its evaluation runs. The constant-replay baseline runs these
pairs as a fixed controller.

    python scripts/policy_mean_fractions.py [--stamps "2026-10-11_ckpt4000000_val20 2026-10-11_ckpt4000000_sens9"]
        [--budgets "1 2 3 4 5 6 8 16 32 64"] [--out cluster/policy_mean_fractions.tsv]

The run directories are the ones under runs/rl_eval/ whose eval_results.csv
was collected into runs/eval_two_axes/<stamp>/policy_guard_on/mem<B>mb.csv;
by default the 4.0M policy on the HM3D val20 and sens9 sets (suffix _c40).
"""
import argparse
import glob
import hashlib
import os

import pandas as pd

RUNS = f"{os.environ.get('SHARP_RUNS', 'runs')}"


def md5(path):
    return hashlib.md5(open(path, "rb").read()).hexdigest()


def run_dir_for(stamp, mb):
    """The run directory whose eval_results.csv is the collected CSV."""
    want = md5(f"{RUNS}/eval_two_axes/{stamp}/policy_guard_on/mem{mb}mb.csv")
    # checkpoint evaluations (cluster/ckpt_eval_watch.sh) tag their runs ce_<tag>_<steps>_<set>
    tag = f"ce_{stamp[len('ckpt_eval_'):]}" if stamp.startswith("ckpt_eval_") else "*"
    for f in glob.glob(f"{RUNS}/rl_eval/eval_{mb}mb_two_axes_policy_guard_on_{tag}/*/eval_results.csv"):
        if md5(f) == want:
            return os.path.dirname(f)
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stamps", default="2026-10-11_ckpt4000000_val20 2026-10-11_ckpt4000000_sens9")
    ap.add_argument("--budgets", default="1 2 3 4 5 6 8 16 32 64")
    ap.add_argument("--out", default="cluster/policy_mean_fractions.tsv")
    a = ap.parse_args()
    rows = []
    for mb in [int(b) for b in a.budgets.split()]:
        frames = []
        for stamp in a.stamps.split():
            d = run_dir_for(stamp, mb)
            if d is None:
                print(f"warning: no run dir for {stamp} {mb} MB")
                continue
            h = pd.read_csv(f"{d}/history_debug.csv", usecols=["ep_idx", "step", "ax_q_m", "ax_q_s"])
            frames.append(h)
        h = pd.concat(frames)
        rows.append(dict(budget_mb=mb, n_steps=len(h),
                         q_m=h.ax_q_m.mean(), q_s=h.ax_q_s.mean(),
                         q_m_median=h.ax_q_m.median(), q_s_median=h.ax_q_s.median()))
    df = pd.DataFrame(rows)
    print(df.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    df.to_csv(a.out, sep="\t", index=False, float_format="%.4f")
    print(f"-> {a.out}")


if __name__ == "__main__":
    main()
