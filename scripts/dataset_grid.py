"""
Small multiples across datasets (full text width figure).

  fig_datasets.pdf     2 x 3 grid: rows = success rate / peak map memory,
                       columns = HM3D / MP3D / Gibson. Identical axes in every
                       panel, so the columns can be compared at a glance.
  fig_datasets_sr.pdf  1 x 3 variant with the success row only.

The data are the collected evaluation CSVs under
$SHARP_RUNS/eval_two_axes (the same folders the results
notebook reads): the packaged 4.0M policy, the budget cut and the two reference
maps, capped at the budget and uncapped. The uncapped reference maps (memory
guard off) sit in the shaded "budget = infinity" column, drawn with the same
markers as their capped runs. HM3D is the union of the 20 same-floor and
the 9 resolution-sensitive val episodes. Peak memory is the mean over episodes
of the largest map size reached during the episode.

Usage:  python scripts/dataset_grid.py [--outdir figures/admission_guard]
        python scripts/dataset_grid.py --ckpt stg_perturb:1500000 --label "start perturbation, 1.5M"

With --ckpt the policy curve is a checkpoint evaluation of a training run
(the ckpt_eval_<tag>_<steps>_<set> folders written by cluster/ckpt_eval_watch.sh)
instead of the packaged 4.0M policy, against the same baselines; the figures are
then named fig_datasets_<tag>_<steps>. Budgets the checkpoint was not evaluated
at are left out of its curve.
"""
import argparse
import os
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

EVALS = Path(f"{os.environ.get('SHARP_RUNS', 'runs')}/eval_two_axes")
BUDGETS = [1, 2, 3, 4, 5, 6, 8, 16, 32, 64]
TEXT_WIDTH = 6.875   # inches, two-column text width

SURFACE = "#fcfcfb"
INK, INK_2, INK_3, MUTED = "#0b0b0b", "#52514e", "#898781", "#898781"
GRID, BASELINE = "#e1e0d9", "#c3c2b7"
BLUE, ORANGE = "#2a78d6", "#eb6834"
NOCAP_BG = "#f1f0ea"

# method -> (legend label, color, marker, line style); drawing order
METHODS = {
    "policy":     ("ours", BLUE,   "o", "-"),
    "budget_cut": ("baseline",      ORANGE, "s", "-"),
    "all_fine":   ("all fine",      MUTED,  "^", "--"),
    "all_coarse": ("all coarse",    MUTED,  "v", ":"),
}
ARM_DIRS = {
    "policy": "policy_guard_on", "budget_cut": "bcut_guard_on",
    "all_fine": "fine_guard_on", "all_coarse": "coarse_guard_on",
}
NOCAP_DIRS = {"all_fine": "fine_nocap", "all_coarse": "coarse_nocap"}

# dataset -> list of (policy stamp, reference stamp) folder pairs
DATASETS = {
    "HM3D": [("2026-10-11_ckpt4000000_val20", "2026-10-05_final_val20_s1"),
             ("2026-10-11_ckpt4000000_sens9", "2026-10-05_final_sens9_s1")],
    "MP3D": [("2026-10-11_ckpt4000000_mp3d45", "2026-10-05_final_mp3d45_s1")],
    "Gibson": [(f"2026-10-11_ckpt4000000_gibson147{c}", f"2026-10-07_final_gibson147{c}")
               for c in ("_c0", "_c1", "_c2")],
}

# dataset -> the set folders of a checkpoint evaluation (--ckpt)
CKPT_SETS = {"HM3D": ["val20", "sens9"], "MP3D": ["mp3d45_c0", "mp3d45_c1"],
             "Gibson": ["gib147_c0", "gib147_c1", "gib147_c2"]}

# x positions: log2 of the budget, plus a separate column for "no cap"
X_INF = np.log2(64) + 1.35
X_COL = (X_INF - 0.5, X_INF + 0.5)


def bx(b):
    return np.log2(np.asarray(b, dtype=float))


def read_csv(folder, mb):
    f = folder / f"mem{mb}mb.csv"
    if not f.exists():
        return None
    df = pd.read_csv(f)
    df = df[df["condition"] != "MEAN"]
    return df[["ep_idx", "success", "mem_max_mb"]].astype(float)


def load_all(ckpt=None):
    """One row per (dataset, method, budget) with the success rate and the mean
    peak memory over the episodes of the set. ckpt = (tag, steps) takes the
    policy from that checkpoint evaluation."""
    rows = []
    for name, pairs in DATASETS.items():
        per = {}   # (method, budget) -> list of episode frames
        if ckpt:
            pols = [f"ckpt_eval_{ckpt[0]}_{ckpt[1]}_{s}" for s in CKPT_SETS[name]]
        else:
            pols = [pol for pol, _ in pairs]
        for pol in pols:
            for b in BUDGETS:
                df = read_csv(EVALS / pol / ARM_DIRS["policy"], b)
                if df is not None:
                    per.setdefault(("policy", b), []).append(df)
        for _, ref in pairs:
            for m, sub in ARM_DIRS.items():
                if m == "policy":
                    continue
                for b in BUDGETS:
                    df = read_csv(EVALS / ref / sub, b)
                    if df is not None:
                        per.setdefault((m, b), []).append(df)
            for m, sub in NOCAP_DIRS.items():
                df = read_csv(EVALS / ref / sub, 64)
                if df is not None:
                    per.setdefault((m, np.inf), []).append(df)
        n = max(sum(len(d) for d in v) for v in per.values())
        for (m, b), frames in per.items():
            df = pd.concat(frames)
            rows.append(dict(dataset=name, n=len(df), method=m, budget=b,
                             k=int(df.success.sum()), success=df.success.mean(),
                             peak_mb=df.mem_max_mb.mean()))
        for (m, b), frames in per.items():
            got = sum(len(d) for d in frames)
            if got != n:
                print(f"warning: {name} {m} {b} MB has {got} episodes, expected {n}")
    return pd.DataFrame(rows)


def style():
    mpl.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "text.color": INK, "axes.labelcolor": INK_2,
        "xtick.color": INK_2, "ytick.color": INK_2,
        "axes.edgecolor": BASELINE, "axes.linewidth": 0.6,
        "grid.color": GRID, "grid.linewidth": 0.5,
        "font.size": 7, "axes.titlesize": 7.5, "axes.titleweight": "bold",
        "axes.labelsize": 7, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
        "legend.fontsize": 6.8, "legend.frameon": False,
        "xtick.major.size": 2, "ytick.major.size": 2,
        "xtick.major.width": 0.5, "ytick.major.width": 0.5,
        "pdf.fonttype": 42, "ps.fonttype": 42,
    })


def style_axis(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", which="major", color=GRID, lw=0.5, zorder=0)
    ax.set_axisbelow(True)


def plot_method(ax, d, m, col):
    label, color, marker, ls = METHODS[m]
    dm = d[d.method == m]
    fin = dm[np.isfinite(dm.budget)].sort_values("budget")
    ax.plot(bx(fin.budget), fin[col], color=color, ls=ls, lw=1.1, marker=marker,
            ms=2.6, mew=0.6, mfc=SURFACE if m.startswith("all") else color,
            label=label, zorder=3)
    nc = dm[np.isinf(dm.budget)]
    if len(nc):
        ax.plot([X_INF], nc[col], marker=marker, ms=2.6, mfc=SURFACE, mec=color,
                mew=0.6, ls="none", zorder=4)


def setup_x(ax, bottom):
    ax.set_xlim(-0.35, X_COL[1])
    major = [1, 2, 4, 8, 16, 32, 64]
    ax.set_xticks(list(bx(major)) + [X_INF])
    ax.set_xticks(bx([3, 5, 6]), minor=True)
    ax.tick_params(axis="x", which="minor", length=1.5, width=0.5, color=INK_2)
    ax.set_xticklabels([str(b) for b in major] + ["$\\infty$"])
    ax.tick_params(axis="x", labelbottom=bottom)
    ax.axvspan(*X_COL, color=NOCAP_BG, lw=0, zorder=0)
    # axis break marks before the "no cap" column
    kw = dict(transform=ax.get_xaxis_transform(), color=INK, lw=0.6,
              clip_on=False, zorder=10)
    for dx in (-0.06, 0.06):
        ax.plot([X_COL[0] + dx - 0.06, X_COL[0] + dx + 0.06], [-0.03, 0.03], **kw)


def success_panel(ax, d):
    d = d.assign(success=d.success * 100)
    for m in ("all_fine", "all_coarse"):
        nc = d[(d.method == m) & np.isinf(d.budget)]
        if len(nc):
            ax.axhline(nc.success.iloc[0], color=METHODS[m][1], lw=0.6,
                       ls=(0, (6, 3)), alpha=0.55, zorder=1)
    for m in METHODS:
        plot_method(ax, d, m, "success")
    ax.set_ylim(0, 102)
    ax.set_yticks([0, 20, 40, 60, 80, 100])


def memory_panel(ax, d, label_region):
    ax.set_yscale("log", base=2)
    xs = np.linspace(-0.35, np.log2(64), 50)
    ax.fill_between(xs, 2 ** xs, 400, color=NOCAP_BG, lw=0, zorder=0)
    ax.plot(xs, 2 ** xs, color=INK_3, lw=0.8, zorder=1)
    nc = d[(d.method == "all_fine") & np.isinf(d.budget)]
    if len(nc):
        ax.axhline(nc.peak_mb.iloc[0], color=METHODS["all_fine"][1], lw=0.6,
                   ls=(0, (6, 3)), alpha=0.55, zorder=1)
    for m in METHODS:
        plot_method(ax, d, m, "peak_mb")
    if label_region:
        ax.text(-0.2, 120, "memory > budget:\nblocked by the memory guard",
                color=INK_2, fontsize=6.3, ha="left", va="top",
                style="italic", linespacing=1.0)
    ax.set_ylim(0.7, 150)
    ticks = [1, 4, 16, 64]
    ax.set_yticks(ticks)
    ax.set_yticklabels([str(t) for t in ticks])
    ax.set_yticks([2, 8, 32, 128], minor=True)
    ax.tick_params(axis="y", which="minor", length=1.5, width=0.5,
                   color=INK_2, labelleft=False)
    ax.grid(axis="y", which="minor", color=GRID, lw=0.4, zorder=0)


def fig_grid(df, out, rows=("success", "memory")):
    names = list(DATASETS)
    nr, nc = len(rows), len(names)
    height = 0.3 + 1.62 * nr
    fig, axes = plt.subplots(nr, nc, figsize=(TEXT_WIDTH, height), squeeze=False,
                             gridspec_kw=dict(wspace=0.09, hspace=0.16))
    fig.subplots_adjust(top=1 - 0.19 / height)
    for j, name in enumerate(names):
        d = df[df.dataset == name]
        for i, r in enumerate(rows):
            ax = axes[i, j]
            if r == "success":
                success_panel(ax, d)
            else:
                memory_panel(ax, d, label_region=(j == 0))
            setup_x(ax, bottom=(i == nr - 1))
            style_axis(ax)
            if j > 0:
                ax.tick_params(axis="y", labelleft=False)
        axes[0, j].set_title(f"{name}  ({int(d.n.max())} episodes)", color=INK,
                             pad=4, loc="center")
    ylabels = {"success": "Success rate (%)", "memory": "Max memory used (MB)"}
    for i, r in enumerate(rows):
        axes[i, 0].set_ylabel(ylabels[r])
    axes[-1, nc // 2].set_xlabel("Memory budget (MB)")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    keep = [labels.index(METHODS[m][0]) for m in METHODS]
    handles = [handles[i] for i in keep]
    labels = [labels[i] for i in keep]
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False,
               bbox_to_anchor=(0.5, 1.0), handlelength=2.6, columnspacing=1.4)
    fig.savefig(out + ".pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(out + ".png", bbox_inches="tight", pad_inches=0.02, dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default=str(Path(__file__).resolve().parent.parent
                                           / "figures" / "admission_guard"))
    ap.add_argument("--ckpt", metavar="TAG:STEPS",
                    help="policy from a checkpoint evaluation, e.g. stg_perturb:1500000")
    ap.add_argument("--label", help="legend label of the policy curve")
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    style()
    ckpt = tuple(args.ckpt.split(":")) if args.ckpt else None
    if args.label:
        METHODS["policy"] = (args.label,) + METHODS["policy"][1:]
    stem = f"_{ckpt[0]}_{ckpt[1]}" if ckpt else ""
    df = load_all(ckpt)
    df.to_csv(os.path.join(args.outdir, f"results_datasets{stem}.csv"), index=False,
              float_format="%.4f")
    fig_grid(df, os.path.join(args.outdir, f"fig_datasets{stem}"))
    fig_grid(df, os.path.join(args.outdir, f"fig_datasets_sr{stem}"), rows=("success",))
    print(df.pivot_table(index=["dataset", "method"], columns="budget",
                         values="k", aggfunc="first").to_string())
