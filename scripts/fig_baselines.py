#!/usr/bin/env python3
"""Success and peak memory against the memory budget, for SHARP and every baseline.

    python scripts/fig_baselines.py [--sets htest mp3d gib] [--outdir paper/figures]

Top panel: share of solved episodes at each budget. Bottom panel: peak memory of the
3D map, averaged over the episodes, with the budget itself as the diagonal. The runs
with a budget are lines; the runs without a memory limit are open markers in the last
column. For the fixed resolutions and MAP-ADAPT these are the runs without the guard. The
rule-based allocators read the budget, so their point there is a run at a budget the guard
never reaches (INF_FROM), checked by its count of refused voxels. The episodes of the chosen sets are pooled, and
a set is used only when every method has all of its episodes at every budget.
MAP-ADAPT is drawn with its own byte count.
"""
import argparse
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from paper_data import BASE_ROWS, EPS, INF_FROM

COL_WIDTH = 3.25   # inches, one column
SURFACE = "#ffffff"
INK, INK_2, GRID = "#0b0b0b", "#52514e", "#e4e2dc"
BUDGETS = [1, 2, 3, 4, 5, 6, 8, 16, 32, 64, 128]
X_INF = 300        # where the unlimited runs sit on the log axis
X_EDGE = 128 * 1.45   # left edge of the column of the unlimited runs
NAMES = {"val": "HM3D validation", "htest": "HM3D test", "mp3d": "MP3D", "gib": "Gibson"}

# key -> (label, color, line style, marker, line width); the fixed resolutions take
# the colors of their voxel level in the behaviour figure
STYLE = {
    "sharp":      ("SHARP",                 INK,       "-",            "o", 1.8),
    "bcut":       ("Budget cut",            "#0072B2", "-",            "s", 1.0),
    "reserve":    ("Reserve rule",          "#8a8880", "-",            "v", 0.9),
    "radius":     ("Fine near, coarse far", "#8a8880", (0, (4, 1.5)),  "^", 0.9),
    "forget":     ("Fine near, erase far",  "#8a8880", (0, (1, 1)),    "x", 0.9),
    "mapadapt":   ("MAP-ADAPT",            "#D55E00", "-",            "P", 1.0),
    "fine":       ("All fine",              "#CC79A7", "-",            "o", 1.0),
    "medium":     ("All medium",            "#E69F00", "-",            "o", 1.0),
    "coarse":     ("All coarse",            "#56B4E9", "-",            "o", 1.0),
}
ORDER = ["sharp", "bcut", "reserve", "radius", "forget", "mapadapt", "fine", "medium", "coarse"]


def pooled(sets):
    """{key: {budget or None: (success %, peak memory MB)}} over the pooled episodes."""
    out = {}
    for key, fn, unlimited, memcol in BASE_ROWS:
        row = {}
        for mb in BUDGETS + ([None] if unlimited else []):
            frames = [fn(ds, mb) for ds in sets]
            if any(f is None for f in frames):
                continue
            d = pd.concat(frames)
            row[mb] = (100 * d["success"].mean(), d[memcol].astype(float).mean())
        if key in INF_FROM:
            frames = [fn(ds, INF_FROM[key]) for ds in sets]
            if all(f is not None for f in frames):
                d = pd.concat(frames)
                assert (d["adm_voxels_refused"].astype(float) == 0).all(), f"{key}: the guard refuses at {INF_FROM[key]} MB"
                row[None] = (100 * d["success"].mean(), d[memcol].astype(float).mean())
        out[key] = row
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", nargs="+", default=["htest", "mp3d", "gib"], choices=list(EPS))
    ap.add_argument("--outdir", type=Path, default=Path(__file__).resolve().parent.parent / "paper" / "figures")
    a = ap.parse_args()
    data = pooled(a.sets)
    n = sum(len(EPS[s]) for s in a.sets)

    mpl.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK_2, "ytick.color": INK_2,
        "font.size": 7, "axes.labelsize": 7, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
        "legend.fontsize": 6.2, "legend.frameon": False, "pdf.fonttype": 42, "ps.fonttype": 42,
        "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    })
    fig, (ax_s, ax_m) = plt.subplots(2, 1, figsize=(COL_WIDTH, 4.3), sharex=True,
                                     gridspec_kw=dict(height_ratios=[1.15, 1], hspace=0.08))
    for ax in (ax_s, ax_m):
        ax.set_xscale("log", base=2)
        ax.grid(True, which="major", color=GRID, lw=0.5)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.axvspan(X_EDGE, X_INF * 1.45, color="#f3f2ee", lw=0, zorder=0)   # the unlimited runs

    ax_m.plot(BUDGETS, BUDGETS, color=INK_2, lw=0.7, ls=(0, (2, 2)), zorder=1)
    ax_m.annotate("budget", (20, 20), xytext=(-3, 3), textcoords="offset points", rotation=38,
                  ha="right", va="bottom", fontsize=6, color=INK_2)

    handles = []
    for z, key in enumerate(reversed(ORDER)):
        label, color, ls, marker, lw = STYLE[key]
        row = data[key]
        xs = [mb for mb in BUDGETS if mb in row]
        big = key == "sharp"
        kw = dict(color=color, ls=ls, lw=lw, marker=marker, ms=3.6 if big else 2.6,
                  mfc=color, mec=SURFACE if big else color, mew=0.5, zorder=3 + z)
        h, = ax_s.plot(xs, [row[mb][0] for mb in xs], label=label, **kw)
        ax_m.plot(xs, [row[mb][1] for mb in xs], **kw)
        handles.append(h)
        if None in row:   # unlimited run: open marker in the last column, joined to the largest budget
            for ax, i in ((ax_s, 0), (ax_m, 1)):
                ax.plot([xs[-1], X_INF], [row[xs[-1]][i], row[None][i]], color=color, ls=ls, lw=0.7 * lw,
                        alpha=0.55, zorder=2 + z)
                ax.plot([X_INF], [row[None][i]], ls="none", marker=marker, ms=4.2, mfc=SURFACE, mec=color, mew=1.0, zorder=3 + z)
    handles = handles[::-1]

    ax_s.set_ylabel("Success Rate (%)")
    ax_s.set_ylim(0, 103)
    ax_m.set_yscale("log", base=2)
    ax_m.set_ylabel("Peak memory (MB)")
    ax_m.set_yticks([1, 2, 4, 8, 16, 32, 64])
    ax_m.set_yticklabels(["1", "2", "4", "8", "16", "32", "64"])
    ax_m.set_ylim(0.8, 90)
    ax_m.set_xlim(0.85, X_INF * 1.45)
    ax_m.set_xticks([1, 2, 4, 8, 16, 32, 64, 128, X_INF])
    ax_m.set_xticklabels(["1", "2", "4", "8", "16", "32", "64", "128", r"$\infty$"])
    ax_m.minorticks_off(); ax_s.minorticks_off()
    ax_m.set_xlabel("Memory budget (MB)")
    leg = fig.legend(handles=handles, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.0),
                     handlelength=1.8, columnspacing=0.7, handletextpad=0.4, labelspacing=0.35,
                     borderaxespad=0.2)
    fig.subplots_adjust(left=0.135, right=0.985, bottom=0.085, top=0.845)
    fig.canvas.draw()
    box = leg.get_window_extent().transformed(fig.transFigure.inverted())
    assert box.x0 >= 0.0 and box.x1 <= 1.0, f"legend runs outside the figure: {box.x0:.3f} to {box.x1:.3f}"

    a.outdir.mkdir(parents=True, exist_ok=True)
    stem = a.outdir / "fig_baselines"
    fig.savefig(f"{stem}.pdf")
    fig.savefig(f"{stem}.png", dpi=300)
    print(f"{stem}.pdf: {' + '.join(NAMES[s] for s in a.sets)}, {n} episodes")
    for key in ORDER:
        print(f"  {STYLE[key][0]:24s}" + " ".join(f"{data[key][mb][0]:5.1f}" if mb in data[key] else "    ." for mb in BUDGETS + [None]))


if __name__ == "__main__":
    main()
