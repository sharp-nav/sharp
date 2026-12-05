#!/usr/bin/env python3
"""The 2D map of the planner around a change of flight height, with the map restarted or kept.

    python scripts/fig_height.py --episode 643 --direction up [--dumps <dir>] [--outdir paper/reports/figures] [--tag far10]
                                 [--name fig_height] [--stops]

Five map panels with the same crop and scale, and one plot. Top row: the map just before the height change,
the same for both variants; the map one frame after it when the 3D map is discarded
(restart); and when it is kept and the band is drawn again from the stored voxels (keep),
both with the route planned to C at that step. The height changes at B, or at the first
point after B that is free at the second height. Bottom row: the map of each variant on
arrival at C with the path taken from B, which shows how much of the scene the restarted
map had to see again. The plot gives the straight-line distance to C against the steps
since B for both variants. The panels are lettered (a) to (f) in reading order. With
--stops a disc marks every place where the robot stood still for several steps, turning
or blocked, with an area proportional to the number of steps. The data are the per-step dumps of the evaluation
(+fig_step_dump_dir), one folder per variant: <dumps>/<direction>_{restart,reslice}/ep<NNNN>/.
The variant that keeps the 3D map is the change mode "reslice" of the evaluation; --kept keep
draws instead the 2D map that is kept as it is and only receives the new frames.
"""
import argparse
import glob
from pathlib import Path
import os

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

TEXT_WIDTH = 6.875   # inches, two-column text width
SURFACE = "#ffffff"
INK, INK_2 = "#0b0b0b", "#52514e"
C_UNKNOWN, C_FREE, C_OBST = "#f1f0ec", "#dcdad2", "#3a3936"
C_ROUTE, C_B, C_C, C_H = "#52514e", "#009E73", "#D55E00", "#CC79A7"
C_VAR = {"restart": "#E69F00", "keep": "#0072B2"}   # path, stops and curve of each variant
CELL_M = 0.05


def load_run(folder):
    """Per-step obstacle and explored maps, robot cells and routes of one run."""
    steps = []
    for f in sorted(glob.glob(str(folder / "step_*.npz"))):
        z = np.load(f)
        h, w = z["map_shape"]
        bits = lambda k: np.unpackbits(z[k])[: h * w].reshape(h, w).astype(bool)
        route = None
        if "vf_route_real" in z.files and len(z["vf_route_real"]):
            route = z["vf_route_real"] + z["vf_win"][[0, 2]]
        steps.append(dict(obst=bits("obst_bits"), expl=bits("expl_bits"), goal=z["goal_rc"],
                          rc=np.array([z["pose"][3], z["pose"][2]]) / CELL_M, route=route))
    return steps


def goal_step(run):
    """First step whose goal is C: the arrival at B."""
    g0 = run[0]["goal"]
    return next(i for i, s in enumerate(run) if not np.array_equal(s["goal"], g0))


def change_step(restart, keep):
    """First step at which the two variants differ: the height change."""
    return next(i for i, (a, b) in enumerate(zip(restart, keep))
                if not (np.array_equal(a["expl"], b["expl"]) and np.array_equal(a["obst"], b["obst"])))


def stops(leg, least=3, radius=10):
    """(row, col, steps) of the places where the robot stood still: stays of at least
    `least` steps at one point, merged when they lie within `radius` cells of each other."""
    out, i = [], 0
    while i < len(leg) - 1:
        j = i
        while j + 1 < len(leg) and np.allclose(leg[j + 1], leg[i]):
            j += 1
        if j - i >= least:
            for q in out:
                if np.hypot(q[0] - leg[i][0], q[1] - leg[i][1]) <= radius:
                    q[2] += j - i
                    break
            else:
                out.append([leg[i][0], leg[i][1], j - i])
        i = j + 1
    return out


def draw(ax, s, crop, title, b_rc, c_rc, walked=None, taken=None, route=True, h_rc=None, color=None, show_stops=False):
    r0, r1, c0, c1 = crop
    img = np.zeros(s["obst"].shape, dtype=np.uint8)
    img[s["expl"]] = 1
    img[s["obst"]] = 2
    ax.imshow(img[r0:r1, c0:c1], cmap=ListedColormap([C_UNKNOWN, C_FREE, C_OBST]), vmin=0, vmax=2,
              interpolation="nearest", extent=(c0, c1, r1, r0))
    if walked is not None:
        ax.plot(walked[:, 1], walked[:, 0], color=INK_2, lw=0.8, zorder=3)
    if taken is not None:
        ax.plot(taken[:, 1], taken[:, 0], color=color, lw=1.4, zorder=3)
        for r, c, m in (stops(taken) if show_stops else []):
            ax.scatter([c], [r], s=3.0 * m, fc=color, ec=SURFACE, lw=0.4, alpha=0.55, zorder=4)
            if m >= 8:
                ax.annotate(f"{m} steps", (c, r), xytext=(-(3.0 * m) ** 0.5 / 2 - 2, 0), textcoords="offset points",
                            ha="right", va="center", fontsize=6.5, color=INK, zorder=7,
                            path_effects=[pe.withStroke(linewidth=2, foreground=SURFACE)])
    if route and s["route"] is not None:
        ax.plot(s["route"][:, 1], s["route"][:, 0], color=C_ROUTE, lw=1.0, ls=(0, (3, 1.5)), zorder=4)
    if h_rc is not None:
        ax.plot(h_rc[1], h_rc[0], marker="D", ms=4.5, mfc=C_H, mec=SURFACE, mew=0.7, zorder=5)
    ax.plot(b_rc[1], b_rc[0], marker="o", ms=5, mfc=C_B, mec=SURFACE, mew=0.7, zorder=5)
    halo = [pe.withStroke(linewidth=2, foreground=SURFACE)]
    ax.annotate("B", (b_rc[1], b_rc[0]), xytext=(5, 5), textcoords="offset points", fontsize=7.5, fontweight="bold",
                color=INK, zorder=6, path_effects=halo)
    if c_rc is not None:
        ax.plot(c_rc[1], c_rc[0], marker="*", ms=8, mfc=C_C, mec=SURFACE, mew=0.6, zorder=5)
        ax.annotate("C", (c_rc[1], c_rc[0]), xytext=(5, 5), textcoords="offset points", fontsize=7.5, fontweight="bold",
                    color=INK, zorder=6, path_effects=halo)
    ax.set_title(title, fontsize=7.5, pad=3, loc="left")
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_color("#c3c2b7"); sp.set_linewidth(0.6)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episode", type=int, required=True)
    ap.add_argument("--direction", choices=["up", "down"], required=True)
    ap.add_argument("--dumps", type=Path, default=Path(os.environ.get('SHARP_RUNS', 'runs')) / 'fig_height_sharp45')
    ap.add_argument("--outdir", type=Path, default=Path(__file__).resolve().parent.parent / "paper" / "reports" / "figures")
    ap.add_argument("--after", type=int, default=1, help="frames after the height change shown in the top right panels")
    ap.add_argument("--tag", default="", help="suffix of the output name")
    ap.add_argument("--name", default="", help="output file name without extension (default: episode, direction and tag)")
    ap.add_argument("--stops", action="store_true", help="mark where the robot stood still on the way to C")
    ap.add_argument("--kept", default="reslice", choices=["reslice", "keep"],
                    help="change mode drawn as Keep: the 3D map drawn again in the new band (reslice) or the old 2D map (keep)")
    a = ap.parse_args()
    runs = {v: load_run(a.dumps / f"{a.direction}_{m}" / f"ep{a.episode:04d}") for v, m in (("restart", "restart"), ("keep", a.kept))}
    kb = goal_step(runs["keep"])                       # arrival at B
    k = change_step(runs["restart"], runs["keep"])     # height change
    before = runs["keep"][k - 1]
    b_rc, c_rc = runs["keep"][kb]["rc"], runs["keep"][kb]["goal"]
    h_rc = runs["keep"][k]["rc"] if k - kb > 1 else None   # drawn only when the change is not at B
    walked = np.array([s["rc"] for s in runs["keep"][:k + 1]])
    legs = {v: np.array([s["rc"] for s in r[kb:]]) for v, r in runs.items()}

    # one crop for the three panels: what was explored on arrival at B, C and both second legs
    rr, cc = np.nonzero(before["expl"])
    pts = np.vstack([np.c_[rr, cc], c_rc[None], legs["restart"], legs["keep"]])
    pad = 12
    r0, c0 = np.floor(pts.min(0)).astype(int) - pad
    r1, c1 = np.ceil(pts.max(0)).astype(int) + pad
    crop = (max(r0, 0), min(r1, before["obst"].shape[0]), max(c0, 0), min(c1, before["obst"].shape[1]))
    aspect = (crop[1] - crop[0]) / (crop[3] - crop[2])

    mpl.rcParams.update({"figure.facecolor": SURFACE, "savefig.facecolor": SURFACE, "text.color": INK,
                         "font.size": 7, "legend.fontsize": 6.5, "legend.frameon": False,
                         "pdf.fonttype": 42, "ps.fonttype": 42})
    pw = (TEXT_WIDTH - 0.1) / 3
    ph = pw * aspect
    H = 2 * ph + 0.9
    fig, axes = plt.subplots(2, 3, figsize=(TEXT_WIDTH, H))
    n = {v: len(r) - 1 - kb for v, r in runs.items()}
    draw(axes[0, 0], before, crop, "(a) Before the height change" if h_rc is not None else "(a) Arrival at B",
         b_rc, c_rc, walked=walked, route=False, h_rc=h_rc)
    for col, v, name, la, lb in ((1, "restart", "Restart", "b", "e"), (2, "keep", "Keep", "c", "f")):
        draw(axes[0, col], runs[v][k + a.after], crop, f"({la}) {name}, right after the change", b_rc, c_rc, h_rc=h_rc)
        draw(axes[1, col], runs[v][-1], crop, f"({lb}) {name}, on arrival at C", b_rc, c_rc,
             taken=legs[v], route=False, h_rc=h_rc, color=C_VAR[v], show_stops=a.stops)
    # 2 m scale bar in the first panel
    y0 = crop[1] - 8
    x0 = crop[2] + 8 if c_rc[1] > (crop[2] + crop[3]) / 2 else crop[3] - 8 - 2 / CELL_M   # the bottom corner away from C
    axes[0, 0].plot([x0, x0 + 2 / CELL_M], [y0, y0], color=INK, lw=1.5, solid_capstyle="butt", zorder=6)
    axes[0, 0].text(x0 + 1 / CELL_M, y0 - 4, "2 m", ha="center", va="bottom", fontsize=6.3, color=INK, zorder=6,
                    path_effects=[pe.withStroke(linewidth=2, foreground=SURFACE)])
    # distance to C against the steps since B
    ax = axes[1, 0]
    ax.set_box_aspect(aspect)
    for v, name in (("restart", "Restart"), ("keep", "Keep")):
        d = np.linalg.norm(legs[v] - c_rc[None], axis=1) * CELL_M
        ax.plot(np.arange(len(d)), d, color=C_VAR[v], lw=1.4)
        i = int(np.nonzero(d > 0.5 * d.max())[0][-1])   # on the final descent
        side = 1 if v == "restart" else -1   # restart is the right curve
        ax.annotate(f"{name}\n{n[v]} steps", (i, d[i]), xytext=(5 * side, 0), textcoords="offset points",
                    ha="left" if side > 0 else "right", va="center", fontsize=6.5, color=INK)
    if k > kb:
        ax.axvline(k - kb, color=C_H, lw=0.8, ls=(0, (2, 2)), zorder=1)
        ax.annotate("height change", (k - kb, 0), xytext=(-2, 3), textcoords="offset points", rotation=90,
                    ha="right", va="bottom", fontsize=6, color=INK_2)
    ax.set_xlabel("Steps since B", fontsize=6.5, labelpad=1)
    ax.set_ylabel("Distance to C (m)", fontsize=6.5, labelpad=1)
    ax.set_ylim(bottom=0)
    ax.set_xlim(0, 1.14 * max(n.values()))
    ax.tick_params(labelsize=6, length=2, pad=1.5, colors=INK_2)
    ax.grid(True, color="#e4e2dc", lw=0.5)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#c3c2b7"); ax.spines[side].set_linewidth(0.6)
    ax.set_title("(d) Distance to C", fontsize=7.5, pad=3, loc="left")
    handles = [Patch(fc=C_OBST, label="obstacle"), Patch(fc=C_FREE, label="explored, free"),
               Patch(fc=C_UNKNOWN, ec="#c3c2b7", lw=0.5, label="unexplored"),
               Line2D([], [], color=INK_2, lw=0.8, label="path up to the height change" if h_rc is not None else "path from A to B"),
               Line2D([], [], color=C_ROUTE, lw=1.0, ls=(0, (3, 1.5)), label="route planned to C"),
               Line2D([], [], color=C_VAR["restart"], lw=1.4, label="path from B to C, restart"),
               Line2D([], [], color=C_VAR["keep"], lw=1.4, label="path from B to C, keep"),
               Line2D([], [], ls="none", marker="o", ms=5, mfc=C_B, mec=SURFACE,
                      label="B, the first goal" if h_rc is not None else "B, where the height changes"),
               Line2D([], [], ls="none", marker="*", ms=8, mfc=C_C, mec=SURFACE, label="C, the second goal")]
    if h_rc is not None:
        handles.insert(-1, Line2D([], [], ls="none", marker="D", ms=4.5, mfc=C_H, mec=SURFACE, label="height change"))
    if a.stops:
        handles.insert(-2, Line2D([], [], ls="none", marker="o", ms=7, mfc="#8a8880", mec=SURFACE, alpha=0.6, label="steps standing still"))
    fig.legend(handles=handles,
               loc="lower center", ncol=5, handlelength=1.6, columnspacing=1.4, labelspacing=0.4, bbox_to_anchor=(0.5, 0.0))
    fig.subplots_adjust(left=0.005, right=0.995, top=1 - 0.2 / H, bottom=0.42 / H, wspace=0.03, hspace=0.26 / ph)
    pos = ax.get_position()   # room for the axis labels of the plot
    ax.set_position([pos.x0 + 0.055, pos.y0 + 0.04 * ph / H * 3, pos.width - 0.065, pos.height - 0.04 * ph / H * 3])
    a.outdir.mkdir(parents=True, exist_ok=True)
    stem = a.outdir / (a.name or f"fig_height_ep{a.episode:04d}_{a.direction}{'_' + a.tag if a.tag else ''}")
    fig.savefig(f"{stem}.pdf", dpi=600)
    fig.savefig(f"{stem}.png", dpi=250)
    print(f"{stem}.pdf: B at step {kb}, height change at step {k}, steps from B to C restart {n['restart']}, keep {n['keep']}")


if __name__ == "__main__":
    main()
