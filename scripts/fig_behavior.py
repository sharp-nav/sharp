"""
Qualitative behaviour figure (full text width): one HM3D episode, five maps.

  fig_behavior.pdf / .png   2 x 5 grid. Columns: unlimited all coarse,
                            SHARP at a small budget (2 MB by default),
                            8 and 64 MB, unlimited all fine.
                            Row 1: the planner's 2D map at the end of the
                            episode (obstacles, explored free space, robot
                            path, start, goal), same crop and scale in every
                            panel. Row 2: the 3D voxel map of the same run up
                            to the top of the height band in which split and
                            merge act (100 cm), each voxel drawn as a cube,
                            same camera in every panel.
                            Every panel is split along its diagonal. Above the
                            diagonal: the map as is (row 1) and the voxels in
                            their mean observed colour (row 2). Below it: the
                            voxel size, in row 1 for each obstacle cell (the
                            finest voxel in the planner's height band that
                            paints it) and in row 2 for every voxel.
  fig_behavior_<row>_<column>.pdf / .png
                            the ten panels on their own.

Input: one npz per run, written by the evaluation with +fig_dump_dir=<dir>
(final planner map, robot poses per step, voxel keys, hit counts and RGB sums
per level). The 3D view is an orthographic z-buffer render of the voxel cubes
done in numpy, so it needs no OpenGL context.

The episode is HM3D val episode 594 (scene QaLdnwvtxbs, val20 set):
SHARP solves it at 1, 2, 8 and 64 MB and the all-fine map solves it, while the
all-coarse map closes the narrow passage between the start corridor and the
goal room and the robot stays stuck there for the full 500 steps.

Usage:  python scripts/fig_behavior.py [--data figures/fig_behavior_data] \
            [--outdir paper/reports/figures] [--low-mb 2]
        python scripts/fig_behavior.py --data <dir> --name fig_guard --width 4.6 \
            --columns "policy_2mb=SHARP, 2 MB, guard on" "policy_guard_off_2mb=SHARP, 2 MB, guard off"
--columns replaces the five columns by any runs of the data folder, as stem=title.
The data folder holds coarse_nocap.npz, policy_<low>mb.npz, policy_8mb.npz,
policy_64mb.npz and fine_nocap.npz.
"""
import argparse
from pathlib import Path

import matplotlib as mpl
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

TEXT_WIDTH = 6.875   # inches, two-column text width

SURFACE = "#fcfcfb"
INK, INK_2 = "#0b0b0b", "#52514e"
C_SPLIT = "#898781"   # the diagonal
# Row 1 colours. Okabe-Ito blue / bluish green / vermillion for path, start and
# goal (colour-blind safe), neutral greys for the map itself.
C_UNKNOWN = SURFACE
C_FREE = "#dcdad2"
C_OBST = "#3a3936"
C_PATH = "#0072B2"
C_START = "#009E73"
C_GOAL = "#D55E00"
# Voxel size, Okabe-Ito reddish purple / orange / sky blue: distinct from each
# other under the common colour-vision deficiencies and from the path, start
# and goal colours above.
LEVEL_COLORS = ["#CC79A7", "#E69F00", "#56B4E9"]       # L0 5 cm, L1 10 cm, L2 20 cm
LEVEL_LABELS = ["fine voxel (5 cm)", "medium voxel (10 cm)", "coarse voxel (20 cm)"]

# Planner height band (cm above the start floor). Row 1 tests it at the centre
# of a voxel's 20 cm ancestor block, as the 2D obstacle repaint does.
BAND_CM = (25.0, 89.0)

# 3D view: azimuth of the camera around the vertical axis (deg, 0 = +x) and
# elevation above the floor plane (deg). -90 puts the camera south of the
# scene, so x runs left to right and y bottom to top as in row 1.
VIEW_AZIM = -72.0
VIEW_ELEV = 52.0
# Row 2 shows the voxels up to the top of the band in which split and merge
# act. As in the map code, a 20 cm block is in band when its vertical extent
# overlaps BAND_CM, i.e. block index floor(z / 20 cm) in [25 // 20, 89 // 20]
# = [1, 4]: the blocks from 20 to 100 cm. Everything above (block index >= 5,
# z >= 100 cm) is dropped; the floor below the band is kept.
BLOCK_CM = 20.0
TOP_BLOCK = int(BAND_CM[1] // BLOCK_CM)
RENDER_PX = 900       # width of one 3D panel in pixels
FACE_SHADE = {"top": 1.0, "x": 0.78, "y": 0.62}
NO_RGB = np.array([0.6, 0.6, 0.6])


def columns(low_mb):
    return [   # (npz stem, column title)
        ("coarse_nocap", "All coarse, unlimited"),
        (f"policy_{low_mb}mb", f"SHARP, {low_mb} MB"),
        ("policy_8mb", "SHARP, 8 MB"),
        ("policy_64mb", "SHARP, 64 MB"),
        ("fine_nocap", "All fine, unlimited"),
    ]


def setup_style():
    mpl.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE, "text.color": INK,
        "font.size": 7, "axes.titlesize": 7.5, "axes.titleweight": "bold",
        "legend.fontsize": 6.8, "legend.frameon": False,
        "pdf.fonttype": 42, "ps.fonttype": 42,
    })


def upper_left(fx, fy):
    """True above the panel diagonal from the bottom-left to the top-right
    corner; fx, fy are positions in the panel in [0, 1], y pointing up."""
    return fy > fx


# ── data ─────────────────────────────────────────────────────────────────────

def load(path):
    d = dict(np.load(path))
    res = float(d["map_res_cm"])
    off = d["offset_xy_cm"]
    traj = d["traj"]                       # (T, 4): world x, y cm; map x, y m
    # Path in world cm. abs_pose is the world pose; fall back to the planner's
    # map-frame pose where it is missing.
    wx, wy = traj[:, 0], traj[:, 1]
    bad = ~np.isfinite(wx)
    if bad.any():
        wx = np.where(bad, traj[:, 2] * 100.0 - off[0], wx)
        wy = np.where(bad, traj[:, 3] * 100.0 - off[1], wy)
    d["path_xy_cm"] = np.stack([wx, wy], 1)
    gr, gc = d["goal_rc"]
    d["goal_xy_cm"] = np.array([(gc + 0.5) * res - off[0], (gr + 0.5) * res - off[1]])
    # Voxels: lower corner and edge length in cm, level, mean colour in [0, 1].
    los, sizes, levels, cols = [], [], [], []
    base = float(d["base_res_cm"])
    for k, sh in enumerate(d["level_shifts"]):
        keys = d[f"keys_l{k}"].astype(np.float64)
        if len(keys) == 0:
            continue
        s = base * (1 << int(sh))
        hits = np.maximum(d[f"hits_l{k}"].astype(np.float64), 1.0)
        rgb = d[f"rgb_sum_l{k}"] / hits[:, None]
        rgb = np.where(np.isfinite(rgb), np.clip(rgb, 0, 1), NO_RGB)
        los.append(keys * s)
        sizes.append(np.full(len(keys), s))
        levels.append(np.full(len(keys), k))
        cols.append(rgb)
    d["vox_lo"] = np.concatenate(los)
    d["vox_size"] = np.concatenate(sizes)
    d["vox_level"] = np.concatenate(levels)
    d["vox_rgb"] = np.concatenate(cols)
    d["obst_level"] = obstacle_levels(d)
    return d


def obstacle_levels(d):
    """Per 2D cell, the finest level among the voxels in the planner's height
    band whose footprint covers it (-1: none). These are the voxels that paint
    the obstacle channel."""
    res = float(d["map_res_cm"])
    off = d["offset_xy_cm"]
    H, W = d["map2d"].shape[1:]
    out = np.full((H, W), 99, dtype=np.int64)
    shifts = d["level_shifts"]
    top = int(shifts[-1])
    base = float(d["base_res_cm"])
    stride_top = base * (1 << top)
    for k, sh in enumerate(shifts):
        keys = d[f"keys_l{k}"].astype(np.int64)
        if len(keys) == 0:
            continue
        zc = ((keys[:, 2] >> (top - int(sh))) * stride_top + stride_top / 2)
        keys = keys[(zc >= BAND_CM[0]) & (zc <= BAND_CM[1])]
        n = 1 << int(sh)
        for dx in range(n):
            for dy in range(n):
                x = (keys[:, 0] * n + dx + 0.5) * base
                y = (keys[:, 1] * n + dy + 0.5) * base
                c = ((x + off[0]) / res).astype(np.int64)
                r = ((y + off[1]) / res).astype(np.int64)
                ok = (r >= 0) & (r < H) & (c >= 0) & (c < W)
                np.minimum.at(out, (r[ok], c[ok]), k)
    out[out == 99] = -1
    return out


def common_crop(runs, margin_cm=60.0):
    """Bounding box (world cm) of everything any run explored, plus a margin."""
    x0 = y0 = np.inf
    x1 = y1 = -np.inf
    for d in runs.values():
        res = float(d["map_res_cm"])
        off = d["offset_xy_cm"]
        m = (d["map2d"][1] > 0.5) | (d["map2d"][0] > 0.5)
        rr, cc = np.nonzero(m)
        x0 = min(x0, cc.min() * res - off[0]); x1 = max(x1, (cc.max() + 1) * res - off[0])
        y0 = min(y0, rr.min() * res - off[1]); y1 = max(y1, (rr.max() + 1) * res - off[1])
    return np.array([x0 - margin_cm, x1 + margin_cm, y0 - margin_cm, y1 + margin_cm])


def square_crop(c):
    cx, cy = (c[0] + c[1]) / 2, (c[2] + c[3]) / 2
    h = max(c[1] - c[0], c[3] - c[2]) / 2
    return np.array([cx - h, cx + h, cy - h, cy + h])


# ── row 1: planner map ───────────────────────────────────────────────────────

def map_image(d, crop, split=True):
    """RGB image of the cropped planner map, origin at the bottom-left. With
    split, obstacle cells below the diagonal take the colour of their voxel
    size."""
    res = float(d["map_res_cm"])
    off = d["offset_xy_cm"]
    c0 = int(np.floor((crop[0] + off[0]) / res)); c1 = int(np.ceil((crop[1] + off[0]) / res))
    r0 = int(np.floor((crop[2] + off[1]) / res)); r1 = int(np.ceil((crop[3] + off[1]) / res))
    obst = d["map2d"][0] > 0.5
    expl = d["map2d"][1] > 0.5
    lev = d["obst_level"]
    H, W = obst.shape
    img = np.empty((r1 - r0, c1 - c0, 3))
    img[:] = mpl.colors.to_rgb(C_UNKNOWN)
    rr = np.arange(r0, r1); cc = np.arange(c0, c1)
    vr = (rr >= 0) & (rr < H); vc = (cc >= 0) & (cc < W)
    sub_o = np.zeros(img.shape[:2], bool); sub_e = np.zeros(img.shape[:2], bool)
    sub_l = np.full(img.shape[:2], -1)
    sub_o[np.ix_(vr, vc)] = obst[np.ix_(rr[vr], cc[vc])]
    sub_e[np.ix_(vr, vc)] = expl[np.ix_(rr[vr], cc[vc])]
    sub_l[np.ix_(vr, vc)] = lev[np.ix_(rr[vr], cc[vc])]
    img[sub_e] = mpl.colors.to_rgb(C_FREE)
    img[sub_o] = mpl.colors.to_rgb(C_OBST)
    if split:
        xc = ((cc + 0.5) * res - off[0] - crop[0]) / (crop[1] - crop[0])
        yc = ((rr + 0.5) * res - off[1] - crop[2]) / (crop[3] - crop[2])
        below = ~upper_left(xc[None, :], yc[:, None])
        for k, col in enumerate(LEVEL_COLORS):
            img[below & sub_o & (sub_l == k)] = mpl.colors.to_rgb(col)
    ext = [c0 * res - off[0], c1 * res - off[0], r0 * res - off[1], r1 * res - off[1]]
    return img, ext


def draw_map(ax, d, crop, split=True):
    img, ext = map_image(d, crop, split)
    ax.imshow(img, origin="lower", extent=ext, interpolation="none")
    if split:
        ax.plot(crop[:2], crop[2:], color=C_SPLIT, lw=0.5, zorder=2)
    p = d["path_xy_cm"]
    halo = [pe.Stroke(linewidth=2.0, foreground="white"), pe.Normal()]
    ax.plot(p[:, 0], p[:, 1], color=C_PATH, lw=1.0, solid_capstyle="round",
            solid_joinstyle="round", zorder=3, path_effects=halo)
    ax.plot(*p[0], "o", ms=4.2, mfc=C_START, mec="white", mew=0.6, zorder=4)
    ax.plot(*d["goal_xy_cm"], "*", ms=7.5, mfc=C_GOAL, mec="white", mew=0.5, zorder=4)
    ax.set_xlim(crop[0], crop[1]); ax.set_ylim(crop[2], crop[3])
    ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color("#c3c2b7"); s.set_linewidth(0.6)


def add_scale_bar(ax, crop, metres=2.0):
    x1 = crop[1] - 0.06 * (crop[1] - crop[0])
    y = crop[2] + 0.06 * (crop[3] - crop[2])
    ax.plot([x1 - metres * 100, x1], [y, y], color=INK, lw=1.4,
            solid_capstyle="butt", zorder=5)
    ax.text(x1 - metres * 50, y + 0.025 * (crop[3] - crop[2]), f"{metres:g} m",
            ha="center", va="bottom", fontsize=6.3, color=INK, zorder=5)


# ── row 2: voxel render ──────────────────────────────────────────────────────

def view_basis(azim=VIEW_AZIM, elev=VIEW_ELEV):
    a, e = np.radians(azim), np.radians(elev)
    v = np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])  # towards camera
    right = np.array([-np.sin(a), np.cos(a), 0.0])
    up = np.cross(v, right)
    return right, up, v


def select_voxels(d, crop, floor_neutral=False):
    lo, s = d["vox_lo"], d["vox_size"]
    block = np.floor(lo[:, 2] / BLOCK_CM + 1e-9)
    keep = ((lo[:, 0] + s > crop[0]) & (lo[:, 0] < crop[1])
            & (lo[:, 1] + s > crop[2]) & (lo[:, 1] < crop[3])
            & (block <= TOP_BLOCK))
    level_rgb = np.array([mpl.colors.to_rgb(c) for c in LEVEL_COLORS])[d["vox_level"][keep]]
    if floor_neutral:   # blocks below the band in the free-space grey of row 1
        level_rgb[block[keep] < int(BAND_CM[0] // BLOCK_CM)] = mpl.colors.to_rgb(C_FREE)
    return lo[keep], s[keep], (d["vox_rgb"][keep], level_rgb)


def screen_bounds(selections, margin=0.03):
    """Screen-space box holding every cube of every run, so all five renders
    share one camera and one scale."""
    right, up, _ = view_basis()
    u0 = w0 = np.inf
    u1 = w1 = -np.inf
    corners = np.array([[i, j, k] for i in (0, 1) for j in (0, 1) for k in (0, 1)], float)
    for lo, s, _ in selections:
        for c in corners:
            p = lo + c[None] * s[:, None]
            u, w = p @ right, p @ up
            u0, u1 = min(u0, u.min()), max(u1, u.max())
            w0, w1 = min(w0, w.min()), max(w1, w.max())
    du, dw = (u1 - u0) * margin, (w1 - w0) * margin
    return u0 - du, u1 + du, w0 - dw, w1 + dw


def render_voxels(lo, size, colorings, bounds, width_px=RENDER_PX, oversample=1.7, chunk=4000):
    """Orthographic z-buffer render of axis-aligned cubes. Each visible face
    (the top and the two sides facing the camera) is sampled densely enough
    to leave no holes, projected, and the nearest sample wins per pixel.
    colorings is a tuple of (N, 3) colour arrays; one image per colouring is
    returned, all from the same depth test."""
    right, up, v = view_basis()
    u0, u1, w0, w1 = bounds
    scale = width_px / (u1 - u0)                         # px per cm
    H = int(np.ceil((w1 - w0) * scale))
    W = width_px
    depth = np.full(H * W, -np.inf)
    owner = np.full(H * W, -1, dtype=np.int64)           # voxel index per pixel
    shade_px = np.ones(H * W)
    sx = 1.0 if v[0] >= 0 else 0.0                       # which x face is visible
    sy = 1.0 if v[1] >= 0 else 0.0
    faces = [  # (fixed axis, fixed value in unit cube, two free axes, shade)
        (2, 1.0, (0, 1), FACE_SHADE["top"]),
        (0, sx, (1, 2), FACE_SHADE["x"]),
        (1, sy, (0, 2), FACE_SHADE["y"]),
    ]
    all_idx = np.arange(len(lo))
    for s_val in np.unique(size):
        m = size == s_val
        L, I = lo[m], all_idx[m]
        n = max(2, int(np.ceil(s_val * scale * oversample)) + 1)
        t = (np.arange(n) + 0.5) / n
        g1, g2 = np.meshgrid(t, t, indexing="ij")
        for ax_fixed, val, (a1, a2), shade in faces:
            unit = np.zeros((n * n, 3))
            unit[:, ax_fixed] = val
            unit[:, a1] = g1.ravel(); unit[:, a2] = g2.ravel()
            off = unit * s_val                            # (n*n, 3) cm
            ou, ow, od = off @ right, off @ up, off @ v
            for i in range(0, len(L), chunk):
                Lc = L[i:i + chunk]
                bu, bw, bd = Lc @ right, Lc @ up, Lc @ v
                pu = (bu[:, None] + ou[None]).ravel()
                pw = (bw[:, None] + ow[None]).ravel()
                pd = (bd[:, None] + od[None]).ravel()
                vid = np.repeat(I[i:i + chunk], n * n)
                px = ((pu - u0) * scale).astype(np.int64)
                py = ((w1 - pw) * scale).astype(np.int64)
                ok = (px >= 0) & (px < W) & (py >= 0) & (py < H)
                idx = py[ok] * W + px[ok]
                pd, vid = pd[ok], vid[ok]
                # nearest sample per pixel inside this batch, then against the buffer
                order = np.lexsort((-pd, idx))
                idx, pd, vid = idx[order], pd[order], vid[order]
                first = np.ones(len(idx), bool)
                first[1:] = idx[1:] != idx[:-1]
                idx, pd, vid = idx[first], pd[first], vid[first]
                win = pd > depth[idx]
                depth[idx[win]] = pd[win]
                owner[idx[win]] = vid[win]
                shade_px[idx[win]] = shade
    hit = owner >= 0
    imgs = []
    for colors in colorings:
        img = np.tile(np.asarray(mpl.colors.to_rgb(SURFACE)), (H * W, 1))
        img[hit] = colors[owner[hit]] * shade_px[hit, None]
        imgs.append(img.reshape(H, W, 3))
    return imgs


def split_render(rgb_img, level_img):
    """Observed colour above the panel diagonal, voxel size below it."""
    H, W = rgb_img.shape[:2]
    fx = (np.arange(W) + 0.5) / W
    fy = 1.0 - (np.arange(H) + 0.5) / H
    above = upper_left(fx[None, :], fy[:, None])
    return np.where(above[..., None], rgb_img, level_img)


def draw_render(ax, img):
    H, W = img.shape[:2]
    ax.imshow(img, interpolation="none", extent=[0, W, H, 0])
    ax.plot([0, W], [H, 0], color=C_SPLIT, lw=0.5)
    ax.set_xlim(0, W); ax.set_ylim(H, 0)
    ax.axis("off")


# ── figure ───────────────────────────────────────────────────────────────────

def save(fig, stem):
    fig.savefig(f"{stem}.pdf", dpi=600)
    fig.savefig(f"{stem}.png", dpi=300)
    plt.close(fig)


def legend_handles():
    top = [
        Patch(fc=C_OBST, ec="none", label="obstacle"),
        Patch(fc=C_FREE, ec="none", label="explored free space"),
        Patch(fc=C_UNKNOWN, ec="#c3c2b7", lw=0.5, label="unexplored"),
        Line2D([], [], color=C_PATH, lw=1.0, label="robot path"),
        Line2D([], [], ls="none", marker="o", ms=4.2, mfc=C_START, mec="white",
               mew=0.6, label="start"),
        Line2D([], [], ls="none", marker="*", ms=7.5, mfc=C_GOAL, mec="white",
               mew=0.5, label="goal"),
    ]
    bottom = [Patch(fc=c, ec="none", label=l) for c, l in zip(LEVEL_COLORS, LEVEL_LABELS)]
    return top, bottom


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("figures/fig_behavior_data"))
    ap.add_argument("--outdir", type=Path, default=Path("paper/reports/figures"))
    ap.add_argument("--name", default="fig_behavior")
    ap.add_argument("--low-mb", type=int, default=2, help="budget of the second column")
    ap.add_argument("--columns", nargs="+", default=None, metavar="STEM=TITLE",
                    help="the columns to draw, in order, instead of the five default ones")
    ap.add_argument("--width", type=float, default=TEXT_WIDTH, help="figure width in inches")
    ap.add_argument("--floor-neutral", action="store_true",
                    help="draw the blocks below the band in grey in the voxel-size half")
    args = ap.parse_args()
    setup_style()
    args.outdir.mkdir(parents=True, exist_ok=True)
    cols = columns(args.low_mb) if args.columns is None else [tuple(c.split("=", 1)) for c in args.columns]
    n = len(cols)

    runs = {k: load(args.data / f"{k}.npz") for k, _ in cols}
    for k, d in runs.items():
        o = d["map2d"][0] > 0.5
        miss = int((o & (d["obst_level"] < 0)).sum())
        extra = int((~o & (d["obst_level"] >= 0)).sum())
        print(f"{k:13s} success={int(d['success'])} steps={int(d['steps'])} "
              f"peak={float(d['mem_max_mb']):.2f} MB voxels={len(d['vox_size'])} "
              f"obstacle cells without a band voxel={miss}, band voxel cells not obstacle={extra}")
    crop = square_crop(common_crop(runs))

    sel = {k: select_voxels(runs[k], crop, args.floor_neutral) for k, _ in cols}
    bounds = screen_bounds(sel.values())

    renders = {}
    for k, _ in cols:
        lo, s, colorings = sel[k]
        rgb_img, lev_img = render_voxels(lo, s, colorings, bounds)
        renders[k] = split_render(rgb_img, lev_img)
        print(f"rendered {k}: {len(s)} voxels")

    aspect3d = renders[cols[0][0]].shape[0] / renders[cols[0][0]].shape[1]
    pw = args.width / n
    legend_h = 0.52 if n >= 5 else 0.95
    fig = plt.figure(figsize=(args.width, pw * (1 + aspect3d) + legend_h))
    fh = fig.get_figheight()
    gs = fig.add_gridspec(2, n, height_ratios=[1, aspect3d], left=0.004, right=0.996,
                          top=1 - 0.17 / fh, bottom=(legend_h - 0.16) / fh, wspace=0.03, hspace=0.03)
    for j, (k, title) in enumerate(cols):
        ax = fig.add_subplot(gs[0, j])
        draw_map(ax, runs[k], crop)
        if j == 0:
            add_scale_bar(ax, crop)
        ax.set_title(title, pad=3)
        draw_render(fig.add_subplot(gs[1, j]), renders[k])
    top, bottom = legend_handles()
    kw = dict(loc="lower center", handlelength=1.4, columnspacing=1.4, borderaxespad=0.1)
    if n >= 5:
        fig.legend(handles=top, ncol=6, bbox_to_anchor=(0.5, 0.15 / fh), **kw)
        fig.legend(handles=bottom, ncol=3, bbox_to_anchor=(0.5, 0.0), **kw)
    else:
        fig.legend(handles=top + bottom, ncol=3, bbox_to_anchor=(0.5, 0.0), **kw)
    save(fig, str(args.outdir / args.name))

    # the ten panels on their own
    for k, title in cols:
        f, ax = plt.subplots(figsize=(pw * 1.5, pw * 1.5))
        draw_map(ax, runs[k], crop)
        add_scale_bar(ax, crop)
        f.subplots_adjust(0, 0, 1, 1)
        save(f, str(args.outdir / f"{args.name}_map_{k}"))
        f, ax = plt.subplots(figsize=(pw * 1.5, pw * 1.5 * aspect3d))
        draw_render(ax, renders[k])
        f.subplots_adjust(0, 0, 1, 1)
        save(f, str(args.outdir / f"{args.name}_3d_{k}"))
    print(f"figure -> {args.outdir / args.name}.pdf")


if __name__ == "__main__":
    main()
