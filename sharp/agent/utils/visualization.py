import cv2
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg


def get_contour_points(pos, origin, size=12):
    x, y, o = pos
    pt1 = (int(x) + origin[0],
           int(y) + origin[1])
    pt2 = (int(x + size / 1.5 * np.cos(o + np.pi * 4 / 3)) + origin[0],
           int(y + size / 1.5 * np.sin(o + np.pi * 4 / 3)) + origin[1])
    pt3 = (int(x + size * np.cos(o)) + origin[0],
           int(y + size * np.sin(o)) + origin[1])
    pt4 = (int(x + size / 1.5 * np.cos(o - np.pi * 4 / 3)) + origin[0],
           int(y + size / 1.5 * np.sin(o - np.pi * 4 / 3)) + origin[1])

    return np.array([pt1, pt2, pt3, pt4])


def draw_line(start, end, mat, steps=25, w=1):
    for i in range(steps + 1):
        x = int(np.rint(start[0] + (end[0] - start[0]) * i / steps))
        y = int(np.rint(start[1] + (end[1] - start[1]) * i / steps))
        mat[x - w:x + w, y - w:y + w] = 1
    return mat


def init_vis_image(goal_name, legend):
    vis_image = np.ones((600, 1165 + 250, 3)).astype(np.uint8) * 255
    font = cv2.FONT_HERSHEY_DUPLEX
    fontScale = 1
    color = (20, 20, 20)  # BGR
    thickness = 1

    text = "RGB Observation (Target: {})".format(goal_name)
    textsize = cv2.getTextSize(text, font, fontScale, thickness)[0]
    textX = (640 - textsize[0]) // 2 + 15
    textY = (50 + textsize[1]) // 2
    vis_image = cv2.putText(vis_image, text, (textX, textY),
                            font, fontScale, color, thickness,
                            cv2.LINE_AA)

    text = "Semantic Map & Prediction"
    textsize = cv2.getTextSize(text, font, fontScale, thickness)[0]
    textX = 640 + (480 - textsize[0]) // 2 + 30
    textY = (50 + textsize[1]) // 2
    vis_image = cv2.putText(vis_image, text, (textX, textY),
                            font, fontScale, color, thickness,
                            cv2.LINE_AA)
    
    text = "Dist Weight"
    textsize = cv2.getTextSize(text, font, fontScale, thickness)[0]
    textX = 640 + 480 + (240 - textsize[0]) // 2 + 45
    textY = (50 + textsize[1]) // 2
    vis_image = cv2.putText(vis_image, text, (textX, textY),
                            font, fontScale, color, thickness,
                            cv2.LINE_AA)
    
    text = "Value Map"
    textsize = cv2.getTextSize(text, font, fontScale, thickness)[0]
    textX = 640 + 480 + (240 - textsize[0]) // 2 + 45
    textY = 530 + (50 + textsize[1]) // 2
    vis_image = cv2.putText(vis_image, text, (textX, textY),
                            font, fontScale, color, thickness,
                            cv2.LINE_AA)

    # draw outlines
    color = [100, 100, 100]
    vis_image[49, 15:655] = color
    vis_image[49, 670:1150] = color
    vis_image[50:530, 14] = color
    vis_image[50:530, 655] = color
    vis_image[50:530, 669] = color
    vis_image[50:530, 1150] = color
    vis_image[530, 15:655] = color
    vis_image[530, 670:1150] = color
    
    vis_image[50:530, 1164] = color

    # draw legend
    lx, ly, _ = legend.shape
    vis_image[537:537 + lx, 582-ly//2:582-ly//2 + ly, :] = legend

    return vis_image


def draw_bottom_stats_strip(top_image, stats, mem_history):
    """Extend top_image (600×1415 BGR) with a 220 px stats strip at the bottom.

    Returns an 820×1415 BGR numpy array.
    stats dict keys:
      "step_actions": (n_split, n_keep, n_merge, n_valid)  — per-step counts
      "occupancy":    [n_L0, n_L1, n_L2]                   — global voxel counts
      "memory":       (used_bytes, budget_bytes)
    mem_history: list[int] of per-step byte counts for this episode.
    If stats is None the strip is left blank white.
    """
    H_TOP, W = top_image.shape[:2]
    H_STRIP = 220
    out = np.ones((H_TOP + H_STRIP, W, 3), dtype=np.uint8) * 255
    out[:H_TOP] = top_image

    if stats is None:
        return out

    step_actions = stats.get("step_actions")
    occupancy    = stats.get("occupancy")
    memory       = stats.get("memory")

    DPI = 100
    PANEL_W, PANEL_H = 350, H_STRIP
    GAP = 5
    starts = [0, PANEL_W + GAP, 2 * (PANEL_W + GAP)]
    fw, fh = PANEL_W / DPI, PANEL_H / DPI

    def _make_fig():
        fig = Figure(figsize=(fw, fh), dpi=DPI)
        ax = fig.add_subplot(111)
        return fig, ax

    def _render(fig):
        c = FigureCanvasAgg(fig)
        c.draw()
        buf = c.buffer_rgba()
        h = int(round(fig.get_figheight() * DPI))
        w = int(round(fig.get_figwidth() * DPI))
        rgba = np.frombuffer(buf, dtype=np.uint8).reshape(h, w, 4)
        return rgba[:, :, [2, 1, 0]]  # RGBA → BGR

    # Panel 1 — action bars (per step)
    fig, ax = _make_fig()
    if step_actions is not None:
        ns, nk, nm, nv = step_actions
        ax.bar(['Split', 'Keep', 'Merge'], [ns, nk, nm],
               color=['#E05050', '#A0A0A0', '#5080E0'])
        ax.set_ylim(0, max(nv, 1))
    ax.set_title('Actions (this step)', fontsize=7)
    ax.tick_params(labelsize=6)
    fig.tight_layout(pad=0.4)
    panels = [_render(fig)]

    # Panel 2 — global block resolution mix
    fig, ax = _make_fig()
    if occupancy is not None:
        total = max(sum(occupancy), 1)
        props = [v / total for v in occupancy]
        ax.bar(['Fine', 'Medium', 'Coarse'], props,
               color=['#50C050', '#C0A030', '#C05050'])
        ax.set_ylim(0, 1.0)
        ax.set_title('Block mix  (F:%d M:%d C:%d)' % tuple(occupancy), fontsize=6)
    ax.tick_params(labelsize=6)
    fig.tight_layout(pad=0.4)
    panels.append(_render(fig))

    MB = 1024 ** 2

    # Panel 3 — memory sparkline (all values in MB)
    fig, ax = _make_fig()
    if memory is not None and mem_history:
        used, budget = memory
        used_mb    = used   / MB
        budget_mb  = budget / MB
        history_mb = [v / MB for v in mem_history]
        peak_mb    = max(history_mb)
        y_max_mb   = max(peak_mb, budget_mb) * 1.2

        ax.plot(history_mb, color='#5080E0', linewidth=1.0)
        ax.axhline(budget_mb, color='#404040', linestyle='--', linewidth=1.0)
        ax.set_ylim(0, y_max_mb)
        ax.set_ylabel('MB', fontsize=5)
        ax.set_title('Mem: %.1fMB / %.1fMB' % (used_mb, budget_mb), fontsize=7)
        ax.set_xlabel('step', fontsize=6)
    ax.tick_params(labelsize=6)
    fig.tight_layout(pad=0.4)
    panels.append(_render(fig))

    # Paste panels into strip
    for panel, col0 in zip(panels, starts):
        ph, pw = panel.shape[:2]
        ph = min(ph, H_STRIP)
        pw = min(pw, PANEL_W)
        col1 = min(col0 + pw, W)
        out[H_TOP:H_TOP + ph, col0:col1] = panel[:ph, :col1 - col0]

    return out
