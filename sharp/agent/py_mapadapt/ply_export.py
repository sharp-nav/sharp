"""Export a GlobalSparseGrid to an ASCII PLY point-cloud file.

Each occupied voxel is written as one point positioned at the voxel *centre*
in world-frame metres.  Two colouring modes are supported:

* **by_class** (default): each point is coloured by the dominant semantic
  class (``argmax(feat[1:])``).
* **by_level**: points at level 0 (fine) are green, level 1 yellow, level 2
  (coarse) red.

A ``resolution_level`` vertex property (0/1/2) is always included so viewers
like MeshLab or Open3D can colour-code by resolution independently of the
RGB channels.

Usage from the RL training loop::

    from sharp.agent.py_mapadapt.ply_export import export_global_grid_ply

    n = export_global_grid_ply(
        global_map_3D,
        path=f"{dump_dir}/ep_{ep_i}_{scene_id}_global_map.ply",
        voxel_size_m=0.05,
    )
    print(f"Wrote {n} voxels → {path}")
"""

from __future__ import annotations

import os
from typing import Literal

import numpy as np

from sharp.class_levels import LEVEL_SHIFTS, GLOBAL_MAP_BASE_RES_CM
from .voxel_map import GlobalSparseGrid

# ---------------------------------------------------------------------------
# Colour palettes
# ---------------------------------------------------------------------------

# 15 visually distinct RGB colours for COCO / HM3D semantic classes:
#   0 chair, 1 couch, 2 potted plant, 3 bed, 4 toilet, 5 tv,
#   6 dining-table, 7 oven, 8 sink, 9 refrigerator,
#   10 book, 11 clock, 12 vase, 13 cup, 14 bottle
_CLASS_COLORS: list[tuple[int, int, int]] = [
    (166,  97,  26),   #  0  chair          – brown
    (230, 138,   0),   #  1  couch           – amber
    ( 53, 155,  50),   #  2  potted plant    – green
    (118,  42, 131),   #  3  bed             – purple
    (200, 200, 200),   #  4  toilet          – light grey
    ( 45, 110, 195),   #  5  tv              – blue
    (210, 180, 140),   #  6  dining-table    – tan
    (150, 150, 150),   #  7  oven            – mid grey
    (100, 200, 220),   #  8  sink            – sky blue
    (240, 240, 240),   #  9  refrigerator    – near-white
    (255, 220,   0),   # 10  book            – yellow
    ( 30,  30,  30),   # 11  clock           – near-black
    (255, 100, 180),   # 12  vase            – pink
    (200,  50,  50),   # 13  cup             – red
    ( 20, 100,  50),   # 14  bottle          – dark green
]

# Fallback for class indices beyond the palette.
_DEFAULT_COLOR: tuple[int, int, int] = (128, 128, 128)

# Level colours: fine=bright green, medium=orange, coarse=red.
_LEVEL_COLORS: list[tuple[int, int, int]] = [
    (220,  40,  40),   # L0 fine   → red
    ( 40, 200,  40),   # L1 medium → green
    ( 40,  80, 220),   # L2 coarse → blue
]


def _class_color(sem_class: int) -> tuple[int, int, int]:
    if 0 <= sem_class < len(_CLASS_COLORS):
        return _CLASS_COLORS[sem_class]
    return _DEFAULT_COLOR


def _level_color(level: int) -> tuple[int, int, int]:
    if 0 <= level < len(_LEVEL_COLORS):
        return _LEVEL_COLORS[level]
    return _DEFAULT_COLOR


# ---------------------------------------------------------------------------
# Cube face definitions for mesh export
# ---------------------------------------------------------------------------
# Each entry: (neighbor_delta, 4_corner_offsets_in_unit_cube)
# Corner offsets are in [0,1]^3 with counter-clockwise winding when viewed
# from outside (correct outward normals for standard renderers).
_FACE_DEFS: list[tuple[tuple[int,int,int], np.ndarray]] = [
    ((+1,  0,  0), np.array([(1,0,0),(1,1,0),(1,1,1),(1,0,1)], dtype=np.float32)),  # +X
    ((-1,  0,  0), np.array([(0,0,0),(0,0,1),(0,1,1),(0,1,0)], dtype=np.float32)),  # -X
    (( 0, +1,  0), np.array([(0,1,0),(0,1,1),(1,1,1),(1,1,0)], dtype=np.float32)),  # +Y
    (( 0, -1,  0), np.array([(0,0,0),(1,0,0),(1,0,1),(0,0,1)], dtype=np.float32)),  # -Y
    (( 0,  0, +1), np.array([(0,0,1),(1,0,1),(1,1,1),(0,1,1)], dtype=np.float32)),  # +Z
    (( 0,  0, -1), np.array([(0,0,0),(0,1,0),(1,1,0),(1,0,0)], dtype=np.float32)),  # -Z
]


# ---------------------------------------------------------------------------
# Main export functions
# ---------------------------------------------------------------------------

def export_global_grid_ply(
    global_map_3D: GlobalSparseGrid,
    path: str,
    voxel_size_m: float = GLOBAL_MAP_BASE_RES_CM / 100.0,
    color_by: Literal["by_class", "colored", "by_level"] = "by_class",
    confidence_threshold: float = 0.01,
) -> int:
    """Write *global_map_3D* to an ASCII PLY file.

    Args:
        global_map_3D: the persistent world-frame map to export.
        path: destination file path (parent directory must exist).
        voxel_size_m: L0 voxel side length in metres (default = GLOBAL_MAP_BASE_RES_CM).
        color_by: ``"by_class"`` colours each point by its dominant semantic
            class using ``_CLASS_COLORS``; ``"colored"`` uses the mean RGB
            stored in the grid (falls back to class colour if absent);
            ``"by_level"`` colours by resolution level (0=fine … 2=coarse).
        confidence_threshold: only used with ``"by_class"``. Voxels whose
            ``max_prob - mean_prob`` is below this value are coloured white,
            indicating an ambiguous semantic label.

    Returns:
        Number of voxels (points) written.
    """
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)

    # ------------------------------------------------------------------
    # Pass 1: collect all point strings and count them.
    # The PLY header must state the exact vertex count, so we build the
    # body first and prepend the header afterwards.
    # ------------------------------------------------------------------
    rows: list[str] = []

    for k in range(global_map_3D.num_levels):
        stride_m = (2 ** LEVEL_SHIFTS[k]) * voxel_size_m
        half = stride_m * 0.5           # place point at voxel centre

        store = global_map_3D.levels[k]
        if not store:
            continue

        # Batch-convert dict items for speed.
        keys = np.array(list(store.keys()), dtype=np.int64)        # (M, 3)
        vecs = np.array(list(store.values()), dtype=np.float32)    # (M, F)

        xs = keys[:, 0] * stride_m + half
        ys = keys[:, 1] * stride_m + half
        zs = keys[:, 2] * stride_m + half

        if color_by == "by_level":
            r, g, b = _level_color(k)
            rs = np.full(len(keys), r, dtype=np.uint8)
            gs = np.full(len(keys), g, dtype=np.uint8)
            bs_arr = np.full(len(keys), b, dtype=np.uint8)
        elif color_by == "colored":
            rgb_store = global_map_3D.rgb_sum_levels[k]
            has_rgb = len(rgb_store) > 0
            palette = np.zeros((len(keys), 3), dtype=np.uint8)
            keys_list = list(store.keys())
            if global_map_3D.F > 1 and vecs.shape[1] > 1:
                sem_classes = np.argmax(vecs[:, 1:], axis=1)
            else:
                sem_classes = np.zeros(len(keys), dtype=np.int64)
            for i, key in enumerate(keys_list):
                if has_rgb and key in rgb_store:
                    count = max(float(vecs[i, 0]), 1.0)
                    mean_rgb = np.clip(rgb_store[key] / count * 255.0, 0, 255)
                    palette[i] = mean_rgb.astype(np.uint8)
                else:
                    palette[i] = _class_color(int(sem_classes[i]))
            rs, gs, bs_arr = palette[:, 0], palette[:, 1], palette[:, 2]
        else:  # by_class
            if global_map_3D.F > 1 and vecs.shape[1] > 1:
                sem_probs = vecs[:, 1:]                              # (M, C)
                sem_classes = np.argmax(sem_probs, axis=1)           # (M,)
                max_prob = sem_probs.max(axis=1)
                confident = (
                    (max_prob > 1e-3) &
                    ((max_prob - sem_probs.mean(axis=1)) >= confidence_threshold)
                )                                                    # (M,)
            else:
                sem_classes = np.zeros(len(keys), dtype=np.int64)
                confident = np.ones(len(keys), dtype=bool)

            palette = np.where(
                confident[:, None],
                np.array([_class_color(int(c)) for c in sem_classes], dtype=np.uint8),
                np.full((len(keys), 3), 255, dtype=np.uint8),        # white
            ).astype(np.uint8)
            rs, gs, bs_arr = palette[:, 0], palette[:, 1], palette[:, 2]

        levels_arr = np.full(len(keys), k, dtype=np.uint8)

        for i in range(len(keys)):
            rows.append(
                f"{xs[i]:.4f} {ys[i]:.4f} {zs[i]:.4f}"
                f" {rs[i]} {gs[i]} {bs_arr[i]} {levels_arr[i]}"
            )

    n_points = len(rows)

    # ------------------------------------------------------------------
    # Pass 2: write header + body.
    # ------------------------------------------------------------------
    header = (
        "ply\n"
        "format ascii 1.0\n"
        f"element vertex {n_points}\n"
        "property float x\n"
        "property float y\n"
        "property float z\n"
        "property uchar red\n"
        "property uchar green\n"
        "property uchar blue\n"
        "property uchar resolution_level\n"
        "end_header\n"
    )

    with open(path, "w") as fh:
        fh.write(header)
        fh.write("\n".join(rows))
        if rows:
            fh.write("\n")

    return n_points


def export_global_grid_mesh_ply(
    global_map_3D: GlobalSparseGrid,
    path: str,
    voxel_size_m: float = GLOBAL_MAP_BASE_RES_CM / 100.0,
    color_by: Literal["by_class", "colored", "by_level"] = "by_class",
    confidence_threshold: float = 0.01,
    robot_positions: list[tuple[float, float, float]] | None = None,
    show_pruned: bool = True,
) -> tuple[int, int]:
    """Write *global_map_3D* as a PLY **mesh** (voxel cubes, exterior faces only).

    Each occupied voxel becomes a box.  Only faces that have no neighbouring
    voxel at the same resolution level are emitted, so internal walls between
    adjacent voxels are culled automatically.  The result opens correctly in
    MeshLab or Open3D as a solid, coloured mesh.

    Args:
        global_map_3D: the persistent world-frame map to export.
        path: destination file path.
        voxel_size_m: L0 voxel side length in metres (default = GLOBAL_MAP_BASE_RES_CM).
        color_by: ``"by_class"`` colours by dominant semantic class using
                  ``_CLASS_COLORS``; ``"colored"`` uses mean RGB stored in the
                  grid (falls back to class colour if absent);
                  ``"by_level"`` colours by resolution level
                  (L0 fine=red, L1 medium=green, L2 coarse=blue).
        confidence_threshold: only used with ``"by_class"``. Voxels whose
            ``max_prob - mean_prob`` is below this value are coloured white,
            indicating an ambiguous semantic label.
        show_pruned: if ``True`` (default), voxels removed by
            ``prune_by_free_count`` are rendered as bright-yellow cubes at L0
            resolution, so you can see where the map was cleaned up.
            Set to ``False`` to suppress them (cleaner output when you only
            care about the surviving map).  Controlled via
            ``+visualize_pruned=true/false`` in the Hydra CLI.

    Returns:
        ``(n_vertices, n_faces)`` written to the file.
    """
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)

    vert_rows: list[str] = []   # "x y z r g b"
    face_rows: list[str] = []   # "3 i0 i1 i2"
    vert_base = 0               # running vertex index offset

    for k in range(global_map_3D.num_levels):
        stride_m = (2 ** LEVEL_SHIFTS[k]) * voxel_size_m
        store = global_map_3D.levels[k]
        if not store:
            continue

        # Build key → dominant semantic class mapping for class-aware culling.
        keys_list = list(store.keys())
        vecs = np.array(list(store.values()), dtype=np.float32)  # (N, F)

        if global_map_3D.F > 1 and vecs.shape[1] > 1:
            sem_classes_arr = np.argmax(vecs[:, 1:], axis=1).tolist()
        else:
            sem_classes_arr = [0] * len(keys_list)

        key_to_class: dict[tuple[int, int, int], int] = {
            key: int(sem_classes_arr[i]) for i, key in enumerate(keys_list)
        }

        if color_by == "by_level":
            r_base, g_base, b_base = _level_color(k)
            colors = np.full((len(keys_list), 3), [r_base, g_base, b_base], dtype=np.uint8)
        elif color_by == "colored":
            rgb_store = global_map_3D.rgb_sum_levels[k]
            has_rgb = len(rgb_store) > 0
            colors = np.zeros((len(keys_list), 3), dtype=np.uint8)
            for i, (key, vec) in enumerate(store.items()):
                if has_rgb and key in rgb_store:
                    count = max(float(vec[0]), 1.0)
                    mean_rgb = np.clip(rgb_store[key] / count * 255.0, 0, 255)
                    colors[i] = mean_rgb.astype(np.uint8)
                else:
                    colors[i] = _class_color(int(sem_classes_arr[i]))
        else:  # by_class
            if global_map_3D.F > 1 and vecs.shape[1] > 1:
                sem_probs = vecs[:, 1:]                              # (N, C)
                max_prob = sem_probs.max(axis=1)
                confident = (
                    (max_prob > 1e-3) &
                    ((max_prob - sem_probs.mean(axis=1)) >= confidence_threshold)
                )                                                    # (N,)
            else:
                confident = np.ones(len(keys_list), dtype=bool)
            colors = np.where(
                confident[:, None],
                np.array([_class_color(int(c)) for c in sem_classes_arr], dtype=np.uint8),
                np.full((len(keys_list), 3), 255, dtype=np.uint8),   # white
            ).astype(np.uint8)

        for i, (lx, ly, lz) in enumerate(keys_list):
            origin = np.array([lx * stride_m, ly * stride_m, lz * stride_m],
                              dtype=np.float32)
            r, g, b = int(colors[i, 0]), int(colors[i, 1]), int(colors[i, 2])
            dom_class = key_to_class[(lx, ly, lz)]

            for (dx, dy, dz), corners in _FACE_DEFS:
                neighbor = (lx + dx, ly + dy, lz + dz)
                # Suppress the face only if the neighbour belongs to the SAME
                # semantic class — adjacent same-class voxels merge into flat
                # surfaces, while class boundaries remain visible.
                if key_to_class.get(neighbor) == dom_class:
                    continue

                # 4 vertices for this face (world-space positions). The trailing
                # resolution_level (= k) lets play_ply_frames.py size its cubes
                # per level (L0/L1/L2) when rebuilding from vertices.
                verts = origin + corners * stride_m  # (4, 3)
                for v in verts:
                    vert_rows.append(
                        f"{v[0]:.4f} {v[1]:.4f} {v[2]:.4f} {r} {g} {b} {k}"
                    )

                # 2 triangles (quad split along diagonal 0-2)
                b0 = vert_base
                face_rows.append(f"3 {b0} {b0+1} {b0+2}")
                face_rows.append(f"3 {b0} {b0+2} {b0+3}")
                vert_base += 4

    # ------------------------------------------------------------------
    # Robot path: pyramid markers (red=start, light-blue=every 5th step)
    # + orange ribbon strips connecting consecutive waypoints.
    # All geometry is added as regular triangle faces so MeshLab renders
    # them without any special settings.
    # ------------------------------------------------------------------
    if robot_positions:
        waypoint_idxs = [i for i in range(len(robot_positions)) if i == 0 or i % 5 == 0]
        waypoints = [robot_positions[i] for i in waypoint_idxs]

        path_verts: list[str] = []
        path_tris: list[tuple[int, int, int]] = []
        lvi = 0  # local vertex index

        def _av(x, y, z, r, g, b) -> int:
            nonlocal lvi
            # resolution_level 0 (matches header); the viewer ignores it for
            # robot/path geometry, which is drawn from faces, not rebuilt cubes.
            path_verts.append(f"{x:.4f} {y:.4f} {z:.4f} {r} {g} {b} 0")
            idx = lvi; lvi += 1; return idx

        # Pyramid marker: diamond base in XY + apex pointing up in Z
        # Size matches one coarse voxel (L2 = 2^3 * base_res = 0.08 m)
        S = 0.04   # half-width of base diamond
        H = 0.08   # spike height above base
        for j, (cx, cy, cz) in enumerate(waypoints):
            r, g, b = (255, 0, 0) if j == 0 else (173, 216, 230)
            n  = _av(cx,     cy - S, cz,     r, g, b)
            s_ = _av(cx,     cy + S, cz,     r, g, b)
            e  = _av(cx + S, cy,     cz,     r, g, b)
            w  = _av(cx - S, cy,     cz,     r, g, b)
            ct = _av(cx,     cy,     cz,     r, g, b)
            ap = _av(cx,     cy,     cz + H, r, g, b)
            # Four pyramid faces
            path_tris += [(n, e, ap), (e, s_, ap), (s_, w, ap), (w, n, ap)]
            # Base cross for visibility from below
            path_tris += [(n, e, ct), (e, s_, ct), (s_, w, ct), (w, n, ct)]

        # Orange ribbon connecting consecutive waypoints
        RR, RG, RB = 255, 165, 0
        WID = 0.04
        for j in range(len(waypoints) - 1):
            x0, y0, z0 = waypoints[j]
            x1, y1, z1 = waypoints[j + 1]
            dx, dy = x1 - x0, y1 - y0
            ln = (dx*dx + dy*dy) ** 0.5
            if ln < 1e-6:
                continue
            px = -dy / ln * WID / 2
            py =  dx / ln * WID / 2
            mz = (z0 + z1) / 2
            a  = _av(x0 + px, y0 + py, mz, RR, RG, RB)
            b_ = _av(x0 - px, y0 - py, mz, RR, RG, RB)
            c_ = _av(x1 + px, y1 + py, mz, RR, RG, RB)
            d  = _av(x1 - px, y1 - py, mz, RR, RG, RB)
            path_tris += [(a, b_, c_), (b_, d, c_)]

        gbase = len(vert_rows)
        vert_rows.extend(path_verts)
        for a, b, c in path_tris:
            face_rows.append(f"3 {gbase+a} {gbase+b} {gbase+c}")

    # ------------------------------------------------------------------
    # Pruned voxels: bright yellow cubes at L0 resolution.
    # These are voxels removed by prune_by_free_count (free_count > hit_count).
    # ------------------------------------------------------------------
    if show_pruned and global_map_3D.pruned_xyz_log:
        all_pruned = np.concatenate(global_map_3D.pruned_xyz_log, axis=0)  # (K, 3) cm
        pruned_xyz_m = all_pruned / 100.0
        PR, PG, PB = 255, 220, 0   # bright yellow
        s = voxel_size_m           # L0 cube side length
        for px, py, pz in pruned_xyz_m:
            origin = np.array([px - s * 0.5, py - s * 0.5, pz - s * 0.5], dtype=np.float32)
            for _, corners in _FACE_DEFS:
                verts = origin + corners * s
                b0 = vert_base
                for v in verts:
                    # resolution_level 0: pruned cubes are drawn at L0 size.
                    vert_rows.append(f"{v[0]:.4f} {v[1]:.4f} {v[2]:.4f} {PR} {PG} {PB} 0")
                face_rows.append(f"3 {b0} {b0+1} {b0+2}")
                face_rows.append(f"3 {b0} {b0+2} {b0+3}")
                vert_base += 4

    n_verts = len(vert_rows)
    n_faces = len(face_rows)

    header = (
        "ply\n"
        "format ascii 1.0\n"
        f"element vertex {n_verts}\n"
        "property float x\n"
        "property float y\n"
        "property float z\n"
        "property uchar red\n"
        "property uchar green\n"
        "property uchar blue\n"
        "property uchar resolution_level\n"
        f"element face {n_faces}\n"
        "property list uchar int vertex_indices\n"
        "end_header\n"
    )

    with open(path, "w") as fh:
        fh.write(header)
        fh.write("\n".join(vert_rows))
        if vert_rows:
            fh.write("\n")
        fh.write("\n".join(face_rows))
        if face_rows:
            fh.write("\n")

    return n_verts, n_faces
