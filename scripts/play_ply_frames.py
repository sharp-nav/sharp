#!/usr/bin/env python3
"""Play (or record) a folder of per-habitat-step PLY point-clouds as an animation.

The frames are produced by ``sharp/rl_train.py`` when run with ``ply_frames=true``:
one ``step_NNNN.ply`` per habitat-step under ``<run>/ply/<stem>_frames/``.  Each
point is one occupied voxel coloured by resolution level (L0=red, L1=green,
L2=blue), so the animation shows the map growing and the policy refining
(SPLIT) / coarsening (MERGE) over time.

By default each voxel is drawn as a solid CUBE sized by its resolution level
(L0=5 cm, L1=10 cm, L2=20 cm).  Pass ``--points`` for the faster point render.

If a ``robot_path.txt`` sidecar is present in the folder (written by rl_train.py),
the robot is drawn at its TRUE footprint -- exactly as the FMM planner sees it --
as a magenta CYLINDER (radius = ``col_rad`` cells x ``map_resolution`` = 4 x 5 cm
= 0.20 m, the disk the planner dilates obstacles by) standing on the floor up to
camera height (0.88 m), with a yellow trail.  Override with ``--robot-radius`` /
``--robot-height`` if your config differs.

The legacy Open3D camera orbits a fixed pivot and zoom stops at a minimum
distance, so you cannot fly *into* a room.  Use ``--hide-ceiling`` (drops voxels
above 2 m) to look down into rooms, and ``--zoom`` to set the initial distance.

Run this LOCALLY (Open3D is not installed in the cluster env).  Copy the frames
folder over first, e.g.::

    scp -r <cluster>:$SHARP_RUNS/.../ply/ep0_<scene>_frames .

Usage
-----
    python scripts/play_ply_frames.py ep0_<scene>_frames
    python scripts/play_ply_frames.py ep0_<scene>_frames --hide-ceiling --zoom 0.4
    python scripts/play_ply_frames.py ep0_<scene>_frames --record out.mp4 --fps 6

Controls (interactive): SPACE pause/resume, N next frame, P prev frame,
mouse-left orbit, mouse-wheel zoom, R reset view, Q/Esc quit.
"""
from __future__ import annotations

import argparse
import glob
import os
import sys
import time

import numpy as np

try:
    import open3d as o3d
except ImportError:
    sys.exit("open3d is required: `pip install open3d` (run this locally, not on the cluster).")

# L0 voxel side in metres; L1/L2 are 2×/4× via the (1, 2, 4) level strides.
_L0_VOXEL_M = 0.05
_LEVEL_STRIDE = np.array([1.0, 2.0, 4.0], dtype=np.float64)

# Unit cube centred at the origin: 8 corners + 12 triangles (CCW outward).
_CUBE_CORNERS = (np.array([
    [0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
    [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1],
], dtype=np.float64) - 0.5)
_CUBE_TRIS = np.array([
    [0, 2, 1], [0, 3, 2],   # bottom (-Z)
    [4, 5, 6], [4, 6, 7],   # top (+Z)
    [0, 1, 5], [0, 5, 4],   # -Y
    [1, 2, 6], [1, 6, 5],   # +X
    [2, 3, 7], [2, 7, 6],   # +Y
    [3, 0, 4], [3, 4, 7],   # -X
], dtype=np.int64)

_ROBOT_COLOR = (1.0, 0.0, 1.0)   # magenta marker
_TRAIL_COLOR = (1.0, 0.85, 0.0)  # yellow trail

# Robot footprint as the FMM planner considers it: obstacles are dilated by
# skimage.morphology.disk(col_rad), so the robot is a disk of radius
# col_rad (cells) * map_resolution (cm) = 4.0 * 5 cm = 0.20 m. The stored
# robot z is the camera height, so the cylinder reaches from the floor up to it.
_ROBOT_RADIUS_M = 4.0 * 5.0 / 100.0   # col_rad * map_resolution
_ROBOT_HEIGHT_M = 0.88                # camera_height (config.yaml)


def _load_ascii_ply(path: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Parse an ASCII PLY with x y z [r g b] [resolution_level] vertices.

    Returns (xyz Nx3 float64, rgb Nx3 float64 in [0,1], level N int).
    """
    with open(path) as fh:
        lines = fh.read().splitlines()

    n_vertices = 0
    props: list[str] = []
    body_start = 0
    in_vertex = False
    for i, ln in enumerate(lines):
        t = ln.split()
        if not t:
            continue
        if t[0] == "element":
            in_vertex = (t[1] == "vertex")
            if in_vertex:
                n_vertices = int(t[2])
        elif t[0] == "property" and in_vertex:
            props.append(t[-1])              # property name is the last token
        elif t[0] == "end_header":
            body_start = i + 1
            break

    idx = {name: j for j, name in enumerate(props)}
    rows = lines[body_start:body_start + n_vertices]
    if not rows:
        return np.zeros((0, 3)), np.zeros((0, 3)), np.zeros(0, dtype=np.int64)

    data = np.array([r.split() for r in rows], dtype=np.float64)
    xyz = data[:, [idx["x"], idx["y"], idx["z"]]]
    if {"red", "green", "blue"} <= idx.keys():
        rgb = data[:, [idx["red"], idx["green"], idx["blue"]]] / 255.0
    else:
        rgb = np.tile([0.6, 0.6, 0.6], (len(xyz), 1))
    if "resolution_level" in idx:
        level = data[:, idx["resolution_level"]].astype(np.int64)
    else:
        level = np.zeros(len(xyz), dtype=np.int64)
    return xyz, rgb, level


def _load_frames(frames_dir, clip_z):
    paths = sorted(glob.glob(os.path.join(frames_dir, "*.ply")))
    if not paths:
        sys.exit(f"No .ply frames found in {frames_dir!r}")
    print(f"Loading {len(paths)} frames from {frames_dir} ...")
    frames = []
    for p in paths:
        xyz, rgb, level = _load_ascii_ply(p)
        if clip_z is not None and len(xyz):
            keep = xyz[:, 2] <= clip_z
            xyz, rgb, level = xyz[keep], rgb[keep], level[keep]
        frames.append((xyz, rgb, level))
    print(f"Loaded. Voxel counts: {frames[0][0].shape[0]} → {frames[-1][0].shape[0]}"
          + (f"  (clipped z ≤ {clip_z} m)" if clip_z is not None else ""))
    return frames


def _load_robot_path(frames_dir):
    path = os.path.join(frames_dir, "robot_path.txt")
    if not os.path.isfile(path):
        return None
    pts = np.loadtxt(path, dtype=np.float64)
    if pts.ndim == 1:
        pts = pts.reshape(1, 3)
    print(f"Robot path: {len(pts)} waypoints")
    return pts


def _build_cube_mesh(xyz, rgb, level, voxel_size, mesh=None):
    """Build (or refill) a TriangleMesh of one cube per voxel, sized by level."""
    n = len(xyz)
    if mesh is None:
        mesh = o3d.geometry.TriangleMesh()
    if n == 0:
        mesh.clear()
        return mesh

    sizes = voxel_size * _LEVEL_STRIDE[np.clip(level, 0, 2)]          # (N,)
    verts = xyz[:, None, :] + _CUBE_CORNERS[None, :, :] * sizes[:, None, None]
    verts = verts.reshape(-1, 3)                                     # (8N, 3)
    faces = _CUBE_TRIS[None, :, :] + (np.arange(n) * 8)[:, None, None]
    faces = faces.reshape(-1, 3)                                     # (12N, 3)
    vcol = np.repeat(rgb, 8, axis=0)                                 # (8N, 3)

    mesh.vertices = o3d.utility.Vector3dVector(verts)
    mesh.triangles = o3d.utility.Vector3iVector(faces)
    mesh.vertex_colors = o3d.utility.Vector3dVector(vcol)
    mesh.compute_vertex_normals()
    return mesh


def play(args) -> None:
    frames = _load_frames(args.frames_dir, args.clip_z)
    robot = _load_robot_path(args.frames_dir)
    as_cubes = not args.points
    vsize = args.voxel_size

    # ── Map geometry ─────────────────────────────────────────────────────────
    if as_cubes:
        geom = _build_cube_mesh(*frames[0], vsize)
    else:
        geom = o3d.geometry.PointCloud()
        geom.points = o3d.utility.Vector3dVector(frames[0][0])
        geom.colors = o3d.utility.Vector3dVector(frames[0][1])

    # ── Robot marker (true-footprint cylinder) + trail (line set) ────────────
    # Cylinder = the disk the FMM planner dilates obstacles by (radius
    # col_rad*map_resolution), reaching from the floor up to camera height.
    marker = trail = base_robot = None
    if robot is not None and len(robot):
        marker = o3d.geometry.TriangleMesh.create_cylinder(
            radius=args.robot_radius, height=args.robot_height, resolution=24)
        marker.paint_uniform_color(_ROBOT_COLOR)
        marker.compute_vertex_normals()
        # create_cylinder is centred at the origin with its axis along +Z; the
        # per-frame translation places its base on the floor (see _set_frame).
        base_robot = np.asarray(marker.vertices).copy()
        trail = o3d.geometry.LineSet()

    if args.record:
        vis = o3d.visualization.Visualizer()
        vis.create_window(width=1280, height=720, visible=False)
    else:
        vis = o3d.visualization.VisualizerWithKeyCallback()
        vis.create_window(width=1280, height=720)
    vis.add_geometry(geom)
    if marker is not None:
        vis.add_geometry(marker)
        vis.add_geometry(trail)
    opt = vis.get_render_option()
    opt.point_size = args.point_size
    opt.background_color = np.array([0.05, 0.05, 0.08])
    opt.mesh_show_back_face = True
    opt.line_width = 4.0

    def _set_frame(k: int) -> None:
        k %= len(frames)
        xyz, rgb, level = frames[k]
        if as_cubes:
            _build_cube_mesh(xyz, rgb, level, vsize, mesh=geom)
        else:
            geom.points = o3d.utility.Vector3dVector(xyz)
            geom.colors = o3d.utility.Vector3dVector(rgb)
        vis.update_geometry(geom)
        if marker is not None:
            j = min(k, len(robot) - 1)
            # robot[j] z is the camera height; drop the cylinder by height/2 so
            # its top sits at the camera and its base rests on the floor.
            offset = robot[j] - np.array([0.0, 0.0, args.robot_height * 0.5])
            marker.vertices = o3d.utility.Vector3dVector(base_robot + offset)
            marker.compute_vertex_normals()
            vis.update_geometry(marker)
            if j >= 1:
                pts = robot[:j + 1]
                lines = np.column_stack([np.arange(j), np.arange(1, j + 1)])
                trail.points = o3d.utility.Vector3dVector(pts)
                trail.lines = o3d.utility.Vector2iVector(lines)
                trail.colors = o3d.utility.Vector3dVector(
                    np.tile(_TRAIL_COLOR, (j, 1)))
            vis.update_geometry(trail)

    def _apply_zoom():
        if args.zoom is not None:
            vis.get_view_control().set_zoom(args.zoom)

    # ── Record mode: offscreen render each frame → mp4 ───────────────────────
    if args.record:
        try:
            import imageio.v2 as imageio
        except ImportError:
            sys.exit("imageio is required for --record: `pip install imageio[ffmpeg]`")
        _set_frame(len(frames) - 1)        # settle auto-camera on full extent
        vis.reset_view_point(True)
        _apply_zoom()
        writer = imageio.get_writer(args.record, fps=args.fps, macro_block_size=None)
        for k in range(len(frames)):
            _set_frame(k)
            vis.poll_events()
            vis.update_renderer()
            img = (np.asarray(vis.capture_screen_float_buffer(True)) * 255).astype(np.uint8)
            writer.append_data(img)
            print(f"\r  rendering frame {k+1}/{len(frames)}", end="", flush=True)
        writer.close()
        vis.destroy_window()
        print(f"\nWrote {args.record}  ({len(frames)} frames @ {args.fps} fps)")
        return

    # ── Interactive mode ──────────────────────────────────────────────────────
    state = {"k": 0, "paused": False, "last": time.time()}
    _set_frame(0)
    vis.reset_view_point(True)
    _apply_zoom()

    def _toggle(_):  state["paused"] = not state["paused"]; return False
    def _next(_):    state["k"] = (state["k"] + 1) % len(frames); _set_frame(state["k"]); return False
    def _prev(_):    state["k"] = (state["k"] - 1) % len(frames); _set_frame(state["k"]); return False
    vis.register_key_callback(ord(" "), _toggle)
    vis.register_key_callback(ord("N"), _next)
    vis.register_key_callback(ord("P"), _prev)

    period = 1.0 / max(args.fps, 0.1)
    print("Playing. SPACE=pause  N=next  P=prev  R=reset view  Q/Esc=quit")
    while True:
        if not state["paused"] and (time.time() - state["last"]) >= period:
            state["k"] = (state["k"] + 1) % len(frames)
            _set_frame(state["k"])
            state["last"] = time.time()
        if not vis.poll_events():
            break
        vis.update_renderer()
    vis.destroy_window()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("frames_dir", help="folder of step_*.ply frames")
    ap.add_argument("--record", metavar="OUT.mp4", default=None,
                    help="render offscreen to this mp4 instead of opening a window")
    ap.add_argument("--fps", type=float, default=6.0, help="playback / video fps")
    ap.add_argument("--point-size", type=float, default=3.0,
                    help="point size when using --points")
    ap.add_argument("--points", action="store_true",
                    help="render as points instead of cubes (faster)")
    ap.add_argument("--voxel-size", type=float, default=_L0_VOXEL_M,
                    help=f"L0 cube side in metres (default {_L0_VOXEL_M})")
    ap.add_argument("--clip-z", type=float, default=None, metavar="MAX_M",
                    help="hide voxels with height z > MAX_M (metres)")
    ap.add_argument("--hide-ceiling", action="store_true",
                    help="shortcut for --clip-z 2.0 (look down into rooms)")
    ap.add_argument("--zoom", type=float, default=None,
                    help="initial camera zoom (smaller = closer, e.g. 0.4)")
    ap.add_argument("--robot-radius", type=float, default=_ROBOT_RADIUS_M,
                    help=f"robot cylinder radius in metres = the FMM planner "
                         f"footprint col_rad*map_resolution (default {_ROBOT_RADIUS_M})")
    ap.add_argument("--robot-height", type=float, default=_ROBOT_HEIGHT_M,
                    help=f"robot cylinder height in metres (default {_ROBOT_HEIGHT_M}, "
                         f"the camera height)")
    args = ap.parse_args()
    if args.hide_ceiling and args.clip_z is None:
        args.clip_z = 2.0
    play(args)


if __name__ == "__main__":
    main()
