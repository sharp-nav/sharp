"""Per-episode BEV (bird's-eye-view) background export for plots of the policy.

A plot of the blocks coloured by value or action is only a grid of squares.
This module saves the two backgrounds to draw under them:

    agent  — the agent's own 2D occupancy map (global_map_2D: obstacle+explored),
             in the SAME frame as the blocks (GPS/abs_pose, centred at map middle).
    gt     — habitat's ground-truth navmesh top-down (navigable / wall / border).

Both are saved as RGB rasters plus a `world_cm → pixel` affine (2x3), so the
a plot overlays the blocks with a single matrix multiply. The block/robot frame is `abs_pose` in cm (robot_x_cm/robot_y_cm in
history.csv); for a block index bx the world-x is `(bx+0.5)*stride` cm.

Alignment (derived once, exact):
    abs_pose = (x_map, y_map)  [GPS, metres]            → robot_{x,y}_cm = *100
    agent map pixel  col = map_size//2 + x_cm/res
                     row = map_size//2 + y_cm/res        (see agent_state + _sim_to_map)
    gt    pixel: block frame → habitat world (invert _sim_to_map) → world_to_px;
                 the whole chain is affine, so we FIT the 2x3 from 4 probe points
                 pushed through the real transforms (no hand-derived rotation).

Saving is gated behind cfg.save_bev (default off) and only fires on a logged eval
(visualize set), so normal training is untouched. Output: <run>/bev/ep_<N>.npz.
"""
from __future__ import annotations

import os

import numpy as np


# ── raster rendering ──────────────────────────────────────────────────────────

def _agent_occupancy_rgb(agent_states) -> np.ndarray:
    """RGB of the agent's global 2D map: white=unknown, light-blue=explored,
    dark-grey=obstacle. Indexed [row, col] (channel 0=obstacle, 1=explored)."""
    m = agent_states.global_map_2D.detach().cpu().numpy()
    obstacle = m[0] > 0.5
    explored = m[1] > 0.5
    h, w = obstacle.shape
    rgb = np.full((h, w, 3), 255, dtype=np.uint8)      # unknown / unobserved
    rgb[explored] = (200, 230, 255)                     # explored free space
    rgb[obstacle] = (80, 80, 80)                        # obstacle
    return rgb


def _gt_topdown_rgb(sim, floor_y: float, meters_per_pixel: float):
    """RGB of habitat's ground-truth navmesh top-down + the (lower_bound, mpp)
    needed to map a habitat world position to a pixel. Indexed [row=Z, col=X]."""
    from habitat.utils.visualizations.maps import get_topdown_map
    td = get_topdown_map(sim.pathfinder, height=floor_y, draw_border=True,
                         meters_per_pixel=meters_per_pixel)   # 0=obs 1=nav 2=border
    h, w = td.shape
    rgb = np.full((h, w, 3), 240, dtype=np.uint8)       # walls / non-navigable
    rgb[td == 1] = (200, 230, 255)                       # navigable
    rgb[td == 2] = (80, 100, 120)                        # border
    lower_bound, _ = sim.pathfinder.get_bounds()
    return rgb, np.asarray(lower_bound, dtype=np.float32)


def _category_palette(n: int):
    """n visually distinct RGB colours (evenly spaced hues), stdlib only — avoids a
    matplotlib dependency inside the habitat env."""
    import colorsys
    out = []
    for i in range(max(n, 1)):
        r, g, b = colorsys.hsv_to_rgb(i / max(n, 1), 0.62, 0.95)
        out.append((int(255 * r), int(255 * g), int(255 * b)))
    return out


# Structural / span-everything categories are skipped so the overlay shows OBJECTS
# (bed, sofa, toilet, …) rather than painting the whole floor one colour.
_SEM_SKIP = {'', 'wall', 'floor', 'ceiling', 'unknown', 'misc', 'objects',
             'void', 'stairs', 'railing', 'column', 'beam'}


def _gt_semantic_rgb(sim, base_rgb: np.ndarray, lower_bound, meters_per_pixel: float):
    """Overlay GT object footprints from sim.semantic_scene onto the navmesh raster,
    each filled with a per-category colour (alpha-blended so the floor plan stays
    visible). Footprints are the objects' axis-aligned bounding boxes projected
    top-down (same world→pixel mapping as the navmesh). Best-effort: returns
    (None, [], empty) when the scene carries no semantic annotations (e.g. the
    semantic asset was not loaded), so a missing semantic mesh never breaks export.

    Returns (sem_rgb, category_names, category_colors[Nx3 uint8])."""
    try:
        objects = list(sim.semantic_scene.objects)
    except Exception:
        return None, [], np.zeros((0, 3), np.uint8)
    if not objects:
        return None, [], np.zeros((0, 3), np.uint8)

    names = []
    for o in objects:
        try:
            names.append(o.category.name().strip().lower() if (o and o.category) else '')
        except Exception:
            names.append('')
    cats = sorted({n for n in names if n and n not in _SEM_SKIP})
    if not cats:
        return None, [], np.zeros((0, 3), np.uint8)
    colours = _category_palette(len(cats))
    cat_color = {c: colours[i] for i, c in enumerate(cats)}

    rgb = base_rgb.copy()
    h, w = rgb.shape[:2]
    lb0, lb2 = float(lower_bound[0]), float(lower_bound[2])
    for o, n in zip(objects, names):
        if not n or n not in cat_color:
            continue
        try:
            c, s = o.aabb.center, o.aabb.sizes
        except Exception:
            continue
        col = (float(c[0]) - lb0) / meters_per_pixel       # world X → col
        row = (float(c[2]) - lb2) / meters_per_pixel       # world Z → row
        hx = max(1.0, abs(float(s[0])) / 2 / meters_per_pixel)
        hz = max(1.0, abs(float(s[2])) / 2 / meters_per_pixel)
        r0, r1 = int(max(0, row - hz)), int(min(h, row + hz))
        c0, c1 = int(max(0, col - hx)), int(min(w, col + hx))
        if r1 <= r0 or c1 <= c0:
            continue
        colr = np.array(cat_color[n], np.uint8)
        patch = rgb[r0:r1, c0:c1].astype(np.float32)
        rgb[r0:r1, c0:c1] = (0.5 * patch + 0.5 * colr).astype(np.uint8)
    return rgb, cats, np.array([cat_color[c] for c in cats], np.uint8)


# ── world_cm → pixel affines ──────────────────────────────────────────────────

def _agent_affine(map_size: int, map_res_cm: float) -> np.ndarray:
    """Exact 2x3 affine mapping (x_cm, y_cm, 1) → (col, row) for the agent map."""
    c = map_size // 2
    return np.array([[1.0 / map_res_cm, 0.0, c],
                     [0.0, 1.0 / map_res_cm, c]], dtype=np.float64)


def _gt_affine(episode, lower_bound, meters_per_pixel: float) -> np.ndarray:
    """Fit the 2x3 affine (x_cm, y_cm, 1) → (col, row) on the GT top-down by
    pushing probe points through the real transforms (invert _sim_to_map, then
    world_to_px). 4 non-degenerate points determine the affine exactly."""
    from habitat.utils.geometry_utils import (
        quaternion_rotate_vector, quaternion_from_coeff)
    origin = np.array(episode.start_position, dtype=np.float32)
    start_rot = quaternion_from_coeff(episode.start_rotation)

    def cm_to_px(x_cm, y_cm):
        x_map, y_map = x_cm / 100.0, y_cm / 100.0          # metres (GPS frame)
        rel = np.array([-y_map, 0.0, -x_map], dtype=np.float32)  # invert _sim_to_map
        world = origin + quaternion_rotate_vector(start_rot, rel)
        col = (world[0] - lower_bound[0]) / meters_per_pixel
        row = (world[2] - lower_bound[2]) / meters_per_pixel
        return col, row

    probes = [(0.0, 0.0), (100.0, 0.0), (0.0, 100.0), (100.0, 100.0)]
    A = np.array([[x, y, 1.0] for x, y in probes])
    B = np.array([cm_to_px(x, y) for x, y in probes])      # (col, row)
    sol, *_ = np.linalg.lstsq(A, B, rcond=None)            # (3,2)
    return sol.T                                            # (2,3): rows = [col; row]


# ── public entry points ───────────────────────────────────────────────────────

def render_episode_bev(env) -> dict | None:
    """Render both BEV backgrounds for the CURRENT (just-finished, pre-reset)
    episode and return them as a dict of arrays — NO file IO. Called from inside
    GOAREnv.step at done, while the agent map + simulator still hold this episode
    (SB3's VecEnv resets right after step returns). Best-effort: any failure is
    swallowed and returns None (diagnostics must never break a run)."""
    try:
        agent_states = env._nav_agent.agent_states
        map_res_cm = float(env._map_res_cm)                 # = cfg.map_resolution (cm)
        map_size = int(agent_states.global_map_2D.shape[-1])

        hab_env = env._hab_env
        sim = hab_env.sim
        episode = hab_env.current_episode
        floor_y = float(episode.start_position[1])
        mpp = map_res_cm / 100.0                            # match agent map scale

        agent_img = _agent_occupancy_rgb(agent_states)
        gt_img, lower_bound = _gt_topdown_rgb(sim, floor_y, mpp)
        payload = {
            'agent_img': agent_img,
            'A_agent': _agent_affine(map_size, map_res_cm).astype(np.float32),
            'gt_img': gt_img,
            'A_gt': _gt_affine(episode, lower_bound, mpp).astype(np.float32),
            'map_size': np.int64(map_size),
            'map_res_cm': np.float32(map_res_cm),
            'meters_per_pixel': np.float32(mpp),
        }
        # GT semantic top-down (navmesh + object footprints coloured by category).
        # Best-effort and isolated: a scene without semantic annotations just omits
        # sem_img, the navmesh/agent rasters are unaffected.
        try:
            sem_img, sem_cats, sem_colors = _gt_semantic_rgb(
                sim, gt_img, lower_bound, mpp)
            if sem_img is not None:
                payload['sem_img'] = sem_img
                payload['sem_cats'] = np.asarray(sem_cats)
                payload['sem_colors'] = np.asarray(sem_colors, np.uint8)
        except Exception as e:                              # pragma: no cover
            print(f'[bev_export] semantic overlay skipped ({type(e).__name__}: {e})')
        return payload
    except Exception as e:                                  # pragma: no cover
        print(f'[bev_export] render skipped ({type(e).__name__}: {e})')
        return None


def save_bev_payload(log_dir: str, ep_count: int, payload: dict) -> str:
    """Write a render_episode_bev() payload to <log_dir>/bev/ep_<N>.npz."""
    out_dir = os.path.join(log_dir, 'bev')
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f'ep_{ep_count}.npz')
    np.savez_compressed(path, **payload)
    return path
