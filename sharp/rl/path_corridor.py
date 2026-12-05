"""Planned-route corridor on a PESSIMISTIC (known-free-only) traversability map.

Why this exists: the failure mode is a single MERGE coarsening a doorway, which
bulges the obstacle footprint across the opening and BLOCKS the route. Once
blocked, the optimistic navigation planner reroutes through unobserved (assumed-
free) space, so every signal that the doorway mattered vanishes and the robot
never returns to reopen it (see the v6/v7 post-mortems). The reactive fixes
(reopen / undo) are therefore hopeless; the fix must be PREVENTIVE: forbid MERGE
on any block the route must pass through, decided BEFORE the merge, on the route
the robot can actually take.

The route is traced on a geodesic FMM distance-to-goal field. Crucially the
traversability here is PESSIMISTIC — unexplored cells are NON-traversable — so the
corridor follows KNOWN free space (the real doorway) instead of an optimistic
phantom shortcut through unobserved area (the second half of the trap). The
corridor is the backtracked robot→goal route dilated by the robot radius; a
super-block whose footprint overlaps it is "on path" and protected from MERGE.

The `shortcut` feature can NOT do this: it scores shortcut-POTENTIAL, which is
~0 on a straight doorway, so no threshold on it protects the chokepoint. Route
membership does, by construction.
"""
from __future__ import annotations

import numpy as np


def path_corridor_mask(
    obstacle_win, explored_win, start, goal_win,
    collision_win, visited_win, selem, pessimistic: bool = True,
    return_route: bool = False, fmm_band: dict | None = None,
):
    """Boolean mask (H, W) over the planning window: cells on the robot→goal route
    corridor (the backtracked route dilated by `selem`).

    Mirrors the traversability construction in goar_env._planned_path_len so the
    geometry matches the planner; when `pessimistic`, unexplored cells
    (explored_win < 0.5) are additionally blocked so the route can only run through
    observed free space. Returns None if the FMM fails or the goal is unreachable
    on this map (e.g. early in an episode, before any route is known — nothing to
    protect yet).

    When return_route, returns (corridor_mask, route_cells) where route_cells is a
    list of (row, col) window-pixel coordinates of the backtracked centre route
    (empty list if none); on failure returns (None, []).

    With `fmm_band`, a dict kept by the caller across steps, the FMM marches
    only out to the robot's distance of the previous call plus a margin (see
    FMMPlanner.set_multi_goal). The route only descends from the robot, so the
    result is the same as with the full field. The robot's distance is written
    back to fmm_band['hint'].
    """
    import skimage.morphology as _morph
    from sharp.agent.utils import morphology as _fm
    from sharp.agent.utils.fmm_planner import FMMPlanner
    try:
        H, W = obstacle_win.shape
        obst_bool = obstacle_win.astype(bool).copy()
        # Carve the goal out of the obstacle map BEFORE dilation. Once the object-goal
        # is FOUND, goal_win is the target object's footprint, which is itself an
        # obstacle on the 2-D map. If left in, dilating by the robot radius seals the
        # goal behind an impassable halo, the FMM reports it unreachable, and the
        # corridor (cyan path) silently disappears for the rest of the episode. We
        # clear the goal cells dilated by the robot radius so the planner can route
        # up to the object, mirroring how _get_stg magnifies hard goals.
        goal_bool = np.asarray(goal_win) > 0.5
        if goal_bool.any():
            goal_free = _fm.binary_dilation(goal_bool, selem)
            obst_bool[goal_free] = False
        trav = _fm.binary_dilation(obst_bool, selem) != True
        if pessimistic:
            trav[explored_win < 0.5] = 0           # unobserved → NOT traversable
        trav[collision_win == 1] = 0
        trav[visited_win == 1] = 1                  # already-walked cells are free
        if goal_bool.any():
            trav[goal_bool] = 1                     # goal cells themselves are free
        sr, sc = int(start[0]), int(start[1])
        trav[max(0, sr - 1):sr + 2, max(0, sc - 1):sc + 2] = 1   # clear around robot

        def _addb(mat, value):
            h, w = mat.shape
            out = np.zeros((h + 2, w + 2)) + value
            out[1:h + 1, 1:w + 1] = mat
            return out

        trav_p = _addb(trav.astype(np.float64), 1)
        g = _addb(np.asarray(goal_win, dtype=np.float64), 0)
        g = _fm.binary_dilation(g, _morph.disk(2)) != True
        g = 1.0 - g * 1.0
        planner = FMMPlanner(trav_p)
        if fmm_band is None:
            planner.set_multi_goal(g)
        else:
            fmm_band['hint'] = planner.set_multi_goal(
                g, near=(sr + 1, sc + 1), hint=fmm_band.get('hint'))
        fd = planner.fmm_dist
        if fd is None:
            return (None, []) if return_route else None
        fill = float(fd.max())
        r, c = sr + 1, sc + 1                       # robot in padded coords
        if not (0 <= r < fd.shape[0] and 0 <= c < fd.shape[1]):
            return (None, []) if return_route else None
        if fd[r, c] >= fill - 0.5:
            # goal unreachable on known space
            return (None, []) if return_route else None

        # Backtrack the route: greedily descend the geodesic field to the goal.
        route = np.zeros_like(fd, dtype=bool)
        route_cells = []                            # ordered robot→goal, padded coords
        cap = 4 * (fd.shape[0] + fd.shape[1])
        cr, cc = r, c
        for _ in range(cap):
            route[cr, cc] = True
            route_cells.append((cr, cc))
            if fd[cr, cc] <= 1.5:                   # reached the goal region
                break
            best, br, bc = fd[cr, cc], cr, cc
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    nr, nc = cr + dr, cc + dc
                    if (0 <= nr < fd.shape[0] and 0 <= nc < fd.shape[1]
                            and fd[nr, nc] < best):
                        best, br, bc = fd[nr, nc], nr, nc
            if (br, bc) == (cr, cc):
                break                               # stuck on a plateau
            cr, cc = br, bc

        corridor_p = _fm.binary_dilation(route, selem)
        corridor = corridor_p[1:H + 1, 1:W + 1]     # strip the 1-px pad
        if return_route:
            # padded coords → window pixels (subtract the 1-px pad), keep in order.
            cells = [(cr - 1, cc - 1) for (cr, cc) in route_cells
                     if 0 <= cr - 1 < H and 0 <= cc - 1 < W]
            return corridor, cells
        return corridor
    except Exception:
        return (None, []) if return_route else None


def route_value_field(corridors, full_shape, window, res_cm, scale_cm):
    """Full-map value field exp(-d / scale_cm), d the distance (cm) to the
    nearest route corridor, or None when no corridor has a cell. The distance
    to the union of the corridors is the minimum of the distances to each, so
    one distance transform gives the max over the per-corridor fields."""
    gx1, gx2, gy1, gy2 = window
    full = np.zeros(full_shape, dtype=bool)
    for corr in corridors:
        if corr is not None and corr.any():
            full[gx1:gx2, gy1:gy2] |= corr
    if not full.any():
        return None
    try:
        # Exact squared distances in numba, the same bits as scipy's transform;
        # the corridor pixels all lie in the window, which bounds the column pass.
        from sharp.agent.utils.edt import distance_transform_edt_exact
        dist = distance_transform_edt_exact(~full, feature_box=(gx1, gx2, gy1, gy2))
    except ImportError:
        from scipy.ndimage import distance_transform_edt
        dist = distance_transform_edt(~full)
    d_cm = dist * res_cm
    return np.exp(-d_cm / scale_cm)
