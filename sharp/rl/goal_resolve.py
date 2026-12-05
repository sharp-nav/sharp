"""Resolve the one navigation target of an episode.

Single source of truth for "the goal": the sim-world position (used for the STOP
decision, the success check and the distance reward) and the full-map pixel the
FMM planner routes to are derived HERE, from the same point. Nothing else may
compute a goal of its own.
"""
from __future__ import annotations

import numpy as np


def sim_to_map(sim_pos, episode, map_size: int, map_resolution: float) -> list:
    """Sim-world (x, y, z) -> full-map pixel [row, col].

    The agent's map lives in the episode's start frame: origin at start_position,
    axes rotated by start_rotation, the agent starting at the map centre.
    """
    from habitat.utils.geometry_utils import (
        quaternion_rotate_vector, quaternion_from_coeff)
    origin    = np.array(episode.start_position, dtype=np.float32)
    start_rot = quaternion_from_coeff(episode.start_rotation)
    rel       = quaternion_rotate_vector(
        start_rot.inverse(),
        np.array(sim_pos, dtype=np.float32) - origin,
    )
    center = map_size // 2
    col = center + int(-rel[2] * 100.0 / map_resolution)
    row = center + int(-rel[0] * 100.0 / map_resolution)
    return [row, col]


def resolve_point_goal(episode, sim, map_size_cm: float, map_resolution: float,
                       geodesic=None):
    """Return (row, col, world_pos) for this episode's point goal.

    The target is the goal view point NEAREST THE START BY GEODESIC DISTANCE.
    ``geodesic(start, point)`` defaults to the navmesh distance; a hovering
    agent passes the distance on its own free-space grid.
    View points are pre-computed navigable poses beside a goal instance, and are
    exactly the set habitat's DISTANCE_TO_GOAL ranks over (DISTANCE_TO:
    VIEW_POINTS in configs/habitat/*.yaml), so point-goal numbers stay comparable
    to habitat's own. Ranking must be geodesic: straight-line distance is
    wall-blind and happily picks a point one thin wall away in another room.

    An episode with no view points falls back to the goal instances' own
    positions (which may be non-navigable — the agent will get as close as the
    navmesh allows and the episode will simply not succeed). Returns
    (-1, -1, None) only when the episode carries no goal at all; the caller then
    runs the episode goalless rather than aborting the whole run.
    """
    try:
        start = episode.start_position
        goals = list(getattr(episode, 'goals', None) or [])
        candidates = [vp.agent_state.position
                      for g in goals
                      for vp in (getattr(g, 'view_points', None) or [])]
        if not candidates:
            candidates = [g.position for g in goals if getattr(g, 'position', None)]
            if candidates:
                print('[goal] episode has no view_points — falling back to the '
                      'goal instances\' own positions')
        if not candidates:
            raise ValueError('episode has no goals')
        dist = geodesic if geodesic is not None else sim.geodesic_distance
        best = min(candidates, key=lambda p: float(dist(start, p)))
        map_size = int(map_size_cm // map_resolution)
        row, col = sim_to_map(list(best), episode, map_size, map_resolution)
        if not (0 <= row < map_size and 0 <= col < map_size):
            # The agent's map is a fixed window centred on the start pose. A goal
            # outside it gets clamped to the edge downstream, so the planner would
            # head for the wrong place while STOP is judged at the true point.
            print('[goal] WARNING: goal pixel (%d,%d) is outside the %dx%d agent '
                  'map — raise map_size_cm (currently %.0f cm) or skip this '
                  'episode' % (row, col, map_size, map_size, map_size_cm))
        return row, col, tuple(float(v) for v in best)
    except Exception as exc:
        print('[goal] point-goal resolve failed (%s) — this episode has no goal '
              'and cannot succeed' % exc)
        return -1, -1, None
