"""Hovering agent for the GOAR environment.

The drone flies at a fixed height above the floor of the episode start. The
scene mesh, not the navmesh, says where it can go (sharp/drone_space.py). The
simulator keeps the agent's base on the floor and the cameras at the flight
height, so odometry and depth unprojection are unchanged; the move filter
that habitat applies after every forward step is replaced by a check on the
drone grid, a blocked step leaves the agent where it was and the mapper
records a collision exactly as on the ground. The obstacle band of the
planner, the column score and the height-band pin follow the drone body.

A second height, when given, is taken the first time the remaining distance
to the goal (fast marching on the first grid) drops below a fraction of the
initial one and the current cell is free and connected to the goal at the
second height. What happens to the map at the change depends on
drone_change_mode:

    reslice   the band moves with the body, the fine voxels of the old band
              are compacted to the coarsest level, and every 2D pixel is
              repainted from the 3D voxels: the map of the new height is
              available at once from what was seen before the change
    restart   the 3D and 2D maps are emptied, as a 2D mapper that starts over
              at the new height
    keep      only new frames are projected at the new height; pixels not
              seen again keep the old band (a 2D mapper that cannot re-read
              its old frames; columns seen again are repainted from all their
              voxels, which favours this baseline slightly)
"""
from __future__ import annotations

import math
import os

import numpy as np

from sharp.class_levels import GLOBAL_MAP_BASE_RES_CM
from sharp.drone_space import DroneGrid

DEFAULT_BODY = (-0.15, 0.15)


class DroneMode:
    def __init__(self, cfg):
        self.h1 = float(cfg.drone_height)
        h2 = getattr(cfg, 'drone_height_2', None)
        self.h2 = None if h2 is None else float(h2)
        self.body1 = tuple(float(v) for v in (getattr(cfg, 'drone_body_1', None) or DEFAULT_BODY))
        self.body2 = tuple(float(v) for v in (getattr(cfg, 'drone_body_2', None) or DEFAULT_BODY))
        self.radius = float(getattr(cfg, 'drone_radius_m', 0.18))
        self.root = str(cfg.drone_grid_root)
        self.change_frac = float(getattr(cfg, 'drone_change_frac', 0.5))
        self.change_mode = str(getattr(cfg, 'drone_change_mode', 'reslice'))
        if self.change_mode not in ('reslice', 'restart', 'keep'):
            raise ValueError(f'drone_change_mode={self.change_mode!r}, expected reslice | restart | keep')
        self.compact = bool(getattr(cfg, 'drone_compact_old_band', True))
        # pin band over both bodies from the start, so the other height keeps
        # the policy's resolution instead of the coarsest level
        self.pin_union = bool(getattr(cfg, 'drone_pin_union', False)) and self.h2 is not None
        # two legs: to the goal at the first height, then at the second height
        # either back to the start ('return', the second leg crosses space
        # mapped during the first) or on to a third point ('onward', drawn on
        # the second grid at a geodesic distance in drone_leg2_dist_m from the goal)
        mode = str(getattr(cfg, 'drone_leg2', 'none') or 'none')
        if bool(getattr(cfg, 'drone_return', False)):
            mode = 'return'
        if mode not in ('none', 'return', 'onward'):
            raise ValueError(f'drone_leg2={mode!r}, expected none | return | onward')
        self.leg2_mode = mode if self.h2 is not None else 'none'
        self.return_mode = self.leg2_mode != 'none'
        self.leg2_dist = tuple(float(v) for v in (getattr(cfg, 'drone_leg2_dist_m', None) or (3.0, 8.0)))
        self._reset_state()

    @classmethod
    def from_cfg(cls, cfg):
        return None if getattr(cfg, 'drone_height', None) is None else cls(cfg)

    def _reset_state(self):
        self.grid = self.grid1 = self.grid2 = None
        self.height, self.body = self.h1, self.body1
        self.infeasible, self.infeasible_reason = False, ''
        self.changed, self.change_step = False, -1
        self.steps_after, self.collisions_after = 0, 0
        self.mem_at_change = float('nan')
        self.goal = None
        self.start = None
        self.initial_fmm = float('nan')
        self._start_field = self._goal_field1 = self._goal_field2 = None
        self.leg, self.leg1_steps, self.leg1_success = 1, -1, 0
        self.c_point = None
        self.leg2_dist_m, self.leg2_seen_frac = float('nan'), float('nan')

    # -- bands ----------------------------------------------------------------------
    def band_cm(self, height=None, body=None):
        h = self.height if height is None else height
        b = self.body if body is None else body
        return (h + b[0]) * 100.0, (h + b[1]) * 100.0

    def pin_band_cm(self):
        """The band kept at the policy's resolution: the current body, or both bodies."""
        if not self.pin_union:
            return self.band_cm()
        lo1, hi1 = self.band_cm(self.h1, self.body1)
        lo2, hi2 = self.band_cm(self.h2, self.body2)
        return min(lo1, lo2), max(hi1, hi2)

    def band_hull_cm(self):
        """The band that holds the body at every height of the episode."""
        lo, hi = self.band_cm(self.h1, self.body1)
        if self.h2 is not None:
            lo2, hi2 = self.band_cm(self.h2, self.body2)
            lo, hi = min(lo, lo2), max(hi, hi2)
        return lo, hi

    # -- episode ----------------------------------------------------------------------
    def begin_episode(self, env, episode) -> None:
        """Grids, move filter, cameras and bands for this episode; before the goal is resolved."""
        self._reset_state()
        scene = str(episode.scene_id)
        if not os.path.isabs(scene):
            scene = os.path.join(str(env._hab_env._config.DATASET.SCENES_DIR), scene)
        floor_y = float(episode.start_position[1])
        self.grid1 = DroneGrid.for_scene(scene, floor_y, self.h1, self.root, self.body1, self.radius)
        if self.h2 is not None:
            self.grid2 = DroneGrid.for_scene(scene, floor_y, self.h2, self.root, self.body2, self.radius)
        self.grid = self.grid1
        sim = env._hab_env.sim
        sim.get_agent(0).controls.move_filter_fn = self.move_filter
        self._set_camera(sim)
        self._set_bands(env)
        sp = episode.start_position
        self.start = tuple(float(v) for v in sp)
        if not self.grid1.is_free(sp[0], sp[2]):
            self.infeasible, self.infeasible_reason = True, 'start_blocked'
            return
        self._start_field = self.grid1.fmm(sp[0], sp[2])

    def geodesic_from_start(self, a, b) -> float:
        """Distance from the episode start to b on the first grid (a is the start)."""
        if self._start_field is None:
            return float('inf')
        return self.grid1.dist_at(self._start_field, b[0], b[2])

    def after_goal(self, env, target) -> None:
        if self.infeasible:
            return
        if target is None:
            self.infeasible, self.infeasible_reason = True, 'no_goal'
            return
        d = self.geodesic_from_start(None, target)
        if not np.isfinite(d):
            self.infeasible, self.infeasible_reason = True, 'goal_unreachable'
            return
        if self.leg2_mode == 'onward':
            self.c_point = self._draw_onward_point(env, target)
            if self.c_point is None:
                self.infeasible, self.infeasible_reason = True, 'no_onward_point'
                return
        else:
            # the point reached at the second height: the goal, or the start on a return leg
            p2 = self.start if self.return_mode else target
            if self.grid2 is not None and not self.grid2.is_free(p2[0], p2[2]) \
                    and self.grid2.nearest_free(p2[0], p2[2], 2 * self.radius) is None:
                self.infeasible, self.infeasible_reason = True, 'goal_blocked_at_second_height'
                return
        self.goal = tuple(float(v) for v in target)
        self.initial_fmm = float(d)
        self._goal_field1 = self.grid1.fmm(target[0], target[2])

    def _draw_onward_point(self, env, b):
        """A third point on the second grid, reachable from the goal b at the second
        height within the configured distance range and inside the agent's map.
        Drawn with a generator seeded by the episode, so every arm gets the same point."""
        from sharp.rl.goal_resolve import sim_to_map
        ep = env._hab_env.current_episode
        field = self.grid2.fmm(b[0], b[2])
        rng = np.random.default_rng([int(str(ep.episode_id)) if str(ep.episode_id).isdigit() else 0, 7])
        map_size = int(env._map_size_cm // env._map_res_cm)
        for _ in range(50):
            p = self.grid2.sample_in_range(field, self.leg2_dist[0], self.leg2_dist[1], rng)
            if p is None:
                return None
            c = (p[0], float(self.start[1]), p[1])
            row, col = sim_to_map(list(c), ep, map_size, env._map_res_cm)
            if 0 <= row < map_size and 0 <= col < map_size:
                return c
        return None

    # -- simulator hooks ---------------------------------------------------------------
    def move_filter(self, start_pos, end_pos):
        """habitat's step filter: the step stands when the arrival cell is free at the flight height."""
        if self.grid is not None and self.grid.is_free(float(end_pos[0]), float(end_pos[2])):
            return end_pos
        return start_pos

    def _set_camera(self, sim) -> None:
        agent = sim.get_agent(0)
        for sensor in agent._sensors.values():
            sensor.node.translation = np.array([0.0, self.height, 0.0], dtype=np.float32)

    def _set_bands(self, env) -> None:
        lo, hi = self.band_cm()
        env._bev_z_lo_cm, env._bev_z_hi_cm = lo, hi
        from sharp.rl.obs_builders import set_column_mode
        set_column_mode(env._column_blocks, lo, hi)
        st = env._nav_agent.agent_states
        st.obstacle_band_cm = (lo, hi)
        st.sem_map_module.agent_height = self.height * 100.0
        buf = getattr(st, 'delta_buffer_3D', None)
        if buf is not None:
            buf.set_z_bands(obstacle_z_cm=(lo, hi), all_z_classes=set())
        gm = env._global_map_3D
        if gm is not None and env._pin_out_of_band and env._column_blocks:
            gm.set_pin_band(*self.pin_band_cm(), GLOBAL_MAP_BASE_RES_CM)

    # -- height change ---------------------------------------------------------------
    def remaining_m(self, env) -> float:
        if self._goal_field1 is None:
            return float('inf')
        p = env._hab_env.sim.get_agent_state().position
        return self.grid1.dist_at(self._goal_field1, float(p[0]), float(p[2]))

    def maybe_change(self, env) -> bool:
        """Switch to the second height when the drone is past the trigger and has room there."""
        if self.h2 is None or self.changed or self.infeasible or self.goal is None:
            return False
        if self.return_mode:
            if self.leg < 2:
                return False
        elif self.remaining_m(env) > self.change_frac * self.initial_fmm:
            return False
        p = env._hab_env.sim.get_agent_state().position
        x, z = float(p[0]), float(p[2])
        if not self.grid2.is_free(x, z):
            return False
        if self._goal_field2 is None:
            self._goal_field2 = self.grid2.fmm(self.goal[0], self.goal[2])
        if not np.isfinite(self.grid2.dist_at(self._goal_field2, x, z)):
            return False
        self._apply_change(env)
        return True

    def _apply_change(self, env) -> None:
        self.grid, self.height, self.body = self.grid2, self.h2, self.body2
        gm = env._global_map_3D
        st = env._nav_agent.agent_states
        self.mem_at_change = float(gm.byte_size()) if gm is not None else float('nan')
        self._set_camera(env._hab_env.sim)
        if self.change_mode == 'reslice' and gm is not None:
            if self.compact:
                gm.compact_outside_band(*self.pin_band_cm(), GLOBAL_MAP_BASE_RES_CM)
            self._set_bands(env)
            for level in range(gm.num_levels):
                gm.reproject_level_to_delta(level)
        elif self.change_mode == 'restart':
            self._set_bands(env)
            if gm is not None:
                gm.reset()
            m2 = st.global_map_2D
            keep = m2[2:4].clone()
            m2.zero_()
            m2[2:4] = keep
            buf = getattr(st, 'delta_buffer_3D', None)
            if buf is not None:
                buf.clear()
        else:
            self._set_bands(env)
        ah = env._nav_agent.agent_helper
        if getattr(ah, 'collision_map', None) is not None:
            ah.collision_map[:] = 0
        ah.prev_blocked = 0
        env._value_field = None
        env._route_full = None
        self.changed, self.change_step = True, int(env._ep_step)

    # -- return leg --------------------------------------------------------------------
    def wants_return(self) -> bool:
        return self.return_mode and self.leg == 1 and not self.infeasible

    def begin_return(self, env) -> None:
        """The goal is reached: the second leg, at the second height, goes back to
        the start or on to the third point."""
        from sharp.rl.goal_resolve import sim_to_map
        self.leg, self.leg1_steps, self.leg1_success = 2, int(env._ep_step), 1
        ep = env._hab_env.current_episode
        target = tuple(self.c_point if self.leg2_mode == 'onward' else self.start)
        map_size = int(env._map_size_cm // env._map_res_cm)
        row, col = sim_to_map(list(target), ep, map_size, env._map_res_cm)
        env._goal_row, env._goal_col, env._target_world_pos = row, col, target
        env._nav_agent.agent_states.fixed_goal_global = [row, col]
        self.goal = target
        self._goal_field1 = self.grid1.fmm(target[0], target[2])
        self._goal_field2 = self.grid2.fmm(target[0], target[2])
        # the second leg is scored on its own: straight-line distance and path from here
        d = env._goal_distance()
        env._init_dist = d if (np.isfinite(d) and d > 0) else 1.0
        env._prev_dist = d if np.isfinite(d) else 999.0
        env._min_dist = d
        env._path_len = 0.0
        p = env._hab_env.sim.get_agent_state().position
        x, z = float(p[0]), float(p[2])
        self.initial_fmm = self.grid1.dist_at(self._goal_field1, x, z)
        self.leg2_dist_m = self.grid2.dist_at(self._goal_field2, x, z)
        # how much of the route of the second leg the first leg has already mapped
        try:
            explored = env._nav_agent.agent_states.global_map_2D[1]
            seen = n = 0
            for qx, qz in self.grid2.trace_path(self._goal_field2, x, z)[::5]:
                r, c = sim_to_map([qx, float(self.start[1]), qz], ep, map_size, env._map_res_cm)
                if 0 <= r < map_size and 0 <= c < map_size:
                    n += 1
                    seen += int(float(explored[r, c]) > 0)
            self.leg2_seen_frac = seen / n if n else float('nan')
        except Exception:
            self.leg2_seen_frac = float('nan')

    def after_step(self, env) -> None:
        if self.changed:
            self.steps_after += 1
            self.collisions_after += int(bool(env._nav_agent.agent_helper.last_collided))

    # -- reporting ---------------------------------------------------------------------
    def info(self) -> dict:
        return {
            'drone_feasible': int(not self.infeasible),
            'drone_infeasible_reason': self.infeasible_reason,
            'drone_height': float(self.height),
            'drone_initial_fmm_m': float(self.initial_fmm),
            'drone_change_step': int(self.change_step),
            'drone_steps_after': int(self.steps_after),
            'drone_collisions_after': int(self.collisions_after),
            'drone_mem_at_change_mb': float(self.mem_at_change) / 1e6 if math.isfinite(self.mem_at_change) else float('nan'),
            'drone_leg': int(self.leg),
            'drone_leg1_steps': int(self.leg1_steps),
            'drone_leg1_success': int(self.leg1_success),
            'drone_leg2_dist_m': float(self.leg2_dist_m),
            'drone_leg2_seen_frac': float(self.leg2_seen_frac),
        }
