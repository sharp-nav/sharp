from collections import deque, defaultdict
import os
import logging
import time
import json
import gym
import torch.nn as nn
import torch
import numpy as np
import skfmm
import skimage.morphology
from numpy import ma

from sharp.agent.mapping import Semantic_Mapping
from sharp.agent.prediction import PEANUT_Prediction_Model
from sharp.agent.py_mapadapt.map_delta import MapDeltaBuffer
from sharp.class_levels import GLOBAL_MAP_BASE_RES_CM


def add_boundary(mat, value=1):
    h, w = mat.shape
    new_mat = np.zeros((h + 2, w + 2)) + value
    new_mat[1:h + 1, 1:w + 1] = mat
    return new_mat


class Agent_State:
    """
    Class containing functions updating map and prediction.
    """

    def __init__(self,args):
        self.args = args
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        if args.cuda:
            torch.cuda.manual_seed(args.seed)
        self.device = torch.device("cuda:" + str(args.sem_gpu_id) if args.cuda else "cpu")

        self.nc = 4 + args.num_sem_categories  # num channels in map
        
        self.map_size = args.map_size_cm // args.map_resolution
        self.full_w, self.full_h = self.map_size, self.map_size
        self.local_w = int(self.full_w / args.global_downscaling)
        self.local_h = int(self.full_h / args.global_downscaling)

        # Initializing full and local map
        # Channels:
        # 0: obstacle map
        # 1: exploration map
        # 2: agent's current location
        # 3: all past locations
        # Rest: semantic categories
        self.global_map_2D = torch.zeros(self.nc, self.full_w, self.full_h).float().to(
            self.device)

        self.local_map_2D = torch.zeros(self.nc, self.local_w,
                                self.local_h).float().to(self.device)

        # Initial full and local pose
        self.full_pose = torch.zeros( 3).float().to(self.device)
        self.local_pose = torch.zeros( 3).float().to(self.device)

        # Origin of local map
        self.origins = np.zeros((3))

        # Local Map Boundaries
        self.local_map_bounds = np.zeros(( 4)).astype(int)

        # Planner pose inputs has 7 dimensions
        # 1-3 store continuous global agent location
        # 4-7 store local map boundaries
        self.planner_pose_inputs = np.zeros(( 7))

        # Semantic Mapping
        self.sem_map_module = Semantic_Mapping(args).to(self.device)
        self.sem_map_module.eval()
        # Obstacle band (cm above the floor) for the 2D projection; None means
        # the ground robot's waist band [25, camera_height + 1]. A hovering
        # agent sets its own band and drops the all-height class exceptions.
        self.obstacle_band_cm = None

        # Absolute GPS pose (x_m, y_m, theta_rad) — updated each step by the agent.
        self.abs_pose = None

        # Delta buffer for retroactive resolution changes on the 2D global_map_2D.
        self.delta_buffer_3D = MapDeltaBuffer(args.map_size_cm, args.map_resolution)

        # Wire the delta buffer into the 3D map so every insert() auto-records.
        if self.sem_map_module.global_map_3D is not None:
            self.sem_map_module.global_map_3D.set_delta_buffer(
                self.delta_buffer_3D, GLOBAL_MAP_BASE_RES_CM
            )

        # Preset corner goals (for Stubborn data collection policy)
        self.global_goal_presets = [(0.1,0.1),(0.9,0.1),(0.9,0.9),(0.1,0.9)]
        self.global_goal_preset_id = 0

        # Unseen Target Prediction
        # Same single predicate as agent_helper: in point-goal mode the goal is
        # given, so the prediction model is never called — don't load it.
        self.point_goal_mode = str(getattr(args, 'goal_mode', 'semantic')) == 'point'
        self.prediction_model = (
            PEANUT_Prediction_Model(args)
            if args.only_explore == 0 and not self.point_goal_mode
            else None
        )
        self.selem = skimage.morphology.disk(args.col_rad)
        self.selem_idx = np.where(skimage.morphology.disk(args.col_rad + 1) > 0)
        self.target_pred = None
        self.value = None
        self.dd_wt = None
        self.last_global_goal = None

        # Full-map pixel [row, col] of the point goal, or None in semantic mode.
        # Set once per episode by GOAREnv.reset() from the resolved target.
        self.fixed_goal_global = None

    def reset(self):
        """Reset per episode."""
        self.l_step = 0
        self.step = 0
        self.goal_cat = -1
        self.found_goal = False
        # Goal-class pixels on the local map at the three stages of the goal
        # test below (raw, after erosion, after the other-class exclusion).
        self.goal_px_raw = self.goal_px_eroded = self.goal_px_excl = 0
        self.abs_pose = None
        self.init_map_and_pose()
        self.target_pred = None
        self.value = None
        self.dd_wt = None
        self.last_global_goal = None
        # Reset the persistent 3D world-frame map.
        self.sem_map_module.reset_global_grid()
        self.delta_buffer_3D.reset(abs_pose_start=None)

        
    def init_with_obs(self, obs, infos):
        """Initialize from initial observation."""

        self.l_step = 0
        self.step = 0

        self.abs_pose = infos.get('abs_pose', None)
        abs_pose_start = (self.abs_pose[0], self.abs_pose[1]) if self.abs_pose is not None else None
        self.delta_buffer_3D.reset(abs_pose_start=abs_pose_start)

        # Configure the Z-height filter applied when projecting voxels to
        # global_map_2D. Mirrors mapping.py: obstacle/semantics use the waist
        # band [25 cm, camera_height + 1 cm]; the per-class "all-Z" allowlist
        # mirrors the per-class exception in mapping.py:177-183.
        cam_h_cm = float(self.args.camera_height) * 100.0
        if self.args.num_sem_categories <= 16:
            all_z_classes = {2, 5}        # potted plant, tv
        else:
            all_z_classes = {3, 9, 14}    # bed, refrigerator, bottle (HM3D)
        if self.obstacle_band_cm is not None:
            self.delta_buffer_3D.set_z_bands(
                obstacle_z_cm=tuple(self.obstacle_band_cm), all_z_classes=set())
        else:
            self.delta_buffer_3D.set_z_bands(
                obstacle_z_cm=(25.0, cam_h_cm + 1.0),
                all_z_classes=all_z_classes,
            )
        self.poses = torch.from_numpy(np.asarray(
            infos['sensor_pose'])
        ).float().to(self.device)
        # forward() now updates global_map_2D in-place via MapDeltaBuffer; local_map_2D
        # is already a view of global_map_2D (set up in init_map_and_pose).
        self.local_pose = self.sem_map_module(
            obs, self.poses, self.local_pose, self)

        # Compute Global policy input
        self.locs = self.local_pose.cpu().numpy()

        r, c = self.locs[1], self.locs[0]
        loc_r, loc_c = [int(r * 100.0 / self.args.map_resolution),
                        int(c * 100.0 / self.args.map_resolution)]

        self.local_map_2D[2:4, loc_r - 1:loc_r + 2, loc_c - 1:loc_c + 2] = 1.
        
        rgoal = [0.1, 0.1]
        self.global_goals = [[int(rgoal[0] * self.local_w), int(rgoal[1] * self.local_h)]]
        self.global_goals = [[min(x, int(self.local_w - 1)), min(y, int(self.local_h - 1))]
                        for x, y in self.global_goals]

        self.goal_maps = np.zeros((self.local_w, self.local_h))
        self.goal_maps[self.global_goals[0][0], self.global_goals[0][1]] = 1


        p_input = {}

        p_input['obstacle'] = self.local_map_2D[0, :, :].cpu().numpy().copy()   # a snapshot on CPU too, as on GPU
        p_input['exp_pred'] = self.local_map_2D[1, :, :].cpu().numpy()
        p_input['pose_pred'] = self.planner_pose_inputs
        p_input['goal'] = self.goal_maps  # global_goals[e]
        p_input['new_goal'] = 1
        p_input['found_goal'] = 0
        if self.args.visualize:
            vlm = torch.clone(self.local_map_2D[4:, :, :])
            vlm[-1] = 1e-5
            p_input['sem_map_pred'] = vlm.argmax(0).cpu().numpy()
            if self.args.use_mapadapt:
                p_input['levels_override'] = self.sem_map_module.levels_override

        self.planner_inputs = p_input


    def get_local_map_boundaries(self, agent_loc, local_sizes, full_sizes):
        """Get boundaries of local map with respect to full map."""

        loc_r, loc_c = agent_loc
        local_w, local_h = local_sizes
        full_w, full_h = full_sizes

        if self.args.global_downscaling > 1:
            gx1, gy1 = loc_r - local_w // 2, loc_c - local_h // 2
            gx1, gy1 = gx1 - gx1%self.args.grid_resolution, gy1 - gy1%self.args.grid_resolution
            gx2, gy2 = gx1 + local_w, gy1 + local_h
            if gx1 < 0:
                gx1, gx2 = 0, local_w
            if gx2 > full_w:
                gx1, gx2 = full_w - local_w, full_w

            if gy1 < 0:
                gy1, gy2 = 0, local_h
            if gy2 > full_h:
                gy1, gy2 = full_h - local_h, full_h
        else:
            gx1, gx2, gy1, gy2 = 0, full_w, 0, full_h

        return [gx1, gx2, gy1, gy2]


    def init_map_and_pose(self):
        """Initialize maps and pose variables."""

        args = self.args
        self.global_map_2D.fill_(0.)
        self.full_pose.fill_(0.)

        self.full_pose[:2] = self.args.map_size_cm / 100.0 / 2.0

        locs = self.full_pose.cpu().numpy()
        self.planner_pose_inputs[:3] = locs

        r, c = locs[1], locs[0]
        loc_r, loc_c = [int(r * 100.0 / args.map_resolution),
                        int(c * 100.0 / args.map_resolution)]

        self.global_map_2D[2:4, loc_r - 1:loc_r + 2, loc_c - 1:loc_c + 2] = 1.0

        self.local_map_bounds = self.get_local_map_boundaries((loc_r, loc_c),
                                                 (self.local_w, self.local_h),
                                                 (self.full_w, self.full_h))

        self.planner_pose_inputs[3:] = self.local_map_bounds
        self.origins = np.array([self.local_map_bounds[2] * args.map_resolution / 100.0,
                        self.local_map_bounds[0] * args.map_resolution / 100.0, 0.])

        self.local_map_2D = self.global_map_2D[:,
                         self.local_map_bounds[0]:self.local_map_bounds[1],
                         self.local_map_bounds[2]:self.local_map_bounds[3]]
        self.local_pose = self.full_pose - \
                          torch.from_numpy(self.origins).to(self.device).float()


    def update_state(self, obs, infos):
        """Update agent state, including semantic map, target prediction, and long-term goal."""

        args = self.args

        self.goal_cat = infos['goal_cat_id']
        self.abs_pose = infos.get('abs_pose', None)
        self.poses = torch.from_numpy(np.asarray(
            infos['sensor_pose'] )
        ).float().to(self.device)

        self.update_global_map_3D(obs)

        if self.l_step == args.num_local_steps - 1:
            self.l_step = 0

            self.update_global_map_2D()

            # If we don't want to activate prediction yet
            if self.step < args.switch_step:
                # Set goal to corner (like Stubborn)
                preset = self.global_goal_presets[self.global_goal_preset_id]
                self.global_goals = [[int(preset[0] * self.local_w), int(preset[1] * self.local_h)]]
                self.global_goals = [[min(x, int(self.local_w - 1)),
                                 min(y, int(self.local_h - 1))]
                                for x, y in self.global_goals]
                
        # Activating prediction
        if self.fixed_goal_global is not None:
            # Convert global coords to local by subtracting local_map_bounds offset
            local_r = self.fixed_goal_global[0] - self.local_map_bounds[0]
            local_c = self.fixed_goal_global[1] - self.local_map_bounds[2]
            local_r = np.clip(local_r, 0, self.local_w - 1)
            local_c = np.clip(local_c, 0, self.local_h - 1)
            self.global_goals = [[int(local_r), int(local_c)]]
        elif (self.step % args.update_goal_freq == args.update_goal_freq - 1 or
            self.step == 0 or
            self.dist_to_goal < args.goal_reached_dist) and self.step >= args.switch_step:

            # No prediction model (point-goal mode whose goal failed to resolve,
            # or only_explore) → nothing to predict, keep the current goal.
            if self.prediction_model is not None:
                self.update_prediction()
                self.update_global_goal()

        self.update_goal_map(infos)
                    
        # ------------------------------------------------------------------
        # Assemble planner inputs
        p_input = {}
        p_input['obstacle'] = self.local_map_2D[0, :, :].cpu().numpy().copy()   # a snapshot on CPU too, as on GPU
        p_input['exp_pred'] = self.local_map_2D[1, :, :].cpu().numpy()
        p_input['pose_pred'] = self.planner_pose_inputs
        p_input['goal'] = self.goal_map  
        p_input['found_goal'] = self.found_goal
        p_input['goal_name'] = infos['goal_name']

        if args.visualize:
            vlm = torch.clone(self.local_map_2D[4:, :, :])
            vlm[-1] = 1e-5
            p_input['sem_map_pred'] = vlm.argmax(0).cpu().numpy()
            if args.use_mapadapt:
                p_input['levels_override'] = self.sem_map_module.levels_override

        self.inc_step()
        return p_input


    def update_global_map_3D(self, obs):
        """Update the agent's local map."""

        args = self.args

        # forward() updates global_map_2D in-place; local_map_2D is a view of global_map_2D.
        self.local_pose = self.sem_map_module(
            obs, self.poses, self.local_pose, self)

        locs = self.local_pose.cpu().numpy()
        self.planner_pose_inputs[:3] = locs + self.origins
        self.local_map_2D[2, :, :].fill_(0.)  # Resetting current location channel

        r, c = locs[1], locs[0]
        loc_r = int(r * 100.0 / args.map_resolution)
        loc_c = int(c * 100.0 / args.map_resolution)
        
        # Recording agent trajectory
        traj_rad = 2
        self.local_map_2D[2:4, loc_r - traj_rad:loc_r + traj_rad + 1, loc_c - traj_rad:loc_c + traj_rad + 1] = 1.

        # Explored under the agent
        to_fill = (self.selem_idx[0] - (args.col_rad+1) + loc_r, self.selem_idx[1] - (args.col_rad+1) + loc_c)
        self.local_map_2D[1][to_fill] = 1.
        
        # Ensure goal is marked as explored once we get close enough
        self.dist_to_goal = np.sqrt((loc_r - (self.global_goals[0][0]))**2 + (loc_c - (self.global_goals[0][1]))**2) * args.map_resolution
        if self.dist_to_goal < args.goal_reached_dist:
            to_fill = (self.selem_idx[0] - (args.col_rad+1) + self.global_goals[0][0], 
                       self.selem_idx[1] - (args.col_rad+1) + self.global_goals[0][1])
            self.local_map_2D[1][to_fill] = 1.

        self.loc_r = loc_r
        self.loc_c = loc_c


    def update_global_map_2D(self):
        """Update the agent's full (global) map."""

        args = self.args 

        self.full_pose = self.local_pose + \
                            torch.from_numpy(self.origins).to(self.device).float()

        locs = self.full_pose.cpu().numpy()
        r, c = locs[1], locs[0]
        loc_r, loc_c = [int(r * 100.0 / args.map_resolution),
                        int(c * 100.0 / args.map_resolution)]

        self.local_map_bounds = self.get_local_map_boundaries((loc_r, loc_c),
                                                    (self.local_w, self.local_h),
                                                    (self.full_w, self.full_h))

        self.planner_pose_inputs[3:] = self.local_map_bounds
        self.origins = np.array([self.local_map_bounds[2] * args.map_resolution / 100.0,
                        self.local_map_bounds[0] * args.map_resolution / 100.0, 0.])

        # Apply any pending voxel-resolution changes recorded by the RL policy.
        self.delta_buffer_3D.apply_to_global_map_2D(self.global_map_2D)

        self.local_map_2D = self.global_map_2D[:,
                            self.local_map_bounds[0]:self.local_map_bounds[1],
                            self.local_map_bounds[2]:self.local_map_bounds[3]]
        self.local_pose = self.full_pose - \
                            torch.from_numpy(self.origins).to(self.device).float()

        locs = self.local_pose.cpu().numpy()
        r, c = locs[1], locs[0]
        self.loc_r = int(r * 100.0 / args.map_resolution)
        self.loc_c = int(c * 100.0 / args.map_resolution)


    def apply_map_deltas(self) -> int:
        """Repaint every dirty pixel on global_map_2D from the 3D grid.

        Pixels marked dirty by GlobalSparseGrid mutations (insert/erase/split/
        merge) are re-evaluated as the max over the voxels currently in
        global_map_3D._col_index[(row, col)].

        Returns the number of pixels repainted.
        Should be called after update_global_map_2D() so the local window is fresh.
        """
        return self.delta_buffer_3D.apply_to_global_map_2D(self.global_map_2D)

    def next_preset_goal(self):
        self.global_goal_preset_id = (self.global_goal_preset_id + 1) % len(self.global_goal_presets)


    def update_prediction(self):
        """Update unseen target prediction."""

        args = self.args

        self.global_map_2D[:, self.local_map_bounds[0]:self.local_map_bounds[1], self.local_map_bounds[2]:self.local_map_bounds[3]] = \
                    self.local_map_2D
            
        # Get prediction aligned with agent's global map
        if self.full_w == args.prediction_window and self.full_h == args.prediction_window:
            object_preds = self.prediction_model.get_prediction(self.global_map_2D.cpu().numpy())
        else:
            x1 = self.full_w // 2 - args.prediction_window // 2
            x2 = x1 + args.prediction_window
            y1 = self.full_h // 2 - args.prediction_window // 2
            y2 = y1 + args.prediction_window
            object_preds = self.prediction_model.get_prediction(self.global_map_2D[:, x1:x2, y1:y2].cpu().numpy())
            temp = np.zeros((object_preds.shape[0], self.full_w, self.full_h))
            temp[:, x1:x2, y1:y2] = object_preds
            object_preds = temp
            
        target = self.goal_cat
            
        # Extract the prediction in the local map bounds
        target_pred = object_preds[target,
                                    self.local_map_bounds[0]:self.local_map_bounds[1],
                                    self.local_map_bounds[2]:self.local_map_bounds[3]]
        target_pred *= self.local_map_2D[1].cpu().numpy() < 0.5  # unexplored regions only
        self.target_pred = target_pred


    def update_global_goal(self):
        """Update long-term goal based on current location."""

        args = self.args

        # Weight value based on inverse geodesic distance
        trav = skimage.morphology.binary_dilation(np.rint(self.global_map_2D[0].cpu().numpy()), self.selem) != True
        gx1, gx2, gy1, gy2 = int(self.local_map_bounds[0]), int(self.local_map_bounds[1]), int(self.local_map_bounds[2]), int(self.local_map_bounds[3])
        
        trav[self.helper.collision_map == 1] = 0     
        trav[self.helper.visited_vis == 1] = 1
        
        traversible_ma = ma.masked_values(trav * 1, 0)
        traversible_ma[np.clip(self.loc_r + self.local_map_bounds[0], a_min=0, a_max=self.full_w-1), 
                        np.clip(self.loc_c + self.local_map_bounds[2], a_min=0, a_max=self.full_h-1)] = 0
        dd = skfmm.distance(traversible_ma, dx=1)
        dd = ma.filled(dd, np.max(dd) + 1)
        dd[np.where(dd == np.max(dd))] = np.inf  # not traversible

        temperature = args.dist_weight_temperature / args.map_resolution
        dd_wt = np.exp(-dd / temperature)[self.local_map_bounds[0]:self.local_map_bounds[1], self.local_map_bounds[2]:self.local_map_bounds[3]]
        
        if np.sum(dd_wt) < 10 and self.dd_wt is not None:  # stuck inside obstacle, use last dd_wt
            dd_wt = self.dd_wt
            
        if args.dist_weight_temperature == -1:  # no weighting
            value = self.target_pred
        elif args.dist_weight_temperature == 0:  # frontier-based exploration
            dd[np.where(dd < 60)] = np.inf
            value = np.exp(-dd / 100.)[self.local_map_bounds[0]:self.local_map_bounds[1], self.local_map_bounds[2]:self.local_map_bounds[3]]
        else:
            value = self.target_pred * dd_wt

        self.dd_wt = dd_wt
        self.value = value
        
        new_global_goal = [np.unravel_index(value.argmax(), value.shape)]
        if new_global_goal != self.last_global_goal:  # avoid repeating the last goal
            self.last_global_goal = self.global_goals
            self.global_goals = new_global_goal


    def update_goal_map(self, infos):
        """Produce goal map to send to planner."""
        
        args = self.args

        self.found_goal = 0
        self.goal_px_raw = self.goal_px_eroded = self.goal_px_excl = 0
        self.goal_map = np.zeros((self.local_w, self.local_h))
        self.goal_map[self.global_goals[0][0], self.global_goals[0][1]] = 1

        # With a point goal, skip the object-detection override: the goal is
        # already known. found_goal=1 marks it as a real target for the planner
        # (a value the FMM's short-term-goal logic keys off).
        if self.fixed_goal_global is not None:
            self.found_goal = 1
            return

        # Update long-term goal if target object is found
        if self.args.only_explore == 0:
            cn = self.goal_cat + 4
            if self.local_map_2D[cn, :, :].sum() != 0.:
                cat_semantic_map = self.local_map_2D[cn, :, :].cpu().numpy()
                cat_semantic_scores = cat_semantic_map
                cat_semantic_scores[cat_semantic_scores > 0] = 1.
                temp_goal = cat_semantic_scores
                self.goal_px_raw = int(temp_goal.sum())

                # Erosion to remove noisy pixels
                if ('tv' not in infos['goal_name']):  # don't erode TV, too thin
                    for _ in range(self.args.goal_erode):
                        temp_goal = skimage.morphology.binary_erosion(temp_goal.astype(bool)).astype(float)
                    temp_goal = skimage.morphology.binary_dilation(temp_goal.astype(bool)).astype(float)
                self.goal_px_eroded = int(temp_goal.sum())

                temp_goal *= (torch.sum(self.local_map_2D[4:10], dim=0) - self.local_map_2D[cn]).cpu().numpy() == 0
                self.goal_px_excl = int(temp_goal.sum())

                if temp_goal.sum() != 0.:
                    self.goal_map = temp_goal
                    self.found_goal = 1


    def inc_step(self):
        """Increase step counters."""
        args = self.args
        self.l_step += 1
        self.step += 1
        self.l_step = self.step % args.num_local_steps
