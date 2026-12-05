import torch
import torch.nn as nn
from torch.nn import functional as F
import numpy as np

import sharp.agent.utils.depth_utils as du
from sharp.agent.utils.model import get_grid
from sharp.agent.py_mapadapt.peanut_adapter import update_global_map
from sharp.agent.py_mapadapt.voxel_map import GlobalSparseGrid
from sharp.class_levels import NUM_LEVELS, GLOBAL_MAP_BASE_RES_CM


class Semantic_Mapping(nn.Module):
    """Per-frame map update.

    Two modes share the same ``forward(...)`` contract: the function
    updates ``agent_states.global_map_2D`` in place and returns the new
    pose.  ``local_map_2D`` is a view of ``global_map_2D`` so the in-place
    update is reflected automatically.

    use_mapadapt=True  (default for the new RL-driven pipeline):
        Insert depth pixels into the persistent ``GlobalSparseGrid`` at
        the coarsest level (L2) and project every touched L2 cell onto
        ``global_map_2D`` via ``MapDeltaBuffer``.  The per-step RL block
        policy then mutates the global grid between this update and the
        planner; its moves are projected through the same buffer.

    use_mapadapt=False (vanilla baseline):
        Build a per-frame dense voxel grid via ``splat_feat_nd``,
        Z-collapse it, place the projected vision-range window inside a
        local-map-shaped tensor, rotate+translate by the current pose
        with ``grid_sample``, then max-merge the result into
        ``global_map_2D[local_map_bounds]`` to drive ``local_map_2D`` (the view).
    """

    def __init__(self, args):
        super(Semantic_Mapping, self).__init__()

        self.device = torch.device("cuda:" + str(args.sem_gpu_id) if args.cuda else "cpu")
        self.screen_h = args.frame_height
        self.screen_w = args.frame_width
        self.resolution = args.map_resolution
        self.z_resolution = args.map_resolution
        self.map_size_cm = args.map_size_cm // args.global_downscaling
        self.vision_range = args.vision_range
        self.fov = args.hfov
        self.du_scale = args.du_scale
        self.args = args
        self.cat_pred_threshold = args.cat_pred_threshold
        self.exp_pred_threshold = args.exp_pred_threshold
        self.map_pred_threshold = args.map_pred_threshold

        self.num_sem_categories = args.num_sem_categories

        self.max_height = int(360 / self.z_resolution)
        self.min_height = int(-40 / self.z_resolution)
        self.agent_height = args.camera_height * 100.
        self.shift_loc = [self.vision_range *
                          self.resolution // 2, 0, np.pi / 2.0]
        self.camera_matrix = du.get_camera_matrix(
            self.screen_w, self.screen_h, self.fov)

        self.levels_override = None

        # MAP-ADAPT baseline: the original C++ mapper builds the 3D map and
        # paints global_map_2D; our grid is kept, empty, so the environment
        # code that reads it still runs.
        self.cpp_mapper = None
        if str(getattr(args, 'mapper', 'ours')) == 'mapadapt_cpp':
            from sharp.agent.py_mapadapt.cpp_mapper import MapAdaptMapper
            self.cpp_mapper = MapAdaptMapper(args, args.map_size_cm, args.map_resolution)

        if getattr(args, 'use_mapadapt', False):
            # Persistent 3D map in world-frame coords (one per episode).
            self.global_map_3D = GlobalSparseGrid(
                num_features=1 + self.num_sem_categories,
                num_levels=NUM_LEVELS,
            )
            self.init_grid = None
        else:
            # Vanilla baseline: per-frame dense voxel grid (recreated each call
            # as ``self.init_grid * 0.``).  No persistent 3D map.
            self.global_map_3D = None
            vr = self.vision_range
            self.init_grid = torch.zeros(
                1, 1 + self.num_sem_categories, vr, vr,
                self.max_height - self.min_height,
            ).float().to(self.device)

        # Per-pixel feature buffer reused across frames.  Channel 0 is the
        # hit indicator; channels 1+ are downsampled per-class probabilities
        # from the segmentation network.
        self.feat = torch.ones(
            1, 1 + self.num_sem_categories,
            self.screen_h // self.du_scale * self.screen_w // self.du_scale
        ).float().to(self.device)

    def set_levels(self, levels):
        """Set per-class resolution levels override (np.ndarray shape (C,))."""
        self.levels_override = levels

    def reset_levels(self):
        """Clear the override; fall back to hardcoded class_levels."""
        self.levels_override = None

    def reset_global_grid(self) -> None:
        """Clear the persistent world-frame map (call at the start of each episode)."""
        if self.global_map_3D is not None:
            self.global_map_3D.reset()
        if self.cpp_mapper is not None:
            self.cpp_mapper.reset()

    def forward(self, obs, pose_obs, poses_last, agent_states):
        pose_obs = pose_obs[None, :]
        poses_last = poses_last[None, :]
        bs, c, h, w = obs.size()
        depth = obs[:, 3, :, :]

        point_cloud_t = du.get_point_cloud_from_z_t(
            depth, self.camera_matrix, self.device, scale=self.du_scale)

        agent_view_t = du.transform_camera_view_t(
            point_cloud_t, self.agent_height, 0, self.device)

        agent_view_centered_t = du.transform_pose_t(
            agent_view_t, self.shift_loc, self.device)

        # Compute world-frame XYZ (cm) for the persistent global grid.
        # abs_pose = (x_m, y_m, theta_rad) from GPS+compass, on agent_states.
        world_xyz_cm = None
        abs_pose = getattr(agent_states, 'abs_pose', None)
        camera_xyz_cm = None
        if self.global_map_3D is not None and abs_pose is not None:
            abs_pose_cm = (
                float(abs_pose[0]) * 100.0,
                float(abs_pose[1]) * 100.0,
                float(abs_pose[2]),
            )
            agent_view_world_t = du.transform_pose_t(
                agent_view_t.clone(), abs_pose_cm, self.device)
            world_xyz_cm = agent_view_world_t.permute(0, 3, 1, 2).reshape(
                bs, 3, -1)
            # Camera position in world frame: XY from GPS, Z from sensor height.
            camera_xyz_cm = np.array([
                abs_pose_cm[0], abs_pose_cm[1], self.agent_height,
            ], dtype=np.float32)

        max_h = self.max_height
        min_h = self.min_height
        xy_resolution = self.resolution
        z_resolution = self.z_resolution
        vision_range = self.vision_range
        XYZ_cm_std = agent_view_centered_t.float()
        XYZ_cm_std[..., :2] = (XYZ_cm_std[..., :2] / xy_resolution)
        XYZ_cm_std[..., :2] = (XYZ_cm_std[..., :2] -
                               vision_range // 2.) / vision_range * 2.
        XYZ_cm_std[..., 2] = XYZ_cm_std[..., 2] / z_resolution
        XYZ_cm_std[..., 2] = (XYZ_cm_std[..., 2] -
                              (max_h + min_h) // 2.) / (max_h - min_h) * 2.
        self.feat[:, 1:, :] = nn.AvgPool2d(self.du_scale)(
            obs[:, 4:, :, :]
        ).view(bs, c - 4, h // self.du_scale * w // self.du_scale)

        XYZ_cm_std = XYZ_cm_std.permute(0, 3, 1, 2)
        XYZ_cm_std = XYZ_cm_std.view(XYZ_cm_std.shape[0],
                                     XYZ_cm_std.shape[1],
                                     XYZ_cm_std.shape[2] * XYZ_cm_std.shape[3])

        # Stair-mask: if the camera is looking down at a low staircase, drop
        # points that would otherwise pollute the floor / obstacle channels.
        my_zs = XYZ_cm_std[0, 2, :]
        my_zs = my_zs[(my_zs > -1) & (my_zs < 1)] * 2 + 1.6
        if (len(my_zs) > 0
                and torch.quantile(my_zs, 0.03) > 0.2
                and torch.sum((my_zs > 0.2) & (my_zs < 0.7)) > 0.2 * len(my_zs)):
            below_floor = XYZ_cm_std[0, 2, :] * 2 + 1.6 < 0.7
            no_toilet = self.feat[0, 1 + 4] == 0
            XYZ_cm_std[:, :, below_floor & no_toilet] = 99999

        # Pose integration via dead-reckoning.  Independent of the map.
        def get_new_pose_batch(pose, rel_pose_change):
            pose[:, 1] += rel_pose_change[:, 0] * \
                torch.sin(pose[:, 2] / 57.29577951308232) \
                + rel_pose_change[:, 1] * \
                torch.cos(pose[:, 2] / 57.29577951308232)
            pose[:, 0] += rel_pose_change[:, 0] * \
                torch.cos(pose[:, 2] / 57.29577951308232) \
                - rel_pose_change[:, 1] * \
                torch.sin(pose[:, 2] / 57.29577951308232)
            pose[:, 2] += rel_pose_change[:, 2] * 57.29577951308232
            pose[:, 2] = torch.fmod(pose[:, 2] - 180.0, 360.0) + 180.0
            pose[:, 2] = torch.fmod(pose[:, 2] + 180.0, 360.0) - 180.0
            return pose

        current_poses = get_new_pose_batch(poses_last, pose_obs)

        # ------------------------------------------------------------------
        # Map update — branch on use_mapadapt.
        # ------------------------------------------------------------------
        if self.cpp_mapper is not None and world_xyz_cm is not None:
            self._update_cpp_mapper(obs, world_xyz_cm, XYZ_cm_std,
                                    camera_xyz_cm, agent_states, h, w)
        elif self.global_map_3D is not None and world_xyz_cm is not None:
            # Mapadapt path: insert pixels into the global 3D grid and project
            # touched L2 cells onto global_map_2D.  global_map_2D updated in place.
            rgb_xyz = nn.AvgPool2d(self.du_scale)(obs[:, 0:3, :, :]).reshape(bs, 3, -1) / 255.0
            update_global_map(
                self.feat, XYZ_cm_std,
                global_map_3D=self.global_map_3D,
                world_xyz_cm=world_xyz_cm,
                resolution=GLOBAL_MAP_BASE_RES_CM,
                rgb_xyz=rgb_xyz,
                camera_xyz_cm=camera_xyz_cm,
                default_level=getattr(self.args, 'default_map_level', 0),
            )
        else:
            # Vanilla baseline: dense voxel grid → Z-collapse → grid_sample.
            voxels = du.splat_feat_nd(
                self.init_grid * 0., self.feat, XYZ_cm_std).transpose(2, 3)
            min_z = int(25 / z_resolution - min_h)
            max_z = int((self.agent_height + 1) / z_resolution - min_h)

            agent_height_proj = voxels[..., min_z:max_z].sum(4)
            all_height_proj = voxels.sum(4)

            if self.num_sem_categories <= 16:
                agent_height_proj[:, 1 + 5] = all_height_proj[:, 1 + 5]
                agent_height_proj[:, 1 + 2] = all_height_proj[:, 1 + 2]
            else:
                agent_height_proj[:, 1 + 3] = all_height_proj[:, 1 + 3]
                agent_height_proj[:, 1 + 9] = all_height_proj[:, 1 + 9]
                agent_height_proj[:, 1 + 14] = all_height_proj[:, 1 + 14]

            fp_map_pred = torch.clamp(
                agent_height_proj[:, 0:1, :, :] / self.map_pred_threshold,
                min=0.0, max=1.0)
            fp_exp_pred = torch.clamp(
                all_height_proj[:, 0:1, :, :] / self.exp_pred_threshold,
                min=0.0, max=1.0)

            local_w = self.map_size_cm // self.resolution
            agent_view = torch.zeros(
                bs, c, local_w, local_w).to(self.device)
            x1 = local_w // 2 - self.vision_range // 2
            x2 = x1 + self.vision_range
            y1 = local_w // 2
            y2 = y1 + self.vision_range
            agent_view[:, 0:1, y1:y2, x1:x2] = fp_map_pred
            agent_view[:, 1:2, y1:y2, x1:x2] = fp_exp_pred
            agent_view[:, 4:, y1:y2, x1:x2] = torch.clamp(
                agent_height_proj[:, 1:, :, :] / self.cat_pred_threshold,
                min=0.0, max=1.0)

            # Rotate + translate the projected window into the local-map frame.
            st_pose = current_poses.clone().detach()
            st_pose[:, :2] = - (st_pose[:, :2]
                                * 100.0 / self.resolution
                                - self.map_size_cm // (self.resolution * 2)) /\
                (self.map_size_cm // (self.resolution * 2))
            st_pose[:, 2] = 90. - (st_pose[:, 2])

            rot_mat, trans_mat = get_grid(st_pose, agent_view.size(), self.device)
            rotated = F.grid_sample(agent_view, rot_mat, align_corners=True)
            translated = F.grid_sample(rotated, trans_mat, align_corners=True)

            # Max-merge into global_map_2D[local_map_bounds] so local_map_2D (a view of that slice)
            # reflects the update without breaking aliasing.
            local_map_bounds = agent_states.local_map_bounds
            fm_slice = agent_states.global_map_2D[
                :, local_map_bounds[0]:local_map_bounds[1], local_map_bounds[2]:local_map_bounds[3]]
            fm_slice.copy_(torch.maximum(fm_slice, translated[0]))

        return current_poses[0]

    def _update_cpp_mapper(self, obs, world_xyz_cm, coords, camera_xyz_cm,
                           agent_states, h, w):
        """One MAP-ADAPT frame: the same in-frustum points our grid receives,
        their RGB and Mask R-CNN scores, and the change of curvature of the
        frame; then the 2D repaint."""
        from sharp.agent.py_mapadapt.memory_tracker import get_active_tracker
        c = coords[0].detach().cpu().numpy()
        in_bounds = ((c[0] > -1) & (c[0] < 1) & (c[1] > -1) & (c[1] < 1)
                     & (c[2] > -1) & (c[2] < 1))
        world = world_xyz_cm[0].detach().cpu().numpy().T
        # set per frame by AgentHelper._preprocess_obs, (H, W) of this frame
        geo = agent_states.mapadapt_geo
        if self.du_scale != 1:
            geo = geo[self.du_scale // 2::self.du_scale, self.du_scale // 2::self.du_scale]
        geo = np.ascontiguousarray(geo).reshape(-1)
        rgb = nn.AvgPool2d(self.du_scale)(obs[:, 0:3, :, :]).reshape(3, -1)
        rgb = (rgb / 255.0).T.detach().cpu().numpy()
        sem = self.feat[0, 1:, :].T.detach().cpu().numpy()
        # the environment sets this episode's budget on our grid when the
        # admission guard is on (0 otherwise); here it bounds MAP-ADAPT's count
        budget = float(getattr(self.global_map_3D, 'budget_bytes', 0.0) or 0.0)
        object_goal = str(getattr(self.args, 'goal_mode', 'semantic')) != 'point'
        # The goal-class rule of our grid (goar_env._insert_priority): points
        # with a score for the goal category enter a refused frame on their own.
        goal_mask = None
        cat = int(getattr(agent_states, 'goal_cat', -1))
        if (object_goal and 0 <= cat < sem.shape[1]
                and (getattr(self.args, 'protect_goal_class_admit', False)
                     or getattr(self.args, 'protect_goal_class', False))):
            goal_mask = sem[in_bounds][:, cat] > 0
        self.cpp_mapper.integrate(world[in_bounds], camera_xyz_cm,
                                  rgb[in_bounds], sem[in_bounds], geo[in_bounds],
                                  budget_bytes=budget, goal_mask=goal_mask)
        db = agent_states.delta_buffer_3D
        self.cpp_mapper.paint(agent_states.global_map_2D, db._offset_x_cm,
                              db._offset_y_cm, db._z_lo_cm, db._z_hi_cm,
                              semantic=object_goal,
                              all_z_classes=getattr(db, '_all_z_classes', frozenset()))
        tracker = get_active_tracker()
        if tracker is not None:
            tracker.record(self.cpp_mapper)
