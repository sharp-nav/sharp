import glob
import math
import os
import shutil
import subprocess
import tempfile

import cv2
import numpy as np
import skimage.morphology
from PIL import Image
from torchvision import transforms
import matplotlib.pyplot as plt
import matplotlib
import math
from sharp.agent.utils import morphology as fast_morph
from sharp.agent.utils.fmm_planner import FMMPlanner
from sharp.agent.utils.segmentation import SemanticPredMaskRCNN
from sharp.constants import color_palette, coco_categories
import sharp.agent.utils.pose as pu
import sharp.agent.utils.visualization as vu


def frames_to_video(frames_dir, output_path, fps=7):
    """Convert a directory of JPG frames into an MP4 video, then delete the frames.

    Mirrors the ffmpeg pipeline in scripts/make_video.sh.
    """
    frames = sorted(glob.glob(os.path.join(frames_dir, '*.jpg')),
                    key=lambda p: int(''.join(c for c in os.path.basename(p).split('Vis-')[-1] if c.isdigit()) or '0'))
    if not frames:
        print('[video] no frames in %s — skipping' % frames_dir)
        return

    duration = '%.6f' % (1.0 / fps)
    tmp = tempfile.NamedTemporaryFile(mode='w', suffix='.txt', delete=False)
    try:
        for f in frames:
            tmp.write("file '%s'\nduration %s\n" % (os.path.abspath(f), duration))
        tmp.close()

        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        subprocess.run([
            'ffmpeg', '-y',
            '-f', 'concat', '-safe', '0',
            '-i', tmp.name,
            '-r', str(fps),
            '-vf', 'pad=ceil(iw/2)*2:ceil(ih/2)*2',
            '-c:v', 'libx264', '-pix_fmt', 'yuv420p',
            output_path,
        ], check=True, capture_output=True)

        shutil.rmtree(frames_dir)
        print('[video] saved %s (%d frames)' % (output_path, len(frames)))
    except subprocess.CalledProcessError as e:
        print('[video] ffmpeg failed for %s: %s' % (output_path, e.stderr.decode()[-500:]))
    finally:
        os.unlink(tmp.name)


# The untrap helper for the bruteforce untrap mode (from Stubborn)
class UnTrapHelper:
    def __init__(self):
        self.total_id = 0
        self.epi_id = 0

    def reset(self, full=False):
        self.total_id += 1
        if full:
            self.total_id = 0
        self.epi_id = 0

    def get_action(self):
        self.epi_id += 1
        if self.epi_id > 30:
            return np.random.randint(2, 4)
        if self.epi_id > 18:
            if self.total_id % 2 == 0:
                return 2
            else:
                return 3
        if self.epi_id  < 3:
            if self.total_id % 2 == 0:
                return 2
            else:
                return 3
        else:
            if self.total_id % 2 == 0:
                return 3
            else:
                return 2


class Agent_Helper:
    """
    Class containing functions for motion planning and visualization.
    """

    def __init__(self, args,agent_states):

        self.args = args
        self._fmm_unreachable_far = bool(getattr(args, 'fmm_unreachable_far', False))
        # Narrow-band FMM for the planner (FMMPlanner.set_multi_goal), hinted by the
        # robot's distance at the previous step. Same short-term goal; the stored
        # field then covers only the band (see planner_fmm_band in the config).
        self._planner_fmm_band = bool(getattr(args, 'planner_fmm_band', False))
        self._planner_band_hint = None

        # initialize transform for RGB observations
        self.res = transforms.Compose(
            [transforms.ToPILImage(),
             transforms.Resize((args.frame_height, args.frame_width),
                               interpolation=Image.NEAREST)])

        # cfg.goal_mode is the ONE predicate for "point goal or not" — it decides
        # both what gets loaded here and what runs per step, so the two can never
        # disagree (they used to: a runtime point goal with a construction-time
        # object goal loaded both models and used neither).
        self.point_goal_mode = str(getattr(args, 'goal_mode', 'semantic')) == 'point'
        # Skip weight loading in point-goal mode: MaskRCNN output is never used,
        # except by the MAP-ADAPT mapper, whose resolution follows the classes.
        self.run_seg = (not self.point_goal_mode
                        or str(getattr(args, 'mapper', 'ours')) == 'mapadapt_cpp')
        self.seg_model = SemanticPredMaskRCNN(args) if self.run_seg else None
        
        # initializations for planning:
        self.selem = skimage.morphology.disk(args.col_rad)

        self.obs = None
        self.obs_shape = None
        self.collision_map = None
        self.visited_vis = None
        self.col_width = None
        self.curr_loc = None
        self.last_loc = None
        self.last_action = None
        self.count_forward_actions = None
        self.last_start = None
        self.rank = 0
        self.episode_no = 0
        self.stg = None
        self.goal_cat = -1
        self.untrap = UnTrapHelper()
        self.agent_states = agent_states

        self.map_size = args.map_size_cm // args.map_resolution
        self.full_w, self.full_h = self.map_size, self.map_size
        self.local_w = int(self.full_w / args.global_downscaling)
        self.local_h = int(self.full_h / args.global_downscaling)
        self.found_goal = None
        self.last_stop = False   # the planner's STOP proposal this step

        self.edge_buffer = 10 if args.num_sem_categories <= 16 else 40

        self.rl_step_stats = None
        self.rl_memory_history = []

        self.last_fmm_dist = None    # (H+2, W+2) float — FMM con padding add_boundary
        self.last_fmm_window = None  # (gx1, gx2, gy1, gy2) in pixel global_map_2D
        self.last_fmm_start = None   # [sr, sc] posizione robot nel frame FMM paddato

        # Planner FMM started ahead of the next plan in a helper process (see
        # prefetch_planner_fmm): the job and the inputs sent, or None. The
        # counters say how often a plan found a usable prefetch ('hit'), one
        # built from other inputs ('miss'), none ('none'), or a helper that
        # failed ('error'); the planned action is the same in every case.
        self._prefetch = None
        self.prefetch_stats = {'hit': 0, 'miss': 0, 'none': 0, 'error': 0}
        self.last_opt_path = None        # [(r,c),...] optimistic route, window pixels
        self.last_opt_path_window = None # (gx1, gx2, gy1, gy2) of last_opt_path

        # Debug telemetry for the LEFT/RIGHT oscillation investigation — read by
        # goar_env.py's per-step CSV logger via agent_helper. nan/-1 when the
        # angle-threshold branch of _plan didn't run this step (STOP).
        self.last_relative_angle = float('nan')
        self.last_stg_rc = (float('nan'), float('nan'))
        self.last_raw_turn_action = -1
        self.last_untrapped = False
        self.last_collided = False
        self.last_ahead_obstacle = float('nan')
        self.last_ahead_world_r = float('nan')
        self.last_ahead_world_c = float('nan')
        self.last_reversal_blocked = False

        if args.visualize:
            self.legend = cv2.imread('sharp/new_hm3d_legend.png')[:118]
            self.vis_image = None
            self.rgb_vis = None

    def reset(self):
        args = self.args

        self.obs_shape = None

        # Episode initializations
        map_shape = (args.map_size_cm // args.map_resolution,
                     args.map_size_cm // args.map_resolution)
        self.collision_map = np.zeros(map_shape)
        self.visited_vis = np.zeros(map_shape)
        self.col_width = 1
        self.count_forward_actions = 0
        self.curr_loc = [args.map_size_cm / 100.0 / 2.0,
                         args.map_size_cm / 100.0 / 2.0, 0.]
        self.last_action = None
        self.episode_no += 1
        self.timestep = 0
        self.prev_blocked = 0
        self._previous_action = -1
        self.block_threshold = 4
        self.untrap.reset(full=True)
        self.last_fmm_dist = None
        self.last_fmm_window = None
        self.last_fmm_start = None
        self._planner_band_hint = None
        self._prefetch = None
        self.last_opt_path = None
        self.last_opt_path_window = None
        self.last_relative_angle = float('nan')
        self.last_stg_rc = (float('nan'), float('nan'))
        self.last_raw_turn_action = -1
        self.last_untrapped = False
        self.last_collided = False
        self.last_ahead_obstacle = float('nan')
        self.last_ahead_world_r = float('nan')
        self.last_ahead_world_c = float('nan')
        self.last_reversal_blocked = False


    def plan_act(self, planner_inputs):
        """
        Function responsible for motion planning and visualization.

        Args:
            planner_inputs (dict):
                dict with following keys:
                    'obstacle'  (ndarray): (M, M) map prediction
                    'exp_pred'  (ndarray): (M, M) exploration mask 
                    'goal'      (ndarray): (M, M) mat denoting goal locations
                    'pose_pred' (ndarray): (7,) array denoting pose (x,y,o)
                                 and planning window (gx1, gx2, gy1, gy2)
                    'found_goal' (bool): whether the goal object is found
                    'goal_name' (str): name of target category

        Returns:
            action (dict): {'action': action}
        """

        self.timestep += 1
        self.goal_name = planner_inputs['goal_name']

        action = self._plan(planner_inputs)

        if self.args.visualize:
            self._visualize(planner_inputs)

        action = {'action': action}
        self.last_action = action['action']
        return action

    
    def set_goal_cat(self, goal_cat):
        self.goal_cat = goal_cat
        

    def preprocess_inputs(self, rgb, depth, info):
        obs = self._preprocess_obs(rgb, depth, info)

        self.obs = obs
        self.info = info

        return obs, info

    
    def _preprocess_obs(self, rgb, depth, info):
        args = self.args
        ds = args.env_frame_width // args.frame_width  # Downscaling factor

        if not self.run_seg:
            # The planner never reads the semantic channels, and MaskRCNN is not
            # loaded (seg_model=None) — hand back zeros, allocated at the size
            # the subsampling below gives the other channels.
            sem_seg_pred = np.zeros(
                (len(range(ds // 2, args.env_frame_height, ds)),
                 len(range(ds // 2, args.env_frame_width, ds)),
                 args.num_sem_categories),
                dtype=np.float32,
            )
            if self.args.visualize:
                self.rgb_vis = rgb.astype(np.uint8)[:, :, ::-1]
        elif args.use_gt_seg:
            sem_seg_pred = np.zeros(
                (args.env_frame_height, args.env_frame_width,
                 args.num_sem_categories),
                dtype=np.float32,
            )
            sem_seg_pred[:, :, self.goal_cat] = info['goalseg']
        else:
            sem_seg_pred = self._get_sem_pred(rgb.astype(np.uint8), depth=depth)

        depth = self._preprocess_depth(depth, args.min_depth, args.max_depth)

        if str(getattr(args, 'mapper', 'ours')) == 'mapadapt_cpp':
            # MAP-ADAPT reads a change-of-curvature value per point, computed
            # on the full-resolution frame before it is downscaled.
            from sharp.agent.py_mapadapt.cpp_mapper import frame_curvature
            self.agent_states.mapadapt_geo = frame_curvature(
                depth, args.hfov, ds, args.min_depth * 100.0,
                args.max_depth * 100.0)
        if ds != 1:
            rgb = np.asarray(self.res(rgb.astype(np.uint8)))
            depth = depth[ds // 2::ds, ds // 2::ds]
            if self.run_seg:   # a prediction is at full resolution; the zeros above are not
                sem_seg_pred = sem_seg_pred[ds // 2::ds, ds // 2::ds]

        depth = np.expand_dims(depth, axis=2)
        state = np.concatenate((rgb, depth, sem_seg_pred),
                               axis=2).transpose(2, 0, 1)

        return state

    def _preprocess_depth(self, depth, min_d, max_d):
        depth = depth[:, :, 0] * 1

        # Invalid pixels have value = 0. A column that is more than 90 percent
        # invalid gets its own maximum there (taken with the zeros still in
        # place), any other column gets 100. Same values as the column loop of
        # _preprocess_depth_ref, over the whole image at once.
        invalid = depth == 0.
        mostly_invalid = np.mean(invalid, axis=0) > 0.9
        fill = np.where(mostly_invalid, depth.max(axis=0), np.float32(100.0))
        depth = np.where(invalid, fill[None, :], depth)

        # Also ignore too-far pixels
        mask2 = depth > 0.99
        depth[mask2] = 0.

        mask1 = depth == 0
        depth[mask1] = 100.0

        # Convert to cm
        depth = min_d * 100.0 + depth * (max_d - min_d) * 100.0
        return depth

    def _preprocess_depth_ref(self, depth, min_d, max_d):
        """Column loop form of _preprocess_depth, kept as the reference."""
        depth = depth[:, :, 0] * 1

        for i in range(depth.shape[1]):
            # Invalid pixels have value = 0
            invalid = depth[:, i] == 0.
            if np.mean(invalid) > 0.9:
                depth[:, i][invalid] = depth[:, i].max()
            else:
                depth[:, i][invalid] = 100.0 

        # Also ignore too-far pixels
        mask2 = depth > 0.99
        depth[mask2] = 0.

        mask1 = depth == 0
        depth[mask1] = 100.0 

        # Convert to cm 
        depth = min_d * 100.0 + depth * (max_d - min_d) * 100.0
        return depth


    def _get_sem_pred(self, rgb, depth=None):
        if self.args.visualize:
            self.rgb_vis = rgb[:, :, ::-1]

        sem_pred, sem_vis = self.seg_model.get_prediction(rgb, depth, goal_cat=self.goal_cat)
        return sem_pred.astype(np.float32)
    
    
    def _plan(self, planner_inputs):
        """
        Function responsible for planning.

        Args:
            planner_inputs (dict):
                dict with following keys:
                    'obstacle'  (ndarray): (M, M) map prediction
                    'exp_pred'  (ndarray): (M, M) exploration mask 
                    'goal'      (ndarray): (M, M) mat denoting goal locations
                    'pose_pred' (ndarray): (7,) array denoting pose (x,y,o)
                                 and planning window (gx1, gx2, gy1, gy2)
                    'found_goal' (bool): whether the goal object is found
                    'goal_name' (str): name of target category

        Returns:
            action (int): action id
        """
        args = self.args

        self.last_loc = self.curr_loc

        self.found_goal = planner_inputs['found_goal']
        goal = planner_inputs['goal']

        # Obstacle map, robot cell and planning window of this plan
        map_pred, start_exact, start, last_start, planning_window, self.curr_loc = \
            self._plan_geometry(planner_inputs, self.last_loc)
        gx1, gx2, gy1, gy2 = planning_window
        start_o = self.curr_loc[2]
        self.last_start = last_start
        self.visited_vis[gx1:gx2, gy1:gy2] = \
            vu.draw_line(last_start, start,
                         self.visited_vis[gx1:gx2, gy1:gy2])

        # Debug: raw (pre-dilation) obstacle occupancy at a fixed lookahead
        # point along the agent's current heading. Logged in WORLD-frame
        # pixel coords (not window-local) so repeated visits to the same
        # physical cell across steps are comparable even as the local
        # planning window re-centers on the agent — lets the CSV logger
        # distinguish a flickering (spurious/churn) obstacle from a stable
        # (real) one at the same location.
        lookahead_px = 40.0 / args.map_resolution  # ~40cm ahead
        ahead_r = start[0] + lookahead_px * math.sin(math.radians(start_o))
        ahead_c = start[1] + lookahead_px * math.cos(math.radians(start_o))
        ahead_rc = pu.threshold_poses(
            [int(round(ahead_r)), int(round(ahead_c))], map_pred.shape)
        self.last_ahead_obstacle = float(map_pred[ahead_rc[0], ahead_rc[1]])
        self.last_ahead_world_r = float(ahead_r + gx1)
        self.last_ahead_world_c = float(ahead_c + gy1)

        # Collision check
        self.last_collided = False
        if self.last_action == 1:
            (self.col_width, self.prev_blocked, self.last_collided,
             cells, untrap_reset) = self._collision_update(
                self.last_loc, self.curr_loc, self.col_width, self.prev_blocked)
            for r, c in cells:
                self.collision_map[r, c] = 1
            if untrap_reset:
                self.untrap.reset()

        # Deterministic Local Policy
        stg, stop = self._get_stg(map_pred, start_exact, np.copy(goal),
                                  planning_window)
        self.last_stop = bool(stop)
        self.last_stg_rc = (float(stg[0]), float(stg[1]))
        self.last_relative_angle = float('nan')  # overwritten below iff the
                                                   # angle-threshold branch runs

        # Proposed STOP. Under GOAREnv this is only a proposal: the env decides
        # STOP from the true distance to the goal and overrides this either way
        # (sharp/rl/goar_env.py).
        if stop and planner_inputs['found_goal'] == 1:
            action = 0
        else:
            (stg_x, stg_y) = stg
            
            # Stay within global map
            stg_x = np.clip(stg_x, self.edge_buffer, self.local_w - self.edge_buffer - 1)
            stg_y = np.clip(stg_y, self.edge_buffer, self.local_h - self.edge_buffer - 1)
            
            angle_st_goal = math.degrees(math.atan2(stg_x - start[0],
                                                    stg_y - start[1]))
            angle_agent = (start_o) % 360.0
            if angle_agent > 180:
                angle_agent -= 360

            relative_angle = (angle_agent - angle_st_goal) % 360.0
            if relative_angle > 180:
                relative_angle -= 360
            self.last_relative_angle = float(relative_angle)

            if relative_angle > self.args.turn_angle / 2.:
                action = 3  # Right
            elif relative_angle < -self.args.turn_angle / 2.:
                action = 2  # Left
            else:
                action = 1  # Forward

        self.last_raw_turn_action = action  # pre-untrap-override decision

        # Debounce: forbid an immediate LEFT<->RIGHT reversal. This is the
        # signature of a tied/near-tied planner decision flip-flopping every
        # step with zero net progress (see oscillating_planner.md) — turning
        # right, then immediately left, then immediately right again, never
        # translating. Substitute FORWARD instead of reversing: moving even a
        # little re-centers the FMM's local search window on a new position,
        # which is very likely to break a purely-rotational tie outright. If
        # FORWARD is genuinely blocked, the existing collision check below
        # (dist < collision_threshold, evaluated at the START of the NEXT
        # _plan call) catches it and imprints the obstacle into
        # self.collision_map, which then excludes those cells from
        # traversible in the next FMM solve — giving the planner new
        # information instead of nothing. Repeated blocks fall through to the
        # existing UnTrapHelper recovery via prev_blocked/block_threshold below.
        is_turn  = action in (2, 3)
        was_turn = self._previous_action in (2, 3)
        debounce_enabled = bool(getattr(self.args, 'reversal_debounce', True))
        self.last_reversal_blocked = bool(
            debounce_enabled and is_turn and was_turn
            and action != self._previous_action)
        if self.last_reversal_blocked:
            action = 1  # Forward instead of reversing direction

        self.last_untrapped = self.prev_blocked >= self.block_threshold
        if self.last_untrapped:
            if self._previous_action == 1:
                action = self.untrap.get_action()
            else:
                action = 1
        self._previous_action = action
        return action


    # ---- the inputs of the planner FMM ----------------------------------------
    # _plan and _get_stg build them while updating the state of this object;
    # prefetch_planner_fmm builds the same arrays from copies, so the FMM of the
    # next plan can start before the plan runs. Both paths go through the
    # functions below, so the two constructions cannot drift apart.

    def _plan_geometry(self, planner_inputs, last_loc):
        """Obstacle grid, robot cell and planning window of a plan.

        `last_loc` is the robot location of the previous plan. Returns
        (map_pred, start_exact, start, last_start, planning_window, curr_loc):
        the rounded obstacle map (a new array), the robot cell in the window as
        floats and as clamped ints, the previous robot cell in this window, the
        window [gx1, gx2, gy1, gy2], and the new location [x, y, o]."""
        args = self.args

        # Obstacle map
        map_pred = np.rint(planner_inputs['obstacle'])

        # Get pose prediction and global policy planning window
        start_x, start_y, start_o, gx1, gx2, gy1, gy2 = \
            planner_inputs['pose_pred']
        gx1, gx2, gy1, gy2 = int(gx1), int(gx2), int(gy1), int(gy2)
        planning_window = [gx1, gx2, gy1, gy2]

        # Get curr loc
        curr_loc = [start_x, start_y, start_o]
        r, c = start_y, start_x
        start_exact = [r * 100.0 / args.map_resolution - gx1,
                       c * 100.0 / args.map_resolution - gy1]
        start = [int(r * 100.0 / args.map_resolution - gx1),
                 int(c * 100.0 / args.map_resolution - gy1)]
        start = pu.threshold_poses(start, map_pred.shape)

        # Get last loc
        last_start_x, last_start_y = last_loc[0], last_loc[1]
        r, c = last_start_y, last_start_x
        last_start = [int(r * 100.0 / args.map_resolution - gx1),
                      int(c * 100.0 / args.map_resolution - gy1)]
        last_start = pu.threshold_poses(last_start, map_pred.shape)
        return map_pred, start_exact, start, last_start, planning_window, curr_loc

    def _collision_update(self, last_loc, curr_loc, col_width, prev_blocked):
        """The collision check of a plan after a forward action, as a function
        of the two robot locations and the counters.

        Returns (col_width, prev_blocked, collided, cells, untrap_reset): the
        new counters, whether the robot was blocked, the full-map cells to mark
        in the collision map, and whether the untrap helper is to be reset."""
        args = self.args
        x1, y1, t1 = last_loc
        x2, y2, _ = curr_loc
        buf = 4 if prev_blocked < self.block_threshold else 2
        length = 2

        if abs(x1 - x2) < 0.05 and abs(y1 - y2) < 0.05:
            col_width += 2
            if col_width == 7:
                length = 4
                buf = 3
            col_width = min(col_width, 1)
        else:
            col_width = 1

        collided = False
        untrap_reset = False
        cells = []
        dist = pu.get_l2_distance(x1, x2, y1, y2)
        if dist < args.collision_threshold:  # Collision
            collided = True
            prev_blocked += 1
            width = col_width
            for i in range(length):
                for j in range(width):
                    wx = x1 + 0.05 * \
                        ((i + buf) * np.cos(np.deg2rad(t1))
                         + (j - width // 2) * np.sin(np.deg2rad(t1)))
                    wy = y1 + 0.05 * \
                        ((i + buf) * np.sin(np.deg2rad(t1))
                         - (j - width // 2) * np.cos(np.deg2rad(t1)))
                    r, c = wy, wx
                    r, c = int(r * 100 / args.map_resolution), \
                        int(c * 100 / args.map_resolution)
                    [r, c] = pu.threshold_poses([r, c],
                                                self.collision_map.shape)
                    cells.append((r, c))

        else:
            if prev_blocked >= self.block_threshold:
                untrap_reset = True
            prev_blocked = 0
        return col_width, prev_blocked, collided, cells, untrap_reset

    @staticmethod
    def _add_boundary(mat, value=1):
        h, w = mat.shape
        new_mat = np.zeros((h + 2, w + 2)) + value
        new_mat[1:h + 1, 1:w + 1] = mat
        return new_mat

    def _edge_rules(self, grid, planning_window):
        """Marks the grid rows and columns that lie on the edge of the full
        map as obstacles, in place."""
        [gx1, gx2, gy1, gy2] = planning_window

        x1, y1, = 0, 0
        x2, y2 = grid.shape

        if gx2 == self.full_w:
            grid[x2 - 1] = 1
        if gy2 == self.full_h:
            grid[:, y2 - 1] = 1

        if gx1 == 0:
            grid[x1] = 1
        if gy1 == 0:
            grid[y1] = 1

    def _traversible(self, grid, start, collision_win, visited_win):
        """Padded traversibility (float64, 1 free) of the planner: the grid
        dilated by the robot radius, collision cells blocked, visited cells
        free, the 3x3 around the robot free, a free border of one cell.
        `collision_win` and `visited_win` are the planning windows of the
        collision and visited maps."""
        x1, y1, = 0, 0
        x2, y2 = grid.shape

        traversible = fast_morph.binary_dilation(
            grid[x1:x2, y1:y2],
            self.selem) != True

        traversible[collision_win[x1:x2, y1:y2] == 1] = 0
        traversible[visited_win[x1:x2, y1:y2] == 1] = 1


        traversible[int(start[0] - x1) - 1:int(start[0] - x1) + 2,
                    int(start[1] - y1) - 1:int(start[1] - y1) + 2] = 1

        return self._add_boundary(traversible)

    def _goal_field_input(self, goal, found_goal, is_toilet):
        """Padded goal map (float64, 1 on goal cells) of the planner: the goal
        cells dilated by a radius that depends on whether the goal is found, on
        the category and on the goal mode."""
        goal = self._add_boundary(goal, value=0)

        selem = skimage.morphology.disk(8 if found_goal == 1 else 2)

        # Smalller radius for toilet
        if is_toilet:
            selem = skimage.morphology.disk(6 if found_goal == 1 else 2)

        # Point-goal mode targets an exact, known, navigable point — there is no
        # object-detection uncertainty to compensate for, unlike object-goal
        # mode's disk(6-8) = 30-40cm dilation. disk(0) = no extra dilation, so
        # the FMM field measures the distance to the actual target.
        if self.point_goal_mode:
            selem = skimage.morphology.disk(0)

        goal = fast_morph.binary_dilation(
            goal, selem) != True

        return 1 - goal * 1.

    def prefetch_planner_fmm(self, planner_inputs, pool, slot=1):
        """Starts the FMM of the next plan in a helper process.

        Builds the traversibility and goal maps the next plan_act call will
        hand to the FMM, from `planner_inputs` and the state of this object,
        without changing that state (the visited line, the collision cells and
        the counters are computed on copies), and submits them as a 'field' job
        to `slot` of `pool` (rl.route_worker.Pool). The next _get_stg collects
        the field and uses it when the inputs it builds itself are the same
        arrays; otherwise it marches in process, so the planned action does
        not depend on this call.

        Call it once `planner_inputs` and the state of this object are final
        for the next plan: after update_maps and after anything that touches
        the 2D map, the collision map, last_action or the counters. A failure
        of the pool raises, with no prefetch left behind; the caller then plans
        without one.
        """
        self._prefetch = None
        found_goal = planner_inputs['found_goal']
        is_toilet = self.info['goal_name'] == 'toilet'

        map_pred, start_exact, start, last_start, planning_window, curr_loc = \
            self._plan_geometry(planner_inputs, self.curr_loc)
        gx1, gx2, gy1, gy2 = planning_window

        visited_win = vu.draw_line(last_start, start,
                                   self.visited_vis[gx1:gx2, gy1:gy2].copy())
        collision_win = self.collision_map[gx1:gx2, gy1:gy2]
        if self.last_action == 1:
            cells = self._collision_update(
                self.curr_loc, curr_loc, self.col_width, self.prev_blocked)[3]
            if cells:
                collision_win = collision_win.copy()
                for r, c in cells:
                    if gx1 <= r < gx2 and gy1 <= c < gy2:
                        collision_win[r - gx1, c - gy1] = 1

        self._edge_rules(map_pred, planning_window)
        traversible = self._traversible(map_pred, start_exact, collision_win, visited_win)
        goal = self._goal_field_input(np.copy(planner_inputs['goal']), found_goal, is_toilet)
        state = [start_exact[0] + 1, start_exact[1] + 1]
        near = (int(state[0]), int(state[1]))

        band = self._planner_fmm_band
        hint = self._planner_band_hint if band else None
        far = self._fmm_unreachable_far
        trav_bool = traversible.astype(bool)
        goal_bool = goal == 1
        pool.submit(slot, 'field', trav_bool, goal_bool,
                    near if band else None, hint, far)
        self._prefetch = {'pool': pool, 'slot': slot, 'trav': trav_bool,
                          'goal': goal_bool, 'near': near, 'hint': hint,
                          'band': band, 'far': far}

    def _wait_prefetch(self, pool, slot):
        """Waits for the prefetched field in `slot` of `pool` and returns
        (fmm_dist, d_near). A method of its own so the wait can be timed."""
        return pool.result(slot)

    def _take_prefetch(self, traversible, goal, near):
        """The prefetched (fmm_dist, d_near) when it was computed from these
        inputs under the current band and fill settings, else None. The
        prefetch is consumed either way and the outcome counted in
        prefetch_stats."""
        pf = self._prefetch
        self._prefetch = None
        if pf is None:
            self.prefetch_stats['none'] += 1
            return None
        hint = self._planner_band_hint if self._planner_fmm_band else None
        same_hint = ((pf['hint'] is None and hint is None)
                     or (pf['hint'] is not None and hint is not None
                         and pf['hint'] == hint))
        same = (pf['band'] == self._planner_fmm_band
                and pf['far'] == self._fmm_unreachable_far
                and pf['near'] == near
                and same_hint
                and pf['trav'].shape == traversible.shape
                and np.array_equal(traversible.astype(bool), pf['trav'])
                and np.array_equal(goal == 1, pf['goal']))
        if not same:
            self.prefetch_stats['miss'] += 1
            return None
        try:
            fmm_dist, d_near = self._wait_prefetch(pf['pool'], pf['slot'])
        except Exception:
            self.prefetch_stats['error'] += 1
            return None
        self.prefetch_stats['hit'] += 1
        return fmm_dist, d_near

    def _get_stg(self, grid, start, goal, planning_window):
        """Get short-term goal"""

        [gx1, gx2, gy1, gy2] = planning_window

        x1, y1, = 0, 0
        x2, y2 = grid.shape

        self._edge_rules(grid, planning_window)

        traversible = self._traversible(
            grid, start,
            self.collision_map[gx1:gx2, gy1:gy2], self.visited_vis[gx1:gx2, gy1:gy2])

        planner = FMMPlanner(traversible, unreachable_far=self._fmm_unreachable_far)

        is_toilet = self.info['goal_name'] == 'toilet'
        goal = self._goal_field_input(goal, self.found_goal, is_toilet)

        state = [start[0] - x1 + 1, start[1] - y1 + 1]
        near = (int(state[0]), int(state[1]))
        prefetched = self._take_prefetch(traversible, goal, near)
        if prefetched is not None:
            # The field a helper marched from the same inputs, as
            # set_multi_goal would leave it.
            planner.fmm_dist, d_near = prefetched
            if self._planner_fmm_band:
                self._planner_band_hint = d_near
        elif self._planner_fmm_band:
            self._planner_band_hint = planner.set_multi_goal(
                goal, near=near, hint=self._planner_band_hint)
        else:
            planner.set_multi_goal(goal)

        # assume replan true suggests failure in planning
        stg_x, stg_y, distance, stop, replan = planner.get_short_term_goal(state)

        # Failed to plan a path
        if replan and bool(getattr(self.args, 'replan_erosion_fallback', True)):
            if self.args.only_explore:
                self.agent_states.next_preset_goal()

            # Try again with eroded obstacle map
            grid = skimage.morphology.binary_erosion(grid.astype(bool)).astype(int)
            traversible = self._traversible(
                grid, start,
                self.collision_map[gx1:gx2, gy1:gy2], self.visited_vis[gx1:gx2, gy1:gy2])

            planner = FMMPlanner(traversible, unreachable_far=self._fmm_unreachable_far)
            planner.set_multi_goal(goal)

            state = [start[0] - x1 + 1, start[1] - y1 + 1]

            # assume replan true suggests failure in planning
            stg_x, stg_y, distance, stop, replan = planner.get_short_term_goal(state)


        # If we fail to plan a path to the goal, make the goal larger. Point-goal
        # mode is exempt: the target is a navigable point by construction, so
        # there is nothing to compensate for, and inflating it would blur the
        # FMM field that feeds the block features and r_fmm.
        if (not self.point_goal_mode and self.found_goal == 1
                and distance > self.args.magnify_goal_when_hard):
            radius = 2
            step = 0

            while distance > 100:
                step += 1
                if step > 8 or (is_toilet and step > 2):
                    break
                selem = skimage.morphology.disk(radius)
                goal = fast_morph.binary_dilation(
                    goal, selem) != True
                goal = 1 - goal * 1.
                planner.set_multi_goal(goal)

                # assume replan true suggests failure in planning
                stg_x, stg_y, distance, stop, replan = planner.get_short_term_goal(
                    state)

        stg_x, stg_y = stg_x + x1 - 1, stg_y + y1 - 1
        self.stg = (stg_x, stg_y)

        # Salva FMM per block_features al prossimo step RL.
        # Cattura sempre l'ultimo planner usato (con replan / magnification).
        if planner.fmm_dist is not None:
            self.last_fmm_dist = planner.fmm_dist.copy()
            self.last_fmm_window = (gx1, gx2, gy1, gy2)
            self.last_fmm_start = [start[0] - x1 + 1, start[1] - y1 + 1]

        return (stg_x, stg_y), stop


    def _visualize(self, inputs):
        """Generate visualization and save."""

        args = self.args
        dump_dir = "{}/".format(args.dump_location)
        ep_dir = '{}/episodes/thread_{}/eps_{}/'.format(
            dump_dir, self.rank, self.episode_no - 1)
        if not os.path.exists(ep_dir):
            os.makedirs(ep_dir)

        map_pred = inputs['obstacle']
        exp_pred = inputs['exp_pred']
        start_x, start_y, start_o, gx1, gx2, gy1, gy2 = inputs['pose_pred']
        goal = inputs['goal']

        sem_map = inputs['sem_map_pred']
        
        self.vis_image = vu.init_vis_image(self.goal_name, self.legend)

        gx1, gx2, gy1, gy2 = int(gx1), int(gx2), int(gy1), int(gy2)

        sem_map += 5
        sem_map[self.collision_map[gx1:gx2, gy1:gy2] == 1] = 14
        if int(self.stg[0]) < self.local_w and int(self.stg[1]) < self.local_h:
            sem_map[int(self.stg[0]),int(self.stg[1])] = 15

        no_cat_mask = sem_map == args.num_sem_categories + 4
        map_mask = np.rint(map_pred) == 1
        exp_mask = np.rint(exp_pred) == 1
        vis_mask = self.visited_vis[gx1:gx2, gy1:gy2] == 1

        sem_map[no_cat_mask] = 0
        m1 = np.logical_and(no_cat_mask, exp_mask)
        sem_map[m1] = 2

        m2 = np.logical_and(no_cat_mask, map_mask)
        sem_map[m2] = 1

        sem_map[vis_mask] = 3

        # Draw goal dot
        selem = skimage.morphology.disk(4)
        goal_mat = 1 - skimage.morphology.binary_dilation(
            goal, selem) != True
        
        goal_mask = goal_mat == 1
        sem_map[goal_mask] = 4

        color_pal = [int(x * 255.) for x in color_palette]
        sem_map_vis = Image.new("P", (sem_map.shape[1],
                                      sem_map.shape[0]))
        sem_map_vis.putpalette(color_pal)
        sem_map_vis.putdata(sem_map.flatten().astype(np.uint8))
        sem_map_vis = sem_map_vis.convert("RGB")
        sem_map_vis = np.flipud(sem_map_vis)

        sem_map_vis = sem_map_vis[:, :, [2, 1, 0]]
        sem_map_vis = cv2.resize(sem_map_vis, (480, 480),
                                 interpolation=cv2.INTER_NEAREST)
        self.vis_image[50:530, 15:655] = self.rgb_vis
        self.vis_image[50:530, 670:1150] = sem_map_vis
        
                        
        right_panel = self.vis_image[:, -250:]

        my_cm = matplotlib.cm.get_cmap('Purples')
        data = self.agent_states.target_pred
        if data is not None and np.max(data) != np.min(data):
            normed_data = (data - np.min(data)) / (np.max(data) - np.min(data))

            mapped_data = my_cm(normed_data)[::-1, :, [2, 1, 0]] * 255

            white_idx = np.where(np.sum(sem_map_vis, axis=2) == 255 * 3)
            mapped_data_vis = cv2.resize(mapped_data, (480, 480),
                                 interpolation=cv2.INTER_NEAREST)
            self.vis_image[50:530, 670:1150][white_idx] = mapped_data_vis[white_idx]

        data = self.agent_states.value
        if data is not None and np.max(data) != np.min(data):
            normed_data = (data - np.min(data)) / (np.max(data) - np.min(data))
            # Gamma compression: value = target_pred * dd_wt is very sparse,
            # so lift mid/low non-zero cells into visible Purples range.
            normed_data = normed_data ** 0.3
            mapped_data = my_cm(normed_data)[::-1, :, [2, 1, 0]] * 255
            mapped_data_vis = cv2.resize(mapped_data, (240, 240),
                                 interpolation=cv2.INTER_NEAREST)
            right_panel[290:530, :240] = mapped_data_vis

        # FMM passability halo: cells added by obstacle dilation (robot radius
        # inflation) — shows what the planner treats as impassable even if the
        # raw obstacle map is free there.
        obstacles_bool = np.rint(map_pred).astype(bool)
        inflated = skimage.morphology.binary_dilation(obstacles_bool, self.selem)
        padding = (inflated & ~obstacles_bool).astype(np.uint8)
        if padding.any():
            padding = np.flipud(padding)
            padding = cv2.resize(padding, (480, 480),
                                 interpolation=cv2.INTER_NEAREST)
            pad_mask = padding > 0
            panel = self.vis_image[50:530, 670:1150].astype(np.float32)
            yellow = np.array([0, 255, 255], dtype=np.float32)  # BGR
            alpha = 0.4
            panel[pad_mask] = (1 - alpha) * panel[pad_mask] + alpha * yellow
            self.vis_image[50:530, 670:1150] = panel.astype(np.uint8)

        data = self.agent_states.dd_wt
        if data is not None and np.max(data) != np.min(data):
            normed_data = (data - np.min(data)) / (np.max(data) - np.min(data))
            mapped_data = my_cm(normed_data)[::-1, :, [2, 1, 0]] * 255
            mapped_data_vis = cv2.resize(mapped_data, (240, 240),
                                 interpolation=cv2.INTER_NEAREST)
            right_panel[50:290, :240] = mapped_data_vis

        border_color = [100] * 3
        right_panel[49, :240] = border_color
        right_panel[530, :240] = border_color
        right_panel[49:531, 240] = border_color
            
                            
        pos = (
            (start_x * 100. / args.map_resolution - gy1)
            * 480 / map_pred.shape[0],
            (map_pred.shape[1] - start_y * 100. / args.map_resolution + gx1)
            * 480 / map_pred.shape[1],
            np.deg2rad(-start_o)
        )

        # Draw agent as an arrow
        agent_arrow = vu.get_contour_points(pos, origin=(670, 50))
        color = (int(color_palette[11] * 255),
                 int(color_palette[10] * 255),
                 int(color_palette[9] * 255))
        cv2.drawContours(self.vis_image, [agent_arrow], 0, color, -1)

        # --- planned-path polyline: trace the planner's FMM field from the robot
        # down-gradient to the goal and draw it GREEN on the semantic-map (BEV)
        # panel. last_fmm_dist is the padded FMM field persisted by _get_stg;
        # following its negative gradient yields the planned route to the goal.
        dd = getattr(self, 'last_fmm_dist', None)
        fmm_start = getattr(self, 'last_fmm_start', None)
        if dd is not None and fmm_start is not None:
            h_map, w_map = map_pred.shape
            hh, ww = dd.shape
            fill = float(dd.max())
            sr, sc = int(fmm_start[0]), int(fmm_start[1])
            path_cells = []
            if 0 <= sr < hh and 0 <= sc < ww and dd[sr, sc] < fill - 0.5:
                cur = (sr, sc); seen = {cur}; path_cells.append(cur)
                for _ in range(3000):
                    r, c = cur
                    if dd[r, c] < 0.5:
                        break
                    best, bestv = None, dd[r, c]
                    for dr in (-1, 0, 1):
                        for dc in (-1, 0, 1):
                            if dr == 0 and dc == 0:
                                continue
                            nr, nc = r + dr, c + dc
                            if (0 <= nr < hh and 0 <= nc < ww
                                    and (nr, nc) not in seen and dd[nr, nc] < bestv):
                                bestv = dd[nr, nc]; best = (nr, nc)
                    if best is None:
                        break
                    cur = best; seen.add(cur); path_cells.append(cur)
            if len(path_cells) >= 2:
                sx = 480.0 / w_map; sy = 480.0 / h_map
                # padded (r,c) → map_pred frame (r-1,c-1) → BEV panel coords,
                # matching the np.flipud applied to the semantic map above.
                pts = np.array(
                    [[int(round(670 + (c - 1) * sx)),
                      int(round(50 + (h_map - (r - 1)) * sy))]
                     for (r, c) in path_cells], dtype=np.int32)
                cv2.polylines(self.vis_image, [pts], False,
                              (0, 255, 0), 2, cv2.LINE_AA)

        # --- optimistic-route polyline: the robot→goal route the policy scores
        # against (computed in goar_env over the confidence-gated obstacle map).
        # Drawn CYAN on the BEV panel so it can be compared with the green planned
        # path on the observed map. last_opt_path is in window pixels (gx1/gy1-rel).
        opt_path = getattr(self, 'last_opt_path', None)
        opt_win  = getattr(self, 'last_opt_path_window', None)
        if opt_path and opt_win is not None and len(opt_path) >= 2:
            h_map, w_map = map_pred.shape
            sx = 480.0 / w_map; sy = 480.0 / h_map
            # last_opt_path cells are window pixels relative to the window the route
            # was computed in (opt_win), which lags this frame's window (gx1,gy1) by
            # one robot move — drawing them verbatim shifts the whole route off the
            # robot/goal. Re-base into THIS panel's window: window→full-map (add the
            # route's origin) then full-map→panel (subtract this frame's origin), so
            # the cell maps with the SAME transform as the agent arrow and goal dot.
            ogx1, ogx2, ogy1, ogy2 = (int(v) for v in opt_win)
            pts = np.array(
                [[int(round(670 + ((c + ogy1) - gy1) * sx)),
                  int(round(50 + (h_map - ((r + ogx1) - gx1)) * sy))]
                 for (r, c) in opt_path], dtype=np.int32)
            cv2.polylines(self.vis_image, [pts], False,
                          (255, 255, 0), 2, cv2.LINE_AA)  # BGR cyan
        
        # --- Resolution level + memory overlay (mapadapt only) ---
        if args.use_mapadapt:
            levels = inputs.get('levels_override', None)
            if levels is not None:
                # Map COCO class index → name for the 10 semantic channels.
                _level_colors = {0: (80, 200, 80), 1: (220, 200, 50), 2: (220, 80, 80)}
                _coco_names = {v: k for k, v in coco_categories.items()}
                font = cv2.FONT_HERSHEY_SIMPLEX
                x0, y0 = 1165, 10
                cv2.rectangle(self.vis_image, (x0, y0), (x0 + 240, y0 + 14 * len(levels) + 6),
                              (240, 240, 240), -1)
                for ch_idx, lvl in enumerate(levels):
                    label = '%s:L%d' % (_coco_names.get(ch_idx, 'cls%d' % ch_idx), int(lvl))
                    color = _level_colors.get(int(lvl), (180, 180, 180))
                    cv2.putText(self.vis_image, label,
                                (x0 + 4, y0 + 12 + ch_idx * 14),
                                font, 0.38, color, 1, cv2.LINE_AA)

        # ------------------------------------------------------------------

        # Append RL stats strip (panels for actions, block mix, memory).
        if args.use_mapadapt and self.rl_step_stats is not None:
            self.vis_image = vu.draw_bottom_stats_strip(
                self.vis_image, self.rl_step_stats, self.rl_memory_history)

        if args.visualize == 1:
            # Displaying the image
            cv2.imshow("Thread {}".format(self.rank), self.vis_image)
            cv2.waitKey(1)

        elif args.visualize in (2, 3):
            # Saving the image (mode 3 = auto-convert to video after episode)
            fn = '{}/episodes/thread_{}/eps_{}/{}-{}-Vis-{}.jpg'.format(
                dump_dir, self.rank, self.episode_no - 1,
                self.rank, self.episode_no - 1, self.timestep)

            cv2.imwrite(fn, self.vis_image, [cv2.IMWRITE_JPEG_QUALITY, 100])


