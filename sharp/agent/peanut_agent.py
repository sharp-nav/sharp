import argparse
import os
import random
import habitat
import torch
import numpy as np
import sharp.agent.utils.pose as pu
from sharp.constants import hm3d_names, hm3d_to_coco
import copy
from sharp.agent.agent_state import Agent_State
from sharp.agent.agent_helper import Agent_Helper


class PEANUT_Agent(habitat.Agent):
    def __init__(self, args, task_config: habitat.Config):
        self._POSSIBLE_ACTIONS = task_config.TASK.POSSIBLE_ACTIONS
        self.agent_states = Agent_State(args)
        self.agent_helper = Agent_Helper(args, self.agent_states)
        self.agent_states.helper = self.agent_helper
        self.last_sim_location = None  # estimated pose: GPS+compass, drifting odometry with pose noise, or the SLAM estimate
        self.last_true_location = None  # what get_sim_location last returned (the pose noise is added on top of it)
        self.device = torch.device("cuda:" + str(args.sem_gpu_id) if args.cuda else "cpu")
        self.first_obs = True
        self.valid_goals = 0
        self.total_episodes = 0
        self.args = args
        self.timestep = 0
        
    def reset(self):
        self.agent_helper.reset()
        self.agent_states.reset()
        self.last_sim_location = None
        self.last_true_location = None
        self.first_obs = True
        self.step = 0
        self.timestep = 0
        self.total_episodes += 1

    def update_maps(self, observations):
        """Run all preprocessing + map updates for this frame.

        Returns the planner_inputs dict to be consumed by ``plan_step``,
        or ``None`` if the timestep limit has been reached (caller should
        treat this as an episode-end stop).

        Split out from ``act`` so the per-step RL block policy can run
        between map update (which modifies the 3D global grid) and the
        nav-action planner (which reads the 2D map). See rl_train.py.
        """
        self.timestep += 1

        # Always stop at episode end
        if self.timestep > self.args.timestep_limit:
            return None

        # Preprocess observations
        # PointNav datasets (habitat=gibson) have no object goal; point mode ignores it.
        goal = observations.get('objectgoal', [0])[0]
        info = self.get_info(observations)
        if self.args.use_gt_seg:
            info['goalseg'] = observations['goalseg']

        info['goal_name'] = hm3d_names[goal]
        goal = hm3d_to_coco[goal]

        self.agent_helper.set_goal_cat(goal)
        obs, info = self.agent_helper.preprocess_inputs(observations['rgb'], observations['depth'], info)
        info['goal_cat_id'] = goal

        obs = obs[np.newaxis, :, :, :]
        obs = torch.from_numpy(obs).float().to(self.device)
        if self.first_obs:
            self.agent_states.init_with_obs(obs, info)
            self.first_obs = False

        return self.agent_states.update_state(obs, info)

    def plan_step(self, planner_inputs):
        """Compute the navigation action for the current planner inputs.

        ``planner_inputs == None`` is the timestep-limit sentinel from
        ``update_maps`` and resolves to a STOP action.
        """
        if planner_inputs is None:
            return {'action': 0}
        return self.agent_helper.plan_act(planner_inputs)

    def act(self, observations):
        """Backward-compatible single-call interface (non-RL callers)."""
        return self.plan_step(self.update_maps(observations))

    def get_info(self, obs):
        """Initialize additional info with relative and absolute pose."""
        info = {}
        dx, dy, do = self.get_pose_change(obs)  # also updates self.last_sim_location
        info['sensor_pose'] = [dx, dy, do]
        info['abs_pose'] = self.last_sim_location  # (x_m, y_m, theta_rad) GPS+compass, or the SLAM estimate
        return info

    def get_sim_location(self,obs):
        """Returns x, y, o pose of the agent in the Habitat simulator."""
        if 'est_pose' in obs:
            # pose_source=slam: GOAREnv attached the SLAM estimate (start frame,
            # metres / radians). Same shapes as GPS+compass, o a length-1 array.
            est = np.asarray(obs['est_pose'], dtype=np.float32)
            return est[0], est[1], est[2:3]
        x = obs['gps'][0]
        y = -obs['gps'][1]
        o = obs['compass']
        if o > np.pi:
            o -= 2 * np.pi
        return x, y, o

    def get_pose_change(self,obs):
        curr_sim_pose = self.get_sim_location(obs)
        if self.last_sim_location is not None:
            dx, dy, do = pu.get_rel_pose_change(
                curr_sim_pose, self.last_true_location)
            dx,dy,do = dx[0],dy[0],do[0]
        else:
            dx, dy, do = 0,0,0
        self.last_true_location = curr_sim_pose
        if self.args.pose_noise_xy > 0 or self.args.pose_noise_th > 0:
            if self.last_sim_location is None:
                # Episode-indexed stream: episode k sees the same noise whatever ran before it.
                self.pose_rng = np.random.default_rng([self.args.seed, self.total_episodes])
                self.last_sim_location = curr_sim_pose
                return dx, dy, do
            dx, dy, do = self.add_odometry_noise(dx, dy, do)
            x, y, o = (float(np.squeeze(v)) for v in self.last_sim_location)
            curr_sim_pose = (x + dx * np.cos(o) - dy * np.sin(o),
                             y + dx * np.sin(o) + dy * np.cos(o),
                             (o + do + np.pi) % (2 * np.pi) - np.pi)
        self.last_sim_location = curr_sim_pose
        return dx, dy, do

    def add_odometry_noise(self, dx, dy, do):
        """Drifting odometry: Gaussian error on every step the agent actually moved
        (std pose_noise_xy per metre travelled, pose_noise_th rad per step)."""
        dist = np.hypot(dx, dy)
        if dist < 1e-3 and abs(do) < 1e-3:
            return dx, dy, do
        dx += self.pose_rng.normal(0, self.args.pose_noise_xy * dist)
        dy += self.pose_rng.normal(0, self.args.pose_noise_xy * dist)
        do += self.pose_rng.normal(0, self.args.pose_noise_th)
        return dx, dy, do





