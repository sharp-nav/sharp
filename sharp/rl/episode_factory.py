"""Build a single training Episode from a scenario YAML.

Pure data layer — does not touch the running Habitat Env. All functions take
inputs and return a fresh Episode (or scenario dict). Importing this module
will not import habitat_sim.

Scenario YAML schema:

    scene_id: 4ok3usBNeis           # required, matches dataset suffix
    episode_id: "12"                # required (string; HM3D ids are strings)
    overrides:                      # all optional
      start_position: [x, y, z]
      start_rotation: [qx, qy, qz, qw]
      object_category: chair
      goal_position: [x, y, z]
      goal_view_points: [[x, y, z], ...]
"""
from __future__ import annotations

import copy
import os
from dataclasses import dataclass
from typing import Any, Optional, Sequence

import yaml


@dataclass
class Scenario:
    """Parsed scenario YAML."""
    scene_id: str
    episode_id: str
    overrides: dict

    @staticmethod
    def from_dict(d: dict) -> 'Scenario':
        if 'scene_id' not in d or 'episode_id' not in d:
            raise ValueError(
                'scenario YAML must define scene_id and episode_id; got %s'
                % sorted(d.keys()))
        return Scenario(
            scene_id=str(d['scene_id']),
            episode_id=str(d['episode_id']),
            overrides=dict(d.get('overrides') or {}),
        )


def load_scenario(yaml_path: str) -> Scenario:
    if not os.path.isfile(yaml_path):
        raise FileNotFoundError(yaml_path)
    with open(yaml_path, 'r') as f:
        return Scenario.from_dict(yaml.safe_load(f) or {})


def select_from_dataset(dataset, scene_id: str, episode_id: str):
    """Find the unique episode whose scene path ends in scene_id and whose
    episode_id matches. Raises if zero or multiple matches."""
    sid = str(scene_id)
    eid = str(episode_id)
    matches = [
        ep for ep in dataset.episodes
        if sid in ep.scene_id and str(ep.episode_id) == eid
    ]
    if not matches:
        raise LookupError(
            'no episode in dataset with scene_id~="%s" and episode_id="%s" '
            '(dataset has %d episodes)'
            % (sid, eid, len(dataset.episodes)))
    if len(matches) > 1:
        raise LookupError(
            'ambiguous: %d episodes match scene_id~="%s" episode_id="%s"'
            % (len(matches), sid, eid))
    return matches[0]


def _override_view_point(view_point, position):
    """Replace the agent_state.position on a view point. Quaternion left as-is."""
    vp = copy.deepcopy(view_point)
    # ObjectViewLocation has agent_state.position as a 3-vector.
    vp.agent_state.position = list(position)
    return vp


def clone_with_overrides(
    ep,
    *,
    start_position: Optional[Sequence[float]] = None,
    start_rotation: Optional[Sequence[float]] = None,
    object_category: Optional[str] = None,
    goal_position: Optional[Sequence[float]] = None,
    goal_view_points: Optional[Sequence[Sequence[float]]] = None,
):
    """Return a deep copy of ep with selected fields replaced.

    Any argument left None preserves the dataset's value. We deep-copy so the
    caller never mutates the dataset's underlying episode list.
    """
    new = copy.deepcopy(ep)
    if start_position is not None:
        new.start_position = [float(x) for x in start_position]
    if start_rotation is not None:
        new.start_rotation = [float(x) for x in start_rotation]
    if object_category is not None:
        new.object_category = str(object_category)

    # Goal patching: ObjectGoalNavEpisode has goals: List[ObjectGoal] with each
    # goal having .position and .view_points (list[ObjectViewLocation]).
    # DISTANCE_TO_GOAL with DISTANCE_TO=VIEW_POINTS reads .view_points; we must
    # keep at least one valid view_point or SPL/distance break.
    if goal_position is not None or goal_view_points is not None:
        if not new.goals:
            raise ValueError(
                'cannot override goal_position/view_points: episode has no goals')
        g0 = new.goals[0]
        if goal_position is not None:
            g0.position = [float(x) for x in goal_position]
            # If caller did not also supply view_points, fall back to a single
            # view_point at the new goal position so DISTANCE_TO_GOAL still
            # has something to query.
            if goal_view_points is None and getattr(g0, 'view_points', None):
                g0.view_points = [_override_view_point(g0.view_points[0], g0.position)]
        if goal_view_points is not None:
            template = (g0.view_points[0]
                        if getattr(g0, 'view_points', None) else None)
            if template is None:
                raise ValueError(
                    'goal has no view_points template to clone from')
            g0.view_points = [
                _override_view_point(template, p) for p in goal_view_points]
    return new


def build_episode(dataset, scenario: Scenario):
    """Top-level: pick the base episode then apply any overrides."""
    base = select_from_dataset(dataset, scenario.scene_id, scenario.episode_id)
    if not scenario.overrides:
        # Still deep-copy so downstream mutation cannot leak into the dataset.
        return copy.deepcopy(base)
    return clone_with_overrides(base, **scenario.overrides)


def describe(ep) -> str:
    """One-line human-readable summary, useful for logs."""
    cat = getattr(ep, 'object_category', '?')
    sp = getattr(ep, 'start_position', None)
    gp = ep.goals[0].position if getattr(ep, 'goals', None) else None
    return ('scene=%s episode_id=%s target=%s start=%s goal=%s'
            % (os.path.basename(ep.scene_id), ep.episode_id, cat, sp, gp))
