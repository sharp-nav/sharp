"""How much the walkable space of an episode depends on the agent's height.

For every episode of a set and every candidate agent height, the navmesh of the
scene is recomputed for an agent of that height (radius unchanged) and the
episode's point goal is resolved as in training: the goal view point nearest
the start by geodesic distance. One row per (episode, height) with

    start_snap_m    distance from the stored start to the nearest navigable point
    n_vp_nav        goal view points (or goal positions) that are navigable
    geo_m           geodesic start to goal distance (inf: no path)
    path_dev_frac   fraction of the path's points farther than dev_m from the
                    path of the reference height (0.88 m), 0 when the two coincide
    nav_area_m2     navigable area of the whole scene
    island_m        radius of the navigable island that holds the start

plus one row per episode for the navmesh shipped with the scene ("shipped").
Heights that give the same geo_m, path and area as the reference change nothing
for that episode; heights that open or close routes show up as a change of geo_m
or a large path_dev_frac.

    python sharp/height_study.py --habitat rl --split val --episodes 0,99,198 \
        --heights 0.4,0.6,0.88,1.0,1.2,1.5 --out /path/height_val20.csv
"""
from __future__ import annotations

import argparse
import csv
import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # repository root
from sharp.rl.module_patches import apply_module_patches  # noqa: E402
apply_module_patches()

REF_HEIGHT = 0.88
RADIUS = 0.18


def load_dataset(habitat_name: str, split: str):
    import habitat
    from hydra import compose, initialize_config_dir
    from sharp.hydra_utils import flatten_habitat_opts
    cfg_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'configs')
    with initialize_config_dir(version_base=None, config_dir=os.path.abspath(cfg_dir)):
        cfg = compose(config_name='config', overrides=[f'habitat={habitat_name}'])
    config = habitat.get_config(opts=flatten_habitat_opts(cfg.habitat))
    config.defrost()
    config.DATASET.SPLIT = split
    config.freeze()
    dataset = habitat.make_dataset(id_dataset=config.DATASET.TYPE, config=config.DATASET)
    return dataset, config.DATASET.SCENES_DIR


def make_sim(scene_path: str, gpu: int):
    import habitat_sim
    sim_cfg = habitat_sim.SimulatorConfiguration()
    sim_cfg.scene_id = scene_path
    sim_cfg.gpu_device_id = gpu
    sim_cfg.enable_physics = False
    sim_cfg.create_renderer = True   # the navmesh recompute needs the scene geometry loaded
    agent_cfg = habitat_sim.agent.AgentConfiguration()
    # the renderer, and with it the scene geometry the navmesh needs, is only
    # created when the agent has a sensor; a 2x2 depth sensor is enough
    spec = habitat_sim.CameraSensorSpec()
    spec.uuid = 'depth'
    spec.sensor_type = habitat_sim.SensorType.DEPTH
    spec.resolution = [2, 2]
    agent_cfg.sensor_specifications = [spec]
    agent_cfg.height = REF_HEIGHT
    agent_cfg.radius = RADIUS
    return habitat_sim.Simulator(habitat_sim.Configuration(sim_cfg, [agent_cfg]))


def recompute(sim, height: float) -> float:
    import habitat_sim
    s = habitat_sim.NavMeshSettings()
    s.set_defaults()
    s.agent_height = float(height)
    s.agent_radius = RADIUS
    t = time.time()
    ok = sim.recompute_navmesh(sim.pathfinder, s, False)
    if not ok:
        raise RuntimeError('navmesh recompute failed')
    return time.time() - t


def goal_candidates(ep):
    cands = [vp.agent_state.position for g in (ep.goals or [])
             for vp in (getattr(g, 'view_points', None) or [])]
    if not cands:
        cands = [g.position for g in (ep.goals or []) if getattr(g, 'position', None) is not None]
    return [np.asarray(c, dtype=np.float32) for c in cands]


def shortest_path(sim, a, b):
    import habitat_sim
    p = habitat_sim.ShortestPath()
    p.requested_start = np.asarray(a, dtype=np.float32)
    p.requested_end = np.asarray(b, dtype=np.float32)
    found = sim.pathfinder.find_path(p)
    return (p.geodesic_distance if found else math.inf), ([np.asarray(q) for q in p.points] if found else [])


def path_points(points, step=0.25):
    """Resample a polyline at a fixed spacing."""
    if len(points) < 2:
        return np.asarray(points, dtype=np.float32).reshape(-1, 3)
    out = [points[0]]
    for a, b in zip(points[:-1], points[1:]):
        seg = np.linalg.norm(b - a)
        n = max(1, int(seg // step))
        for k in range(1, n + 1):
            out.append(a + (b - a) * (k / n))
    return np.asarray(out, dtype=np.float32)


def path_deviation(path, ref, dev_m: float) -> float:
    if len(path) == 0 or len(ref) == 0:
        return float('nan')
    P, R = path_points(path), path_points(ref)
    d = np.sqrt(((P[:, None, :] - R[None, :, :]) ** 2).sum(-1)).min(1)
    return float((d > dev_m).mean())


def measure(sim, ep, ref_path, dev_m: float) -> dict:
    pf = sim.pathfinder
    start = np.asarray(ep.start_position, dtype=np.float32)
    snap = pf.snap_point(start)
    start_snap = float(np.linalg.norm(np.asarray(snap) - start)) if np.all(np.isfinite(snap)) else math.inf
    cands = goal_candidates(ep)
    nav = [c for c in cands if pf.is_navigable(c, 0.5)]
    best_geo, best_path = math.inf, []
    for c in cands:
        geo, pts = shortest_path(sim, snap if np.all(np.isfinite(snap)) else start, c)
        if geo < best_geo:
            best_geo, best_path = geo, pts
    try:
        island = float(pf.island_radius(snap))
    except Exception:
        island = float('nan')
    return dict(start_snap_m=start_snap, n_vp=len(cands), n_vp_nav=len(nav), geo_m=best_geo,
                path_dev_frac=path_deviation(best_path, ref_path, dev_m) if ref_path is not None else float('nan'),
                nav_area_m2=float(pf.navigable_area), island_m=island), best_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--habitat', default='rl', help='habitat config group: rl (HM3D), mp3d, gibson')
    ap.add_argument('--split', default='val')
    ap.add_argument('--episodes', required=True,
                    help="comma list of dataset indices, a file with one, or 'all' for the whole split")
    ap.add_argument('--stride', type=int, default=1, help='with all: every stride-th episode')
    ap.add_argument('--shard', default='0/1', help='with all: contiguous slice k/n of the selection')
    ap.add_argument('--heights', default='0.4,0.6,0.88,1.0,1.2,1.5')
    ap.add_argument('--dev_m', type=float, default=0.5)
    ap.add_argument('--gpu', type=int, default=0)
    ap.add_argument('--out', required=True)
    ap.add_argument('--set', default='', help='label written in every row')
    a = ap.parse_args()
    heights = [float(h) for h in a.heights.split(',')]
    if REF_HEIGHT not in heights:
        heights.append(REF_HEIGHT)
    heights.sort()

    dataset, scenes_dir = load_dataset(a.habitat, a.split)
    episodes = dataset.episodes
    if a.episodes == 'all':
        indices = list(range(0, len(episodes), max(1, a.stride)))
        k, n = (int(x) for x in a.shard.split('/'))
        size = -(-len(indices) // n)
        indices = indices[k * size:(k + 1) * size]
    else:
        eps_raw = open(a.episodes).read() if os.path.isfile(a.episodes) else a.episodes
        indices = [int(x) for x in eps_raw.replace('\n', ',').split(',') if x.strip()]
    print(f'{len(episodes)} episodes in {a.habitat}/{a.split}; studying {len(indices)}', flush=True)
    by_scene: dict = {}
    for i in indices:
        ep = episodes[i % len(episodes)]
        by_scene.setdefault(ep.scene_id, []).append((i, ep))

    cols = ['set', 'ep_idx', 'scene', 'height', 'navmesh_s', 'start_snap_m', 'n_vp', 'n_vp_nav', 'geo_m',
            'path_dev_frac', 'nav_area_m2', 'island_m']
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for scene_id, eps in by_scene.items():
            scene_path = scene_id if os.path.isabs(scene_id) else os.path.join(scenes_dir, scene_id)
            scene = os.path.basename(scene_id).split('.')[0]
            t0 = time.time()
            sim = make_sim(scene_path, a.gpu)
            # the navmesh shipped with the scene, as the training runs use it
            shipped = {}
            for i, ep in eps:
                m, p = measure(sim, ep, None, a.dev_m)
                shipped[i] = (m, p)
            results = {}
            for h in heights:
                dt = recompute(sim, h)
                for i, ep in eps:
                    m, p = measure(sim, ep, None, a.dev_m)
                    results[(i, h)] = (m, p, dt)
            for i, ep in eps:
                ref_path = results[(i, REF_HEIGHT)][1]
                m, p = shipped[i]
                m['path_dev_frac'] = path_deviation(p, ref_path, a.dev_m)
                w.writerow(dict(set=a.set, ep_idx=i, scene=scene, height='shipped', navmesh_s=0.0, **m))
                for h in heights:
                    m, p, dt = results[(i, h)]
                    m['path_dev_frac'] = path_deviation(p, ref_path, a.dev_m)
                    w.writerow(dict(set=a.set, ep_idx=i, scene=scene, height=h, navmesh_s=round(dt, 2), **m))
            fh.flush()
            sim.close()
            print(f'{scene}: {len(eps)} episodes, {len(heights)} heights, {time.time() - t0:.0f} s', flush=True)
    print('wrote', a.out)


if __name__ == '__main__':
    main()
