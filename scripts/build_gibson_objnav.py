#!/usr/bin/env python
"""Gibson object-goal episodes in Habitat's ObjectNav-v1 format, from Semantic
Exploration's validation set (Chaplot et al. 2020, objectnav_gibson_v1.1).

Their episodes give a start pose and a goal class only; they score success on
their own top-down maps (val_info.pbz2): the agent ends within 1 m (straight
line) of a cell of the goal class. Here that same region becomes Habitat goals:

  - one goal per connected group of goal-class cells (an object instance);
  - its view points are the navigable points within 1 m of the instance, every
    10 cm, snapped to the scene's navmesh, FROM WHICH THE INSTANCE IS VISIBLE,
    each facing the instance. That is Habitat's object-goal rule as used for
    HM3D (view points within 1 m of the object with the object in view; success
    = STOP within 0.1 m of one). Their own region (1 m in a straight line,
    through walls) is only the candidate set. Visibility is tested with the
    agent's depth camera (0.88 m, 79 deg, 640x480) turned towards the instance:
    a footprint cell of the instance counts as seen when, at some height between
    0.1 and 1.5 m, the depth along its ray reaches the cell (within 0.15 m), i.e.
    no wall or other surface stands in between. A view point is kept when at
    least 10% (and at least one) of the instance's cells in view are seen; that
    fraction is stored as its "iou".
  - the point goal derived from an episode (nearest view point,
    sharp/rl/goal_resolve.py) is then a spot from which the object is seen.

Episodes keep Semantic Exploration's order (scene by scene, file order), so
index i of the new set is their episode i % 200 of scene i // 200. Classes take
HM3D's names and task ids, so the agent's existing mapping applies unchanged.
Their start_rotation is [w, x, y, z]; Habitat's is [x, y, z, w].

Runs under the nav environment's Python (habitat_sim for the navmesh and the
depth renders, so on a GPU node; numpy, scipy). The info pickle holds numpy arrays only; it is read with a loader that
refuses any other import.

    python build_gibson_objnav.py --semexp <dir with val/content/*_episodes.json.gz and val/val_info.pbz2> \
        --scenes <dir holding gibson/<Scene>.glb and .navmesh> --out <dir> [--check]
"""
import argparse
import bz2
import collections
import gzip
import io
import json
import math
import os
import pickle

import numpy as np
from scipy import ndimage

SCENES = ['Collierville', 'Corozal', 'Darden', 'Markleeville', 'Wiconisco']
SEMEXP_CATS = ['chair', 'couch', 'potted plant', 'bed', 'toilet', 'tv']           # their object_id order
TO_HM3D = {'chair': 'chair', 'couch': 'sofa', 'potted plant': 'plant', 'bed': 'bed',
           'toilet': 'toilet', 'tv': 'tv_monitor'}
HM3D_TASK_IDS = {'chair': 0, 'bed': 1, 'plant': 2, 'toilet': 3, 'tv_monitor': 4, 'sofa': 5}
CELL = 0.05             # m per map cell (their map_resolution 5 cm, "* 20" in their code)
SUCCESS_DIST = 1.0      # their success_dist: region = goal cells dilated by 1 m
VP_STRIDE = 2           # view point every 2 cells = 10 cm
SNAP_XZ = 0.10          # a view point must snap within this of its cell centre (m)
SNAP_Y = 1.0            # and stay on the episode floor (m from the floor height)
CAM_H, HFOV, W, H = 0.88, 79.0, 640, 480      # the agent's depth camera (configs/habitat/rl.yaml)
VIS_HEIGHTS = np.arange(0.1, 1.51, 0.1)     # heights (m) at which a footprint cell is looked for
VIS_TOL = 0.15          # depth may stop this short of the cell (m): cell size + object surface
VIS_MIN_HEIGHTS = 2     # a cell is seen when this many of its heights are
VIS_MIN_FRAC = 0.10     # a view point is kept when this fraction of the cells in view are seen
VIS_MAX_RANGE = 3.0     # cells farther than this from the view point are not tested (m)


# ── Reading their files ───────────────────────────────────────────────────────

class _NumpyOnly(pickle.Unpickler):
    ALLOWED = {('numpy.core.multiarray', '_reconstruct'), ('numpy._core.multiarray', '_reconstruct'),
               ('numpy.core.multiarray', 'scalar'), ('numpy._core.multiarray', 'scalar'),
               ('numpy', 'ndarray'), ('numpy', 'dtype'), ('_codecs', 'encode')}

    def find_class(self, module, name):
        if (module, name) not in self.ALLOWED:
            raise pickle.UnpicklingError('refused %s.%s' % (module, name))
        if module.startswith('numpy._core') and not hasattr(np, '_core'):
            module = module.replace('numpy._core', 'numpy.core')
        return super().find_class(module, name)


def load_info(path):
    return _NumpyOnly(io.BytesIO(bz2.open(path).read()), encoding='latin1').load()


def disk(r):
    y, x = np.ogrid[-r:r + 1, -r:r + 1]
    return x * x + y * y <= r * r


class SceneMap:
    """Their map of floor 0: channel 0 floor, channel 1 + k goal class k, origin in cm.
    Habitat (x, z) <-> cell (row, col) = ((x - min_y) * 20, (z - min_x) * 20), as in
    their envs/habitat/objectgoal_env.py."""

    def __init__(self, floor):
        self.sm = np.asarray(floor['sem_map'])
        self.min_x, self.min_y = np.asarray(floor['origin'], dtype=np.float64) / 100.0
        self.trav = ndimage.binary_dilation(self.sm[0] > 0, disk(2))

    def cell(self, p):
        return int((p[0] - self.min_y) / CELL), int((p[2] - self.min_x) / CELL)

    def xz(self, r, c):
        """Centre of a cell in Habitat x, z."""
        return self.min_y + (r + 0.5) * CELL, self.min_x + (c + 0.5) * CELL

    def region(self, mask):
        return ndimage.binary_dilation(mask, disk(int(round(SUCCESS_DIST / CELL))))

    def map_distance(self, start, k):
        """Their starting distance (m): grid geodesic over the floor to the class region, + 1 m."""
        import heapq
        trav, goal = self.trav, self.region(self.sm[k + 1] > 0)
        r0, c0 = self.cell(start)
        H, W = trav.shape
        if not (0 <= r0 < H and 0 <= c0 < W) or not trav[r0, c0]:
            return float('nan')
        d = np.full((H, W), np.inf)
        d[r0, c0] = 0.0
        h = [(0.0, r0, c0)]
        s2 = 2 ** .5
        while h:
            dd, r, c = heapq.heappop(h)
            if goal[r, c]:
                return dd * CELL + SUCCESS_DIST
            if dd > d[r, c]:
                continue
            for a, b, w in ((-1, 0, 1.), (1, 0, 1.), (0, -1, 1.), (0, 1, 1.),
                            (-1, -1, s2), (-1, 1, s2), (1, -1, s2), (1, 1, s2)):
                rr, cc = r + a, c + b
                if 0 <= rr < H and 0 <= cc < W and (trav[rr, cc] or goal[rr, cc]) and dd + w < d[rr, cc]:
                    d[rr, cc] = dd + w
                    heapq.heappush(h, (dd + w, rr, cc))
        return float('inf')


def yaw_quat(theta):
    """Habitat rotation [x, y, z, w] of a yaw theta about +y."""
    return [0.0, math.sin(theta / 2.0), 0.0, math.cos(theta / 2.0)]


def facing(src, dst):
    """Yaw that points the agent (forward = -z) from src towards dst."""
    return math.atan2(-(dst[0] - src[0]), -(dst[2] - src[2]))


def wxyz_to_xyzw(q):
    w, x, y, z = (float(v) for v in q)
    return [x, y, z, w]


# ── Visibility ────────────────────────────────────────────────────────────────

class DepthCamera:
    """The agent's depth camera in one scene (habitat_sim, GPU)."""

    def __init__(self, glb):
        import habitat_sim
        spec = habitat_sim.CameraSensorSpec()
        spec.uuid, spec.sensor_type = 'depth', habitat_sim.SensorType.DEPTH
        spec.resolution, spec.position, spec.hfov = [H, W], [0.0, CAM_H, 0.0], HFOV
        agent = habitat_sim.agent.AgentConfiguration()
        agent.sensor_specifications = [spec]
        cfg = habitat_sim.SimulatorConfiguration()
        cfg.scene_id, cfg.gpu_device_id = glb, 0
        self.sim = habitat_sim.Simulator(habitat_sim.Configuration(cfg, [agent]))
        self.f = (W / 2.0) / math.tan(math.radians(HFOV) / 2.0)

    def seen_fraction(self, pos, yaw, cells_xz):
        """Fraction of the instance's footprint cells in view that the camera at
        pos (floor point), turned to yaw, has a free line of sight to."""
        import habitat_sim
        from habitat_sim.utils.common import quat_from_coeffs
        st = habitat_sim.AgentState()
        st.position = np.asarray(pos, dtype=np.float32)
        st.rotation = quat_from_coeffs(yaw_quat(yaw))
        self.sim.get_agent(0).set_state(st)
        depth = self.sim.get_sensor_observations()['depth']
        fwd = np.array([-math.sin(yaw), -math.cos(yaw)])          # (x, z) of the camera's forward
        right = np.array([math.cos(yaw), -math.sin(yaw)])
        rel = cells_xz - np.array([pos[0], pos[2]])
        zc, xc = rel @ fwd, rel @ right                             # camera depth and lateral offset
        dist = np.hypot(rel[:, 0], rel[:, 1])
        inview = (zc > 0.05) & (np.abs(xc) < zc * math.tan(math.radians(HFOV) / 2.0) * 0.98) & (dist < VIS_MAX_RANGE)
        if not inview.any():
            return 0.0, 0
        zc, xc = zc[inview], xc[inview]
        col = np.clip(np.round(W / 2.0 - 0.5 + self.f * xc / zc).astype(int), 0, W - 1)
        seen = np.zeros(len(zc), dtype=int)
        for h in VIS_HEIGHTS:
            row = np.round(H / 2.0 - 0.5 - self.f * (h - CAM_H) / zc).astype(int)
            ok = (row >= 0) & (row < H)
            d = np.zeros(len(zc))
            d[ok] = depth[row[ok], col[ok]]
            seen += ok & (d >= zc - VIS_TOL)
        n = len(zc)
        return float((seen >= VIS_MIN_HEIGHTS).sum()) / n, n

    def close(self):
        self.sim.close()


# ── Building one scene ────────────────────────────────────────────────────────

def build_scene(name, episodes, floor, navmesh, stats, visibility=True):
    import habitat_sim
    pf = habitat_sim.PathFinder()
    assert pf.load_nav_mesh(navmesh), navmesh
    cam = DepthCamera(navmesh[:-len('.navmesh')] + '.glb') if visibility else None
    m = SceneMap(floor)
    floor_y = float(np.median([e['start_position'][1] for e in episodes]))
    goals_by_category, next_id = {}, 0
    classes = sorted({e['object_id'] for e in episodes})
    for k in classes:
        cat = TO_HM3D[SEMEXP_CATS[k]]
        cells = m.sm[k + 1] > 0
        lab, n = ndimage.label(cells, structure=np.ones((3, 3), dtype=bool))
        goals = []
        for i in range(1, n + 1):
            inst = lab == i
            rr, cc = np.nonzero(inst)
            cx, cz = m.xz(rr.mean(), cc.mean())
            cells_xz = np.array([m.xz(r, c) for r, c in zip(rr, cc)])
            centre = [float(cx), floor_y + 0.5, float(cz)]     # height unknown in their maps: 0.5 m above the floor
            reg = m.region(inst)
            vr, vc = np.nonzero(reg)
            keep = (vr % VP_STRIDE == 0) & (vc % VP_STRIDE == 0)
            vps, seen = [], set()
            for r, c in zip(vr[keep], vc[keep]):
                x, z = m.xz(r, c)
                p = np.array(pf.snap_point(np.array([x, floor_y, z], dtype=np.float32)))
                stats['vp_tried'] += 1
                if not np.all(np.isfinite(p)) or math.hypot(p[0] - x, p[2] - z) > SNAP_XZ \
                        or abs(p[1] - floor_y) > SNAP_Y:
                    stats['vp_off_navmesh'] += 1
                    continue
                key = tuple(np.round(p, 3))
                if key in seen:
                    continue
                seen.add(key)
                pos = [float(v) for v in p]
                yaw = facing(pos, centre)
                iou = None
                if cam is not None:
                    frac, n_in = cam.seen_fraction(pos, yaw, cells_xz)
                    if n_in == 0 or frac < VIS_MIN_FRAC:
                        stats['vp_not_visible'] += 1
                        continue
                    iou = round(frac, 4)
                vps.append({'agent_state': {'position': pos, 'rotation': yaw_quat(yaw)}, 'iou': iou})
            if not vps:
                stats['instances_without_vp'] += 1
                continue
            goals.append({'position': centre, 'radius': None, 'object_id': next_id,
                          'object_name': '%s_%d' % (cat, next_id), 'object_name_id': None,
                          'object_category': cat, 'room_id': None, 'room_name': None,
                          'view_points': vps})
            stats['instances'] += 1
            stats['view_points'] += len(vps)
            next_id += 1
        goals_by_category['%s.glb_%s' % (name, cat)] = goals
    if cam is not None:
        cam.close()

    out = []
    for e in episodes:
        cat = TO_HM3D[e['object_category']]
        assert SEMEXP_CATS.index(e['object_category']) == e['object_id']
        start = [float(v) for v in e['start_position']]
        ends = [vp['agent_state']['position'] for g in goals_by_category['%s.glb_%s' % (name, cat)]
                for vp in g['view_points']]
        path = habitat_sim.MultiGoalShortestPath()
        path.requested_start = np.array(start, dtype=np.float32)
        path.requested_ends = [np.array(p, dtype=np.float32) for p in ends]
        found = bool(ends) and pf.find_path(path) and np.isfinite(path.geodesic_distance)
        geo = float(path.geodesic_distance) if found else float('inf')
        eucl = min(math.dist(start, p) for p in ends) if ends else float('inf')
        theirs = m.map_distance(start, e['object_id'])
        stats['episodes'] += 1
        stats['start_navigable'] += bool(pf.is_navigable(np.array(start, dtype=np.float32)))
        stats['reachable'] += bool(found)
        out.append({
            'episode_id': str(e['episode_id']),
            'scene_id': 'gibson/%s.glb' % name,
            'start_position': start,
            'start_rotation': wxyz_to_xyzw(e['start_rotation']),
            'info': {'geodesic_distance': geo if found else None,
                     'euclidean_distance': eucl if np.isfinite(eucl) else None,
                     'semexp_scene': name, 'semexp_episode_id': e['episode_id'],
                     'semexp_map_distance': theirs if np.isfinite(theirs) else None},
            'goals': [], 'start_room': None, 'shortest_paths': None,
            'object_category': cat,
        })
    return goals_by_category, out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--semexp', required=True)
    ap.add_argument('--scenes', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--only', default='', help='comma-separated scenes (debugging)')
    ap.add_argument('--no-visibility', action='store_true', help="their 1 m region only (no GPU needed)")
    a = ap.parse_args()
    info = load_info(os.path.join(a.semexp, 'val', 'val_info.pbz2'))
    os.makedirs(os.path.join(a.out, 'val', 'content'), exist_ok=True)
    cats = {'category_to_task_category_id': HM3D_TASK_IDS,
            'category_to_scene_annotation_category_id': dict(HM3D_TASK_IDS)}
    with gzip.open(os.path.join(a.out, 'val', 'val.json.gz'), 'wt') as f:
        json.dump(dict(episodes=[], **cats), f)
    report = []
    for name in (a.only.split(',') if a.only else SCENES):
        stats = collections.Counter()
        eps = json.load(gzip.open(os.path.join(a.semexp, 'val', 'content', '%s_episodes.json.gz' % name)))['episodes']
        goals, out = build_scene(name, eps, info[name][0],
                                 os.path.join(a.scenes, 'gibson', '%s.navmesh' % name), stats,
                                 visibility=not a.no_visibility)
        with gzip.open(os.path.join(a.out, 'val', 'content', '%s.json.gz' % name), 'wt') as f:
            json.dump(dict(goals_by_category=goals, episodes=out, **cats), f)
        geo = np.array([e['info']['geodesic_distance'] for e in out if e['info']['geodesic_distance'] is not None])
        pairs = np.array([(e['info']['geodesic_distance'] + SUCCESS_DIST, e['info']['semexp_map_distance'])
                          for e in out if e['info']['geodesic_distance'] is not None
                          and e['info']['semexp_map_distance'] is not None])
        diff = pairs[:, 0] - pairs[:, 1] if len(pairs) else np.array([np.nan])
        line = ('%-13s episodes %d (start navigable %d, goal reachable %d) | goals %d instances, %d view points '
                '(%d of %d grid points off the navmesh, %d without sight of the object, %d instances dropped) '
                '| geodesic to goal: median %.1f, max %.1f m '
                '| ours + 1 m minus their map distance: median %+.2f, 90%% within %.2f m'
                % (name, stats['episodes'], stats['start_navigable'], stats['reachable'], stats['instances'],
                   stats['view_points'], stats['vp_off_navmesh'], stats['vp_tried'], stats['vp_not_visible'],
                   stats['instances_without_vp'],
                   np.median(geo), geo.max(), np.median(diff), np.percentile(np.abs(diff), 90)))
        print(line, flush=True)
        report.append(line)
    with open(os.path.join(a.out, 'BUILD_REPORT.txt'), 'w') as f:
        f.write('\n'.join(report) + '\n')


if __name__ == '__main__':
    main()
