#!/usr/bin/env python
"""Build one large single-floor scene (a "virtual building") out of several MP3D scans, plus a
PointNav episode set in it.

The result is an ordinary Habitat scene: one .glb, one .navmesh, one PointNav-v1 episode file. The
navigation stack runs on it unchanged (configs/habitat/vbuilding.yaml); only the map size and the
step limit are raised by config overrides, which the report prints.

How the building is made
  1. Per scan: the navmesh the evaluation uses (same agent radius / height), the floor with the
     largest navigable area, and the mesh cropped to that storey (floor - 0.5 m .. floor + 3.2 m),
     moved so that the floor is at height 0. Only the mesh within --margin of the navigable floor is kept.
  2. Layout: the storeys are packed on a grid without overlap of their meshes: each one slides
     towards its left neighbour (first row) or the row above until the meshes are --gap apart.
  3. Connectors: every pair of grid neighbours is joined by a straight corridor between their two
     closest floor points that have --clearance of free space. Inside the corridor box
     (--door-width wide, 0.12 to 2.4 m high) all geometry is removed, a floor is added, and walls
     and a ceiling are added along the part that lies outside the rooms.
  4. Export: one .glb (vertex colours baked from the textures), its navmesh, and checks: the floor
     points of every scan are still navigable at their new place, and both ends of every connector
     are joined by a path.
  5. Episodes: start and goal in two different scans, on the building's main navmesh island.

Runs in the nav environment (habitat_sim, open3d, scipy), on a GPU node (habitat_sim loads the scenes).

    python scripts/build_virtual_building.py --scenes-dir $D/mp3d --out $D/vbuilding --name vb01
"""
import argparse
import gzip
import json
import math
import os
import sys

import numpy as np
from scipy.spatial import cKDTree

MP3D_VAL = ['2azQ1b91cZZ', '8194nk5LbLH', 'EU6Fwq7SyZv', 'QUCTc6BB5sX', 'TbHJrupSAjP', 'X7HyMhZNoso',
            'Z6MFQCViBuw', 'oLBMNvg9in8', 'pLe4wQe7qrG', 'x8F5xyUWy9e', 'zsNo4HB9uLZ']
AGENT_RADIUS, AGENT_HEIGHT = 0.18, 0.88          # configs/habitat/base.yaml
SLAB_LO, SLAB_HI = -0.5, 3.2                     # storey kept around the floor (m)
CUT_LO, CUT_HI = 0.12, 2.4                       # corridor box heights (m): floors and sills stay
# raw mesh -> habitat frame (y up) candidates: identity, z-up -> y-up, and its inverse
FRAMES = {'identity': np.eye(3),
          'zup': np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], dtype=np.float64),
          'zup_inv': np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], dtype=np.float64)}


def log(*a):
    print(*a, flush=True)


# ── habitat_sim ──────────────────────────────────────────────────────────────

def open_sim(glb, recompute=None):
    """The scene as the evaluation loads it (agent radius / height of the nav config).
    recompute: NavMeshSettings to rebuild the navmesh with, or None to keep what the load gives."""
    import habitat_sim
    cfg = habitat_sim.SimulatorConfiguration()
    cfg.scene_id = glb
    cfg.enable_physics = False
    cfg.gpu_device_id = 0
    agent = habitat_sim.agent.AgentConfiguration()
    agent.radius, agent.height = AGENT_RADIUS, AGENT_HEIGHT
    # habitat_sim loads the scene geometry (which the navmesh needs) only with a sensor
    spec = habitat_sim.CameraSensorSpec()
    spec.uuid, spec.sensor_type, spec.resolution = 'depth', habitat_sim.SensorType.DEPTH, [8, 8]
    agent.sensor_specifications = [spec]
    sim = habitat_sim.Simulator(habitat_sim.Configuration(cfg, [agent]))
    if recompute is not None:
        assert sim.recompute_navmesh(sim.pathfinder, recompute), 'navmesh build failed: ' + glb
    return sim


def pick_nav_settings(sim):
    """The navmesh settings of the evaluation: habitat_sim rebuilds the navmesh of a scene with
    its defaults and the agent's radius and height (Simulator._config_pathfinder). The merged
    scene gets the same."""
    import habitat_sim
    st = habitat_sim.NavMeshSettings()
    st.agent_radius, st.agent_height = AGENT_RADIUS, AGENT_HEIGHT
    got = sim.pathfinder.nav_mesh_settings
    log('navmesh settings of a loaded scan:', settings_dict(got))
    assert abs(got.agent_radius - AGENT_RADIUS) < 1e-6 and abs(got.agent_height - AGENT_HEIGHT) < 1e-6, \
        'the loaded navmesh is not the one rebuilt for the agent'
    return st


def settings_dict(s):
    keys = ['cell_size', 'cell_height', 'agent_height', 'agent_radius', 'agent_max_climb', 'agent_max_slope',
            'region_min_size', 'region_merge_size', 'edge_max_len', 'edge_max_error', 'verts_per_poly',
            'detail_sample_dist', 'detail_sample_max_error', 'filter_low_hanging_obstacles', 'filter_ledge_spans',
            'filter_walkable_low_height_spans']
    return {k: getattr(s, k) for k in keys if hasattr(s, k)}


def geodesic(pf, a, b):
    import habitat_sim
    p = habitat_sim.ShortestPath()
    p.requested_start, p.requested_end = np.asarray(a, np.float32), np.asarray(b, np.float32)
    return p.geodesic_distance if pf.find_path(p) else math.inf


def sample_floor(pf, n, rng):
    """n navigable points (uniform in area), their clearance, and the floor with the most of them."""
    pf.seed(int(rng.integers(1 << 30)))
    pts = np.array([pf.get_random_navigable_point() for _ in range(n)], dtype=np.float64)
    hist, edges = np.histogram(pts[:, 1], bins=np.arange(pts[:, 1].min() - 0.1, pts[:, 1].max() + 0.3, 0.2))
    k = int(np.argmax(hist + np.r_[hist[1:], 0]))            # two adjacent bins: a floor is not perfectly flat
    floor_y = float(np.median(pts[(pts[:, 1] >= edges[k]) & (pts[:, 1] < edges[min(k + 2, len(edges) - 1)]), 1]))
    on = np.abs(pts[:, 1] - floor_y) < 0.35
    cand = pts[on]
    # the largest connected part of that floor: try a few reference points, keep the best
    best = None
    for ref in cand[rng.choice(len(cand), size=min(8, len(cand)), replace=False)]:
        reach = np.array([math.isfinite(geodesic(pf, ref, p)) for p in cand])
        if best is None or reach.sum() > best.sum():
            best = reach
        if reach.mean() > 0.8:
            break
    cand = cand[best]
    clear = np.array([pf.distance_to_closest_obstacle(p.astype(np.float32), 2.0) for p in cand])
    return cand, clear, floor_y, float(on.mean()), float(best.mean())


# ── meshes ───────────────────────────────────────────────────────────────────

def load_mesh(glb):
    """Vertices, triangles and per-vertex colours (baked from the textures when there are any)."""
    import open3d as o3d
    m = o3d.io.read_triangle_mesh(glb, enable_post_processing=False)
    V, F = np.asarray(m.vertices, dtype=np.float64), np.asarray(m.triangles, dtype=np.int64)
    C = np.full((len(V), 3), 0.7)
    if m.has_vertex_colors():
        C = np.asarray(m.vertex_colors, dtype=np.float64).copy()
    elif m.has_triangle_uvs() and len(m.textures) > 0:
        try:
            uv = np.asarray(m.triangle_uvs, dtype=np.float64)                       # (3 * faces, 2)
            mat = np.asarray(m.triangle_material_ids, dtype=np.int64) if m.has_triangle_material_ids() \
                else np.zeros(len(F), np.int64)
            corner_v = F.reshape(-1)
            corner_m = np.repeat(mat, 3)
            for i, tex in enumerate(m.textures):
                if tex.is_empty():                      # np.asarray of an empty image aborts the process
                    continue
                img = np.asarray(tex)
                if img.ndim != 3 or img.size == 0:
                    continue
                sel = corner_m == i
                h, w = img.shape[:2]
                u = np.clip((uv[sel, 0] % 1.0) * (w - 1), 0, w - 1).astype(np.int64)
                v = np.clip((uv[sel, 1] % 1.0) * (h - 1), 0, h - 1).astype(np.int64)
                C[corner_v[sel]] = img[v, u, :3] / 255.0
        except Exception as e:                                                      # colours are cosmetic
            log('   (texture bake skipped: %s)' % e)
    return V, F, C


def pick_frame(V, floor_pts):
    """Which rotation takes the raw mesh into the habitat frame: the one that puts mesh vertices
    under the navmesh floor points."""
    sub = V[np.random.default_rng(0).choice(len(V), size=min(len(V), 400000), replace=False)]
    score = {}
    for name, R in FRAMES.items():
        d, _ = cKDTree(sub @ R.T).query(floor_pts[:500], k=1)
        score[name] = float((d < 0.25).mean())
    best = max(score, key=score.get)
    return best, score


def keep_faces(V, F, C, mask):
    F = F[mask]
    used = np.zeros(len(V), bool)
    used[F.reshape(-1)] = True
    idx = np.cumsum(used) - 1
    return V[used], idx[F], C[used]


def tri_samples(V, F, n=5):
    """Points spread over every triangle (barycentric grid), shape (faces, k, 3)."""
    w = [(i / n, j / n, 1 - i / n - j / n) for i in range(n + 1) for j in range(n + 1 - i)]
    w = np.array(w)                                                                  # (k, 3)
    return np.einsum('kc,fcd->fkd', w, V[F])


class Corridor:
    """Straight corridor from a to b (habitat frame, y up) of the given clear width."""

    def __init__(self, a, b, width):
        self.a, self.b, self.w = np.asarray(a, float), np.asarray(b, float), float(width)
        d = self.b - self.a
        d[1] = 0.0
        self.L = float(np.linalg.norm(d))
        self.d = d / self.L
        self.n = np.array([-self.d[2], 0.0, self.d[0]])                              # horizontal normal
        self.ext = 0.3                                                               # reach past both ends

    def local(self, P):
        r = P - self.a
        return r @ self.d, r @ self.n, P[..., 1]

    def inside(self, P, grow=0.0):
        s, t, y = self.local(P)
        return (s >= -self.ext) & (s <= self.L + self.ext) & (np.abs(t) <= self.w / 2 + grow) & \
               (y >= CUT_LO) & (y <= CUT_HI)

    def cut(self, V, F):
        """Mask of the faces to keep: those with no sample point inside the box."""
        lo = np.minimum(self.a, self.b) - (self.w + self.ext + 0.5)
        hi = np.maximum(self.a, self.b) + (self.w + self.ext + 0.5)
        tri = V[F]
        near = np.all(tri.max(1)[:, [0, 2]] >= lo[[0, 2]], 1) & np.all(tri.min(1)[:, [0, 2]] <= hi[[0, 2]], 1)
        keep = np.ones(len(F), bool)
        if near.any():
            S = tri_samples(V, F[near])
            keep[np.where(near)[0][self.inside(S).any(1)]] = False
        return keep

    def geometry(self, wall_range):
        """Floor over the whole corridor; walls and ceiling over wall_range = (s0, s1) or None."""
        def pt(s, t, y):
            return self.a * [1, 0, 1] + self.d * s + self.n * t + np.array([0.0, y, 0.0])

        ya, yb = self.a[1] + 0.02, self.b[1] + 0.02
        yat = lambda s: ya + (yb - ya) * min(max(s / self.L, 0.0), 1.0)
        quads = []
        s0, s1, hw = -self.ext, self.L + self.ext, self.w / 2 + 0.1
        quads.append([pt(s0, -hw, yat(s0)), pt(s1, -hw, yat(s1)), pt(s1, hw, yat(s1)), pt(s0, hw, yat(s0))])
        if wall_range is not None:
            w0, w1 = wall_range
            for t in (-self.w / 2, self.w / 2):
                quads.append([pt(w0, t, yat(w0) - 0.05), pt(w1, t, yat(w1) - 0.05), pt(w1, t, CUT_HI), pt(w0, t, CUT_HI)])
            quads.append([pt(w0, -self.w / 2, CUT_HI), pt(w1, -self.w / 2, CUT_HI),
                          pt(w1, self.w / 2, CUT_HI), pt(w0, self.w / 2, CUT_HI)])
        V = np.array([p for q in quads for p in q])
        F = []
        for k in range(len(quads)):
            o = 4 * k
            F += [[o, o + 1, o + 2], [o, o + 2, o + 3], [o, o + 2, o + 1], [o, o + 3, o + 2]]   # both sides
        return V, np.array(F, dtype=np.int64), np.full((len(V), 3), 0.82)


def band_extreme(V, F, move, lo, bin_m, nb, largest):
    """Per band of the other horizontal axis, the largest (or smallest) coordinate along `move`
    of the mesh. Every face counts in all the bands it spans: a wall of two large triangles has
    vertices only at its ends, and a vertex-only outline would leave the bands in between open."""
    band = 2 - move
    tri = V[F]
    b0 = np.clip(((tri[:, :, band].min(1) - lo) / bin_m).astype(int), 0, nb - 1)
    b1 = np.clip(((tri[:, :, band].max(1) - lo) / bin_m).astype(int), 0, nb - 1)
    val = tri[:, :, move].max(1) if largest else tri[:, :, move].min(1)
    n = b1 - b0 + 1
    idx = np.repeat(b0, n) + (np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n))
    out = np.full(nb, -np.inf if largest else np.inf)
    (np.maximum if largest else np.minimum).at(out, idx, np.repeat(val, n))
    return out


def slide(prev, cur, gap, move, bin_m=0.5):
    """Shift along axis `move` (0 = x, 2 = z) that puts the mesh cur = (V, F) just past the meshes
    prev = [(V, F), ...] (gap apart), compared in bands of the other horizontal axis so that
    concave outlines nest."""
    band = 2 - move
    lo = min(min(V[:, band].min() for V, _ in prev), cur[0][:, band].min())
    hi = max(max(V[:, band].max() for V, _ in prev), cur[0][:, band].max())
    nb = int((hi - lo) / bin_m) + 1
    pmax = np.maximum.reduce([band_extreme(V, F, move, lo, bin_m, nb, True) for V, F in prev])
    cmin = band_extreme(cur[0], cur[1], move, lo, bin_m, nb, False)
    # a band also blocks its two neighbours (walls are not aligned with the bins)
    pmax = np.maximum.reduce([pmax, np.r_[pmax[1:], -np.inf], np.r_[-np.inf, pmax[:-1]]])
    need = pmax - cmin
    need = need[np.isfinite(need)]
    if len(need) == 0:                                    # no band in common: bounding boxes
        return max(V[:, move].max() for V, _ in prev) - cur[0][:, move].min() + gap
    return need.max() + gap


def picture(path, scans, corridors, episodes, lo, hi):
    """Top-down picture: mesh outline (grey), floor points per scan, floor points that are no
    longer navigable in the merged scene (red), corridors (black), episodes (thin lines)."""
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(18, 18 * (hi[2] - lo[2]) / (hi[0] - lo[0]) + 1))
        for s in scans:
            v = s['V'][::7]
            v = v[(v[:, 1] > 0.3) & (v[:, 1] < 2.0)]
            ax.scatter(v[:, 0], v[:, 2], s=0.2, color='0.75')
        for s in scans:
            keep = ~s.get('lost', np.zeros(len(s['pts']), bool))
            ax.scatter(s['pts'][keep, 0], s['pts'][keep, 2], s=1.5, label='%s (%.0f m2)' % (s['scan'], s['area']))
        for s in scans:
            if 'lost' in s:
                ax.scatter(s['pts'][s['lost'], 0], s['pts'][s['lost'], 2], s=3, color='red')
        for c in corridors:
            ax.plot([c['cor'].a[0], c['cor'].b[0]], [c['cor'].a[2], c['cor'].b[2]], 'k-', lw=3)
        for e in episodes:
            ax.plot([e['start_position'][0], e['goals'][0]['position'][0]],
                    [e['start_position'][2], e['goals'][0]['position'][2]], '-', color='0.4', lw=0.5)
        ax.set_aspect('equal'); ax.legend(markerscale=8, fontsize=8); ax.set_xlabel('x (m)'); ax.set_ylabel('z (m)')
        fig.savefig(path, dpi=80, bbox_inches='tight')
        plt.close(fig)
        log('picture: ' + path)
    except Exception as e:
        log('(no picture: %s)' % e)


# ── main ─────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--scenes-dir', required=True, help='folder with <scan>/<scan>.glb (MP3D)')
    ap.add_argument('--scans', default=','.join(MP3D_VAL))
    ap.add_argument('--num', type=int, default=6, help='use the scans with the largest floors')
    ap.add_argument('--cols', type=int, default=3)
    ap.add_argument('--out', required=True)
    ap.add_argument('--name', default='vb01')
    ap.add_argument('--gap', type=float, default=0.4)
    ap.add_argument('--margin', type=float, default=2.5, help='mesh kept around the navigable floor (m)')
    ap.add_argument('--door-width', type=float, default=1.2)
    ap.add_argument('--clearance', type=float, default=0.5)
    ap.add_argument('--max-corridor', type=float, default=20.0)
    ap.add_argument('--episodes', type=int, default=24)
    ap.add_argument('--min-geodesic', type=float, default=30.0)
    ap.add_argument('--min-geodesic-q', type=float, default=None,
                    help='keep only long routes: the route must also be longer than this quantile of the '
                         'routes between random points of two different scans')
    ap.add_argument('--max-reach', type=float, default=90.0,
                    help='a start may be at most this far (m) from the farthest floor point: bounds the 2D map')
    ap.add_argument('--samples', type=int, default=6000)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--no-check', action='store_true', help='go on when a scan lost part of its floor')
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    import habitat_sim
    import open3d as o3d

    # 1. scans: navmesh as the evaluation sees it, main floor, storey mesh at height 0
    scans, nav_settings = [], None
    for scan in a.scans.split(','):
        glb = os.path.join(a.scenes_dir, scan, scan + '.glb')
        sim = open_sim(glb)
        pf = sim.pathfinder
        if nav_settings is None:
            nav_settings = pick_nav_settings(sim)
        pts, clear, floor_y, frac_floor, frac_conn = sample_floor(pf, a.samples, rng)
        area = pf.navigable_area * frac_floor * frac_conn
        sim.close()
        scans.append(dict(scan=scan, glb=glb, pts=pts, clear=clear, floor_y=floor_y, area=area))
        log('%-12s floor at %+.2f m, %5.0f m2 navigable on it (%d points)' % (scan, floor_y, area, len(pts)))
    scans = sorted(scans, key=lambda s: -s['area'])[:a.num]
    log('using:', ', '.join('%s (%.0f m2)' % (s['scan'], s['area']) for s in scans))

    frame_name = None
    for s in scans:
        V, F, C = load_mesh(s['glb'])
        name, score = pick_frame(V, s['pts'])
        # flat floors have few vertices, so the right frame scores well below 1; it must clearly win
        others = max(v for k, v in score.items() if k != name)
        clear = score[name] > 0.5 and score[name] > others + 0.2
        if not clear and frame_name is not None and score[frame_name] > score[name] - 0.05:
            # a storey whose floor lies at height 0 scores about the same upside down (oLBMNvg9in8:
            # zup 0.99, zup_inv 0.98). The scans of one dataset share a frame, so the larger scans
            # before it decide
            log('%-12s frame is ambiguous %s: taking %s from the scans before it' % (s['scan'], score, frame_name))
            name = frame_name
        else:
            assert score[name] > 0.5 and score[name] > others + 0.2, \
                'no frame puts the mesh of %s under its navmesh: %s' % (s['scan'], score)
        assert frame_name in (None, name), 'scans in different frames'
        frame_name = name
        V = V @ FRAMES[name].T
        # height 0 = the floor of the mesh, not of the navmesh: navmesh heights are quantised in
        # steps of 0.2 m (recast cell height), the mesh floor is where the horizontal faces near that
        # height have most of their area
        tri = V[F]
        nrm = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        area = np.linalg.norm(nrm, axis=1) / 2
        cy = tri[:, :, 1].mean(1)
        flat = (np.abs(nrm[:, 1]) > 0.9 * 2 * np.maximum(area, 1e-12)) & (np.abs(cy - s['floor_y']) < 0.45)
        hist, edges = np.histogram(cy[flat], bins=np.arange(s['floor_y'] - 0.45, s['floor_y'] + 0.47, 0.02),
                                   weights=area[flat])
        floor_true = float(edges[int(np.argmax(hist))] + 0.01)
        log('%-12s mesh floor at %+.2f m (navmesh floor %+.2f m)' % (s['scan'], floor_true, s['floor_y']))
        s['floor_y'] = floor_true
        V[:, 1] -= floor_true
        s['pts'] = s['pts'] - [0, floor_true, 0]
        s['nav_y'] = float(np.median(s['pts'][:, 1]))
        # the storey: faces that reach into the slab (a large floor triangle may stick out of it) and
        # lie within --margin of the navigable floor, which drops rooms and outdoor parts the floor
        # does not reach and keeps the building compact
        inside = (V[:, 1] >= SLAB_LO) & (V[:, 1] <= SLAB_HI)
        near, _ = cKDTree(s['pts'][:, [0, 2]]).query(V[:, [0, 2]], k=1)
        V, F, C = keep_faces(V, F, C, inside[F].any(1) & (near <= a.margin)[F].any(1) &
                             ((V[:, 1] >= SLAB_LO - 1.0) & (V[:, 1] <= SLAB_HI + 1.0))[F].all(1))
        s.update(V=V, F=F, C=C)
        log('%-12s frame %s %s, storey mesh %d vertices, %d faces' % (s['scan'], name, score, len(V), len(F)))

    # 2. layout on a grid without overlap of the meshes. First row: each scan slides along x up to
    # its left neighbour. Next rows: a scan is centred under the one above it, kept right of its
    # left neighbour's bounding box, and slides along z up to the row above.
    rows = [scans[i:i + a.cols] for i in range(0, len(scans), a.cols)]
    for r, row in enumerate(rows):
        for c, s in enumerate(row):
            s['grid'] = (r, c)
            V0 = s['V']
            t = np.array([-V0[:, 0].min(), 0.0, -V0[:, 2].min()])
            if r == 0:
                if c > 0:
                    t[0] += slide([(row[c - 1]['V'], row[c - 1]['F'])], (V0 + t, s['F']), a.gap, move=0)
            else:
                above = rows[r - 1][min(c, len(rows[r - 1]) - 1)]['V']
                t[0] = (above[:, 0].min() + above[:, 0].max()) / 2 - (V0[:, 0].min() + V0[:, 0].max()) / 2
                if c > 0:
                    t[0] = max(t[0], row[c - 1]['V'][:, 0].max() + a.gap - V0[:, 0].min())
                t[2] += slide([(q['V'], q['F']) for q in rows[r - 1]], (V0 + t, s['F']), a.gap, move=2)
            s['t'] = t
            s['V'] = V0 + t
            s['pts'] = s['pts'] + t
    lo = np.min([s['V'].min(0) for s in scans], 0)
    hi = np.max([s['V'].max(0) for s in scans], 0)
    log('building extent: %.1f x %.1f m' % (hi[0] - lo[0], hi[2] - lo[2]))

    # 3. connectors between grid neighbours
    all_pts = np.concatenate([s['pts'] for s in scans])
    floor_tree = cKDTree(all_pts[:, [0, 2]])
    corridors = []
    for i, s in enumerate(scans):
        for j, o in enumerate(scans):
            if j <= i or abs(s['grid'][0] - o['grid'][0]) + abs(s['grid'][1] - o['grid'][1]) != 1:
                continue
            A = s['pts'][(s['clear'] >= a.clearance) & (np.abs(s['pts'][:, 1] - s['nav_y']) < 0.1)]
            B = o['pts'][(o['clear'] >= a.clearance) & (np.abs(o['pts'][:, 1] - o['nav_y']) < 0.1)]
            d, k = cKDTree(B[:, [0, 2]]).query(A[:, [0, 2]], k=1)
            ia = int(np.argmin(d))
            pa, pb = A[ia] * [1, 0, 1], B[k[ia]] * [1, 0, 1]      # both mesh floors are at height 0
            if d[ia] > a.max_corridor:
                log('!! no connector %s - %s: closest floor points %.1f m apart' % (s['scan'], o['scan'], d[ia]))
                continue
            cor = Corridor(pa, pb, a.door_width)
            # walls along the part of the corridor that is outside every room
            ss = np.linspace(0, cor.L, max(2, int(cor.L / 0.1)))
            centre = (pa * [1, 0, 1])[None] + ss[:, None] * cor.d[None]
            dist, _ = floor_tree.query(centre[:, [0, 2]], k=1)
            out = dist > 0.45
            wall = (float(ss[out][0]) - 0.1, float(ss[out][-1]) + 0.1) if out.sum() >= 3 else None
            corridors.append(dict(a=s['scan'], b=o['scan'], cor=cor, wall=wall))
            log('connector %s - %s: %.1f m long, walls %s' % (s['scan'], o['scan'], cor.L,
                                                             'none' if wall is None else '%.1f to %.1f m' % wall))
    for s in scans:
        keep = np.ones(len(s['F']), bool)
        for c in corridors:
            keep &= c['cor'].cut(s['V'], s['F'])
        log('%-12s faces removed by the corridors: %d' % (s['scan'], int((~keep).sum())))
        s['V'], s['F'], s['C'] = keep_faces(s['V'], s['F'], s['C'], keep)

    # 4. one mesh, exported in the raw frame of the source scans (so that it loads like one of them)
    parts = [(s['V'], s['F'], s['C']) for s in scans] + [c['cor'].geometry(c['wall']) for c in corridors]
    off, Vs, Fs, Cs = 0, [], [], []
    for V, F, C in parts:
        Vs.append(V); Fs.append(F + off); Cs.append(C)
        off += len(V)
    V, F, C = np.concatenate(Vs), np.concatenate(Fs), np.concatenate(Cs)
    scene_rel = os.path.join('mp3d', a.name, a.name + '.glb')
    glb = os.path.join(a.out, scene_rel)
    os.makedirs(os.path.dirname(glb), exist_ok=True)
    mesh = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(V @ FRAMES[frame_name]),   # R^-1 = R^T
                                     o3d.utility.Vector3iVector(F.astype(np.int32)))
    mesh.vertex_colors = o3d.utility.Vector3dVector(np.clip(C, 0, 1))
    mesh.compute_vertex_normals()
    assert o3d.io.write_triangle_mesh(glb, mesh), 'could not write ' + glb
    log('wrote %s: %d vertices, %d faces, %.0f MB' % (glb, len(V), len(F), os.path.getsize(glb) / 1e6))

    nav = glb[:-4] + '.navmesh'
    if os.path.exists(nav):
        os.remove(nav)
    sim = open_sim(glb, recompute=nav_settings)
    pf = sim.pathfinder
    pf.save_nav_mesh(nav)
    nav_area = float(pf.navigable_area)
    log('navmesh: %.0f m2 navigable, settings %s' % (pf.navigable_area, settings_dict(pf.nav_mesh_settings)))

    # checks: the floor points of every scan are navigable where they were moved to, connectors join
    ok = True
    ref = scans[0]['pts'][int(np.argmax(scans[0]['clear']))]
    for s in scans:
        snapped = np.array([np.asarray(pf.snap_point(p.astype(np.float32)), dtype=np.float64) for p in s['pts']])
        d = snapped - s['pts']
        dist = np.linalg.norm(d, axis=1)
        # same place on the floor plan; the height may differ by a navmesh height step (0.2 m)
        s['lost'] = ~((np.linalg.norm(d[:, [0, 2]], axis=1) < 0.15) & (np.abs(d[:, 1]) < 0.45))   # nan counts as lost
        nav_frac = float((~s['lost']).mean())
        sub = s['pts'][rng.choice(len(s['pts']), size=min(150, len(s['pts'])), replace=False)]
        reach = float(np.mean([math.isfinite(geodesic(pf, ref, p)) for p in sub]))
        s['nav_frac'], s['reach'] = nav_frac, reach
        log('%-12s floor points still navigable: %.1f%%, joined to %s: %.1f%%' % (s['scan'], 100 * nav_frac,
                                                                                    scans[0]['scan'], 100 * reach))
        lostd = d[s['lost'] & np.isfinite(dist)]
        log('             lost points: %d without navmesh nearby, %d moved (median %.2f m sideways, %+.2f m up); '
            'mesh %.0f x %.0f m, floor %.0f x %.0f m, heights of the floor points %.2f..%.2f m' % (
                int((~np.isfinite(dist)).sum()), len(lostd),
                float(np.median(np.linalg.norm(lostd[:, [0, 2]], axis=1))) if len(lostd) else 0.0,
                float(np.median(lostd[:, 1])) if len(lostd) else 0.0,
                np.ptp(s['V'][:, 0]), np.ptp(s['V'][:, 2]), np.ptp(s['pts'][:, 0]), np.ptp(s['pts'][:, 2]),
                s['pts'][:, 1].min(), s['pts'][:, 1].max()))
        ok &= nav_frac > 0.85
    for c in corridors:
        g = geodesic(pf, c['cor'].a, c['cor'].b)
        c['geodesic'] = g
        log('connector %s - %s: path through it %.1f m (straight %.1f m)' % (c['a'], c['b'], g, c['cor'].L))
    picture(os.path.join(a.out, a.name + '_check.png'), scans, corridors, [], lo, hi)
    assert ok or a.no_check, 'the merged scene does not keep the floors of the scans (see %s_check.png)' % a.name

    # 5. episodes: start and goal in different scans, both on the island of `ref`
    def good(s):
        m = (s['clear'] >= 0.3) & (np.abs(s['pts'][:, 1] - s['nav_y']) < 0.3)
        return s['pts'][m]
    pools = [good(s) for s in scans]
    pairs = [(i, j) for i in range(len(scans)) for j in range(len(scans)) if i != j]
    rng.shuffle(pairs)
    if a.min_geodesic_q is not None:
        # how long the routes between two scans are in this building (own random stream, so the
        # episode draws below do not depend on it)
        r2, survey = np.random.default_rng(a.seed + 1000), []
        for _ in range(800):
            i, j = pairs[int(r2.integers(len(pairs)))]
            st = np.asarray(pf.snap_point(pools[i][r2.integers(len(pools[i]))].astype(np.float32)), dtype=np.float64)
            go = np.asarray(pf.snap_point(pools[j][r2.integers(len(pools[j]))].astype(np.float32)), dtype=np.float64)
            if not (np.isfinite(st).all() and np.isfinite(go).all()):
                continue
            g = geodesic(pf, st, go)
            if math.isfinite(g) and math.isfinite(geodesic(pf, ref, st)) and \
                    float(np.max(np.linalg.norm(all_pts[:, [0, 2]] - st[[0, 2]], axis=1))) <= a.max_reach:
                survey.append(g)
        qs = np.quantile(survey, [0, 0.25, 0.5, 0.75, 1])
        thr = float(np.quantile(survey, a.min_geodesic_q))
        log('routes between two scans (%d random pairs): min %.0f, quartiles %.0f / %.0f / %.0f, max %.0f m; '
            'quantile %.2f = %.1f m' % ((len(survey),) + tuple(qs) + (a.min_geodesic_q, thr)))
        a.min_geodesic = max(a.min_geodesic, thr)
        log('episodes need a route of at least %.1f m' % a.min_geodesic)
    episodes, tries = [], 0
    while len(episodes) < a.episodes and tries < 200 * a.episodes:
        i, j = pairs[tries % len(pairs)]
        tries += 1
        st = np.asarray(pf.snap_point(pools[i][rng.integers(len(pools[i]))].astype(np.float32)), dtype=np.float64)
        go = np.asarray(pf.snap_point(pools[j][rng.integers(len(pools[j]))].astype(np.float32)), dtype=np.float64)
        if not (np.isfinite(st).all() and np.isfinite(go).all()):
            continue
        g = geodesic(pf, st, go)
        if not math.isfinite(g) or g < a.min_geodesic or not math.isfinite(geodesic(pf, ref, st)):
            continue
        reach = float(np.max(np.linalg.norm(all_pts[:, [0, 2]] - st[[0, 2]], axis=1)))
        if reach > a.max_reach:
            continue
        yaw = float(rng.uniform(0, 2 * math.pi))
        episodes.append(dict(
            episode_id=str(len(episodes)), scene_id=scene_rel,
            start_position=[float(x) for x in st], start_rotation=[0.0, math.sin(yaw / 2), 0.0, math.cos(yaw / 2)],
            info=dict(geodesic_distance=float(g), euclidean_distance=float(np.linalg.norm(go - st)),
                      start_scan=scans[i]['scan'], goal_scan=scans[j]['scan'],
                      scans_apart=abs(scans[i]['grid'][0] - scans[j]['grid'][0]) + abs(scans[i]['grid'][1] - scans[j]['grid'][1]),
                      map_reach_m=reach),
            goals=[dict(position=[float(x) for x in go], radius=None)], shortest_paths=None, start_room=None))
    sim.close()
    ep_dir = os.path.join(a.out, 'pointnav_' + a.name, 'val')
    os.makedirs(ep_dir, exist_ok=True)
    with gzip.open(os.path.join(ep_dir, 'val.json.gz'), 'wt') as f:
        json.dump(dict(episodes=episodes), f)

    # the agent starts at the centre of its 2D map, so half the map must reach the farthest floor
    # point from any start, plus the 5 m depth range. The planner window stays 24 x 24 m.
    reach = max(e['info']['map_reach_m'] for e in episodes) + 5.5
    k = max(2, math.ceil(2 * reach / 24.0))
    overrides = 'habitat=vbuilding map_size_cm=%d global_downscaling=%d' % (2400 * k, k)
    report = dict(
        name=a.name, glb=glb, navmesh=nav, frame=frame_name, extent_m=[float(hi[0] - lo[0]), float(hi[2] - lo[2])],
        navigable_area_m2=nav_area,
        scans=[dict(scan=s['scan'], grid=list(s['grid']), floor_area_m2=s['area'], floor_y=s['floor_y'],
                    translation=[float(x) for x in s['t']], navigable_after=s['nav_frac'], joined=s['reach'])
               for s in scans],
        connectors=[dict(a=c['a'], b=c['b'], start=c['cor'].a.tolist(), end=c['cor'].b.tolist(),
                         length_m=c['cor'].L, walls=c['wall'], path_m=c['geodesic']) for c in corridors],
        door_width_m=a.door_width, episodes=len(episodes),
        geodesic_m=[min(e['info']['geodesic_distance'] for e in episodes),
                    float(np.median([e['info']['geodesic_distance'] for e in episodes])),
                    max(e['info']['geodesic_distance'] for e in episodes)],
        overrides=overrides)
    with open(os.path.join(a.out, a.name + '_report.json'), 'w') as f:
        json.dump(report, f, indent=1)
    log('%d episodes, geodesic %.0f / %.0f / %.0f m (min / median / max)' % ((len(episodes),) + tuple(report['geodesic_m'])))
    for e in episodes:
        i = e['info']
        log('  ep %2s  %s -> %s  %d apart  geodesic %5.1f m  straight %5.1f m' % (
            e['episode_id'], i['start_scan'], i['goal_scan'], i['scans_apart'], i['geodesic_distance'],
            i['euclidean_distance']))
    log('OVERRIDES: ' + overrides)

    picture(os.path.join(a.out, a.name + '_topdown.png'), scans, corridors, episodes, lo, hi)


if __name__ == '__main__':
    sys.exit(main())
