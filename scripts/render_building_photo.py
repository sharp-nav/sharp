#!/usr/bin/env python3
"""A virtual building seen from above, with the textures of its source scenes.

    python render_building_photo.py --report <name>_report.json --scenes-dir <dir with <scan>/<scan>.glb> --out <stem>

The merged scene of build_virtual_building.py has no textures, so the picture is put together from the source
scenes: each one is rendered by an orthographic camera looking straight down from --cut metres above its floor
(so the ceiling is cut away), kept within --margin of its navigable floor as in the build, and placed with the
translation the build gave it. The corridors that join the scenes are drawn from the report.
Needs a GPU (habitat_sim). Writes <stem>.png, <stem>.pdf and <stem>_<scan>.png.
"""
import argparse
import itertools
import json

import numpy as np


def make_sim(glb, res=(8, 8), ortho_scale=None):
    import habitat_sim
    cfg = habitat_sim.SimulatorConfiguration()
    cfg.scene_id = glb
    cfg.enable_physics = False
    cfg.gpu_device_id = 0
    agent = habitat_sim.agent.AgentConfiguration()
    specs = []
    for uuid, kind in (('rgb', habitat_sim.SensorType.COLOR), ('depth', habitat_sim.SensorType.DEPTH)):
        s = habitat_sim.CameraSensorSpec()
        s.uuid, s.sensor_type, s.resolution = uuid, kind, [int(res[0]), int(res[1])]
        s.position = [0.0, 0.0, 0.0]
        s.orientation = [-np.pi / 2, 0.0, 0.0]            # looking straight down
        if ortho_scale is not None:
            s.sensor_subtype = habitat_sim.SensorSubType.ORTHOGRAPHIC
            s.ortho_scale = float(ortho_scale)
        for k, v in (('near', 0.01), ('far', 50.0)):
            try:
                setattr(s, k, v)
            except Exception as e:                           # older habitat_sim: fixed clip planes
                print('   (sensor %s not set: %s)' % (k, e))
        specs.append(s)
    agent.sensor_specifications = specs
    return habitat_sim.Simulator(habitat_sim.Configuration(cfg, [agent]))


def floor_points(pf, floor_y, rng, n=30000):
    """Random navigable points of the storey at floor_y."""
    pf.seed(int(rng.integers(1 << 30)))
    pts = np.array([pf.get_random_navigable_point() for _ in range(n)], dtype=np.float64)
    pts = pts[np.abs(pts[:, 1] - floor_y) < 0.6]
    assert len(pts) > 200, 'no navmesh at the floor height %.2f' % floor_y
    return pts


def render_scan(glb, floor_y, cut, ppm, margin, seed=0):
    """RGBA picture of one scene from above and its box (x0, x1, z0, z1) in the scene frame; rows grow with z."""
    import habitat_sim
    from scipy.spatial import cKDTree
    rng = np.random.default_rng(seed)
    sim = make_sim(glb)
    assert sim.pathfinder.is_loaded, 'no navmesh for ' + glb
    pts = floor_points(sim.pathfinder, floor_y, rng)
    sim.close()
    x0, z0 = pts[:, [0, 2]].min(0) - margin
    x1, z1 = pts[:, [0, 2]].max(0) + margin
    Wm, Dm = x1 - x0, z1 - z0
    Wp, Hp = int(round(Wm * ppm)), int(round(Dm * ppm))
    cx, cz, cam_y = (x0 + x1) / 2, (z0 + z1) / 2, floor_y + cut
    print('   floor box %.1f x %.1f m -> %d x %d px, camera at y %.2f' % (Wm, Dm, Wp, Hp, cam_y))

    def shoot(k):
        """k: metres of view width per unit of 1 / ortho_scale, which this habitat_sim may define as 1 or 2."""
        sim = make_sim(glb, (Hp, Wp), ortho_scale=k / Wm)
        st = habitat_sim.AgentState()
        st.position = np.array([cx, cam_y, cz], dtype=np.float32)
        sim.get_agent(0).set_state(st, reset_sensors=True)
        obs = sim.get_sensor_observations()
        rgb, dep = np.array(obs['rgb'])[..., :3].copy(), np.array(obs['depth'], dtype=np.float64).copy()
        sim.close()
        return rgb, dep

    def score(dep, k_view, sx, sz):
        """Share of the floor points that fall on a pixel at the depth of the floor, if the image shows
        k_view * Wm metres across and its columns / rows grow with sx * x / sz * z."""
        s = Wp / (k_view * Wm)
        c = np.round((pts[:, 0] - cx) * sx * s + Wp / 2 - 0.5).astype(int)
        r = np.round((pts[:, 2] - cz) * sz * s + Hp / 2 - 0.5).astype(int)
        ok = (c >= 0) & (c < Wp) & (r >= 0) & (r < Hp)
        if ok.mean() < 0.5:
            return 0.0
        d = dep[r[ok], c[ok]]
        d = d[d > 0]
        if len(d) < 100:
            return 0.0
        med = np.median(d)
        return float((np.abs(d - med) < 0.03 * med).sum() / len(pts))

    best = None
    for k in (1.0, 2.0):
        rgb, dep = shoot(k)
        # with ortho_scale = k / Wm the image shows Wm metres if the convention is k, else Wm * (1/k or 2/k)
        for k_view, sx, sz in itertools.product((0.5, 1.0, 2.0), (1, -1), (1, -1)):
            sc = score(dep, k_view, sx, sz)
            print('   ortho k=%g: view %.1f x box, x %+d, z %+d -> floor share %.3f' % (k, k_view, sx, sz, sc))
            if abs(k_view - 1.0) < 1e-9 and (best is None or sc > best[0]):
                best = (sc, k, sx, sz, rgb, dep)
    sc, k, sx, sz, rgb, dep = best
    print('   chosen: ortho_scale = %g / width, x %+d, z %+d, floor share %.3f' % (k, sx, sz, sc))
    if sc < 0.5:
        print('   !! the depth image does not confirm the camera (best share %.2f): check the picture' % sc)
    if sx < 0:
        rgb, dep = rgb[:, ::-1], dep[:, ::-1]
    if sz < 0:
        rgb, dep = rgb[::-1], dep[::-1]
    # keep what lies within the margin of the navigable floor, as the build does, and was hit by the camera
    xs = x0 + (np.arange(Wp) + 0.5) / ppm
    zs = z0 + (np.arange(Hp) + 0.5) / ppm
    gx, gz = np.meshgrid(xs, zs)
    dist, _ = cKDTree(pts[:, [0, 2]]).query(np.c_[gx.ravel(), gz.ravel()], k=1)
    hit = dep > 0 if (dep > 0).any() else rgb.sum(2) > 0
    keep = (dist.reshape(Hp, Wp) <= margin) & hit
    rgba = np.dstack([rgb, np.where(keep, 255, 0).astype(np.uint8)])
    return rgba, (x0, x1, z0, z1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--report', required=True)
    ap.add_argument('--scenes-dir', required=True)
    ap.add_argument('--out', required=True, help='output file without extension')
    ap.add_argument('--cut', type=float, default=2.0, help='camera height above the floor (m)')
    ap.add_argument('--ppm', type=float, default=50.0, help='pixels per metre')
    ap.add_argument('--margin', type=float, default=2.5)
    ap.add_argument('--scale-bar', type=float, default=10.0)
    a = ap.parse_args()
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon

    rep = json.load(open(a.report))
    shots = []
    for s in rep['scans']:
        glb = '%s/%s/%s.glb' % (a.scenes_dir, s['scan'], s['scan'])
        print('%s floor at %+.2f m, translation %s' % (s['scan'], s['floor_y'], np.round(s['translation'], 2)))
        rgba, (x0, x1, z0, z1) = render_scan(glb, s['floor_y'], a.cut, a.ppm, a.margin)
        tx, tz = s['translation'][0], s['translation'][2]
        box = (x0 + tx, x1 + tx, z0 + tz, z1 + tz)
        shots.append((s['scan'], rgba, box))
        plt.imsave('%s_%s.png' % (a.out, s['scan']), rgba)
        np.save('%s_%s_box.npy' % (a.out, s['scan']), np.array(box))

    X0 = min(b[0] for _, _, b in shots); X1 = max(b[1] for _, _, b in shots)
    Z0 = min(b[2] for _, _, b in shots); Z1 = max(b[3] for _, _, b in shots)
    # crop to what is drawn
    lo = [np.inf, np.inf]; hi = [-np.inf, -np.inf]
    for _, rgba, b in shots:
        rr, cc = np.nonzero(rgba[..., 3])
        lo = [min(lo[0], b[0] + cc.min() / a.ppm), min(lo[1], b[2] + rr.min() / a.ppm)]
        hi = [max(hi[0], b[0] + (cc.max() + 1) / a.ppm), max(hi[1], b[2] + (rr.max() + 1) / a.ppm)]
    pad = 0.5
    X0, Z0, X1, Z1 = lo[0] - pad, lo[1] - pad, hi[0] + pad, hi[1] + pad
    dpi = 200
    fig = plt.figure(figsize=((X1 - X0) * a.ppm / dpi, (Z1 - Z0) * a.ppm / dpi), dpi=dpi)
    ax = fig.add_axes([0, 0, 1, 1])
    for _, rgba, b in shots:
        ax.imshow(rgba, extent=[b[0], b[1], b[3], b[2]], interpolation='none', zorder=1)
    w = float(rep.get('door_width_m', 1.2))
    for c in rep['connectors']:
        p, q = np.array(c['start'])[[0, 2]], np.array(c['end'])[[0, 2]]
        d = (q - p) / np.linalg.norm(q - p)
        nrm = np.array([-d[1], d[0]])
        ax.add_patch(Polygon([p + nrm * w / 2, q + nrm * w / 2, q - nrm * w / 2, p - nrm * w / 2], closed=True,
                             fc='#b3b3b3', ec='none', zorder=2))
        if c.get('walls'):
            s0, s1 = c['walls']
            for sgn in (1, -1):
                e0, e1 = p + d * s0 + sgn * nrm * w / 2, p + d * s1 + sgn * nrm * w / 2
                ax.plot([e0[0], e1[0]], [e0[1], e1[1]], color='#3a3936', lw=1.2, solid_capstyle='butt', zorder=3)
    if a.scale_bar > 0:
        xb, zb = X1 - 1.0, Z1 - 1.0
        ax.plot([xb - a.scale_bar, xb], [zb, zb], color='#0b0b0b', lw=2.0, solid_capstyle='butt', zorder=4)
        ax.text(xb - a.scale_bar / 2, zb - 0.4, '%g m' % a.scale_bar, ha='center', va='bottom', fontsize=9,
                color='#0b0b0b', zorder=4)
    ax.set_xlim(X0, X1); ax.set_ylim(Z1, Z0); ax.axis('off')
    fig.savefig(a.out + '.png', dpi=dpi, facecolor='white')
    fig.savefig(a.out + '.pdf', dpi=dpi, facecolor='white')
    print('picture -> %s.png (%.1f x %.1f m)' % (a.out, X1 - X0, Z1 - Z0))


if __name__ == '__main__':
    main()
