"""Free space of a hovering agent, computed from the scene mesh.

A drone flying at height h above the floor occupies the slab
[h - half_height, h + half_height]. Every triangle of the scene mesh that
crosses the slab is an obstacle. The slab is rasterised on a grid over the
floor plane, the obstacles are grown by the agent radius, and the result
replaces the navmesh for a hovering agent: a collision check for the
simulator's move filter, geodesic distances by fast marching, and the choice
of the goal view point nearest the start.

Habitat loads HM3D meshes with a z-up to y-up rotation; the loader applies
the same rotation so that grid coordinates are habitat world coordinates
(x, z over the floor, y up). Grids are cached as .npz files keyed by scene,
floor height, flight height, slab half-height and radius.

    python sharp/drone_space.py --scene <scene.basis.glb> --floor_y 0.1 \
        --heights 1.2,1.4,1.6 --out $SHARP_RUNS/drone_grids
    python sharp/drone_space.py --scene <scene.basis.glb> --floor_y 0.1 --check
"""
from __future__ import annotations

import argparse
import math
import os
import time

import numpy as np

RES_M = 0.05           # grid cell over the floor plane
HALF_HEIGHT_M = 0.15   # the drone body spans h +- this
RADIUS_M = 0.18        # same as the ground robot, so only the height changes
POINTS_PER_M2 = 10000  # surface samples per square metre (1 cm spacing)
# a cell belongs to this floor when the mesh has a surface below the body slab,
# from this far under the floor height (the navmesh sits up to one 20 cm cell
# above the mesh floor) up to the bottom of the slab: the floor itself, or the
# furniture standing on it, which an unscanned floor under a bed does not show
SUPPORT_BELOW_M = 0.45
SUPPORT_CLOSE_M = 0.30  # holes in the scanned surfaces up to this size still count

# habitat loads the HM3D stage with up=+z, front=+y of the file: (x, y, z)_file -> (x, z, -y)_habitat
_FILE_TO_HABITAT = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], dtype=np.float64)


def load_scene_mesh(path: str):
    """Vertices (N,3) in habitat world coordinates and faces (M,3) of a scene mesh."""
    import open3d as o3d
    m = o3d.io.read_triangle_mesh(path, enable_post_processing=False, print_progress=False)
    V = np.asarray(m.vertices, dtype=np.float64) @ _FILE_TO_HABITAT.T
    F = np.asarray(m.triangles, dtype=np.int64)
    if len(F) == 0:
        raise RuntimeError(f'no triangles in {path}')
    return V, F


def slab_points(V: np.ndarray, F: np.ndarray, y_lo: float, y_hi: float,
                density: float = POINTS_PER_M2, seed: int = 0) -> np.ndarray:
    """Surface samples of every triangle that crosses the slab, kept when inside it."""
    tri = V[F]                                    # (M,3,3)
    ty = tri[:, :, 1]
    cross = (ty.max(1) >= y_lo) & (ty.min(1) <= y_hi)
    tri = tri[cross]
    if len(tri) == 0:
        return np.zeros((0, 3))
    a, b, c = tri[:, 0], tri[:, 1], tri[:, 2]
    area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    n = np.maximum(1, np.ceil(area * density)).astype(np.int64)
    rng = np.random.default_rng(seed)
    idx = np.repeat(np.arange(len(tri)), n)
    r1 = np.sqrt(rng.random(len(idx)))
    r2 = rng.random(len(idx))
    P = (1 - r1)[:, None] * a[idx] + (r1 * (1 - r2))[:, None] * b[idx] + (r1 * r2)[:, None] * c[idx]
    # the vertices themselves, so a triangle smaller than a sample still counts
    P = np.concatenate([P, tri.reshape(-1, 3)], axis=0)
    keep = (P[:, 1] >= y_lo) & (P[:, 1] <= y_hi)
    return P[keep]


class DroneGrid:
    """Occupancy of a height slab over the floor plane, with the derived free space.

    Arrays are indexed [ix, iz] with x = origin[0] + ix * res, z = origin[1] + iz * res.
    """

    def __init__(self, occ: np.ndarray, support: np.ndarray, origin, res: float, radius: float,
                 y_lo: float, y_hi: float, floor_y: float, height: float):
        from scipy import ndimage
        self.occ = occ.astype(bool)
        self.support = support.astype(bool)
        self.origin = np.asarray(origin, dtype=np.float64)
        self.res = float(res)
        self.radius = float(radius)
        self.y_lo, self.y_hi = float(y_lo), float(y_hi)
        self.floor_y, self.height = float(floor_y), float(height)
        # a cell is free when it has floor below and its centre is farther than
        # the radius from every obstacle cell
        dist = ndimage.distance_transform_edt(~self.occ) * self.res
        self.clearance = dist
        self.free = (dist > self.radius) & self.support

    # -- construction ------------------------------------------------------------
    @staticmethod
    def _frame(V, radius, res, bounds=None):
        if bounds is None:
            lo, hi = V.min(0), V.max(0)
        else:
            lo, hi = np.asarray(bounds[0]), np.asarray(bounds[1])
        pad = radius + 2 * res
        origin = np.array([lo[0] - pad, lo[2] - pad])
        nx = int(math.ceil((hi[0] + pad - origin[0]) / res)) + 1
        nz = int(math.ceil((hi[2] + pad - origin[1]) / res)) + 1
        return origin, (nx, nz)

    @staticmethod
    def _rasterise(P, origin, shape, res):
        occ = np.zeros(shape, dtype=bool)
        if len(P):
            ix = np.floor((P[:, 0] - origin[0]) / res).astype(np.int64)
            iz = np.floor((P[:, 2] - origin[1]) / res).astype(np.int64)
            ok = (ix >= 0) & (ix < shape[0]) & (iz >= 0) & (iz < shape[1])
            occ[ix[ok], iz[ok]] = True
        return occ

    @classmethod
    def from_mesh(cls, V, F, floor_y: float, height: float, body=(-HALF_HEIGHT_M, HALF_HEIGHT_M),
                  radius: float = RADIUS_M, res: float = RES_M, bounds=None):
        """Grid of an agent whose body spans [height + body[0], height + body[1]] above the floor."""
        from scipy import ndimage
        y_lo, y_hi = floor_y + height + body[0], floor_y + height + body[1]
        origin, shape = cls._frame(V, radius, res, bounds)
        occ = cls._rasterise(slab_points(V, F, y_lo, y_hi), origin, shape, res)
        floor = cls._rasterise(slab_points(V, F, floor_y - SUPPORT_BELOW_M, y_lo), origin, shape, res)
        k = int(round(SUPPORT_CLOSE_M / res))
        support = ndimage.binary_closing(floor, structure=np.ones((k, k), dtype=bool), border_value=0)
        support |= floor
        return cls(occ, support, origin, res, radius, y_lo, y_hi, floor_y, height)

    @staticmethod
    def cache_path(root: str, scene: str, floor_y: float, height: float,
                   body=(-HALF_HEIGHT_M, HALF_HEIGHT_M), radius: float = RADIUS_M) -> str:
        name = os.path.basename(scene).split('.')[0]
        return os.path.join(root, name, f'floor{floor_y:+.2f}_h{height:.2f}_body{body[0]:+.2f}{body[1]:+.2f}_r{radius:.2f}.npz')

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        np.savez_compressed(path, occ=np.packbits(self.occ, axis=None), support=np.packbits(self.support, axis=None),
                            shape=np.array(self.occ.shape), origin=self.origin, res=self.res, radius=self.radius,
                            y=np.array([self.y_lo, self.y_hi, self.floor_y, self.height]))

    @classmethod
    def load(cls, path: str) -> 'DroneGrid':
        d = np.load(path)
        shape = tuple(int(s) for s in d['shape'])
        n = shape[0] * shape[1]
        occ = np.unpackbits(d['occ'])[:n].reshape(shape).astype(bool)
        support = np.unpackbits(d['support'])[:n].reshape(shape).astype(bool)
        y = d['y']
        return cls(occ, support, d['origin'], float(d['res']), float(d['radius']), y[0], y[1], y[2], y[3])

    @classmethod
    def for_scene(cls, scene_path: str, floor_y: float, height: float, cache_root: str,
                  body=(-HALF_HEIGHT_M, HALF_HEIGHT_M), radius: float = RADIUS_M) -> 'DroneGrid':
        """The cached grid of a scene at a flight height, computed on first use."""
        floor_y = round(float(floor_y), 2)
        p = cls.cache_path(cache_root, scene_path, floor_y, height, body, radius)
        if os.path.isfile(p):
            return cls.load(p)
        V, F = load_scene_mesh(scene_path)
        g = cls.from_mesh(V, F, floor_y, height, body, radius)
        g.save(p)
        return g

    # -- queries -------------------------------------------------------------------
    def cell(self, x: float, z: float):
        ix = int(math.floor((x - self.origin[0]) / self.res))
        iz = int(math.floor((z - self.origin[1]) / self.res))
        return ix, iz

    def inside(self, ix: int, iz: int) -> bool:
        return 0 <= ix < self.occ.shape[0] and 0 <= iz < self.occ.shape[1]

    def is_free(self, x: float, z: float) -> bool:
        ix, iz = self.cell(x, z)
        return self.inside(ix, iz) and bool(self.free[ix, iz])

    def nearest_free(self, x: float, z: float, max_m: float):
        """Centre of the nearest free cell within max_m, or None."""
        ix, iz = self.cell(x, z)
        r = int(math.ceil(max_m / self.res))
        best, best_d = None, max_m
        for dx in range(-r, r + 1):
            for dz in range(-r, r + 1):
                jx, jz = ix + dx, iz + dz
                if self.inside(jx, jz) and self.free[jx, jz]:
                    cx = self.origin[0] + (jx + 0.5) * self.res
                    cz = self.origin[1] + (jz + 0.5) * self.res
                    d = math.hypot(cx - x, cz - z)
                    if d <= best_d:
                        best, best_d = (cx, cz), d
        return best

    def fmm(self, x: float, z: float) -> np.ndarray:
        """Geodesic distance (m) from the free cell at (x, z) to every free cell, inf elsewhere."""
        import skfmm
        ix, iz = self.cell(x, z)
        if not (self.inside(ix, iz) and self.free[ix, iz]):
            p = self.nearest_free(x, z, 3 * self.radius)
            if p is None:
                return np.full(self.occ.shape, np.inf)
            ix, iz = self.cell(*p)
        phi = np.ma.MaskedArray(np.ones(self.occ.shape), mask=~self.free)
        phi[ix, iz] = 0.0
        return skfmm.distance(phi, dx=self.res).filled(np.inf)

    def dist_at(self, field: np.ndarray, x: float, z: float) -> float:
        ix, iz = self.cell(x, z)
        if not self.inside(ix, iz):
            return float('inf')
        if np.isfinite(field[ix, iz]):
            return float(field[ix, iz])
        # a point just inside the eroded margin reads the nearest finite cell
        p = self.nearest_free(x, z, 3 * self.radius)
        if p is None:
            return float('inf')
        jx, jz = self.cell(*p)
        return float(field[jx, jz]) + math.hypot(p[0] - x, p[1] - z)

    def geodesic(self, a, b) -> float:
        """Geodesic distance between two world points (x, y, z); inf when disconnected."""
        return self.dist_at(self.fmm(a[0], a[2]), b[0], b[2])

    def trace_path(self, field: np.ndarray, x: float, z: float, max_cells: int = 20000):
        """Cells from (x, z) down the distance field to its source, as world (x, z) centres."""
        ix, iz = self.cell(x, z)
        if not (self.inside(ix, iz) and np.isfinite(field[ix, iz])):
            p = self.nearest_free(x, z, 3 * self.radius)
            if p is None:
                return []
            ix, iz = self.cell(*p)
        out = []
        for _ in range(max_cells):
            out.append((self.origin[0] + (ix + 0.5) * self.res, self.origin[1] + (iz + 0.5) * self.res))
            best, bd = None, field[ix, iz]
            for dx in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    jx, jz = ix + dx, iz + dz
                    if (dx or dz) and self.inside(jx, jz) and field[jx, jz] < bd:
                        best, bd = (jx, jz), field[jx, jz]
            if best is None:
                break
            ix, iz = best
        return out

    def sample_in_range(self, field: np.ndarray, lo_m: float, hi_m: float, rng):
        """A random free cell whose distance in the field lies in [lo_m, hi_m]; None when there is none."""
        ok = np.argwhere(self.free & np.isfinite(field) & (field >= lo_m) & (field <= hi_m))
        if len(ok) == 0:
            return None
        ix, iz = ok[rng.integers(len(ok))]
        return (self.origin[0] + (ix + 0.5) * self.res, self.origin[1] + (iz + 0.5) * self.res)

    def free_area_m2(self) -> float:
        return float(self.free.sum()) * self.res ** 2


def check_against_navmesh(V, F, navmesh_path: str, floor_y: float):
    """Compare the slab of a ground robot with habitat's navmesh on one floor."""
    import habitat_sim
    pf = habitat_sim.PathFinder()
    pf.load_nav_mesh(navmesh_path)
    nv = np.asarray(pf.build_navmesh_vertices())
    from scipy.spatial import cKDTree
    d, _ = cKDTree(V).query(nv[::20])
    print(f'navmesh vertices to nearest mesh vertex: median {np.median(d):.3f} m, p90 {np.percentile(d, 90):.3f} m')
    # ground robot: obstacles between 25 cm and 89 cm above the floor, radius 0.18
    g = DroneGrid.from_mesh(V, F, floor_y, 0.88, body=(-0.63, 0.01))
    nav = np.zeros(g.occ.shape, dtype=bool)
    xs = g.origin[0] + (np.arange(g.occ.shape[0]) + 0.5) * g.res
    zs = g.origin[1] + (np.arange(g.occ.shape[1]) + 0.5) * g.res
    for i, x in enumerate(xs):
        for j, z in enumerate(zs):
            nav[i, j] = pf.is_navigable([float(x), float(floor_y), float(z)], 0.3)
    both = (nav & g.free).sum()
    print(f'floor {floor_y:+.2f}: navmesh {nav.sum() * g.res ** 2:.1f} m2, slab free {g.free_area_m2():.1f} m2, '
          f'IoU {both / max(1, (nav | g.free).sum()):.3f}, navmesh cells also free in the slab {both / max(1, nav.sum()):.3f}')
    return g, nav


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--scene', required=True, help='scene mesh (.glb)')
    ap.add_argument('--floor_y', type=float, required=True, help='floor height of the episode (habitat y, m)')
    ap.add_argument('--heights', default='1.2,1.4,1.6')
    ap.add_argument('--body', default=f'{-HALF_HEIGHT_M},{HALF_HEIGHT_M}',
                    help='vertical extent of the body around the flight height, m')
    ap.add_argument('--radius', type=float, default=RADIUS_M)
    ap.add_argument('--out', default=f"{os.environ.get('SHARP_RUNS', 'runs')}/drone_grids")
    ap.add_argument('--check', action='store_true', help='compare the ground band with the shipped navmesh')
    ap.add_argument('--png', action='store_true', help='write a picture of every grid next to the npz')
    a = ap.parse_args()
    t = time.time()
    V, F = load_scene_mesh(a.scene)
    print(f'{os.path.basename(a.scene)}: {len(V)} vertices, {len(F)} faces, {time.time() - t:.1f} s')
    if a.check:
        g, nav = check_against_navmesh(V, F, a.scene.replace('.basis.glb', '.basis.navmesh'), a.floor_y)
        if a.png:
            import imageio
            img = np.zeros(g.occ.shape + (3,), dtype=np.uint8)
            img[nav] = (0, 120, 255)
            img[g.free] = (0, 200, 0)
            img[nav & g.free] = (230, 230, 230)
            img[g.occ] = (0, 0, 0)
            p = os.path.join(a.out, os.path.basename(a.scene).split('.')[0], f'check_floor{a.floor_y:+.2f}.png')
            os.makedirs(os.path.dirname(p), exist_ok=True)
            imageio.imwrite(p, np.rot90(img))
            print('wrote', p)
    body = tuple(float(x) for x in a.body.split(','))
    for h in [float(x) for x in a.heights.split(',')]:
        t = time.time()
        g = DroneGrid.from_mesh(V, F, a.floor_y, h, body, a.radius)
        p = DroneGrid.cache_path(a.out, a.scene, round(a.floor_y, 2), h, body, a.radius)
        g.save(p)
        print(f'height {h:.2f}: free {g.free_area_m2():.1f} m2, occupied cells {int(g.occ.sum())}, '
              f'{time.time() - t:.1f} s -> {p}')
        if a.png:
            import imageio
            img = np.full(g.occ.shape + (3,), 255, dtype=np.uint8)
            img[~g.free] = (180, 180, 180)
            img[g.occ] = (0, 0, 0)
            imageio.imwrite(p.replace('.npz', '.png'), np.rot90(img))


if __name__ == '__main__':
    main()
