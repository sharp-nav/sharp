"""MAP-ADAPT (Zheng et al., ECCV 2024) as the 3D map of the navigation agent.

The original C++ integrator (voxblox TSDF with semantic and geometric
subvoxels) is called through the ``mapadapt_py`` binding, one frame per step,
with the same world-frame points our own grid receives. After every frame its
voxels are projected onto ``global_map_2D`` with the rules of our grid: a
voxel is in the obstacle band when the 20 cm cell that contains it has its
centre inside the band, and footprints are painted at 5 cm.

A TSDF voxel stores a signed distance to the closest surface, not a hit
count. Our grid marks a cell as an obstacle when a depth point fell in it, and
the TSDF counterpart is a voxel the surface passes through, so a voxel is an
obstacle when it was observed and |distance| <= half its size. Voxels in front
of or behind the surface inside the truncation band are not obstacles. Every
observed voxel, at any height, marks its footprint as explored. At every base voxel the level
read is the one the MAP-ADAPT mesher reads, the finest level whose child
array holds an observed voxel.

With an object goal the semantic channels (4 + class) are painted from the
same surface voxels: a voxel carries the class of its most likely label, the
one the MAP-ADAPT mesher colours it with, and paints its footprint on that
class's channel when its 20 cm cell is in the obstacle band, or at any height
for the classes our grid also projects from every height (potted plant, tv).

Memory, recorded after every frame:
  a  bytes by the MAP-ADAPT formula (their server's memory report),
  b  every voxel held in memory at the per-voxel price of our map,
  c  only the observed voxels (weight > 0) at the per-voxel price of our map.
``byte_size()`` returns b, so the episode tracker of the environment logs b.

With a budget (the admission guard on), the budget bounds a, the byte count of
MAP-ADAPT itself, and a frame that would take a above it is refused as a whole:
the binding restores the map it had before the frame. MAP-ADAPT has no budget
of its own; this guard is ours. With an object goal and the goal-class rule
of our grid (protect_goal_class_admit), a refused frame is integrated again
with its goal-class points alone, which are kept if they fit, so a detected
target can still enter a full map.
"""

from __future__ import annotations

import os
import sys

import numpy as np
import torch

# Per-voxel price of our map: feature vector, RGB sum and hash-set key (see
# GlobalSparseGrid.new_voxel_bytes).
OUR_VOXEL_BYTES = 688

# Our Mask R-CNN classes (constants.map_category_names) to MAP-ADAPT quality
# levels, following their allocation 1 on HSSD: chair and couch fine, potted
# plant and tv middle, bed, toilet and background coarse. Fireplace, bathtub and
# mirror have no HSSD class and take the level of the closest one (coarse).
# Label 1 is background; our class k is label k + 2.
N_OUR_CLASSES = 9                  # Mask R-CNN classes passed to MAP-ADAPT, labels 2..10
FINE_CLASSES = (0, 1)              # chair, sofa
COARSE_CLASSES = (3, 4, 6, 7, 8)   # bed, toilet, fireplace, bathtub, mirror
BACKGROUND_LABEL = 1


def change_of_curvature(query: np.ndarray, cloud: np.ndarray,
                        radius: float) -> np.ndarray:
    """Change of curvature of the MAP-ADAPT paper at every query point,
    lambda_min / (l1 + l2 + l3) of the covariance of the cloud points within
    ``radius``; -1 where fewer than 3 neighbours exist."""
    from scipy.spatial import cKDTree
    geo = np.full(len(query), -1.0, dtype=np.float32)
    if len(cloud) < 3 or len(query) == 0:
        return geo
    neigh = cKDTree(cloud).query_ball_point(query, radius)
    lens = np.fromiter((len(n) for n in neigh), dtype=np.int64, count=len(neigh))
    keep = np.nonzero(lens >= 3)[0]
    if len(keep) == 0:
        return geo
    lens = lens[keep]
    flat = np.concatenate([np.asarray(neigh[i], dtype=np.int64) for i in keep])
    p = cloud[flat].astype(np.float64)
    starts = np.concatenate([[0], np.cumsum(lens)[:-1]])
    s1 = np.add.reduceat(p, starts, axis=0)
    s2 = np.add.reduceat(p[:, :, None] * p[:, None, :], starts, axis=0)
    mean = s1 / lens[:, None]
    cov = s2 / lens[:, None, None] - mean[:, :, None] * mean[:, None, :]
    ev = np.linalg.eigvalsh(cov)
    tot = ev.sum(1)
    ok = tot > 0
    geo[keep[ok]] = (np.clip(ev[ok, 0], 0, None) / tot[ok]).astype(np.float32)
    return geo


def change_of_curvature_torch(query: np.ndarray, cloud: np.ndarray,
                              radius: float, device: str = 'cuda',
                              chunk: int = 256) -> np.ndarray:
    """Same quantity as ``change_of_curvature``, on the GPU. Queries are taken
    in spatially compact chunks, each against the cloud points inside its
    bounding box grown by the radius. Moments are summed in coordinates
    relative to the query point, so float32 keeps the precision of a 10 cm
    neighbourhood."""
    geo = np.full(len(query), -1.0, dtype=np.float32)
    if len(cloud) < 3 or len(query) == 0:
        return geo
    # Spatially compact chunks: visit the queries sorted by the cell of side
    # 2 * radius they fall in, so each chunk's bounding box stays small.
    cell = np.floor(query / (2.0 * radius)).astype(np.int64)
    order = np.lexsort((cell[:, 2], cell[:, 1], cell[:, 0]))
    q_all = torch.as_tensor(query[order], dtype=torch.float32, device=device)
    c_all = torch.as_tensor(cloud, dtype=torch.float32, device=device)
    r2 = radius * radius
    covs = torch.zeros((len(query), 3, 3), device=device)
    counts = torch.zeros(len(query), device=device)
    for s in range(0, len(query), chunk):
        q = q_all[s:s + chunk]
        lo = q.min(0).values - radius
        hi = q.max(0).values + radius
        c = c_all[((c_all >= lo) & (c_all <= hi)).all(1)]
        if len(c) == 0:
            continue
        d = c[None, :, :] - q[:, None, :]                  # (Q, M, 3)
        m = ((d * d).sum(-1) <= r2).to(d.dtype)             # (Q, M)
        n = m.sum(1)                                        # (Q,)
        md = m[:, :, None] * d
        mean = md.sum(1) / n.clamp(min=1)[:, None]
        s2 = torch.bmm(md.transpose(1, 2), d) / n.clamp(min=1)[:, None, None]
        covs[s:s + chunk] = s2 - mean[:, :, None] * mean[:, None, :]
        counts[s:s + chunk] = n
    covs = covs.cpu().numpy().astype(np.float64)
    counts = counts.cpu().numpy()
    ev = np.linalg.eigvalsh(covs)
    tot = ev.sum(1)
    ok = (counts >= 3) & (tot > 0)
    out = np.full(len(query), -1.0, dtype=np.float32)
    out[ok] = (np.clip(ev[ok, 0], 0, None) / tot[ok]).astype(np.float32)
    geo[order] = out
    return geo


def frame_curvature(depth_cm: np.ndarray, hfov_deg: float, ds: int,
                    min_cm: float, max_cm: float,
                    radius_cm: float = 10.0) -> np.ndarray:
    """Change of curvature for the pixels the map receives.

    MAP-ADAPT computes it on the full-resolution frame, at every second pixel,
    with the neighbours taken from that stride-2 cloud (this reproduces the
    curvature images shipped with their demo data). The map receives the
    pixels (ds//2 :: ds); for even ds these lie on the stride-2 grid, so the
    value is read there. Returns (H//ds, W//ds), -1 where not defined."""
    h, w = depth_cm.shape
    f = (w / 2.0) / np.tan(np.deg2rad(hfov_deg / 2.0))
    cx, cy = (w - 1) / 2.0, (h - 1) / 2.0
    v, u = np.mgrid[0:h:2, 0:w:2]
    d = depth_cm[::2, ::2].astype(np.float64)
    valid = (d >= min_cm) & (d <= max_cm)
    xyz = np.stack([(u - cx) * d / f, (v - cy) * d / f, d], -1)
    cloud = xyz[valid]
    rows = np.arange(ds // 2, h, ds)
    cols = np.arange(ds // 2, w, ds)
    out = np.full((len(rows), len(cols)), -1.0, dtype=np.float32)
    if ds % 2 != 0:
        raise ValueError('frame_curvature needs an even downscaling factor')
    r2, c2 = rows // 2, cols // 2
    qv = valid[np.ix_(r2, c2)]
    q = xyz[np.ix_(r2, c2)][qv]
    if torch.cuda.is_available():
        out[qv] = change_of_curvature_torch(q, cloud, radius_cm)
    else:
        out[qv] = change_of_curvature(q, cloud, radius_cm)
    return out


def _load_binding():
    # This build exports the most likely label of every voxel and counts label
    # bytes as the MAP-ADAPT server does (third_party/mapadapt/binding).
    # MAPADAPT_PY_DIR points at the folder that holds the built module.
    path = os.environ.get('MAPADAPT_PY_DIR')
    if not path:
        raise RuntimeError('mapper=mapadapt needs the MAP-ADAPT binding: build it '
                           '(third_party/mapadapt/README.md) and set MAPADAPT_PY_DIR '
                           'to the folder that holds mapadapt_py')
    if path not in sys.path:
        sys.path.insert(0, path)
    import mapadapt_py
    return mapadapt_py


class MapAdaptMapper:
    def __init__(self, args, map_size_cm: int, map_resolution: int) -> None:
        m = _load_binding()
        self.voxel_size_m = float(getattr(args, 'mapadapt_voxel_size_m', 0.20))
        self.ratio_middle = int(getattr(args, 'mapadapt_ratio_middle', 2))
        self.ratio_small = int(getattr(args, 'mapadapt_ratio_small', 4))
        self.mode = str(getattr(args, 'mapadapt_mode', 'geo_semantic'))
        # What a pixel without a Mask R-CNN detection tells MAP-ADAPT:
        # 'background' (label 1 with probability 1) or 'none' (label 0, which
        # MAP-ADAPT skips in its semantic update; the geometry is still fused).
        self.undetected = str(getattr(args, 'mapadapt_undetected', 'auto'))
        if self.undetected == 'auto':
            point_goal = str(getattr(args, 'goal_mode', 'semantic')) == 'point'
            self.undetected = 'background' if point_goal else 'none'
        if self.undetected not in ('background', 'none'):
            raise ValueError(f'mapadapt_undetected={self.undetected!r}')
        self.adaptive = bool(getattr(args, 'mapadapt_adaptive', True))
        self.min_weight = 1e-4
        self.surface_k = 0.5
        self._m = m.MapAdapt(
            voxel_size=self.voxel_size_m,
            voxels_per_side=int(getattr(args, 'mapadapt_voxels_per_side', 16)),
            truncation_distance=float(getattr(args, 'mapadapt_truncation_m', 0.20)),
            adaptive_mapping=self.adaptive,
            ratio_middle=self.ratio_middle,
            ratio_small=self.ratio_small,
            small_semantic=[c + 2 for c in FINE_CLASSES],
            large_semantic=[BACKGROUND_LABEL] + [c + 2 for c in COARSE_CLASSES],
            geo_thresholds=[0.05, 0.1],
            method='fast',
            integrator_threads=int(getattr(args, 'mapadapt_threads', 1)),
        )
        self.map_size_cm = map_size_cm
        self.res = map_resolution
        self.H = self.W = int(map_size_cm // map_resolution)
        self._obst = np.zeros((self.H, self.W), dtype=np.uint8)
        self._expl = np.zeros((self.H, self.W), dtype=np.uint8)
        self._sem = None   # (classes, H, W), allocated on the first semantic paint
        self.history = {'a': [], 'b': [], 'c': [], 'n_allocated': [],
                        'n_observed': [], 'refused': [], 'goal_admitted': []}
        self._last_b = 0

    # ------------------------------------------------------------------
    def reset(self) -> None:
        self._m.reset()
        self._obst[:] = 0
        self._expl[:] = 0
        if self._sem is not None:
            self._sem[:] = 0
        for v in self.history.values():
            v.clear()
        self._last_b = 0

    def byte_size(self) -> int:
        return self._last_b

    # ------------------------------------------------------------------
    @staticmethod
    def encode_semantics(sem: np.ndarray, undetected: str = 'background'
                         ) -> tuple[np.ndarray, np.ndarray]:
        """Top-4 labels and probabilities packed as MAP-ADAPT expects them.

        sem: (N, C) per-point class scores from Mask R-CNN (0 where no
        detection). A detected point gets its class with the detection score,
        and background with the rest when that is at least 0.1. Any other
        point is background with probability 1 (undetected='background') or
        carries no semantic information, label 0 (undetected='none').
        """
        n = sem.shape[0]
        n_cls = min(sem.shape[1], N_OUR_CLASSES)
        best = sem[:, :n_cls].argmax(1) if n_cls > 0 else np.zeros(n, int)
        score = sem[np.arange(n), best] if n_cls > 0 else np.zeros(n)
        det = score >= 0.1
        none = undetected == 'none'
        lab0 = np.where(det, best + 2, 0 if none else BACKGROUND_LABEL).astype(np.uint32)
        p0 = np.where(det, score, 0.0 if none else 1.0)
        # MAP-ADAPT keeps only labels above 0.1 (and its Bayesian update
        # rejects any listed label under 0.09), so background is listed second
        # only when the detection leaves at least 0.1 for it.
        second = det & (1.0 - score >= 0.1)
        lab1 = np.where(second, BACKGROUND_LABEL, 0).astype(np.uint32)
        p1 = np.where(second, 1.0 - score, 0.0)
        to_u8 = lambda p: np.clip(np.round(p * 255.0), 0, 255).astype(np.uint32)
        labels = lab0 | (lab1 << 8)
        probs = to_u8(p0) | (to_u8(p1) << 8)
        return labels, probs

    def integrate(self, world_xyz_cm: np.ndarray, camera_xyz_cm: np.ndarray,
                  rgb: np.ndarray, sem: np.ndarray, geo: np.ndarray,
                  budget_bytes: float = 0.0,
                  goal_mask: np.ndarray | None = None) -> bool:
        """One frame. world_xyz_cm (N,3), camera_xyz_cm (3,), rgb (N,3) in
        [0,1], sem (N,C), geo (N,) with -1 where it was not computed.
        budget_bytes > 0 bounds the MAP-ADAPT byte count; returns False when
        the frame was refused. goal_mask (N,) marks the goal-class points; a
        refused frame is integrated again with those points alone, and they
        stay in the map if the count still fits the budget.

        The integrator takes points in the camera frame and the camera pose.
        We pass the points relative to the camera position with an identity
        rotation, which gives the same rays as the full pose."""
        cam_m = camera_xyz_cm.astype(np.float32) / 100.0
        pts_c = world_xyz_cm.astype(np.float32) / 100.0 - cam_m[None]
        T = np.eye(4, dtype=np.float32)
        T[:3, 3] = cam_m
        cols = np.clip(rgb * 255.0, 0, 255).astype(np.uint8)
        labels, probs = self.encode_semantics(sem, self.undetected)
        geo = geo.astype(np.float32)
        admitted = self._m.integrate(pts_c, T, cols, geo,
                                     labels, probs, self.mode, float(budget_bytes))
        goal_admitted = False
        if (not admitted and budget_bytes > 0 and goal_mask is not None
                and goal_mask.any()):
            g = np.ascontiguousarray(goal_mask)
            goal_admitted = self._m.integrate(
                np.ascontiguousarray(pts_c[g]), T, np.ascontiguousarray(cols[g]),
                np.ascontiguousarray(geo[g]), np.ascontiguousarray(labels[g]),
                np.ascontiguousarray(probs[g]), self.mode, float(budget_bytes))
        mem = self._m.memory(self.min_weight)
        a = int(mem['bytes_mapadapt'])
        b = OUR_VOXEL_BYTES * int(mem['n_allocated'])
        c = OUR_VOXEL_BYTES * int(mem['n_observed'])
        self.history['a'].append(a)
        self.history['b'].append(b)
        self.history['c'].append(c)
        self.history['n_allocated'].append(int(mem['n_allocated']))
        self.history['n_observed'].append(int(mem['n_observed']))
        self.history['refused'].append(int(not admitted))
        self.history['goal_admitted'].append(int(goal_admitted))
        self._last_b = b
        self.last_memory = mem
        return admitted

    # ------------------------------------------------------------------
    def paint(self, global_map_2D: torch.Tensor, offset_x_cm: float,
              offset_y_cm: float, z_lo_cm: float, z_hi_cm: float,
              semantic: bool = False, all_z_classes=frozenset()) -> int:
        """Project the current voxels onto channels 0 (obstacle) and 1
        (explored) of global_map_2D and, with semantic, onto the class
        channels 4 + k (label k + 2): a surface voxel paints its footprint on
        the channel of its most likely label when its 20 cm cell is in the
        band, or at any height for a class in all_z_classes. Only pixels whose
        value changed since the last call are written. Returns the number of
        pixels written."""
        n_cls = (max(0, min(int(global_map_2D.shape[0]) - 4, N_OUR_CLASSES))
                 if semantic else 0)
        if n_cls:
            xyz, size, level, dist, _w, lab = self._m.export_voxels(self.min_weight, True)
        else:
            xyz, size, level, dist, _w = self._m.export_voxels(self.min_weight)
        obst = np.zeros_like(self._obst)
        expl = np.zeros_like(self._expl)
        sem = np.zeros((n_cls, self.H, self.W), dtype=np.uint8) if n_cls else None
        if len(size) > 0:
            xyz_cm = xyz * 100.0
            size_cm = size * 100.0
            base_cm = self.voxel_size_m * 100.0
            # in-band test on the containing 20 cm cell, as in our grid
            zc = (np.floor(xyz_cm[:, 2] / base_cm) + 0.5) * base_cm
            in_band = (zc >= z_lo_cm) & (zc <= z_hi_cm)
            is_obst = np.abs(dist) <= self.surface_k * size
            if n_cls:
                cls = lab.astype(np.int64) - 2
                has_cls = is_obst & (cls >= 0) & (cls < n_cls)
                any_z = np.isin(cls, np.fromiter(all_z_classes, dtype=np.int64))
                paint_cls = has_cls & (in_band | any_z)
            for s in np.unique(size_cm):
                sel = np.isclose(size_cm, s)
                n_sub = max(1, int(round(s / self.res)))
                # footprint sampled at the centres of its 5 cm cells
                off = (np.arange(n_sub) + 0.5) * (s / n_sub) - s / 2.0
                ox, oy = np.meshgrid(off, off, indexing='ij')
                px = xyz_cm[sel, 0][:, None] + ox.ravel()[None]
                py = xyz_cm[sel, 1][:, None] + oy.ravel()[None]
                cols = ((px + offset_x_cm) / self.res).astype(np.int64)
                rows = ((py + offset_y_cm) / self.res).astype(np.int64)
                ok = (rows >= 0) & (rows < self.H) & (cols >= 0) & (cols < self.W)
                expl[rows[ok], cols[ok]] = 1
                ob = (in_band[sel] & is_obst[sel])[:, None] & ok
                obst[rows[ob], cols[ob]] = 1
                if n_cls:
                    sm = paint_cls[sel][:, None] & ok
                    if sm.any():
                        kk = np.broadcast_to(cls[sel][:, None], sm.shape)[sm]
                        sem[kk, rows[sm], cols[sm]] = 1
        ch_o = np.nonzero(obst != self._obst)
        ch_e = np.nonzero(expl != self._expl)
        dev, dt = global_map_2D.device, global_map_2D.dtype
        if len(ch_o[0]):
            r = torch.from_numpy(ch_o[0]).to(dev)
            c = torch.from_numpy(ch_o[1]).to(dev)
            global_map_2D[0, r, c] = torch.from_numpy(obst[ch_o].astype(np.float32)).to(dev, dt)
        if len(ch_e[0]):
            r = torch.from_numpy(ch_e[0]).to(dev)
            c = torch.from_numpy(ch_e[1]).to(dev)
            global_map_2D[1, r, c] = torch.from_numpy(expl[ch_e].astype(np.float32)).to(dev, dt)
        self._obst, self._expl = obst, expl
        n_written = int(len(ch_o[0]) + len(ch_e[0]))
        if n_cls:
            if self._sem is None or self._sem.shape != sem.shape:
                self._sem = np.zeros_like(sem)
            ch_s = np.nonzero(sem != self._sem)
            if len(ch_s[0]):
                k = torch.from_numpy(ch_s[0] + 4).to(dev)
                r = torch.from_numpy(ch_s[1]).to(dev)
                c = torch.from_numpy(ch_s[2]).to(dev)
                global_map_2D[k, r, c] = torch.from_numpy(sem[ch_s].astype(np.float32)).to(dev, dt)
            self._sem = sem
            n_written += int(len(ch_s[0]))
        return n_written

    # ------------------------------------------------------------------
    def episode_stats(self) -> dict:
        h = self.history
        out = {}
        for k in ('a', 'b', 'c'):
            v = h[k]
            out[f'mem_{k}_mean_mb'] = float(np.mean(v)) / 1e6 if v else 0.0
            out[f'mem_{k}_max_mb'] = float(np.max(v)) / 1e6 if v else 0.0
        out['n_allocated_max'] = int(max(h['n_allocated'])) if h['n_allocated'] else 0
        out['n_observed_max'] = int(max(h['n_observed'])) if h['n_observed'] else 0
        out['frames_refused'] = int(sum(h['refused']))
        out['frames_goal_admitted'] = int(sum(h['goal_admitted']))
        return out
