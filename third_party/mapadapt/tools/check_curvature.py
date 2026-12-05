"""Compare a recomputed change-of-curvature image with the one shipped in the
MAP-ADAPT demo data.

The paper defines the change of curvature of a point as
lambda_min / (lambda_1 + lambda_2 + lambda_3), the eigenvalues of the
covariance of its 3D neighbours within a sphere of radius r, computed on a
stride-2 pixel subset. The shipped images hold a value at every (even, even)
pixel and -1 elsewhere. Several variants are scored against them: which
intrinsics back-project the depth, whether the neighbours come from the
stride-2 cloud or the full cloud, and the radius.

Usage: python check_curvature.py <collection dir> <frame ids, comma separated>
"""
import sys
import itertools

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree


def backproject(depth, fx, fy, cx, cy, stride):
    v, u = np.mgrid[0:depth.shape[0]:stride, 0:depth.shape[1]:stride]
    d = depth[::stride, ::stride]
    x = (u - cx) * d / fx
    y = (v - cy) * d / fy
    return np.stack([x, y, d], -1), d > 0


def change_of_curvature(query, cloud, radius, min_neighbours=3):
    tree = cKDTree(cloud)
    out = np.full(len(query), -1.0, dtype=np.float64)
    neigh = tree.query_ball_point(query, radius, workers=-1)
    for i, idx in enumerate(neigh):
        if len(idx) < min_neighbours:
            continue
        p = cloud[idx]
        c = np.cov(p.T, bias=True)
        ev = np.linalg.eigvalsh(c)
        s = ev.sum()
        if s > 0:
            out[i] = ev[0] / s
    return out


def main():
    root = sys.argv[1]
    frames = [int(f) for f in sys.argv[2].split(',')]
    intrinsics = {'fx320_fy240': (320.0, 240.0, 319.0, 239.0),
                  'fx320_fy320': (320.0, 320.0, 319.5, 239.5)}
    sources = ['stride2', 'full']
    radii = [0.05, 0.1]
    rows = []
    for f in frames:
        depth = np.array(Image.open(f'{root}/depth/frame_{f:05d}.TIFF'), dtype=np.float64)
        ref = np.array(Image.open(f'{root}/change_of_curvature_stride_2/frame_{f:05d}.TIFF'),
                       dtype=np.float64)[::2, ::2]
        for (kname, k), src, r in itertools.product(intrinsics.items(), sources, radii):
            q, qv = backproject(depth, *k, stride=2)
            if src == 'stride2':
                c, cv = q, qv
            else:
                c, cv = backproject(depth, *k, stride=1)
            mine = np.full(qv.shape, -1.0)
            mine[qv] = change_of_curvature(q[qv], c[cv], r)
            both = (ref > 0) & (mine >= 0)
            a, b = ref[both], mine[both]
            corr = np.corrcoef(a, b)[0, 1] if both.sum() > 2 else np.nan
            mae = np.abs(a - b).mean()
            # agreement on the level the thresholds 0.05 / 0.1 would pick
            lev = lambda x: np.digitize(x, [0.05, 0.1])
            agree = (lev(a) == lev(b)).mean()
            valid_match = ((ref > 0) == (mine > 0)).mean()
            rows.append((f, kname, src, r, both.sum(), corr, mae, agree, valid_match))
            print(f'frame {f:5d} {kname:12s} {src:8s} r={r:.2f} n={both.sum():6d} '
                  f'corr={corr:.4f} mae={mae:.4f} level_agree={agree:.3f} '
                  f'valid_mask_agree={valid_match:.3f}', flush=True)


if __name__ == '__main__':
    main()
