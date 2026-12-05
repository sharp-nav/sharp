#!/usr/bin/env python3
"""Rebuild the per-step semantic 3D map written with ``map_frames=true``
(format: ``sharp/agent/py_mapadapt/map_frames.py``) and export it as binary PLY
point clouds, one per kept step, with the robot drawn in.

Each output ``step_NNNN.ply`` holds the voxels live at that step (colour by
semantic class, white = no confident class, or by observed RGB), the robot as
a magenta post from the floor to camera height with a heading tick, and the
trajectory so far in yellow. Points are at voxel centres in metres, z up.

``replay(ep_dir)`` is the reusable part: it yields ``(step, pose, state)``
after applying each frame, ``state`` mapping encoded voxel keys to packed
``cls/rgb`` — use it to drive another viewer.

Usage:
    python scripts/map_frames.py <run>/map_frames/b1000_ep0099_memory --every 10
    python scripts/map_frames.py <ep_dir> --every 1 --color rgb --out frames_rgb
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np

_B = 20                       # bits per axis of an encoded key
_OFF = 1 << (_B - 1)
_MASK = (1 << _B) - 1


def _encode(level: np.ndarray, key: np.ndarray) -> np.ndarray:
    k = key.astype(np.int64) + _OFF
    return ((level.astype(np.int64) << (3 * _B)) | (k[:, 0] << (2 * _B))
            | (k[:, 1] << _B) | k[:, 2])


def _decode(enc: np.ndarray):
    level = enc >> (3 * _B)
    key = np.stack([(enc >> (2 * _B)) & _MASK, (enc >> _B) & _MASK, enc & _MASK], 1) - _OFF
    return level, key


def replay(ep_dir: str):
    """Yield (step, pose, state) after each frame, in step order. ``state``
    maps encoded key -> (cls + 1) << 24 | r << 16 | g << 8 | b."""
    state: dict = {}
    for path in sorted(glob.glob(os.path.join(ep_dir, 'step_*.npz'))):
        f = np.load(path)
        for e in _encode(f['del_level'], f['del_key']).tolist():
            state.pop(e, None)
        packed = (((f['cls'].astype(np.int64) + 1) << 24) | (f['rgb'][:, 0].astype(np.int64) << 16)
                  | (f['rgb'][:, 1].astype(np.int64) << 8) | f['rgb'][:, 2])
        state.update(zip(_encode(f['level'], f['key']).tolist(), packed.tolist()))
        yield int(os.path.basename(path)[5:9]), f['pose'], state


def _write_ply(path: str, xyz: np.ndarray, rgb: np.ndarray) -> None:
    v = np.empty(len(xyz), dtype=[('x', '<f4'), ('y', '<f4'), ('z', '<f4'),
                                  ('red', 'u1'), ('green', 'u1'), ('blue', 'u1')])
    v['x'], v['y'], v['z'] = xyz.T
    v['red'], v['green'], v['blue'] = rgb.T
    with open(path, 'wb') as fh:
        fh.write((f'ply\nformat binary_little_endian 1.0\nelement vertex {len(v)}\n'
                  'property float x\nproperty float y\nproperty float z\n'
                  'property uchar red\nproperty uchar green\nproperty uchar blue\n'
                  'end_header\n').encode())
        fh.write(v.tobytes())


def _robot_points(pose, trail: list) -> tuple:
    x, y, z, th = (float(p) for p in pose)
    post = np.stack([np.full(40, x), np.full(40, y), np.linspace(0, z, 40)], 1)
    t = np.linspace(0, 0.3, 15)[:, None]
    tick = np.hstack([x + t * np.cos(th), y + t * np.sin(th), np.full_like(t, z)])
    path = np.array([(px, py, 0.02) for px, py in trail])
    xyz = np.vstack([post, tick, path])
    rgb = np.vstack([np.tile([255, 0, 255], (len(post) + len(tick), 1)),
                     np.tile([255, 220, 0], (len(path), 1))])
    return xyz, rgb.astype(np.uint8)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('ep_dir')
    ap.add_argument('--every', type=int, default=10, help='keep every N-th step (and the last)')
    ap.add_argument('--color', choices=['class', 'rgb'], default='class')
    ap.add_argument('--out', default=None, help='output dir (default <ep_dir>/ply)')
    args = ap.parse_args()

    meta = json.load(open(os.path.join(args.ep_dir, 'meta.json')))
    stride_cm = np.array([(1 << s) * meta['base_res_cm'] for s in meta['level_shifts']])
    palette = np.vstack([[255, 255, 255], meta['class_colors'],
                         np.full((256, 3), 128)]).astype(np.uint8)  # cls -1 -> white
    out = args.out or os.path.join(args.ep_dir, 'ply')
    os.makedirs(out, exist_ok=True)

    n_steps = len(glob.glob(os.path.join(args.ep_dir, 'step_*.npz')))
    trail: list = []
    for step, pose, state in replay(args.ep_dir):
        trail.append((float(pose[0]), float(pose[1])))
        if step % args.every and step != n_steps - 1:
            continue
        enc = np.fromiter(state.keys(), dtype=np.int64, count=len(state))
        packed = np.fromiter(state.values(), dtype=np.int64, count=len(state))
        level, key = _decode(enc)
        xyz = (key + 0.5) * stride_cm[level][:, None] / 100.0
        if args.color == 'class':
            rgb = palette[packed >> 24]
        else:
            rgb = np.stack([(packed >> 16) & 255, (packed >> 8) & 255, packed & 255], 1).astype(np.uint8)
        rxyz, rrgb = _robot_points(pose, trail)
        _write_ply(os.path.join(out, f'step_{step:04d}.ply'),
                   np.vstack([xyz, rxyz]), np.vstack([rgb, rrgb]))
        print(f'step {step:4d}: {len(state)} voxels, robot ({pose[0]:.2f}, {pose[1]:.2f}) m')


if __name__ == '__main__':
    main()
