"""SLAM sidecar: the process that runs the SLAM package for pose_source=slam.

It runs under the SLAM environment's own Python (cuVSLAM needs CPython 3.10+,
the nav stack is 3.8), so it imports nothing from this repo: stdlib and numpy
only, plus the SLAM package for its backend. sharp/slam/client.py starts it and
talks to it over an inherited pipe. Every message is a JSON header sent with
send_bytes; frames follow as raw bytes (no pickle, the two environments have
different numpy versions).

    {"op": "init", w, h, fx, fy, cx, cy, depth_scale, loop_closure, fps}
    {"op": "reset"}                        new episode: a fresh tracker
    {"op": "track", "n": k, "gt": [...]}   then k x (rgb bytes, depth bytes)
    {"op": "close"}
    reply: {"ok": true, "T": [16 floats] | null, ...} or {"ok": false, "error": traceback}

"T" is the camera pose after the LAST frame of the batch: 4x4 camera-to-world,
row-major, OpenCV camera axes, world = first camera of the episode. null = lost.

Check an install on a GPU node (no nav stack involved):

    <slam python> sharp/slam/server.py --selftest
"""
import argparse
import json
import sys
import traceback

import numpy as np


def _log(msg):
    print('[slam sidecar] %s' % msg, file=sys.stderr, flush=True)


def _matrix(translation, rotation_xyzw):
    x, y, z, w = (float(v) for v in rotation_xyzw)
    T = np.eye(4)
    T[:3, :3] = [[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                 [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                 [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]
    T[:3, 3] = [float(v) for v in translation]
    return T


class OracleBackend:
    """Echoes the ground-truth pose sent with each frame. No SLAM package needed:
    it exercises the process, the pipe, the in-between frames and the frame
    conversion, and must reproduce a pose_source=gt run."""

    def __init__(self, p):
        self.info = 'oracle (ground-truth pose through the SLAM plumbing)'

    def reset(self):
        pass

    def track(self, rgb, depth, gt):
        return np.asarray(gt, dtype=np.float64).reshape(4, 4)


class CuvslamBackend:
    """NVIDIA cuVSLAM, RGB-D mode. All cuVSLAM calls are here, written against
    release 17.0.1 (examples/tum/track_tum.py and examples/kitti/track_kitti_slam.py
    of that tag); later releases changed the Tracker constructor."""

    def __init__(self, p):
        import cuvslam
        self.cv, self.p = cuvslam, p
        self.info = 'cuvslam %s' % getattr(cuvslam, '__version__', '(version unknown)')
        self.dt_ns = int(round(1e9 / float(p['fps'])))
        self.frame = 0          # never reset: timestamps only ever increase
        self.tracker = None
        self.lost = False

    def reset(self):
        cv, p = self.cv, self.p
        cam = cv.Camera()
        cam.size = (int(p['w']), int(p['h']))
        cam.focal = (float(p['fx']), float(p['fy']))
        cam.principal = (float(p['cx']), float(p['cy']))
        rgbd = cv.Tracker.OdometryRGBDSettings()
        rgbd.depth_scale_factor = float(p['depth_scale'])
        rgbd.depth_camera_id = 0
        rgbd.enable_depth_stereo_tracking = False
        # async_sba / sync_mode: everything in the calling thread, so a run is
        # repeatable and the pose returned belongs to the frame just sent.
        odom = cv.Tracker.OdometryConfig(
            async_sba=False,
            odometry_mode=cv.Tracker.OdometryMode.RGBD,
            rgbd_settings=rgbd)
        slam = cv.Tracker.SlamConfig(sync_mode=True) if p['loop_closure'] else None
        self.tracker = None     # release the previous episode's tracker first
        self.tracker = cv.Tracker(cv.Rig([cam]), odom, slam)
        self.lost = False

    def track(self, rgb, depth, gt):
        self.frame += 1
        est, slam_pose = self.tracker.track(self.frame * self.dt_ns, images=[rgb], depths=[depth])
        rig = est.world_from_rig
        if (rig is None) != self.lost:
            self.lost = rig is None
            _log('frame %d: tracking %s' % (self.frame, 'LOST' if self.lost else 'ok'))
        if rig is None:
            return None
        # With loop closure on, the second value is the loop-closed pose.
        pose = slam_pose if slam_pose is not None else rig.pose
        pose = getattr(pose, 'pose', pose)
        return _matrix(pose.translation, pose.rotation)


BACKENDS = {'oracle': OracleBackend, 'cuvslam': CuvslamBackend}


def serve(fd, backend_name):
    from multiprocessing.connection import Connection
    conn = Connection(fd)
    backend, shape = None, None
    while True:
        try:
            head = json.loads(conn.recv_bytes().decode())
        except EOFError:        # the nav process is gone
            return
        try:
            op = head['op']
            if op == 'track':   # take the whole batch off the pipe before anything can fail
                raw = [(conn.recv_bytes(), conn.recv_bytes()) for _ in range(head['n'])]
            reply = {'ok': True}
            if op == 'init':
                shape = (int(head['h']), int(head['w']))
                backend = BACKENDS[backend_name](head)
                reply['info'] = backend.info
                _log('ready: %s' % backend.info)
            elif op == 'reset':
                backend.reset()
            elif op == 'track':
                T = None
                for (rgb, depth), gt in zip(raw, head['gt']):
                    T = backend.track(
                        np.frombuffer(rgb, dtype=np.uint8).reshape(shape + (3,)).copy(),
                        np.frombuffer(depth, dtype=np.uint16).reshape(shape).copy(), gt)
                reply['T'] = None if T is None else [float(v) for v in np.asarray(T).reshape(-1)]
            elif op != 'close':
                raise ValueError('unknown op %r' % (op,))
        except Exception:
            reply = {'ok': False, 'error': traceback.format_exc()}
            _log(reply['error'])
        conn.send_bytes(json.dumps(reply).encode())
        if head.get('op') == 'close':
            return


def selftest():
    """Install check: import cuVSLAM, build an RGB-D tracker on the GPU and track a
    synthetic sequence (a textured wall 2 m away, the camera sliding to its right)."""
    w, h, fx, z, shift, n = 640, 480, 388.2, 2.0, 4, 30
    backend = CuvslamBackend({'w': w, 'h': h, 'fx': fx, 'fy': fx, 'cx': (w - 1) / 2.0,
                              'cy': (h - 1) / 2.0, 'depth_scale': 1000.0,
                              'loop_closure': True, 'fps': 30.0})
    print(backend.info)
    backend.reset()
    print('tracker created (RGB-D mode, loop closure on)')
    rng = np.random.default_rng(0)
    cells = rng.integers(40, 216, size=(h // 8 + 1, (w + shift * n) // 8 + 1)).astype(np.uint8)
    wall = np.kron(cells, np.ones((8, 8), dtype=np.uint8))
    depth = np.full((h, w), int(z * 1000), dtype=np.uint16)
    T, tracked = None, 0
    for i in range(n + 1):
        gray = wall[:h, i * shift:i * shift + w]
        T = backend.track(np.ascontiguousarray(np.stack([gray] * 3, axis=-1)), depth, None)
        tracked += T is not None
    print('tracked %d / %d frames' % (tracked, n + 1))
    if T is None:
        print('SELFTEST FAILED: cuVSLAM runs but lost the synthetic sequence at its end')
        return 1
    want = n * shift * z / fx
    print('camera x translation: %.3f m (expected about +%.3f m), y %.3f, z %.3f'
          % (T[0, 3], want, T[1, 3], T[2, 3]))
    if abs(T[0, 3] - want) > 0.25 * want:
        print('WARNING: translation is off on this synthetic wall; judge accuracy on a real episode')
    print('SELFTEST OK')
    return 0


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--fd', type=int, help='pipe inherited from sharp/slam/client.py')
    ap.add_argument('--backend', default='cuvslam', choices=sorted(BACKENDS))
    ap.add_argument('--selftest', action='store_true')
    args = ap.parse_args()
    if args.selftest:
        sys.exit(selftest())
    if args.fd is None:
        ap.error('--fd is required (this script is started by sharp/slam/client.py)')
    serve(args.fd, args.backend)
