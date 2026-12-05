"""Starts the SLAM sidecar (sharp/slam/server.py) and builds the PoseSource on top of it.

The sidecar runs under another Python (cuVSLAM cannot be installed next to the
nav stack: it needs CPython 3.10+). One sidecar per process, kept for the whole
run: GOAREnv is rebuilt every episode, the sidecar only gets a "reset".

A sidecar that dies, stalls or reports an error raises here. The run fails; the
pose never silently falls back to something else.
"""
import atexit
import json
import multiprocessing
import os
import subprocess
import sys
import time

import numpy as np

from sharp.slam.pose_source import PoseFilter, PoseSource

_SERVER = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'server.py')


def resolve_python(configured, backend):
    """Interpreter for the sidecar: config, then $SLAM_PYTHON, then the conda env
    named 'cuvslam' next to the active one. The oracle backend needs no SLAM
    package and runs under this interpreter."""
    choice = str(configured or '') or os.environ.get('SLAM_PYTHON', '')
    if not choice:
        if backend == 'oracle':
            return sys.executable
        choice = os.path.join(os.path.dirname(sys.prefix), 'cuvslam', 'bin', 'python')
    if not os.path.isfile(choice):
        raise FileNotFoundError(
            'SLAM interpreter not found: %s. Create the environment with '
            'cluster/install_slam_env.sh, or point slam_python / $SLAM_PYTHON at its python.' % choice)
    return choice


def _sidecar_env():
    """This process's environment minus the library dirs of its own Python env,
    so the sidecar loads its own CUDA libraries and not this env's."""
    env = dict(os.environ)
    dirs = [d for d in env.get('LD_LIBRARY_PATH', '').split(':')
            if d and not d.startswith(sys.prefix)]
    env.pop('LD_LIBRARY_PATH', None)
    if dirs:
        env['LD_LIBRARY_PATH'] = ':'.join(dirs)
    return env


class SidecarClient:
    """The PoseSource backend that forwards frames to the sidecar process."""

    def __init__(self, python, backend, params, log_path, timeout_s=300.0):
        self._timeout_s, self._log_path = float(timeout_s), log_path
        self._shape = (int(params['h']), int(params['w']))
        parent, child = multiprocessing.Pipe()
        self._log = open(log_path, 'ab')
        # -s -E: the sidecar must not pick up this environment's PYTHONPATH or user site.
        self._proc = subprocess.Popen(
            [python, '-s', '-E', '-u', _SERVER, '--fd', str(child.fileno()), '--backend', backend],
            pass_fds=[child.fileno()], stdin=subprocess.DEVNULL,
            stdout=self._log, stderr=subprocess.STDOUT, env=_sidecar_env())
        child.close()
        self._conn = parent
        self.info = self._call({'op': 'init', **params})['info']

    def _fail(self, what):
        try:
            with open(self._log_path, 'rb') as f:
                tail = f.read()[-3000:].decode(errors='replace')
        except OSError:
            tail = ''
        raise RuntimeError('SLAM sidecar %s (log: %s)\n%s' % (what, self._log_path, tail))

    def _call(self, head, payload=()):
        try:
            self._conn.send_bytes(json.dumps(head).encode())
            for buf in payload:
                self._conn.send_bytes(buf)
            t0 = time.time()
            while not self._conn.poll(1.0):
                if self._proc.poll() is not None:
                    self._fail('exited with code %s' % self._proc.returncode)
                if time.time() - t0 > self._timeout_s:
                    self._fail('did not answer %r within %.0f s' % (head['op'], self._timeout_s))
            reply = json.loads(self._conn.recv_bytes().decode())
        except (EOFError, OSError) as exc:
            self._fail('connection lost (%s)' % exc)
        if not reply['ok']:
            raise RuntimeError('SLAM sidecar error:\n%s' % reply['error'])
        return reply

    def reset(self):
        self._call({'op': 'reset'})

    def track(self, frames):
        gt, payload = [], []
        for rgb, depth, T in frames:
            if rgb.shape != self._shape + (3,) or depth.shape != self._shape:
                raise ValueError('frame is %s / %s, the SLAM camera was set up for %s'
                                 % (rgb.shape, depth.shape, self._shape))
            gt.append(None if T is None else [float(v) for v in np.asarray(T).reshape(-1)])
            payload += [np.ascontiguousarray(rgb, dtype=np.uint8).tobytes(),
                        np.ascontiguousarray(depth, dtype=np.uint16).tobytes()]
        T = self._call({'op': 'track', 'n': len(frames), 'gt': gt}, payload)['T']
        return None if T is None else np.asarray(T, dtype=np.float64).reshape(4, 4)

    def close(self):
        if self._proc.poll() is None:
            try:
                self._call({'op': 'close'})
                self._proc.wait(timeout=10)
            except Exception:
                self._proc.kill()
        self._conn.close()
        self._log.close()


_SOURCE = None


def get_pose_source(cfg, forward_m, turn_deg):
    """The process-wide PoseSource for pose_source=slam (built on first use).
    forward_m / turn_deg: what one FORWARD / TURN action does in the simulator."""
    global _SOURCE
    if _SOURCE is None:
        backend = str(cfg.slam_backend)
        w, h = int(cfg.env_frame_width), int(cfg.env_frame_height)
        f = (w / 2.0) / np.tan(np.deg2rad(float(cfg.hfov)) / 2.0)
        params = {
            # Same pinhole model as agent/utils/depth_utils.get_camera_matrix, at sensor resolution.
            'w': w, 'h': h, 'fx': f, 'fy': f, 'cx': (w - 1) / 2.0, 'cy': (h - 1) / 2.0,
            'depth_scale': 1000.0,      # frames carry depth in uint16 millimetres
            'loop_closure': bool(cfg.slam_loop_closure),
            'fps': 30.0,
        }
        client = SidecarClient(
            resolve_python(getattr(cfg, 'slam_python', ''), backend), backend, params,
            os.path.join(str(getattr(cfg, 'dump_location', '.') or '.'), 'slam_sidecar.log'))
        print('[slam] %s  substeps=%d  loop_closure=%s  gate=%.2f m / %.0f deg'
              % (client.info, int(cfg.slam_substeps), bool(cfg.slam_loop_closure),
                 float(cfg.slam_gate_m), float(cfg.slam_gate_deg)))
        _SOURCE = PoseSource(client, PoseFilter(
            forward_m, np.deg2rad(float(turn_deg)),
            float(cfg.slam_gate_m), np.deg2rad(float(cfg.slam_gate_deg))))
        atexit.register(close_pose_source)
    return _SOURCE


def close_pose_source():
    global _SOURCE
    if _SOURCE is not None:
        _SOURCE.close()
        _SOURCE = None
