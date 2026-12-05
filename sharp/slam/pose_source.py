"""Pose from a SLAM package instead of GPS+compass (pose_source=slam).

numpy only, so it imports and is tested without habitat, torch or a GPU
(sharp/tests/test_pose_source.py).

Frames. The stack's pose is (x, y, yaw) in the episode-start frame: x forward,
y left, yaw counter-clockwise in radians, (0, 0, 0) at the start (MAPFRAMES.md).
A SLAM package reports the camera pose T_world_cam (4x4, camera to world) with
OpenCV camera axes (x right, y down, z forward) and the first camera as world.
The camera never tilts and sits at a fixed height, so the planar part is all
the mapper uses, and the first camera frame IS the start frame.
"""
import numpy as np

STOP, FORWARD, TURN_LEFT, TURN_RIGHT = 0, 1, 2, 3


def wrap(a):
    """Angle to [-pi, pi)."""
    return (a + np.pi) % (2.0 * np.pi) - np.pi


# ── Frame conversions ────────────────────────────────────────────────────────

def planar_from_Twc(T):
    """SLAM camera pose (4x4, OpenCV axes, world = first camera) -> (x, y, yaw)."""
    T = np.asarray(T, dtype=np.float64).reshape(4, 4)
    return np.array([T[2, 3], -T[0, 3], np.arctan2(-T[0, 2], T[2, 2])])


def quat_to_rot(q):
    """Rotation matrix of a quaternion in habitat's coefficient order [x, y, z, w]."""
    x, y, z, w = np.asarray(q, dtype=np.float64) / np.linalg.norm(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


_GL_TO_CV = np.diag([1.0, -1.0, -1.0])   # habitat camera (x right, y up, z back) -> OpenCV


def Twc_from_habitat(pos, quat, start_pos, start_quat):
    """Ground-truth camera pose in the SLAM convention, from habitat agent states.

    What a perfect SLAM would report: the pose relative to the episode start,
    with the axes flipped from habitat's OpenGL camera to OpenCV. The sensor sits
    straight above the agent, so its offset cancels. Used by the oracle backend;
    planar_from_Twc of the result equals (gps[0], -gps[1], compass).
    """
    R0 = quat_to_rot(start_quat)
    rel = R0.T @ (np.asarray(pos, dtype=np.float64) - np.asarray(start_pos, dtype=np.float64))
    T = np.eye(4)
    T[:3, :3] = _GL_TO_CV @ (R0.T @ quat_to_rot(quat)) @ _GL_TO_CV
    T[:3, 3] = _GL_TO_CV @ rel
    return T


def interp_pose(p0, q0, p1, q1, t):
    """Pose a fraction t of the way from (p0, q0) to (p1, q1): lerp + slerp ([x, y, z, w])."""
    p0, p1 = np.asarray(p0, dtype=np.float64), np.asarray(p1, dtype=np.float64)
    q0 = np.asarray(q0, dtype=np.float64) / np.linalg.norm(q0)
    q1 = np.asarray(q1, dtype=np.float64) / np.linalg.norm(q1)
    d = float(np.dot(q0, q1))
    if d < 0.0:                       # same rotation, shorter way round
        q1, d = -q1, -d
    if d > 0.9995:
        q = q0 + t * (q1 - q0)
    else:
        th = np.arccos(d)
        q = (np.sin((1.0 - t) * th) * q0 + np.sin(t * th) * q1) / np.sin(th)
    return (1.0 - t) * p0 + t * p1, q / np.linalg.norm(q)


def depth_to_mm(depth, min_depth, max_depth):
    """Habitat's normalised depth -> uint16 millimetres, 0 where there is no reading.

    Habitat clips to [min_depth, max_depth] before normalising, so BOTH ends are
    "no reading": 0 is a hole or closer than min_depth, ~1 is max_depth or
    farther. Same cut as Agent_Helper._preprocess_depth (> 0.99).
    """
    d = np.asarray(depth, dtype=np.float32)
    if d.ndim == 3:
        d = d[..., 0]
    mm = np.rint((min_depth + d * (max_depth - min_depth)) * 1000.0)
    mm[(d <= 0.0) | (d > 0.99)] = 0
    return mm.astype(np.uint16)


def metres_to_mm(depth_m, min_depth, max_depth):
    """The simulator's own depth (metres, not clipped) -> uint16 millimetres, 0
    outside [min_depth, max_depth]: a depth camera with that range, which need
    not be the range of the agent's depth sensor (slam_depth_min / slam_depth_max)."""
    d = np.asarray(depth_m, dtype=np.float32)
    if d.ndim == 3:
        d = d[..., 0]
    ok = np.isfinite(d) & (d >= min_depth) & (d <= max_depth)
    return np.where(ok, np.rint(np.where(ok, d, 0.0) * 1000.0), 0).astype(np.uint16)


# ── SE(2) ────────────────────────────────────────────────────────────────────

def se2_compose(a, b):
    """Pose b, given in frame a, expressed in a's parent frame."""
    c, s = np.cos(a[2]), np.sin(a[2])
    return np.array([a[0] + c * b[0] - s * b[1], a[1] + s * b[0] + c * b[1], wrap(a[2] + b[2])])


def se2_inverse(a):
    c, s = np.cos(a[2]), np.sin(a[2])
    return np.array([-(c * a[0] + s * a[1]), s * a[0] - c * a[1], wrap(-a[2])])


def relative_motion(T_prev, T_curr):
    """What the SLAM says the camera did between two of its poses, in the camera
    frame of the first: [forward m, left m, yaw rad, tilt rad, lift m].

    The first three are the planar step the stack uses. tilt is the part of the
    rotation that is not about the vertical axis and lift the vertical
    translation. The camera never tilts and only changes height while the robot
    drives over a step or a ramp, so they measure how impossible the SLAM's
    step is. Taken in the camera frame and not in the SLAM's world frame
    on purpose: one bad frame can leave the SLAM's world rotated or tilted for
    the rest of the episode, while the motion it reports between two later
    frames, seen from the camera, is right again.
    """
    D = np.linalg.inv(np.asarray(T_prev, dtype=np.float64).reshape(4, 4)) @ \
        np.asarray(T_curr, dtype=np.float64).reshape(4, 4)
    return np.array([D[2, 3], -D[0, 3], np.arctan2(-D[0, 2], D[2, 2]),
                     np.arccos(np.clip(D[1, 1], -1.0, 1.0)), -D[1, 3]])


# ── Gate and fallback ────────────────────────────────────────────────────────

class PoseFilter:
    """Turns the SLAM's motion over each action (or "lost") into the agent's estimate.

    The SLAM's step since its previous pose (relative_motion) is accepted when
    it is physically possible for the actions executed since then: at most
    forward_m per FORWARD plus gate_m, a heading change within gate_rad of the
    commanded turns, no tilt beyond tilt_rad (the camera stays level), and no
    more lift than forward_m per FORWARD plus lift_m (a step or ramp changes the
    height, a turn does not). The estimate then advances by that step.
    Loop-closure corrections inside the gate pass through.

    Otherwise, and while the SLAM is lost, the estimate is dead-reckoned:
    commanded turns are applied (they are exact in habitat without actuation
    noise), FORWARD holds position. Holding is deliberate. Tracking is mostly
    lost facing a close blank surface, which is also where FORWARD is blocked,
    and the planner only learns of a collision from "FORWARD moved less than
    collision_threshold" in this very estimate; advancing it would hide the
    collision and walk the estimate through the wall. The SLAM's later motion
    is measured from the pose it reported at the rejected step, so it is used
    again from the next step on.
    """
    OK, LOST, REANCHORED = 0, 1, 2      # REANCHORED: the SLAM's step was rejected

    def __init__(self, forward_m, turn_rad, gate_m, gate_rad,
                 tilt_rad=np.deg2rad(5.0), lift_m=0.05):
        self.forward_m, self.turn_rad = float(forward_m), float(turn_rad)
        self.gate_m, self.gate_rad = float(gate_m), float(gate_rad)
        self.tilt_rad, self.lift_m = float(tilt_rad), float(lift_m)
        self.begin(False)

    def begin(self, tracking):
        """First frame of an episode: the estimate is the origin by definition.
        tracking: the SLAM returned a pose for that frame."""
        self.est = np.zeros(3)
        self.state = self.OK if tracking else self.LOST
        self.steps = self.lost_steps = self.reanchors = 0
        self._mark()
        return self.est.copy()

    def _mark(self):
        """A SLAM pose arrived: its next step is measured from here."""
        self._base = self.est.copy()      # the estimate at that pose
        self._n_fwd, self._turn = 0, 0.0  # actions executed since then

    def update(self, rel, action):
        """rel: relative_motion since the SLAM's previous pose, after `action`;
        None while the SLAM is lost."""
        self.steps += 1
        dturn = self.turn_rad * ((action == TURN_LEFT) - (action == TURN_RIGHT))
        self._n_fwd += int(action == FORWARD)
        self._turn += dturn
        dead = np.array([self.est[0], self.est[1], wrap(self.est[2] + dturn)])
        if rel is None:
            self.lost_steps += 1
            self.est, self.state = dead, self.LOST
            return self.est.copy()
        fwd, left, yaw, tilt, lift = (float(v) for v in rel)
        if (np.hypot(fwd, left) <= self.forward_m * self._n_fwd + self.gate_m
                and abs(wrap(yaw - self._turn)) <= self.gate_rad
                and tilt <= self.tilt_rad
                and abs(lift) <= self.forward_m * self._n_fwd + self.lift_m):
            self.est, self.state = se2_compose(self._base, (fwd, left, yaw)), self.OK
        else:
            self.est, self.state = dead, self.REANCHORED
            self.reanchors += 1
        self._mark()
        return self.est.copy()


class PoseSource:
    """One episode at a time: frames in, (x, y, yaw) out.

    backend: reset(), track(frames) -> T_world_cam of the last frame or None
    (lost), close(). A frame is (rgb uint8 HxWx3, depth uint16 mm HxW,
    ground-truth T_world_cam); only the oracle backend reads the third item.
    """

    def __init__(self, backend, pose_filter):
        self.backend, self.filter = backend, pose_filter
        self._T = None        # the SLAM's last pose
        self.raw = None       # its last step (relative_motion), for the log

    def begin_episode(self, frame):
        self.backend.reset()
        self._T, self.raw = self.backend.track([frame]), None
        return self.filter.begin(self._T is not None).astype(np.float32)

    def step(self, frames, action):
        """frames: what the camera saw during `action`, the last one at its end."""
        T = self.backend.track(frames)
        if T is None:
            rel = None
        elif self._T is None:               # first pose of the episode: nothing to measure from
            rel = np.full(5, np.inf)
        else:
            rel = relative_motion(self._T, T)
        if T is not None:
            self._T = T
        self.raw = rel
        return self.filter.update(rel, int(action)).astype(np.float32)

    @property
    def state(self):
        return self.filter.state

    def stats(self):
        f = self.filter
        return {'slam_lost_frac': f.lost_steps / f.steps if f.steps else 0.0,
                'slam_reanchors': f.reanchors}

    def close(self):
        self.backend.close()
