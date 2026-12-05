"""Checks the SLAM pose path (sharp/slam) without habitat, a GPU or cuVSLAM:

    python sharp/tests/test_pose_source.py

Covers the frame conventions (against the maths of habitat's GPS and compass
sensors), the gate / fallback / re-anchor rule, depth packing, and a round trip
through a real sidecar process with the oracle backend.
"""
import sys, os, tempfile
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))

import numpy as np
from sharp.slam import pose_source as ps
from sharp.slam.client import SidecarClient, resolve_python

rng = np.random.default_rng(0)
FWD, TURN = 0.25, np.deg2rad(30.0)


def yaw_quat(theta):
    """Habitat rotation [x, y, z, w]: theta counter-clockwise about the up (y) axis."""
    return np.array([0.0, np.sin(theta / 2.0), 0.0, np.cos(theta / 2.0)])


def habitat_gps_compass(pos, quat, start_pos, start_quat):
    """(gps, compass) as habitat-lab 0.2.1 computes them (EpisodicGPSSensor,
    EpisodicCompassSensor), written out with rotation matrices."""
    R0, R = ps.quat_to_rot(start_quat), ps.quat_to_rot(quat)
    rel = R0.T @ (pos - start_pos)
    gps = np.array([-rel[2], rel[0]])
    heading = (R.T @ R0) @ np.array([0.0, 0.0, -1.0])
    return gps, np.arctan2(heading[0], -heading[2])


# ── Frame conventions: oracle pose == what PEANUT_Agent reads from GPS+compass ──
for _ in range(200):
    start_pos = rng.uniform(-5, 5, 3)
    start_quat = yaw_quat(rng.uniform(-np.pi, np.pi))
    pos = start_pos + np.array([rng.uniform(-4, 4), 0.0, rng.uniform(-4, 4)])
    quat = yaw_quat(rng.uniform(-np.pi, np.pi))
    gps, compass = habitat_gps_compass(pos, quat, start_pos, start_quat)
    want = np.array([gps[0], -gps[1], compass])        # PEANUT_Agent.get_sim_location
    got = ps.planar_from_Twc(ps.Twc_from_habitat(pos, quat, start_pos, start_quat))
    assert np.allclose(got[:2], want[:2], atol=1e-9), (got, want)
    assert abs(ps.wrap(got[2] - want[2])) < 1e-9, (got, want)

# Spelled out once: start facing -z (habitat's forward). 1 m forward, then 0.5 m
# to the left, turned 90 degrees left.
T = ps.Twc_from_habitat(np.array([-0.5, 0.0, -1.0]), yaw_quat(np.pi / 2), np.zeros(3), yaw_quat(0.0))
assert np.allclose(ps.planar_from_Twc(T), [1.0, 0.5, np.pi / 2])
assert np.allclose(ps.planar_from_Twc(np.eye(4)), 0.0)
print('frame conventions ok')

# ── interp_pose ───────────────────────────────────────────────────────────────
p, q = ps.interp_pose(np.zeros(3), yaw_quat(0.0), np.array([1.0, 0, 0]), yaw_quat(np.deg2rad(30)), 0.5)
assert np.allclose(p, [0.5, 0, 0]) and np.allclose(q, yaw_quat(np.deg2rad(15)))
_, q = ps.interp_pose(np.zeros(3), yaw_quat(np.deg2rad(170)), np.zeros(3), -yaw_quat(np.deg2rad(200)), 0.5)
assert np.allclose(ps.quat_to_rot(q), ps.quat_to_rot(yaw_quat(np.deg2rad(185))))   # short way round
print('interp_pose ok')

# ── depth packing: both clipped ends are "no reading" ─────────────────────────
d = np.array([[0.0, 0.5, 0.99, 0.995, 1.0]], dtype=np.float32)[..., None]
mm = ps.depth_to_mm(d, 0.5, 5.0)
assert mm.dtype == np.uint16 and mm.shape == (1, 5)
assert list(mm[0]) == [0, 2750, 4955, 0, 0], mm
print('depth packing ok')

# ── SE(2) ─────────────────────────────────────────────────────────────────────
for _ in range(100):
    a, b = rng.uniform(-3, 3, 3), rng.uniform(-3, 3, 3)
    assert np.allclose(ps.se2_compose(a, ps.se2_inverse(a)), 0.0, atol=1e-12)
    back = ps.se2_compose(ps.se2_inverse(a), ps.se2_compose(a, b))
    assert np.allclose(back[:2], b[:2]) and abs(ps.wrap(back[2] - b[2])) < 1e-12


# ── Gate and fallback ─────────────────────────────────────────────────────────
def walk(actions):
    """True planar poses after each action (no collisions)."""
    pose, out = np.zeros(3), []
    for a in actions:
        step = {ps.FORWARD: [FWD, 0, 0], ps.TURN_LEFT: [0, 0, TURN], ps.TURN_RIGHT: [0, 0, -TURN]}[a]
        pose = ps.se2_compose(pose, np.array(step, dtype=float))
        out.append(pose)
    return out


def T_of(planar):
    """The SLAM-convention camera pose (4x4) of a planar pose (x, y, yaw)."""
    x, y, th = planar
    return ps.Twc_from_habitat(np.array([-y, 0.0, -x]), yaw_quat(th), np.zeros(3), yaw_quat(0.0))


def rot(axis, deg):
    """4x4 rotation about a camera-convention axis (0 = x right, 1 = y down, 2 = z forward)."""
    c, s_ = np.cos(np.deg2rad(deg)), np.sin(np.deg2rad(deg))
    i, j = [(1, 2), (2, 0), (0, 1)][axis]
    R = np.eye(4)
    R[i, i], R[i, j], R[j, i], R[j, j] = c, -s_, s_, c
    return R


class Script:
    """A SLAM backend that plays back a list of poses (None = lost)."""

    def __init__(self, poses):
        self.poses = list(poses)

    def reset(self):
        pass

    def track(self, frames):
        return self.poses.pop(0)


def source(poses, gate_m=0.5, gate_deg=20.0):
    src = ps.PoseSource(Script(poses), ps.PoseFilter(FWD, TURN, gate_m, np.deg2rad(gate_deg)))
    src.begin_episode(None)
    return src


def same(est, t, tol=1e-9):
    return np.allclose(est[:2], t[:2], atol=tol) and abs(ps.wrap(est[2] - t[2])) < tol


actions = [ps.FORWARD, ps.TURN_LEFT, ps.FORWARD, ps.FORWARD, ps.TURN_RIGHT, ps.TURN_RIGHT, ps.FORWARD] * 6
truth = walk(actions)
start = [T_of(np.zeros(3))]

# relative_motion: the planar step in the camera frame; tilt and lift flag what a planar robot cannot do.
a_, b_ = np.array([1.0, 2.0, 0.4]), np.array([FWD, 0.03, TURN])
rel = ps.relative_motion(T_of(a_), T_of(ps.se2_compose(a_, b_)))
assert np.allclose(rel, [FWD, 0.03, TURN, 0.0, 0.0], atol=1e-9)
rel = ps.relative_motion(T_of(a_), T_of(a_) @ rot(2, 10.0))            # a roll of 10 degrees
assert abs(np.rad2deg(rel[3]) - 10.0) < 1e-6 and np.allclose(rel[:3], 0.0, atol=1e-9)
lifted = T_of(a_).copy()
lifted[1, 3] -= 0.2                                                    # 20 cm up (camera y points down)
assert np.allclose(ps.relative_motion(T_of(a_), lifted), [0, 0, 0, 0, 0.2], atol=1e-9)

# A perfect SLAM passes straight through.
src = source(start + [T_of(t) for t in truth])
for a, t in zip(actions, truth):
    assert same(src.step(None, a), t, 1e-6) and src.state == ps.PoseFilter.OK
assert src.stats() == {'slam_lost_frac': 0.0, 'slam_reanchors': 0}

# So does a SLAM whose world is not the start frame, even a tilted one: only its
# motion between frames, seen from the camera, is used.
E = T_of(np.array([2.0, -1.0, 0.7])) @ rot(0, 80.0) @ rot(2, 35.0)
src = source([E @ T for T in start + [T_of(t) for t in truth]])
for a, t in zip(actions, truth):
    assert same(src.step(None, a), t, 1e-6) and src.state == ps.PoseFilter.OK

# Lost: turns are applied, FORWARD holds (so the planner sees a collision).
back = np.array([FWD, 0.0, TURN])
src = source(start + [None, None, T_of(back)])
assert np.allclose(src.step(None, ps.FORWARD), [0, 0, 0]) and src.state == ps.PoseFilter.LOST
assert np.allclose(src.step(None, ps.TURN_LEFT), [0, 0, TURN])
assert src.stats() == {'slam_lost_frac': 1.0, 'slam_reanchors': 0}
# Tracking returns, within what the actions since its last pose allow: taken as is.
assert same(src.step(None, ps.FORWARD), back, 1e-6) and src.state == ps.PoseFilter.OK
assert src.stats()['slam_reanchors'] == 0

# Blocked FORWARD with a healthy SLAM: the estimate does not move.
src = source(start + start)
assert np.allclose(src.step(None, ps.FORWARD), 0.0) and src.state == ps.PoseFilter.OK

# A loop-closure correction inside the gate passes; the next step is judged from it.
corrected = ps.se2_compose(np.array([0.2, -0.2, np.deg2rad(5)]), truth[1])
after = ps.se2_compose(corrected, np.array([FWD, 0.0, 0.0]))
src = source(start + [T_of(truth[0]), T_of(corrected), T_of(after)])
src.step(None, actions[0])
assert same(src.step(None, actions[1]), corrected, 1e-6) and src.state == ps.PoseFilter.OK
assert same(src.step(None, ps.FORWARD), after, 1e-6) and src.state == ps.PoseFilter.OK

# An impossible jump (the SLAM restarted in a new frame): rejected, then its motion is followed again.
frame2 = T_of(np.array([3.0, 2.0, 1.0]))
src = source(start + [T_of(t) for t in truth[:5]] + [frame2 @ T_of(t) for t in truth[5:]])
for a in actions[:5]:
    src.step(None, a)
est = src.step(None, actions[5])
assert src.state == ps.PoseFilter.REANCHORED and src.stats()['slam_reanchors'] == 1
assert np.allclose(est[:2], truth[4][:2], atol=1e-6) and abs(ps.wrap(est[2] - truth[5][2])) < 1e-6   # turn applied
for a, t in zip(actions[6:], truth[6:]):
    assert same(src.step(None, a), t, 1e-6) and src.state == ps.PoseFilter.OK
assert src.stats()['slam_reanchors'] == 1

# One bad frame that leaves the SLAM's world tilted (what cuVSLAM does facing a
# close surface): that step is rejected on its tilt alone, every later step is right.
# The bad step is a turn, so nothing is lost: the commanded turn is exact.
k = 8                                                   # actions[8] is a turn
assert actions[k] == ps.TURN_LEFT
glitch = T_of(truth[k - 1]) @ rot(0, 60.0) @ rot(2, 50.0) @ np.linalg.inv(T_of(truth[k - 1]))
poses = start + [T_of(t) for t in truth[:k]] + [glitch @ T_of(t) for t in truth[k:]]
for gate in ((0.5, 20.0), (0.05, 3.0)):
    src = source(poses, *gate)
    for i, (a, t) in enumerate(zip(actions, truth)):
        est = src.step(None, a)
        assert same(est, t, 1e-6), (gate, i)
        assert src.state == (ps.PoseFilter.REANCHORED if i == k else ps.PoseFilter.OK)
        assert (np.rad2deg(src.raw[3]) > 30.0) == (i == k)
    assert src.stats()['slam_reanchors'] == 1

# Stairs and ramps: a FORWARD may change the camera height by up to what it moved; a turn may not.
up = T_of(np.array([FWD, 0.0, 0.0])).copy()
up[1, 3] -= 0.2                                         # 20 cm up over one step
src = source(start + [up])
assert same(src.step(None, ps.FORWARD), [FWD, 0.0, 0.0], 1e-6) and src.state == ps.PoseFilter.OK
hop = T_of(np.array([0.0, 0.0, TURN])).copy()
hop[1, 3] -= 0.2
src = source(start + [hop])
assert np.allclose(src.step(None, ps.TURN_LEFT), [0, 0, TURN]) and src.state == ps.PoseFilter.REANCHORED

# A heading that disagrees with the commanded turn is rejected too.
src = source(start + [T_of(np.array([0.0, 0.0, np.deg2rad(60)]))])
assert np.allclose(src.step(None, ps.TURN_LEFT), [0, 0, TURN]) and src.state == ps.PoseFilter.REANCHORED

# Lost on the very first frame: dead-reckon until the first pose, then follow its motion.
first = np.array([5.0, 5.0, 2.0])
src = source([None, None, T_of(first), T_of(ps.se2_compose(first, np.array([FWD, 0, 0])))])
src.step(None, ps.TURN_LEFT)
est = src.step(None, ps.FORWARD)
assert src.state == ps.PoseFilter.REANCHORED and np.allclose(est, [0, 0, TURN])
est = src.step(None, ps.FORWARD)
assert np.allclose(est, [FWD * np.cos(TURN), FWD * np.sin(TURN), TURN], atol=1e-6) and src.state == ps.PoseFilter.OK
print('gate and fallback ok')

# ── Round trip through a real sidecar process (oracle backend) ────────────────
H, W = 48, 64
params = {'w': W, 'h': H, 'fx': 40.0, 'fy': 40.0, 'cx': (W - 1) / 2.0, 'cy': (H - 1) / 2.0,
          'depth_scale': 1000.0, 'loop_closure': True, 'fps': 30.0}


def frame(planar):
    """A frame whose ground-truth pose is the planar pose (x, y, yaw)."""
    x, y, th = planar
    T = ps.Twc_from_habitat(np.array([-y, 0.0, -x]), yaw_quat(th), np.zeros(3), yaw_quat(0.0))
    return (rng.integers(0, 256, (H, W, 3), dtype=np.uint8),
            rng.integers(0, 5000, (H, W), dtype=np.uint16), T)


with tempfile.TemporaryDirectory() as tmp:
    log = os.path.join(tmp, 'slam_sidecar.log')
    client = SidecarClient(resolve_python('', 'oracle'), 'oracle', params, log)
    assert 'oracle' in client.info
    src = ps.PoseSource(client, ps.PoseFilter(FWD, TURN, 0.5, np.deg2rad(20)))
    for episode in range(2):                             # the sidecar outlives an episode
        est = src.begin_episode(frame(np.zeros(3)))
        assert est.dtype == np.float32 and np.allclose(est, 0.0)
        prev = np.zeros(3)
        for a, t in zip(actions, truth):
            # 8 frames per action, as GOAREnv renders them; only the last one's pose counts.
            mid = [frame(prev + (t - prev) * k / 8.0) for k in range(1, 8)]
            est = src.step(mid + [frame(t)], a)
            assert np.allclose(est[:2], t[:2], atol=1e-6) and abs(ps.wrap(est[2] - t[2])) < 1e-6
            prev = t
        assert src.stats() == {'slam_lost_frac': 0.0, 'slam_reanchors': 0}
    # A frame of the wrong size is refused before it reaches the sidecar.
    try:
        client.track([(np.zeros((H, W + 1, 3), np.uint8), np.zeros((H, W + 1), np.uint16), None)])
        raise AssertionError('wrong frame size accepted')
    except ValueError:
        pass
    # A sidecar that dies fails loudly.
    client._proc.kill()
    client._proc.wait()
    try:
        client.reset()
        raise AssertionError('dead sidecar not noticed')
    except RuntimeError as exc:
        assert 'SLAM sidecar' in str(exc)
    client.close()
    assert 'ready: oracle' in open(log).read()
print('sidecar round trip ok')
print('ALL OK')
