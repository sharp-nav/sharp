#!/usr/bin/env python
"""Look at the goals of the Gibson object-goal set: for every scene and goal
class, render what the agent's camera (640x480, 79 deg, 0.88 m) sees from one
view point of each of up to two instances, turned towards the instance. One
contact sheet per run; the class name is written on each tile, so a wrong goal
(a "toilet" tile showing a sofa, or a wall) is visible at a glance.

    python render_goal_check.py --data <dataset dir> --scenes <dir with gibson/*.glb> --out sheet.png
"""
import argparse
import gzip
import json
import math
import os

import numpy as np
import cv2
import habitat_sim
from habitat_sim.utils.common import quat_from_coeffs


def make_sim(glb):
    spec = habitat_sim.CameraSensorSpec()
    spec.uuid, spec.sensor_type = 'rgb', habitat_sim.SensorType.COLOR
    spec.resolution, spec.position, spec.hfov = [480, 640], [0.0, 0.88, 0.0], 79.0
    agent = habitat_sim.agent.AgentConfiguration()
    agent.sensor_specifications = [spec]
    sim_cfg = habitat_sim.SimulatorConfiguration()
    sim_cfg.scene_id, sim_cfg.gpu_device_id = glb, 0
    return habitat_sim.Simulator(habitat_sim.Configuration(sim_cfg, [agent]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--scenes', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--per-class', type=int, default=2)
    a = ap.parse_args()
    tiles = []
    content = os.path.join(a.data, 'val', 'content')
    for f in sorted(os.listdir(content)):
        scene = f.split('.')[0]
        d = json.load(gzip.open(os.path.join(content, f)))
        sim = make_sim(os.path.join(a.scenes, 'gibson', scene + '.glb'))
        for key, goals in sorted(d['goals_by_category'].items()):
            cat = key.split('_', 1)[1]
            for g in sorted(goals, key=lambda g: -len(g['view_points']))[:a.per_class]:
                c = g['position']
                # the view point closest to 1.2 m from the instance centre, among the
                # better-seeing half of the view points (by their stored iou)
                vps = g['view_points']
                ious = sorted(v['iou'] or 0.0 for v in vps)
                good = [v for v in vps if (v['iou'] or 0.0) >= ious[len(ious) // 2]] or vps
                vp = min(good, key=lambda v: abs(math.hypot(v['agent_state']['position'][0] - c[0],
                                                           v['agent_state']['position'][2] - c[2]) - 1.2))
                st = habitat_sim.AgentState()
                st.position = np.array(vp['agent_state']['position'], dtype=np.float32)
                st.rotation = quat_from_coeffs(vp['agent_state']['rotation'])
                sim.get_agent(0).set_state(st)
                rgb = sim.get_sensor_observations()['rgb'][..., :3]
                tile = cv2.cvtColor(cv2.resize(rgb, (320, 240), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2BGR)
                dist = math.hypot(st.position[0] - c[0], st.position[2] - c[2])
                label = '%s: %s #%d (%.1f m, seen %.0f%%)' % (scene, cat, g['object_id'], dist, 100 * (vp['iou'] or 0))
                cv2.rectangle(tile, (0, 0), (320, 22), (0, 0, 0), -1)
                cv2.putText(tile, label, (5, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
                tiles.append(tile)
        sim.close()
        print('rendered', scene, len(tiles), flush=True)
    cols = 6
    rows = int(math.ceil(len(tiles) / cols))
    sheet = np.full((rows * 240, cols * 320, 3), 255, np.uint8)
    for i, t in enumerate(tiles):
        r, c = divmod(i, cols)
        sheet[r * 240:(r + 1) * 240, c * 320:(c + 1) * 320] = t
    cv2.imwrite(a.out, sheet)
    print('wrote', a.out, sheet.shape)


if __name__ == '__main__':
    main()
