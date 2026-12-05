#!/usr/bin/env python
"""MP3D object-goal episodes for this project, from Habitat's MP3D ObjectNav
validation split (objectnav_mp3d_v1/val: 2195 episodes, 11 scenes, 21 classes).

Habitat's goals already follow the HM3D rule: every goal instance carries view
points from Habitat's generator, kept where the object is in view (their "iou"),
and success is STOP within 0.1 m of one. So the goals are taken as they are.
What changes:

  - only the agent's 6 goal classes (chair, sofa, plant, bed, toilet,
    tv_monitor), with HM3D's task ids, so the agent's class mapping applies
    unchanged (MP3D numbers its 21 classes differently);
  - only scenes present under --scenes (mp3d/<scene>/<scene>.glb and .navmesh);
  - only same-floor episodes, as on HM3D: the start and its point goal (the view
    point nearest by geodesic distance, sharp/rl/goal_resolve.py) at most
    --max-dh apart in height (HM3D test 84: every episode within 0.06 m, the
    other-floor ones 2.7 m or more).

Episodes keep Habitat's order (scenes in name order, file order within a scene);
info.mp3d_index is the episode's position in Habitat's content file.

    python build_mp3d_objnav.py --src <objectnav_mp3d_v1> --scenes <3dv/data> --out <dir>
"""
import argparse
import collections
import gzip
import json
import os

import numpy as np

SIX = ['chair', 'sofa', 'plant', 'bed', 'toilet', 'tv_monitor']
HM3D_TASK_IDS = {'chair': 0, 'bed': 1, 'plant': 2, 'toilet': 3, 'tv_monitor': 4, 'sofa': 5}


def nearest_view_point(pf, start, ends):
    """(geodesic m, index into ends) of the view point nearest start by geodesic distance."""
    import habitat_sim
    best = (float('inf'), -1)
    p = habitat_sim.ShortestPath()
    p.requested_start = s = np.asarray(start, dtype=np.float32)
    E = np.asarray(ends, dtype=np.float32)
    eucl = np.linalg.norm(E - s, axis=1)
    for i in np.argsort(eucl):          # geodesic >= euclidean: stop once no closer end can win
        if eucl[i] >= best[0]:
            break
        p.requested_end = E[i]
        if pf.find_path(p) and p.geodesic_distance < best[0]:
            best = (float(p.geodesic_distance), int(i))
    return best


def main():
    import habitat_sim
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--src', required=True)
    ap.add_argument('--scenes', required=True, help='directory holding mp3d/<scene>/<scene>.glb')
    ap.add_argument('--out', required=True)
    ap.add_argument('--max-dh', type=float, default=0.5)
    a = ap.parse_args()
    content = os.path.join(a.src, 'val', 'content')
    os.makedirs(os.path.join(a.out, 'val', 'content'), exist_ok=True)
    cats = {'category_to_task_category_id': HM3D_TASK_IDS,
            'category_to_scene_annotation_category_id': dict(HM3D_TASK_IDS)}
    with gzip.open(os.path.join(a.out, 'val', 'val.json.gz'), 'wt') as f:
        json.dump(dict(episodes=[], **cats), f)
    report, total = [], collections.Counter()
    for fn in sorted(os.listdir(content)):
        scene = fn.split('.')[0]
        navmesh = os.path.join(a.scenes, 'mp3d', scene, scene + '.navmesh')
        d = json.load(gzip.open(os.path.join(content, fn)))
        n6 = sum(e['object_category'] in SIX for e in d['episodes'])
        if not os.path.isfile(navmesh):
            report.append('%-12s skipped: scene not under %s (%d episodes of the 6 classes)' % (scene, a.scenes, n6))
            total['skipped_missing_scene'] += n6
            continue
        pf = habitat_sim.PathFinder()
        assert pf.load_nav_mesh(navmesh), navmesh
        goals = {k: v for k, v in d['goals_by_category'].items() if any(k.endswith('_' + c) for c in SIX)}
        out, stat = [], collections.Counter()
        for i, e in enumerate(d['episodes']):
            cat = e['object_category']
            if cat not in SIX:
                continue
            stat['six'] += 1
            key = '%s_%s' % (os.path.basename(e['scene_id']), cat)
            ends = [vp['agent_state']['position'] for g in goals[key] for vp in g['view_points']]
            geo, j = nearest_view_point(pf, e['start_position'], ends)
            if j < 0:
                stat['unreachable'] += 1
                continue
            dh = abs(float(ends[j][1]) - float(e['start_position'][1]))
            if dh > a.max_dh:
                stat['other_floor'] += 1
                continue
            e = dict(e)
            e['info'] = dict(e.get('info') or {}, mp3d_index=i, point_goal_geodesic=geo, point_goal_dh_m=dh)
            out.append(e)
            stat['kept'] += 1
        used = {'%s_%s' % (os.path.basename(e['scene_id']), e['object_category']) for e in out}
        goals = {k: v for k, v in goals.items() if k in used}
        with gzip.open(os.path.join(a.out, 'val', 'content', fn), 'wt') as f:
            json.dump(dict(goals_by_category=goals, episodes=out, **cats), f)
        geo = sorted(e['info']['point_goal_geodesic'] for e in out)
        report.append('%-12s episodes of the 6 classes %3d: kept %3d, other floor %3d, unreachable %d | classes %s '
                      '| geodesic to point goal median %.1f m'
                      % (scene, stat['six'], stat['kept'], stat['other_floor'], stat['unreachable'],
                         dict(collections.Counter(e['object_category'] for e in out)),
                         geo[len(geo) // 2] if geo else float('nan')))
        total.update(stat)
    report.append('TOTAL %s' % dict(total))
    print('\n'.join(report))
    with open(os.path.join(a.out, 'BUILD_REPORT.txt'), 'w') as f:
        f.write('\n'.join(report) + '\n')


if __name__ == '__main__':
    main()
