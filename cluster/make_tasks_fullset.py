#!/usr/bin/env python
"""Task tables (cluster/rl_eval_baselines.sbatch format) for the baselines on the point-goal test episodes
outside the 243 resolution-sensitive ones, so the full-set tables (every test episode) get their baseline rows.
Standard setting: exact poses, no noise.

Episodes (1,673), in cluster/:
    eval_episodes_hm3d_other343.txt    the 427 same-floor HM3D test-scene episodes (l0_goal_dh_m < 0.5 in the
                                       winnability sweep) minus HM3D test 84 and the 4 used in development
                                       (264, 594, 1353, 1881)
    eval_episodes_mp3d_other457.txt    the 495 MP3D val episodes minus MP3D 38
    eval_episodes_gibson_other873.txt  the 994 Gibson val episodes minus Gibson 121

Tables (one line = one method, one budget, up to 16 episodes; 8 for the slow ones):
    tasks_fullbase.txt  Budget cut tau 0.95, All coarse / fine / medium with the guard, Reserve k 2,
                        Fine near coarse far r 5, Fine near erase far r 3, at 1 2 4 8 64 MB; without a
                        budget: All medium and the two radius rules with guard_admit=false. (All fine and
                        All coarse without a budget: cluster/launch_baselines.sh.)
    tasks_mapadapt.txt  MAP-ADAPT with the guard (arm 17) at 1 2 4 8 64 MB, and without a budget (arm 16)
    tasks_randact.txt   Random actions with the guard (arm 14) at 1 2 4 8 64 MB, and without a budget (arm 15)
Order: 2, 8, 1, 4, 64 MB, then no budget; inside a budget one method at a time. With --check every table
starts with a check block on MP3D 38 (2 MB; also no budget for MAP-ADAPT and Random actions), to compare per
episode with the paper's MP3D table before the long runs.

    python cluster/make_tasks_fullset.py [--root <result root>] [--out <dir>] [--check]

The tables are long (about 6,000 lines in all): run them with cluster/claim_worker.sh, e.g.
    TASKS=$PWD/cluster/tasks/tasks_fullbase.txt CLAIMS=$SHARP_RUNS/claims/fullbase LIMIT_MIN=239 \\
      sbatch --array=0-19 --time=239 --gpus=1 cluster/claim_worker.sh
MAP-ADAPT needs the binding (third_party/mapadapt/README.md).
Results: <root>/<method>/<param>/<set>_c<k>/<arm dir>/mem<B>mb.csv
"""
import argparse
import math
import os

HERE = os.path.dirname(os.path.abspath(__file__))

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument('--root', default=f'{os.environ.get("SHARP_RUNS", "runs")}/eval_fullbase/point', help='result root')
ap.add_argument('--out', default=os.path.join(HERE, 'tasks'))
ap.add_argument('--check', action='store_true', help='start every table with the MP3D 38 check block')
a = ap.parse_args()


def ids(name):
    f = os.path.join(HERE, f'eval_episodes_{name}.txt')
    return [int(x) for x in open(f).read().replace('\n', ',').split(',') if x.strip()]


m38 = ids('mp3d_test38')
SETS = [('hm3d', 'other_hm3d343', ids('hm3d_other343')), ('mp3d', 'other_mp3d457', ids('mp3d_other457')),
        ('gib', 'other_gib873', ids('gibson_other873'))]
assert [len(s[2]) for s in SETS] == [343, 457, 873] and len(m38) == 38
HAB = {'hm3d': 'goal_mode=point', 'mp3d': 'goal_mode=point habitat=mp3d dataset_split=val',
       'gib': 'goal_mode=point habitat=gibson dataset_split=val'}
ARM_DIR = {2: 'bcut_guard_on', 3: 'fine_guard_on', 4: 'coarse_guard_on', 7: 'reserve_guard_on', 8: 'radius_guard_on',
           9: 'forget_guard_on', 10: 'medium_guard_on', 11: 'medium_nocap', 14: 'randact_guard_on',
           15: 'randact_nocap', 16: 'mapadapt_nocap', 17: 'mapadapt_guard_on'}
# (method folder, param folder, arm, overrides), the paper's parameter for every baseline
BASE_CAP = [('bcut', 'tau0.95', 2, 'bcut.f_target=0.95'), ('coarse', 'cap', 4, ''), ('fine', 'cap', 3, ''),
            ('medium', 'cap', 10, ''), ('reserve', 'k2', 7, 'reserve.k_steps=2'),
            ('radius', 'r5', 8, 'value_radius_m=5'), ('forget', 'r3', 9, 'value_radius_m=3 forget_radius_m=3')]
BASE_NOCAP = [('medium', 'nocap', 11, ''), ('radius', 'nocap', 8, 'value_radius_m=5 guard_admit=false'),
              ('forget', 'nocap', 9, 'value_radius_m=3 forget_radius_m=3 guard_admit=false')]


def chunks(eps, size):
    n = math.ceil(len(eps) / size)
    per = math.ceil(len(eps) / n)
    out = [eps[c * per:(c + 1) * per] for c in range(n)]
    assert sum(map(len, out)) == len(eps) and all(out)
    return out


def line(meth, param, arm, ovr, mb, ds, name, eps):
    root = f'{a.root}/{meth}/{param}'
    o = ' '.join(x for x in (HAB[ds], ovr) if x)
    return (f'{arm} {mb} {",".join(map(str, eps))} {root} {name} _fb_{meth}_{param}_{name} '
            f'{root}/{name}/{ARM_DIR[arm]}/mem{mb}mb.csv {o}')


def table(cap, nocap, check_nocap, size, check_size):
    """cap / nocap: lists of (method, param, arm, overrides); size(mb) -> episodes per line."""
    lines = []
    if a.check:
        for m in cap:
            lines += [line(*m, 2, 'mp3d', f'check_mp3d38_c{k}', ch) for k, ch in enumerate(chunks(m38, check_size))]
        for m in (nocap if check_nocap else []):
            lines += [line(*m, 64, 'mp3d', f'check_mp3d38_c{k}', ch) for k, ch in enumerate(chunks(m38, check_size))]
    n_check = len(lines)
    for mb in (2, 8, 1, 4, 64):
        for m in cap:
            for ds, s, eps in SETS:
                lines += [line(*m, mb, ds, f'{s}_c{k}', ch) for k, ch in enumerate(chunks(eps, size(mb)))]
    for m in nocap:
        for ds, s, eps in SETS:
            lines += [line(*m, 64, ds, f'{s}_c{k}', ch) for k, ch in enumerate(chunks(eps, size(64)))]
    assert len({l.split()[6] for l in lines}) == len(lines)
    return lines, n_check


os.makedirs(a.out, exist_ok=True)
TABLES = {
    'fullbase': (BASE_CAP, BASE_NOCAP, False, lambda mb: 16, 16),
    # MAP-ADAPT: 5 to 8 minutes per episode
    'mapadapt': ([('mapadapt', 'cap', 17, '')], [('mapadapt', 'nocap', 16, '')], True, lambda mb: 8, 8),
    # Random actions: about 2 minutes per episode up to 8 MB, 7 at 64 MB and without a budget
    'randact': ([('randact', 'seed1', 14, '')], [('randact', 'nocap', 15, '')], True,
                lambda mb: 16 if mb <= 8 else 8, 8),
}
for name, (cap, nocap, check_nocap, size, check_size) in TABLES.items():
    lines, n_check = table(cap, nocap, check_nocap, size, check_size)
    path = os.path.join(a.out, f'tasks_{name}.txt')
    open(path, 'w').write('\n'.join(lines) + '\n')
    print(f'{os.path.relpath(path)}: {len(lines)} lines ({n_check} check), '
          f'{sum(len(l.split()[2].split(",")) for l in lines)} episode runs')
