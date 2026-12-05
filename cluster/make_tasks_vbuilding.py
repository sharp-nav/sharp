#!/usr/bin/env python
"""Task tables (cluster/rl_eval_baselines.sbatch format) for one virtual building (supp. Sec. 11, Tab. S26).

One line per (episode, method, budget):
    fine    All fine without a budget (arm 5, logged at 64 MB)
    coarse  All coarse without a budget (arm 6, logged at 64 MB)
    sharp   SHARP with the guard (arm 0) at every budget
    bcut    Budget cut with the guard (arm 2, bcut.f_target=0.95, its paper parameter) at every budget
The All fine runs are the long ones, so they get their own table: tasks_<name>_fine.txt and
tasks_<name>_rest.txt. A run whose result CSV already exists is left out, so the command doubles as resume.
Overrides come from the building's report (map size and downscaling for its extent) plus the step limit.

    python cluster/make_tasks_vbuilding.py hm5 [--budgets 2,8,16,32,64] [--methods fine,coarse,sharp,bcut]
                                               [--max-steps 3000] [--out cluster/tasks]

Then, with the building named in VBUILDING (configs/habitat/vbuilding.yaml reads it) and the paper policy:
    VBUILDING=hm5 CKPT_ON=$PWD/checkpoints/sharp_4.5M/policy.zip \\
      sbatch --array=0-<n-1> --export=ALL,TASKS=<table> cluster/rl_eval_baselines.sbatch
Results: <root>/<method>/<param>/<name>_e<episode>/<arm dir>/mem<B>mb.csv; scripts/vbuilding_table.py
turns them into Tab. S26.
"""
import argparse
import json
import os

# method -> (param folder, arm, arm dir, extra overrides, budgets: None = the --budgets list)
METHODS = {
    'fine':   ('nocap', 5, 'fine_nocap', '', [64]),
    'coarse': ('nocap', 6, 'coarse_nocap', '', [64]),
    'sharp':  ('refuse300_4.5M', 0, 'policy_guard_on', '', None),
    'bcut':   ('tau0.95', 2, 'bcut_guard_on', ' bcut.f_target=0.95', None),
}

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument('name', help='building name, e.g. hm2 .. hm5 (Tab. S26) or vb01')
ap.add_argument('--data', default=f'{os.environ.get("SHARP_DATA", "data")}/data/vbuilding',
                help='folder with <name>_report.json (the --out of build_virtual_building.py)')
ap.add_argument('--root', default=f'{os.environ.get("SHARP_RUNS", "runs")}/eval_vbuilding', help='result root')
ap.add_argument('--budgets', default='2,8,16,32,64')
ap.add_argument('--methods', default='fine,coarse,sharp,bcut')
ap.add_argument('--max-steps', type=int, default=3000)
ap.add_argument('--episodes', default='', help='comma list of episode indices (default: all)')
ap.add_argument('--out', default=os.path.dirname(os.path.abspath(__file__)))
a = ap.parse_args()

rep = json.load(open(os.path.join(a.data, f'{a.name}_report.json')))
eps = [int(e) for e in a.episodes.split(',') if e] or list(range(int(rep['episodes'])))
ovr = f"{rep['overrides']} dataset_split=val goal_mode=point max_episode_length={a.max_steps}"
budgets = [int(b) for b in a.budgets.split(',') if b]

tables, skipped = {'fine': [], 'rest': []}, 0
for method in a.methods.split(','):
    param, arm, arm_dir, extra, mbs = METHODS[method]
    root = f'{a.root}/{method}/{param}'
    for mb in (mbs or budgets):
        for e in eps:
            s = f'{a.name}_e{e}'
            csv = f'{root}/{s}/{arm_dir}/mem{mb}mb.csv'
            if os.path.exists(csv):
                skipped += 1
                continue
            line = f'{arm} {mb} {e} {root} {s} _vb_{method}_{param}_{s} {csv} {ovr}{extra}'
            tables['fine' if method == 'fine' else 'rest'].append(line)

os.makedirs(a.out, exist_ok=True)
for tag, lines in tables.items():
    path = os.path.join(a.out, f'tasks_{a.name}_{tag}.txt')
    with open(path, 'w') as f:
        f.write('\n'.join(lines) + ('\n' if lines else ''))
    if lines:
        print(f'VBUILDING={a.name} CKPT_ON=$PWD/checkpoints/sharp_4.5M/policy.zip '
              f'sbatch --array=0-{len(lines) - 1} --export=ALL,TASKS=$PWD/{os.path.relpath(path)} '
              f'cluster/rl_eval_baselines.sbatch')
print(f'{a.name}: {len(eps)} episodes; {len(tables["fine"])} All fine lines, {len(tables["rest"])} other lines, '
      f'{skipped} already done; overrides: {ovr}')
