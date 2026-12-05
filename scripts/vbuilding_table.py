#!/usr/bin/env python
"""Tab. S26 (supp. Sec. 11): SHARP, Budget cut, All fine and All coarse on the virtual buildings.

For every building and run: success rate (%) and the mean and maximum over the episodes of the peak 3D map
memory (MB). Reads the result CSVs that cluster/make_tasks_vbuilding.py's tables write.

    python scripts/vbuilding_table.py hm2 hm3 hm4 hm5 [--root <result root>] [--budgets 2,8,16,32,64]
                                      [--episodes-csv out.csv] [--tex]

A run missing for some episode is reported (n= column) and its row is computed over the episodes present.
"""
import argparse
import csv
import glob
import os
import sys

COLS = ['success', 'spl', 'steps', 'path_len_m', 'mem_max_mb', 'min_dtg', 'initial_dtg',
        'adm_frac_steps_refusing', 'terminated_reason']

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument('buildings', nargs='+')
ap.add_argument('--root', default=f'{os.environ.get("SHARP_RUNS", "runs")}/eval_vbuilding')
ap.add_argument('--budgets', default='2,8,16,32,64')
ap.add_argument('--episodes-csv', help='also write one row per (building, episode, run)')
ap.add_argument('--tex', action='store_true', help='print LaTeX rows instead of a text table')
a = ap.parse_args()
budgets = [int(b) for b in a.budgets.split(',') if b]

# (label, budget label, method folder, param folder, arm dir, budget MB of the CSV)
RUNS = [('All fine', 'none', 'fine', 'nocap', 'fine_nocap', 64),
        ('All coarse', 'none', 'coarse', 'nocap', 'coarse_nocap', 64)] + \
       [('Budget cut', str(mb), 'bcut', 'tau0.95', 'bcut_guard_on', mb) for mb in budgets] + \
       [('SHARP', str(mb), 'sharp', 'refuse300_4.5M', 'policy_guard_on', mb) for mb in budgets]


def episode_row(path):
    """The one episode row of a result CSV (the MEAN summary row dropped), or None."""
    if not os.path.exists(path):
        return None
    rows = [r for r in csv.DictReader(open(path)) if r.get('condition') != 'MEAN']
    return rows[0] if len(rows) == 1 else None


per_ep = csv.writer(open(a.episodes_csv, 'w', newline='')) if a.episodes_csv else None
if per_ep:
    per_ep.writerow(['building', 'ep', 'method', 'budget'] + COLS)

stats = {}   # (label, budget label, building) -> (n, sr, mean, max)
for name in a.buildings:
    eps = sorted({int(d.rsplit('_e', 1)[1]) for d in glob.glob(f'{a.root}/*/*/{name}_e*')})
    if not eps:
        sys.exit(f'no results for {name} under {a.root}')
    for label, blabel, meth, param, adir, mb in RUNS:
        succ, mem = [], []
        for e in eps:
            r = episode_row(f'{a.root}/{meth}/{param}/{name}_e{e}/{adir}/mem{mb}mb.csv')
            if per_ep:
                per_ep.writerow([name, e, label, blabel] + ([r.get(c, '') for c in COLS] if r else ['missing']))
            if r is None:
                continue
            succ.append(float(r['success']))
            mem.append(float(r['mem_max_mb']))
        if succ:
            stats[(label, blabel, name)] = (len(succ), 100.0 * sum(succ) / len(succ),
                                            sum(mem) / len(mem), max(mem))

if a.tex:
    for label, blabel, *_ in RUNS:
        cells = []
        for name in a.buildings:
            s = stats.get((label, blabel, name))
            cells += ['%.0f & %.0f & %.0f' % s[1:] if s else '-- & -- & --']
        print(f'{label} & {blabel} & ' + ' & '.join(cells) + r' \\')
else:
    head = f'{"Method":<12}{"Budget":>7}' + ''.join(f'  | {n:^24}' for n in a.buildings)
    print(head)
    print(f'{"":<19}' + ''.join(f'  | {"n":>3} {"SR":>5} {"Mean":>6} {"Max":>6} ' for _ in a.buildings))
    for label, blabel, *_ in RUNS:
        cells = ''
        for name in a.buildings:
            s = stats.get((label, blabel, name))
            cells += '  | %3d %5.0f %6.0f %6.0f ' % s if s else f'  | {"-":>3} {"-":>5} {"-":>6} {"-":>6} '
        print(f'{label:<12}{blabel:>7}' + cells)
