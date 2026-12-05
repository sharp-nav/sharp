"""Write the result CSV of every task of a lane table whose episodes all have a
row in the run directories of its tag, also when the run that wrote them did
not get to collect its CSV (cut by the time limit or stopped by a read error).

  python cluster/randact_finalize.py <task table> [runs root]

When <task table>.peers exists, each of its lines names the result root of
another person running the same tasks; a task done there is copied to this
table's result path, so the lanes of this table skip it.

Prints one line per CSV written and the number of tasks with a result.
"""
import glob
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_resume import episodes, read_rows, write_rows  # noqa: E402

ARM_DIR = 'randact_guard_on'


def peers_of(table):
    try:
        return [l.strip() for l in open(table + '.peers') if l.strip() and not l.startswith('#')]
    except OSError:
        return []


def complete_rows(paths, want):
    """Header and the rows of the listed episodes from these result files, the
    first file first; None when an episode is missing."""
    head, rows = None, {}
    for f in paths:
        h, rr = read_rows(f)
        if h is None:
            continue
        head = head or h
        for d in rr:
            rows.setdefault(int(d['ep_idx']), d)
    if head is None or not all(e in rows for e in want):
        return None
    return head, [rows[e] for e in want]


def main(table, runs_root):
    peers = peers_of(table)
    n_done = n_all = 0
    for line in open(table):
        p = line.split()
        if not p:
            continue
        n_all += 1
        mb, eps, root, suffix, csv_path = p[2], p[3], p[4], p[6], p[7]
        if os.path.isfile(csv_path):
            n_done += 1
            continue
        want = episodes(eps)
        tag = os.path.join(runs_root, 'rl_eval', f'eval_{mb}mb_two_axes_{ARM_DIR}{suffix}')
        got = complete_rows(sorted(glob.glob(os.path.join(tag, '*', 'eval_results.csv'))), want)
        how = 'wrote'
        if got is None:
            rel = os.path.relpath(csv_path, root)
            for peer in peers:
                got = complete_rows([os.path.join(peer, rel)], want)
                if got is not None:
                    how = f'imported from {peer}:'
                    break
        if got is not None:
            os.makedirs(os.path.dirname(csv_path), exist_ok=True)
            write_rows(csv_path, *got)
            n_done += 1
            print(f'{how} {csv_path} ({len(want)} episodes)')
    print(f'{n_done}/{n_all} tasks with a result')


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else f"{os.environ.get('SHARP_RUNS', 'runs')}")
