"""Resume an evaluation that a time limit cut.

The evaluation streams one row per finished episode to the eval_results.csv of
its run directory, so a run stopped by the time limit keeps the episodes it
finished. Every run of one tag lives under the same tag directory.

  eval_resume.py collect <tag dir> <episode list> <kept csv>
      Writes the rows of the listed episodes found in <tag dir>/*/eval_results.csv
      to <kept csv> (complete rows only, the earliest run first) and prints the
      episodes still to run, comma separated, or an empty line when none is left.
  eval_resume.py merge <kept csv> <new csv> <episode list> <dest csv>
      Writes the kept rows and the rows of the new run to <dest csv> through a
      temporary file, in the order of the episode list. Exits with 1, writing
      nothing, if a listed episode has no row.
"""
import csv
import glob
import os
import sys


def episodes(arg):
    return [int(x) for x in arg.split(',') if x.strip()]


def read_rows(path):
    """Header and the complete episode rows of one results file, as dicts."""
    try:
        with open(path, newline='') as f:
            r = csv.reader(f)
            head = next(r, None)
            if not head:
                return None, []
            rows = []
            for raw in r:
                if len(raw) < len(head):   # row cut while being written
                    continue
                d = dict(zip(head, raw))
                if d.get('condition') == 'MEAN' or not d.get('terminated_reason'):
                    continue
                try:
                    int(d['ep_idx'])
                    float(d['success'])
                except (KeyError, ValueError):
                    continue
                rows.append(d)
            return head, rows
    except OSError:
        return None, []


def write_rows(path, head, rows):
    tmp = f'{path}.tmp{os.getpid()}'
    with open(tmp, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=head, extrasaction='ignore')
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, path)


def collect(tag_dir, ep_arg, kept_csv):
    want = episodes(ep_arg)
    wanted = set(want)
    head, kept = None, {}
    for p in sorted(glob.glob(os.path.join(tag_dir, '*', 'eval_results.csv'))):
        h, rows = read_rows(p)
        if h is None:
            continue
        head = head or h
        for d in rows:
            e = int(d['ep_idx'])
            if e in wanted and e not in kept:
                kept[e] = d
    if kept:
        write_rows(kept_csv, head, [kept[e] for e in want if e in kept])
    print(f'resume: {len(kept)} of {len(want)} episodes kept from earlier runs of this tag',
          file=sys.stderr)
    print(','.join(str(e) for e in want if e not in kept))


def merge(kept_csv, new_csv, ep_arg, dest):
    want = episodes(ep_arg)
    head, rows = None, {}
    for p in (new_csv, kept_csv):
        if not os.path.isfile(p):
            continue
        h, rr = read_rows(p)
        if h is None:
            continue
        head = head or h
        for d in rr:
            rows.setdefault(int(d['ep_idx']), d)
    missing = [e for e in want if e not in rows]
    if missing:
        print(f'merge: no row for {len(missing)} episodes: {missing[:10]}', file=sys.stderr)
        sys.exit(1)
    write_rows(dest, head, [rows[e] for e in want])
    print(f'merge: {len(want)} episodes -> {dest}', file=sys.stderr)


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else ''
    if mode == 'collect' and len(sys.argv) == 5:
        collect(*sys.argv[2:])
    elif mode == 'merge' and len(sys.argv) == 6:
        merge(*sys.argv[2:])
    else:
        sys.exit(__doc__)
