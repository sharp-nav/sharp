#!/usr/bin/env python3
"""Summarise the agent-height navmesh study (sharp/height_study.py).

    python scripts/height_study_report.py [$SHARP_RUNS/height_study]

For every set and height, against the 0.88 m reference computed the same way:
    n            episodes
    unreach      episodes whose goal has no path at this height
    geo+5%       episodes whose geodesic start-goal distance differs by more than 5 %
    path>20%     episodes where more than 20 % of the path lies over 0.5 m from the reference path
    any          episodes with any of the three
    area%        mean change of the scene's navigable area, in percent
    vp_lost%     mean share of goal view points no longer navigable
and, per set, the heights whose rows differ from the next lower height for at
least one episode, so that heights that give the same map can be dropped.
"""
import glob
import os
import sys

import numpy as np
import pandas as pd

REF = 0.88


def load(root):
    frames = [pd.read_csv(f) for f in sorted(glob.glob(os.path.join(root, "height_*.csv")))]
    if not frames:
        sys.exit(f"no height_*.csv under {root}")
    d = pd.concat(frames, ignore_index=True)
    d = d[d.height != "shipped"].copy()
    d["height"] = d.height.astype(float)
    return d


def main():
    root = sys.argv[1] if len(sys.argv) > 1 else f"{os.environ.get('SHARP_RUNS', 'runs')}/height_study"
    d = load(root)
    ref = d[np.isclose(d.height, REF)].set_index(["set", "ep_idx"])
    rows = []
    for (s, h), g in d.groupby(["set", "height"]):
        g = g.set_index(["set", "ep_idx"])
        r = ref.loc[g.index]
        geo_ref = r.geo_m.replace(np.inf, np.nan)
        rel = (g.geo_m.replace(np.inf, np.nan) - geo_ref).abs() / geo_ref
        unreach = ~np.isfinite(g.geo_m)
        geo5 = (rel > 0.05) | (unreach & np.isfinite(r.geo_m))
        path20 = g.path_dev_frac.fillna(0) > 0.20
        rows.append(dict(set=s, height=h, n=len(g), unreach=int(unreach.sum()), **{"geo+5%": int(geo5.sum())},
                         **{"path>20%": int(path20.sum())}, any=int((unreach | geo5 | path20).sum()),
                         **{"area%": 100 * ((g.nav_area_m2 - r.nav_area_m2) / r.nav_area_m2).mean()},
                         **{"vp_lost%": 100 * (1 - g.n_vp_nav / r.n_vp_nav.clip(lower=1)).mean()}))
    t = pd.DataFrame(rows).sort_values(["set", "height"])
    pd.set_option("display.width", 200)
    print(t.to_string(index=False, float_format=lambda x: f"{x:.1f}"))

    print("\nheights that change at least one episode against the next lower height "
          "(geodesic > 2 %, path > 10 %, or reachability):")
    for s, g in d.groupby("set"):
        hs = sorted(g.height.unique())
        changing = []
        for lo, hi in zip(hs[:-1], hs[1:]):
            a = g[np.isclose(g.height, lo)].set_index("ep_idx").sort_index()
            b = g[np.isclose(g.height, hi)].set_index("ep_idx").sort_index()
            geo_a = a.geo_m.replace(np.inf, np.nan)
            geo_b = b.geo_m.replace(np.inf, np.nan)
            diff = ((geo_b - geo_a).abs() / geo_a > 0.02) | (np.isfinite(a.geo_m) != np.isfinite(b.geo_m))
            # path deviation is measured against 0.88; a jump between neighbours is a change
            diff |= (b.path_dev_frac.fillna(0) - a.path_dev_frac.fillna(0)).abs() > 0.10
            n = int(diff.sum())
            if n:
                changing.append(f"{lo:.2f}->{hi:.2f}: {n}")
        print(f"  {s}: " + (", ".join(changing) if changing else "none"))


if __name__ == "__main__":
    main()
