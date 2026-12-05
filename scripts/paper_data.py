"""Loaders for the paper tables and figures.

Every cell is read from the result CSVs under runs/eval_two_axes and runs/eval_baselines,
checked against the episode list of its set, its budget and its memory bound, and returned
only when every episode of the set is there. AUDIT collects what failed a check and DATES
the days on which the files of each row were written.
"""
import os, re, glob, datetime
from pathlib import Path
import pandas as pd

R = Path(f"{os.environ.get('SHARP_RUNS', 'runs')}"); EV = R / "eval_two_axes"; BL = R / "eval_baselines"
REPO = Path(__file__).resolve().parent.parent
def _list(name): return [int(t) for t in (REPO / "cluster" / name).read_text().replace("\n", "").split(",") if t.strip()]
EPS = {"val": _list("eval_episodes_hm3d_val60.txt"), "htest": _list("eval_episodes_hm3d_test84.txt"),
       "mp3d": _list("eval_episodes_mp3d_test38.txt"), "gib": _list("eval_episodes_gibson_test121.txt")}
CHUNKS = {"val": ["val20", "sens9", "hval60_c0", "hval60_c1"], "htest": [f"htest84_c{c}" for c in range(3)],
          "mp3d": ["mp3d45_c0", "mp3d45_c1"], "gib": [f"gib147_c{c}" for c in range(3)]}
B11 = [1, 2, 3, 4, 5, 6, 8, 16, 32, 64, 128]
PAPER = "stg_rw_refuse_ref300_4500000"
PARAM = {"bcut": ("tau0.95", "bcut_guard_on"), "reserve": ("k2", "reserve_guard_on"), "radius": ("r5", "radius_guard_on"),
         "forget": ("r3", "forget_guard_on")}
# budget at which each rule-based allocator stands for "no memory limit": the guard refuses no voxel there
INF_FROM = {"bcut": 1024, "reserve": 1024, "radius": 64, "forget": 64}
AUDIT = []   # (what, problem)
DATES = {}   # what -> set of dates

def _read(folders, mb):
    fr = []
    for f in folders:
        p = Path(f) / f"mem{mb}mb.csv"
        if not p.exists(): return None
        d = pd.read_csv(p); d = d[d["condition"] != "MEAN"].copy()
        d["_date"] = datetime.date.fromtimestamp(p.stat().st_mtime).isoformat()
        fr.append(d)
    return pd.concat(fr) if fr else None

def load(what, cands, mb, ds, budget=None, memcol="mem_max_mb"):
    """First candidate folder list that holds every episode of the set exactly once."""
    want = set(EPS[ds])
    for folders in cands:
        d = _read(folders, mb)
        if d is None: continue
        d = d[d["ep_idx"].astype(int).isin(want)]
        dup = d[d.duplicated("ep_idx", keep=False)]
        if len(dup):
            g = dup.groupby("ep_idx")[["success", "steps"]].nunique().max().max()
            if g > 1: AUDIT.append((what, f"{ds} {mb} MB: duplicated episodes with different results"))
            d = d.drop_duplicates("ep_idx")
        if set(d["ep_idx"].astype(int)) != want: continue
        if budget is not None:
            if not (d["budget_mb"].astype(float) == float(budget)).all(): AUDIT.append((what, f"{ds} {mb} MB: budget column differs"))
            over = (d[memcol].astype(float) > budget + 1e-6).sum()
            if over: AUDIT.append((what, f"{ds} {mb} MB: {over} episodes above the budget, max {d[memcol].astype(float).max():.2f}"))
        DATES.setdefault((what, ds), set()).update(d["_date"].unique())
        return d
    return None

def sharp(ds, mb, tag=PAPER):
    return load(f"policy {tag}", [[EV / f"ckpt_eval_{tag}_{s}" / "policy_guard_on" for s in CHUNKS[ds]]], mb, ds, budget=mb)

def rule(name, ds, mb):
    p, arm = PARAM[name]
    return load(name, [[BL / name / p / s / arm for s in CHUNKS[ds]]], mb, ds, budget=mb)

def fixed(kind, ds, mb=None):
    """mb None: unlimited."""
    cap = mb is not None; arm = f"{kind}_guard_on" if cap else f"{kind}_nocap"; sub = "cap" if cap else "nocap"
    def one(s):
        f = BL / kind / sub / s / arm
        if (f / f"mem{mb if cap else 64}mb.csv").exists() or kind == "medium": return f
        if s in ("val20", "sens9"): return EV / f"2026-10-05_final_{s}_s1" / arm
        if s.startswith("mp3d45"): return EV / "2026-10-05_final_mp3d45_s1" / arm
        if s.startswith("gib147"): return EV / f"2026-10-07_final_gibson147_{s[-2:]}" / arm
        return f
    c = [list(dict.fromkeys(one(s) for s in CHUNKS[ds]))]
    if ds == "htest" and not cap and kind != "medium": c.append([EV / f"hm3dpool_nocap_c{k}" / arm for k in range(8)])
    return load(f"{kind} {'budget' if cap else 'unlimited'}", c, mb if cap else 64, ds, budget=mb if cap else None)

def mapadapt(ds, mb=None):
    cap = mb is not None; arm = "mapadapt_guard_on" if cap else "mapadapt_nocap"
    sets = [f"htcand84_c{c}" for c in range(3)] if ds == "htest" else CHUNKS[ds]
    return load(f"mapadapt {'budget' if cap else 'unlimited'}", [[BL / "mapadapt" / ("cap" if cap else "nocap") / s / arm for s in sets]],
                mb if cap else 64, ds, budget=mb if cap else None, memcol="mem_a_max_mb")

def stats(d, memcol="mem_max_mb"):
    if d is None: return None
    return dict(n=len(d), solved=int(d["success"].sum()), sr=100 * d["success"].mean(), spl=d["spl"].mean(), mem=d[memcol].astype(float).mean())

# rows of the baseline tables, in table order: (key, loader(ds, mb or None), has an unlimited run, memory column)
BASE_ROWS = [("sharp", lambda ds, mb: sharp(ds, mb) if mb else None, False, "mem_max_mb"),
             ("mapadapt", mapadapt, True, "mem_a_max_mb"),
             ("coarse", lambda ds, mb: fixed("coarse", ds, mb), True, "mem_max_mb"),
             ("medium", lambda ds, mb: fixed("medium", ds, mb), True, "mem_max_mb"),
             ("fine", lambda ds, mb: fixed("fine", ds, mb), True, "mem_max_mb"),
             ("bcut", lambda ds, mb: rule("bcut", ds, mb) if mb else None, False, "mem_max_mb"),
             ("reserve", lambda ds, mb: rule("reserve", ds, mb) if mb else None, False, "mem_max_mb"),
             ("radius", lambda ds, mb: rule("radius", ds, mb) if mb else None, False, "mem_max_mb"),
             ("forget", lambda ds, mb: rule("forget", ds, mb) if mb else None, False, "mem_max_mb")]

ABL = [("stg_rw_refuse_ref300"), ("r3_curr_no_stage1"), ("r3_curr_no_stage2"), ("r3_curr_stage3_only"),
       ("r3_rw_no_dpath"), ("r3_rw_no_unreach"), ("r3_rw_no_clear"), ("r3_rw_no_refuse"), ("r3_rw_no_alloc"), ("r3_rw_success"),
       ("r3_obs_no_budget"), ("r3_obs_no_admit"), ("r3_obs_no_values"), ("r3_obs_no_levels"), ("r3_obs_no_prices"), ("r3_obs_budget_only"),
       ("r3_vf_real_only")]
# checkpoint each run keeps: most solved validation runs over 7 budgets, ties by SPL, then the earlier one (scripts/select_ckpt.py)
SEL = {"stg_rw_refuse_ref300": "4500000", "r3_base_s2": "4000000", "r3_curr_no_stage1": "4000000", "r3_curr_no_stage2": "2500000",
       "r3_curr_stage3_only": "1000000", "r3_rw_no_dpath": "4500000", "r3_rw_no_unreach": "5000000", "r3_rw_no_clear": "3500000",
       "r3_rw_no_refuse": "1000000", "r3_rw_no_alloc": "4000000", "r3_rw_success": "4000000", "r3_obs_no_budget": "4500000",
       "r3_obs_no_admit": "2000000", "r3_obs_no_values": "4000000", "r3_obs_no_levels": "3000000", "r3_obs_no_prices": "4000000",
       "r3_obs_budget_only": "1500000", "r3_vf_real_only": "4000000"}
