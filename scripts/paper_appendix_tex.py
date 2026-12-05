#!/usr/bin/env python3
"""Fill the appendix tables of paper/sec/X_suppl.tex from the result files.

    python scripts/paper_appendix_tex.py

Every data row of a table is rewritten in place, in the order of the table. A cell with no
complete result is written as \\pend, so the script can be rerun as the runs finish.
"""
import re
import sys

import pandas as pd

from paper_data import *
import numpy as np
TEX = REPO / "paper" / "sec" / "X_suppl.tex"
P = r"\pend"
DSS = ["val", "htest", "mp3d", "gib"]

def spl_s(x): return f"{x:.2f}"[1:] if x < 1 else "1.0"       # .61
def cellrows(tex, label):
    """(start, end) line span of the table with this label."""
    i = next(k for k, l in enumerate(tex) if l.strip() == rf"\label{{{label}}}")
    j = next(k for k in range(i, len(tex)) if tex[k].startswith(r"\end{table}"))
    return i, j
def is_data(l):
    s = l.strip()
    return s.endswith(r"\\") and "&" in s and not s.startswith((r"\multicolumn", "&", "MB &", "Memory budget", "Heights"))
def fill(tex, label, rows, keep=1):
    """rows: one list of cells per data row of the table, in order; None leaves the row as it is.
    keep: number of leading cells of the row that stay."""
    i, j = cellrows(tex, label)
    lines = [k for k in range(i, j) if is_data(tex[k])]
    assert len(lines) == len(rows), (label, len(lines), len(rows))
    for k, r in zip(lines, rows):
        if r is None: continue
        head = re.split(r"\s*&\s*", tex[k].rstrip()[:-2].rstrip())[:keep]
        tex[k] = " & ".join(head + [P if c is None else c for c in r]) + r" \\"

tex = TEX.read_text().split("\n")
OUT = {}   # numbers for the figures

# ---- SHARP at every budget
rows = []
for mb in B11 + [None]:
    r = []
    for ds in DSS:
        s = stats(sharp(ds, mb)) if mb else stats(fixed("fine", ds, None))
        r += [None] * 3 if s is None else [f"{s['sr']:.1f}", f"{s['spl']:.2f}", f"{s['mem']:.1f}"]
    rows.append(r)
fill(tex, "tab:supp_sharp_full", rows)

# ---- perturbed starts
rows = []
for mb in B11:
    r = []
    for ds in ["htest", "mp3d", "gib"]:
        sr, sp = [], []
        for seed in range(1, 11):
            d = load("perturbed", [[EV / f"pert2.5_s{seed}_sharp_{s}" / "policy_guard_on" for s in CHUNKS[ds]]], mb, ds, budget=mb)
            if d is not None: sr.append(100 * d["success"].mean()); sp.append(d["spl"].mean())
        if len(sr) == 10:
            r += [rf"{np.mean(sr):.1f}\,$\pm$\,{np.std(sr, ddof=1):.1f}", rf"{np.mean(sp):.2f}\,$\pm$\,{np.std(sp, ddof=1):.2f}"]
            OUT[f"pert_{ds}_{mb}"] = [float(np.mean(sr)), float(np.std(sr, ddof=1))]
        else: r += [rf"{P}\,$\pm$\,{P}"] * 2
    rows.append(r)
fill(tex, "tab:supp_perturb", rows)

# ---- noise, zero-shot: SR (%) over the three test sets pooled, SHARP then budget cut
def noise(level, mb, arm):
    fr = []
    for ds in ["htest", "mp3d", "gib"]:
        if level == "clean": d = sharp(ds, mb) if arm == "policy_guard_on" else rule("bcut", ds, mb)
        else: d = load(f"noise {level} {arm}", [[EV / f"noise_{level}_{s}" / arm for s in CHUNKS[ds]]], mb, ds, budget=mb)
        if d is None: return None
        fr.append(d)
    return f"{100 * pd.concat(fr)['success'].mean():.1f}"
rows = [[noise(l, mb, arm) for mb in [1, 2, 4, 8, 64]] for arm in ["policy_guard_on", "bcut_guard_on"]
        for l in ["clean", "dn1", "dn2", "dn4", "pn1", "pn2", "pn3"]]
fill(tex, "tab:supp_noise", rows)

# ---- baselines at every budget
def inf_rule(key, fn, ds, mc):
    """Column infinity of a rule-based allocator: its run at INF_FROM, "na" when there is none."""
    if key not in INF_FROM: return "na"
    d = fn(ds, INF_FROM[key])
    if d is None: return "na"
    assert (d["adm_voxels_refused"].astype(float) == 0).all(), (key, ds)
    return stats(d, mc)

for ds, label in zip(DSS, ["tab:supp_base_hval", "tab:supp_base_htest", "tab:supp_base_mp3d", "tab:supp_base_gib"]):
    top, bot = [], []
    for key, fn, unl, mc in BASE_ROWS:
        ss = [stats(fn(ds, mb), mc) for mb in B11] + [stats(fn(ds, None), mc) if unl else inf_rule(key, fn, ds, mc)]
        f = lambda s, g: "--" if s == "na" else (None if s is None else g(s))
        top.append([f(s, lambda s: str(s["solved"])) for s in ss] + [f(s, lambda s: spl_s(s["spl"])) for s in ss])
        bot.append([f(s, lambda s: f"{s['mem']:.1f}") for s in ss] + [""] * 12)
        OUT[f"base_{ds}_{key}"] = [None if s in (None, "na") else [s["solved"], s["spl"], s["mem"]] for s in ss]
    fill(tex, label, top + bot)

# ---- ablations at every budget
for ds, label in zip(DSS, ["tab:supp_abl_hval", "tab:supp_abl_htest", "tab:supp_abl_mp3d", "tab:supp_abl_gib"]):
    rows = []
    for tag in ABL:
        ss = [stats(sharp(ds, mb, f"{tag}_{SEL[tag]}")) for mb in [1, 2, 3, 4, 6, 8, 64, 128]]
        r = [None if s is None else str(s["solved"]) for s in ss] + [None if s is None else spl_s(s["spl"]) for s in ss]
        if ds == "val": r = [f"{int(SEL[tag]) / 1e6:.1f}"] + r
        rows.append(r)
    fill(tex, label, rows)

# ---- MAP-ADAPT refused frames
i, j = cellrows(tex, "tab:supp_mapadapt")
a = next(k for k in range(i, j) if tex[k].startswith("HM3D")); b = next(k for k in range(i, j) if tex[k].startswith("Gibson"))
new = []
for name, ds in [("HM3D validation", "val"), ("HM3D test", "htest"), ("MP3D", "mp3d"), ("Gibson", "gib")]:
    cells = []
    for mb in B11[:-1]:
        d = mapadapt(ds, mb)
        cells.append(P if d is None else f"{100 * (d['frames_refused'] / d['steps']).mean():.1f}")
    new.append(f"{name} & " + " & ".join(cells) + r" \\")
tex[a:b + 1] = new

TEX.write_text("\n".join(tex))
print("audit problems:", sorted(set(AUDIT)))
print("pending cells left:", sum(l.count(P) for l in tex))
