#!/usr/bin/env python3
"""Tables of the non-learned baselines, as markdown on the terminal or as the
tables of paper/reports/baselines.tex.

    python scripts/baselines_tex.py                 # markdown: every sweep, the best parameters, the comparison
    python scripts/baselines_tex.py --tex           # refresh the tables of paper/reports/baselines.tex in place,
                                                    # between the markers % BEGIN TABLE <name> ... % END TABLE <name>
    python scripts/baselines_tex.py --init          # write the whole paper/reports/baselines.tex (text and tables)
    python scripts/baselines_tex.py --select-on HM3D-val   # choose each baseline's parameter per budget on the HM3D validation episodes
                                                    # and apply it to every dataset (default: per dataset)
    python scripts/baselines_tex.py --chosen HM3D-val     # the chosen parameters, as cluster/launch_baselines.sh reads them

Each swept baseline has one parameter for every budget: the value with the
most episodes solved on the selection dataset, summed over the budgets of that
dataset, ties by mean SPL. --per-budget chooses one value per budget instead.

The baseline results are the CSVs cluster/launch_baselines.sh collects under
runs/eval_baselines/<baseline>/<param>/<set>/<arm dir>/mem<B>mb.csv. The policy
and the fixed resolutions come from the folders of the main experiments under
runs/eval_two_axes/. A cell with no result yet is printed as --.
"""
import argparse
import os
import re
import sys
from pathlib import Path

import pandas as pd

# RUNS_ROOT points the script at a mounted copy of scratch (e.g. an sftp mount).
RUNS = Path(os.environ.get("RUNS_ROOT", f"{os.environ.get('SHARP_RUNS', 'runs')}"))
BL = RUNS / "eval_baselines"
EV = RUNS / "eval_two_axes"
TEX = Path(__file__).resolve().parent.parent / "paper" / "reports" / "baselines.tex"
BUDGETS = [1, 2, 3, 4, 5, 6, 8, 16, 32, 64]
OBJNAV_BUDGETS = [2, 4, 8, 16, 32, 64]   # the six budgets of the earlier object-goal sets

# dataset -> (episodes, set folders of the baselines, policy folders, reference folders)
# A reference folder "bl:<set>" is a set of the baseline launcher (fine and
# coarse under runs/eval_baselines/), any other name a folder of runs/eval_two_axes/.
DATASETS = {
    "HM3D-val": (60, ["val20", "sens9", "hval60_c0", "hval60_c1"],
                 [],
                 ["2026-10-05_final_val20_s1", "2026-10-05_final_sens9_s1", "bl:hval60_c0", "bl:hval60_c1"]),
    "HM3D-test": (84, [f"htest84_c{c}" for c in range(3)],
                  [], [f"bl:htest84_c{c}" for c in range(3)]),
    "MP3D": (45, ["mp3d45_c0", "mp3d45_c1"],
             ["2026-10-11_ckpt4000000_mp3d45"], ["2026-10-05_final_mp3d45_s1"]),
    "Gibson": (147, [f"gib147_c{c}" for c in range(3)],
               [f"2026-10-11_ckpt4000000_gibson147_c{c}" for c in range(3)],
               [f"2026-10-07_final_gibson147_c{c}" for c in range(3)]),
    # Object goal (cluster/launch_baselines.sh sets objnav20 / objnav100). No
    # reference folders: the fine and coarse rows come from the `fine` and
    # `coarse` baselines of the same launcher.
    "ObjNav20": (20, ["objnav20"], ["ckpt_eval_objnav_v0_4250000_sens20"], []),
    "ObjNav30": (30, ["objnav30_c0", "objnav30_c1"], [], []),   # the sweep set, no policy row
    "ObjNav100": (100, [f"objnav100_c{c}" for c in range(5)],
                  [f"objnav100_v0_5M_s{c:02d}" for c in range(5)], []),
    # Object goal on the final HM3D splits (cluster/README_splits.md): the
    # parameters are chosen on the validation episodes and the test episodes
    # are run only at the chosen values. Name the policy evaluation folders of
    # these sets here to get the policy row.
    "ObjNav-val": (60, ["objnav_val60"], [], []),
    "ObjNav-test": (84, ["objnav_test84"], [], []),
}
# dataset -> file with the episodes that count (the validation: 4 episodes in
# each of 15 scenes, out of the val20, sens9 and hval60 runs)
KEEP_FILE = {"HM3D-val": Path(__file__).resolve().parent.parent / "cluster" / "eval_episodes_hm3d_val60.txt"}
_keep = {}


def keep_of(ds):
    """The episode indices that count for a dataset, or None for all."""
    if ds not in KEEP_FILE:
        return None
    if ds not in _keep:
        _keep[ds] = {int(t) for t in KEEP_FILE[ds].read_text().replace("\n", "").split(",") if t.strip()}
    return _keep[ds]


def ref_folder(name, kind, cap, arm):
    """Result folder of a fixed resolution (kind: fine, coarse) on a reference folder name."""
    if name.startswith("bl:"):
        return BL / kind / cap / name[3:] / arm
    return EV / name / arm
# dataset -> the budgets it is run at, when not all of BUDGETS
# (the final object-goal splits, ObjNav-val and ObjNav-test, run all ten)
DS_BUDGETS = {ds: OBJNAV_BUDGETS for ds in ("ObjNav20", "ObjNav30", "ObjNav100")}


def budgets_of(ds):
    return DS_BUDGETS.get(ds, BUDGETS)


# baseline -> (title, arm dir, parameter symbol, how a param label reads)
BASELINES = {
    "bcut":         ("Budget cut",        "bcut_guard_on",    r"$\tau$",  lambda p: p[3:]),
    "reserve":      ("Reserve rule",      "reserve_guard_on", "$k$",      lambda p: p[1:]),
    "radius":       ("Fine near the robot", "radius_guard_on", "$r$ (m)", lambda p: p[1:]),
    "forget":       ("Fine near the robot, forget far", "forget_guard_on", "$r$ (m)", lambda p: p[1:]),
    "const_grid":   ("Constant fractions", "const_guard_on",  "$(q_m, q_s)$",
                     lambda p: "(" + ", ".join(re.findall(r"qm([\d.]+)_qs([\d.]+)", p)[0]) + ")"),
}
# single-parameter baselines: (title, baseline folder, param folder, arm dir)
SINGLES = [
    ("All medium",     "medium",       "cap",    "medium_guard_on"),
    ("Policy means",   "const_replay", "replay", "const_guard_on"),
]


def overrides_of(name, p):
    """The Hydra overrides that reproduce a parameter folder name."""
    if name == "bcut":
        return f"bcut.f_target={p[3:]}"
    if name == "reserve":
        return f"reserve.k_steps={p[1:]}"
    if name == "radius":
        return f"value_radius_m={p[1:]}"
    if name == "forget":
        return f"value_radius_m={p[1:]} forget_radius_m={p[1:]}"
    qm, qs = re.findall(r"qm([\d.]+)_qs([\d.]+)", p)[0]
    return f"const_q_m={qm} const_q_s={qs}"


def set_dirs(parent, sets):
    """The result folders of the sets under parent. A set launched in chunks
    (CHUNKS of cluster/launch_baselines.sh) is its folders <set>_c<i>; the
    folder of the whole set wins when both exist."""
    out = []
    for s in sets:
        chunks = sorted((d for d in parent.glob(f"{s}_c*") if d.name[len(s) + 2:].isdigit()),
                        key=lambda d: int(d.name[len(s) + 2:]))
        out += [parent / s] if (parent / s).exists() or not chunks else chunks
    return out


def read(folder, mb):
    f = Path(folder) / f"mem{mb}mb.csv"
    if not f.exists():
        return None
    df = pd.read_csv(f)
    df = df[df["condition"] != "MEAN"]
    return df[["ep_idx", "success", "spl", "mem_max_mb"]].astype(float)


def gather(folders, mb, n, keep=None):
    """Concatenate the episode rows of the folders, only the episodes in keep
    when given; None unless all n are there."""
    frames = [read(f, mb) for f in folders]
    if not frames or any(f is None for f in frames):
        return None
    df = pd.concat(frames)
    if keep is not None:
        df = df[df["ep_idx"].astype(int).isin(keep)]
    return df if len(df) == n else None


def load_baseline(name):
    """{param: {dataset: {budget: frame}}} for one swept baseline."""
    _, arm, _, _ = BASELINES[name]
    out = {}
    def key(d):   # numbers in the folder name sort as numbers (k2 before k10)
        return [float(t) if re.match(r"^[0-9.]+$", t) else t for t in re.findall(r"[0-9.]+|[^0-9.]+", d.name)]
    for pdir in sorted((BL / name).glob("*"), key=key) if (BL / name).exists() else []:
        p = pdir.name
        for ds, (n, sets, _, _) in DATASETS.items():
            for mb in BUDGETS:
                df = gather([d / arm for d in set_dirs(pdir, sets)], mb, n, keep_of(ds))
                if df is not None:
                    out.setdefault(p, {}).setdefault(ds, {})[mb] = df
    return out


def load_single(baseline, param, arm):
    out = {}
    for ds, (n, sets, _, _) in DATASETS.items():
        for mb in BUDGETS:
            df = gather([d / arm for d in set_dirs(BL / baseline / param, sets)], mb, n, keep_of(ds))
            if df is not None:
                out.setdefault(ds, {})[mb] = df
    return out


def load_reference():
    """policy, all fine, all coarse (capped), and the two uncapped maps at 'inf'."""
    ref = {"Policy": {}, "All fine": {}, "All coarse": {}}
    for ds, (n, sets, pol, refs) in DATASETS.items():
        def folders(arm, base, param):   # the reference folders, else the launcher's fine/coarse runs
            return ([ref_folder(f, base, param, arm) for f in refs] if refs
                    else [d / arm for d in set_dirs(BL / base / param, sets)])
        for mb in BUDGETS:
            df = gather([EV / f / "policy_guard_on" for f in pol], mb, n, keep_of(ds))
            if df is not None:
                ref["Policy"].setdefault(ds, {})[mb] = df
            for label, kind in (("All fine", "fine"), ("All coarse", "coarse")):
                df = gather(folders(f"{kind}_guard_on", kind, "cap"), mb, n, keep_of(ds))
                if df is not None:
                    ref[label].setdefault(ds, {})[mb] = df
        for label, kind in (("All fine", "fine"), ("All coarse", "coarse")):
            df = gather(folders(f"{kind}_nocap", kind, "nocap"), 64, n, keep_of(ds))
            if df is not None:
                ref[label].setdefault(ds, {})["inf"] = df
    nocap = load_single("medium", "nocap", "medium_nocap")
    for ds in nocap:
        if 64 in nocap[ds]:
            ref.setdefault("All medium", {}).setdefault(ds, {})["inf"] = nocap[ds][64]
    return ref


def k(df):
    return int(df.success.sum()) if df is not None else None


# One parameter per baseline for every budget (PER_BUDGET False), or one per budget.
PER_BUDGET = False


def pick_best(per_param, ds_select, ds, mb):
    """The parameter chosen on ds_select, and its frame on ds at mb (None when
    not evaluated there). The parameter is the one with the most solved episodes
    summed over every budget of ds_select, ties by mean SPL; a parameter missing
    one of those budgets is not eligible. With PER_BUDGET the one with the most
    solved episodes at mb alone."""
    best = None
    budgets = budgets_of(ds_select)
    for p, d in per_param.items():
        frames = d.get(ds_select, {})
        if PER_BUDGET:
            if mb not in frames:
                continue
            key = (frames[mb].success.sum(), frames[mb].spl.mean())
        else:
            if any(b not in frames for b in budgets):
                continue
            key = (sum(frames[b].success.sum() for b in budgets), sum(frames[b].spl.mean() for b in budgets))
        if best is None or key > best[0]:
            best = (key, p)
    if best is None:
        return None, None
    return best[1], per_param[best[1]].get(ds, {}).get(mb)


def how_chosen():
    return "per budget" if PER_BUDGET else "once for every budget"


# ---------------------------------------------------------------------------
# tables as rows of strings
def fmt(v):
    return "--" if v is None else str(v)


def sweep_rows(name, per_param):
    """rows: (dataset, param label, [k per budget])"""
    _, _, _, label = BASELINES[name]
    rows = []
    for ds in DATASETS:
        for p in per_param:
            rows.append((ds, label(p), [k(per_param[p].get(ds, {}).get(mb)) for mb in BUDGETS]))
    return rows


def comparison_rows(ref, singles, swept, select_on):
    """rows: (dataset, method, [k per budget], k at inf or None, chosen params per budget or None)"""
    rows = []
    for ds in DATASETS:
        for label in ("All coarse", "All medium", "All fine"):
            d = ref.get(label, {}).get(ds, {})
            if label == "All medium":
                d = dict(singles.get("All medium", {}).get(ds, {}), **d)
            rows.append((ds, label, [k(d.get(mb)) for mb in BUDGETS], k(d.get("inf")), None))
        for label in ("Policy means",):
            d = singles.get(label, {}).get(ds, {})
            rows.append((ds, label, [k(d.get(mb)) for mb in BUDGETS], None, None))
        for name, (title, _, _, lab) in BASELINES.items():
            sel = select_on or ds
            picks = [pick_best(swept.get(name, {}), sel, ds, mb) for mb in BUDGETS]
            rows.append((ds, title + " (best)", [k(df) for _, df in picks], None,
                         [None if p is None else lab(p) for p, _ in picks]))
        d = ref["Policy"].get(ds, {})
        rows.append((ds, "Policy (ours)", [k(d.get(mb)) for mb in BUDGETS], None, None))
    return rows


# ---------------------------------------------------------------------------
# markdown
def md_table(hdr, rows):
    print("| " + " | ".join(hdr) + " |")
    print("|" + "---|" * len(hdr))
    for r in rows:
        print("| " + " | ".join(r) + " |")
    print()


def markdown(ref, singles, swept, select_on):
    for name, (title, _, sym, _) in BASELINES.items():
        print(f"### {title}: sweep over {sym}\n")
        rows = sweep_rows(name, swept.get(name, {}))
        md_table(["dataset", sym] + [f"{b} MB" for b in BUDGETS],
                 [[ds, p] + [fmt(v) for v in ks] for ds, p, ks in rows])
    print(f"### Comparison, parameters chosen {how_chosen()} on {select_on or 'the same dataset'}\n")
    rows = comparison_rows(ref, singles, swept, select_on)
    md_table(["dataset", "method"] + [f"{b} MB" for b in BUDGETS] + ["no cap"],
             [[ds, m] + [fmt(v) for v in ks] + [fmt(ki)] for ds, m, ks, ki, _ in rows])
    print("### Chosen parameters\n")
    md_table(["dataset", "method"] + [f"{b} MB" for b in BUDGETS],
             [[ds, m] + [fmt(v) for v in ps] for ds, m, _, _, ps in rows if ps is not None])


# ---------------------------------------------------------------------------
# latex
def tex_sweep(name, per_param):
    title, _, sym, _ = BASELINES[name]
    nb = len(BUDGETS)
    L = [r"\begin{table*}[htbp]", r"\centering",
         rf"\caption{{{title}: episodes solved at each budget for every value of {sym}. "
         "The number of episodes in each set follows its name. Best in bold.}",
         rf"\label{{tab:bl_{name}}}", r"\small",
         r"\begin{tabular}{l" + "r" * nb + "}", r"\toprule",
         rf" & \multicolumn{{{nb}}}{{c}}{{Memory budget (MB)}} \\",
         rf"\cmidrule(lr){{2-{nb + 1}}}",
         f"{sym} & " + " & ".join(str(b) for b in BUDGETS) + r" \\"]
    rows = sweep_rows(name, per_param)
    for ds, (n, _, _, _) in DATASETS.items():
        L += [r"\midrule", rf"\multicolumn{{{nb + 1}}}{{l}}{{\textit{{{ds}, {n} episodes}}}} \\"]
        drows = [r for r in rows if r[0] == ds]
        best = [max((r[2][i] for r in drows if r[2][i] is not None), default=None) for i in range(nb)]
        for _, p, ks in drows:
            cells = [fmt(v) if (v is None or v != best[i]) else rf"\textbf{{{v}}}" for i, v in enumerate(ks)]
            L.append(f"{p} & " + " & ".join(cells) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    return L


def tex_comparison(ref, singles, swept, select_on):
    nb = len(BUDGETS)
    how = (f"chosen {how_chosen()} on {select_on} and applied to every dataset" if select_on
           else f"chosen {how_chosen()} and per dataset, the best its sweep found")
    L = [r"\begin{table*}[htbp]", r"\centering",
         r"\caption{Episodes solved at each memory budget, per dataset and method, with every "
         f"swept baseline at its best parameter ({how}; the parameters are in "
         r"\Cref{tab:bl_chosen}). The $\infty$ column is the fixed resolutions with the guard off "
         r"and no memory limit; every other entry runs with the guard on. Best in bold.}",
         r"\label{tab:bl_comparison}", r"\small",
         r"\begin{tabular}{l" + "r" * (nb + 1) + "}", r"\toprule",
         rf" & \multicolumn{{{nb + 1}}}{{c}}{{Memory budget (MB)}} \\",
         rf"\cmidrule(lr){{2-{nb + 2}}}",
         " & " + " & ".join(str(b) for b in BUDGETS) + r" & $\infty$ \\"]
    rows = comparison_rows(ref, singles, swept, select_on)
    for ds, (n, _, _, _) in DATASETS.items():
        L += [r"\midrule", rf"\multicolumn{{{nb + 2}}}{{l}}{{\textit{{{ds}, {n} episodes}}}} \\"]
        drows = [r for r in rows if r[0] == ds]
        best = [max((r[2][i] for r in drows if r[2][i] is not None), default=None) for i in range(nb)]
        for _, m, ks, ki, _ in drows:
            cells = [fmt(v) if (v is None or v != best[i]) else rf"\textbf{{{v}}}" for i, v in enumerate(ks)]
            L.append(f"{m} & " + " & ".join(cells) + f" & {fmt(ki)}" + r" \\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    # chosen parameters
    C = [r"\begin{table*}[htbp]", r"\centering",
         r"\caption{The parameter of each swept baseline behind \Cref{tab:bl_comparison}: "
         + ("per budget, the value with the most solved episodes" if PER_BUDGET
            else "one value for every budget, the one with the most solved episodes summed over the budgets")
         + ", ties broken by the mean SPL.}",
         r"\label{tab:bl_chosen}", r"\small",
         r"\begin{tabular}{l" + "r" * nb + "}", r"\toprule",
         rf" & \multicolumn{{{nb}}}{{c}}{{Memory budget (MB)}} \\",
         rf"\cmidrule(lr){{2-{nb + 1}}}",
         " & " + " & ".join(str(b) for b in BUDGETS) + r" \\"]
    for ds, (n, _, _, _) in DATASETS.items():
        if select_on and ds != select_on:
            continue
        C += [r"\midrule", rf"\multicolumn{{{nb + 1}}}{{l}}{{\textit{{{ds}}}}} \\"]
        for _, m, _, _, ps in rows:
            if _ == ds and ps is not None:
                C.append(f"{m[:-7]} & " + " & ".join(fmt(p) for p in ps) + r" \\")
    C += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    return L, C


def tex_replay():
    f = Path(__file__).resolve().parent.parent / "cluster" / "policy_mean_fractions.tsv"
    if not f.exists():
        return [r"% no cluster/policy_mean_fractions.tsv"]
    t = pd.read_csv(f, sep="\t")
    L = [r"\begin{table}[htbp]", r"\centering",
         r"\caption{Mean merge fraction $q_m$ and split fraction $q_s$ the policy emitted per "
         "budget over its evaluation steps on the HM3D set. The policy-means baseline runs "
         "these pairs as constants.}",
         r"\label{tab:bl_replay}", r"\small",
         r"\begin{tabular}{l" + "r" * len(t) + "}", r"\toprule",
         "Budget (MB) & " + " & ".join(str(int(b)) for b in t.budget_mb) + r" \\", r"\midrule",
         "$q_m$ & " + " & ".join(f"{v:.3f}" for v in t.q_m) + r" \\",
         "$q_s$ & " + " & ".join(f"{v:.3f}" for v in t.q_s) + r" \\",
         r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return L


def all_tables(ref, singles, swept, select_on):
    tabs = {name: tex_sweep(name, swept.get(name, {})) for name in BASELINES}
    tabs["comparison"], tabs["chosen"] = tex_comparison(ref, singles, swept, select_on)
    tabs["replay"] = tex_replay()
    return tabs


def block(name, lines):
    return [f"% BEGIN TABLE {name}"] + lines + [f"% END TABLE {name}"]


def refresh(tabs):
    text = TEX.read_text()
    for name, lines in tabs.items():
        pat = re.compile(rf"% BEGIN TABLE {name}\n.*?% END TABLE {name}", re.S)
        if not pat.search(text):
            print(f"warning: no markers for table {name} in {TEX}")
            continue
        text = pat.sub(lambda m: "\n".join(block(name, lines)), text)
    TEX.write_text(text)
    print(f"-> {TEX}")


def init(tabs):
    body = (Path(__file__).resolve().parent / "baselines_text.tex").read_text()
    for name, lines in tabs.items():
        body = body.replace(f"%% TABLE {name}", "\n".join(block(name, lines)))
    TEX.write_text(body)
    print(f"-> {TEX}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tex", action="store_true", help="refresh the tables of paper/reports/baselines.tex")
    ap.add_argument("--init", action="store_true", help="write the whole paper/reports/baselines.tex")
    ap.add_argument("--select-on", default=None, choices=[None] + list(DATASETS),
                    help="choose the parameters on this dataset (default: on each dataset itself)")
    ap.add_argument("--chosen", default=None, choices=list(DATASETS),
                    help="print '<baseline> <budget> <param folder> <overrides>' for the parameter "
                         "chosen on this dataset (cluster/launch_baselines.sh BEST_ON)")
    ap.add_argument("--per-budget", action="store_true", help="choose the parameter per budget instead of one for all budgets")
    a = ap.parse_args()
    global PER_BUDGET
    PER_BUDGET = a.per_budget
    if a.chosen:
        for name in BASELINES:
            per = load_baseline(name)
            for mb in budgets_of(a.chosen):
                p, _ = pick_best(per, a.chosen, a.chosen, mb)
                if p is not None:
                    print(name, mb, p, overrides_of(name, p))
        return
    ref = load_reference()
    singles = {t: load_single(b, p, arm) for t, b, p, arm in SINGLES}
    swept = {name: load_baseline(name) for name in BASELINES}
    if a.init or a.tex:
        tabs = all_tables(ref, singles, swept, a.select_on)
        (init if a.init else refresh)(tabs)
    else:
        markdown(ref, singles, swept, a.select_on)


if __name__ == "__main__":
    main()
