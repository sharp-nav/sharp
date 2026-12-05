#!/usr/bin/env python3
"""Write paper/reports/ablation_study.tex, or refresh its result tables in place.

    python scripts/ablation_study_tex.py --init    # write the whole document
    python scripts/ablation_study_tex.py           # replace only the tables, between the markers

One report for both training ablations: the single-stage base run and its arms,
then the staged recipe and its arms, then a summary that compares them, then the
perturbed evaluation. The arm texts and the per-run tables come from
scripts/ablation_tex.py and scripts/ablation_staged_tex.py; the numbers from the
checkpoint evaluations under runs/eval_two_axes/.
"""
import argparse
import csv
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ablation_tex as base  # noqa: E402
import ablation_staged_tex as stg  # noqa: E402

TEX = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "paper", "reports", "ablation_study.tex")


def after(text, marker):
    """The part of text from marker on (marker included)."""
    i = text.index(marker)
    return text[i:]


# the description of the base run and of the staged control, without their section headings
BASE_DESC = after(base.HEAD, r"\paragraph{Task and data.}").strip()
STG_DESC = after(stg.HEAD, r"\paragraph{Stages.}").strip()
STG_DESC = STG_DESC[:STG_DESC.index(r"\paragraph{Evaluation.}")].rstrip() + "\n\n" + r"""\paragraph{Evaluation.}
Every run is evaluated as in Section~\ref{sec:abl_base}: every 500k steps, on the same episodes of HM3D, MP3D and Gibson, at the same seven budgets, with the guard on and from the stored starts.
This holds for the guard-off run too, and a run that zeroes observation entries or changes the value field is evaluated with the same change."""

# per-arm notes that only hold for one recipe
STG_NOTES = {
    "obs_no_admit": "The checkpoints up to 2M were first evaluated without the mask, so they are left blank until they are evaluated again with it.",
    "rw_refuse_ref300": "This run went on after the three stages with the stage-3 settings to 5M steps, so its table also has the 4.5M and 5M checkpoints.",
    "perturb_refuse300": "It started training on 1 November 2026, and its table fills in as the checkpoints are evaluated.",
}

PREAMBLE = r"""% Training ablation study: the single-stage base run and its arms, the staged recipe and its arms,
% a summary that compares them, and the perturbed evaluation.
% The tables between the BEGIN TABLE / END TABLE markers are written by
% scripts/ablation_study_tex.py from the checkpoint evaluations; the text is written by hand.
\documentclass[10pt,letterpaper]{article}
\usepackage[pagenumbers]{cvpr}
\input{preamble}
\usepackage{float}
\usepackage{array}
\definecolor{cvprblue}{rgb}{0.21,0.49,0.74}
\usepackage[pagebackref,breaklinks,colorlinks,allcolors=cvprblue]{hyperref}
\def\paperID{*****}
\def\confName{CVPR}
\def\confYear{2026}

\title{Training ablation study}
\author{}

\begin{document}
\maketitle

\section{Purpose}
The policy of the main experiments was trained in three stages, each with its own episodes, budgets and allocation weight, and taken at 4.0M steps.
This report asks which parts of the training matter, in two studies.
The first study fixes a simpler recipe, the base run, trained once from scratch to 4M steps in a single stage, and trains one run per change in which exactly one thing differs from it (Section~\ref{sec:part_base}).
The second study trains the staged recipe of the main policy again from scratch as a control, and applies one change at a time to all three stages, with one more run that combines the two changes that did best (Section~\ref{sec:part_staged}).
Every run of both studies is evaluated at the same checkpoints on the same episodes and budgets, so all numbers in this report can be compared with each other.
Section~\ref{sec:summary} collects the results in summary tables and compares the two studies, Section~\ref{sec:policy_means} compares the best staged run with a fixed controller that applies its mean fractions, and Section~\ref{sec:perturbed} reports an evaluation of the best runs from perturbed starts.
The text describes the runs and reports the numbers; it does not interpret them.
"""

PART_BASE = r"""\clearpage
\section{Ablations on the single-stage base run}
\label{sec:part_base}
The first study starts from the base run described below.
Each arm changes one thing in it, for the whole run, and the second-round arms combine changes that looked promising in the first round.
Thirteen first-round runs were stopped on 22 October, between 1.1M and 2.5M steps, to free compute for the staged study, so their tables end at their last evaluated checkpoint.
The four arms that remove two or three reward terms at once stopped the same day at 0.2M to 0.25M steps, before their first evaluation, so their tables are empty.
The base run and the second-round runs went on to 4M steps.

\subsection{Base run}
\label{sec:abl_base}
"""

PART_STAGED = r"""\clearpage
\section{Ablations on the staged recipe}
\label{sec:part_staged}
The second study starts from the recipe of the policy used in the main experiments.
The control run trains that recipe again from scratch, and each arm changes exactly one thing in all three stages, except the last one, which combines the start perturbation with refusal reference 300.
A stage hands over to the next one from its last checkpoint, with the policy weights, the optimizer state and the step counter carried over, so every run goes through the same three stages at the same step counts.

\subsection{Control run}
\label{sec:stg_base}
"""

SUMMARY = r"""\clearpage
\section{Summary}
\label{sec:summary}
The tables of this section give, for every run, the number of episodes solved summed over the three datasets and the seven budgets, out of 1547, at each checkpoint.
In the first two tables, bold marks the best run at each checkpoint and underline the best value of the table.

\subsection{Single-stage base run: all arms}
Table~\ref{tab:base_overview} lists the base run and every arm of the first study.
The noise arms are trained and evaluated under sensor noise, so their numbers come from a harder task than the others.

% BEGIN TABLE base_overview
% END TABLE base_overview

\clearpage
\subsection{Staged recipe: all arms}
Table~\ref{tab:staged_overview} lists the control run and every arm of the second study.

% BEGIN TABLE staged_overview
% END TABLE staged_overview

\subsection{Staged recipe against the single-stage base run}
Table~\ref{tab:compare} compares the two control runs per dataset at each checkpoint, with the policy of the main experiments in the last row.
The single-stage base run trains on the 17 episodes with the ten evaluation budgets and allocation weight 0.1 from the start; the staged control trains on 10 episodes with large budgets first and reaches the 17 episodes only in its third stage.

% BEGIN TABLE compare
% END TABLE compare

\clearpage
Eleven changes were run on both recipes.
Table~\ref{tab:same_change} gives, for each of them, the difference to the control run of the same recipe at the same checkpoint, at 1M and 2M steps, where both studies have results.

% BEGIN TABLE same_change
% END TABLE same_change
"""

POLICY_MEANS = r"""\clearpage
\section{The best staged run against its mean fractions}
\label{sec:policy_means}
The policy outputs two numbers at every step, the share of the merge list to merge and the share of the split list to split.
This section asks how much of its result a fixed pair of numbers per budget already reaches.
The fixed controller applies, at each budget, the mean of the two outputs of the staged run with refusal reference 300 at 4M steps, taken over every step of that policy's evaluation on the two HM3D sets at that budget (2300 to 3400 steps per budget).
Every step counts once, so long episodes weigh more than short ones.
The controller runs with the guard on, with the same block order, and on the same episodes and budgets as the policy.
The MP3D and Gibson episodes did not enter the means.
Table~\ref{tab:policy_means} gives the pairs and the results at the ten budgets.

\paragraph{Results.}
Over the seven budgets of the other tables, the policy solves 1474 episodes and the fixed controller 1473.
At every budget the two differ by at most two episodes.
The episodes solved by only one of the two are about as many in each direction, 14 against 15 at 1\,MB and at most 8 at any other budget.
The SPL of the policy is higher by 0.004 to 0.018 at every budget up to 16\,MB, equal at 32\,MB and lower by 0.002 at 64\,MB.
The mean merge share is about 0.02 from 1 to 8\,MB and falls to 0.009 at 64\,MB, and the mean split share stays between 0.001 and 0.002.

% BEGIN TABLE policy_means
% END TABLE policy_means
"""

PERTURBED = r"""\clearpage
\section{Perturbed evaluation}
\label{sec:perturbed}

\paragraph{Why.}
Every evaluation above starts each episode from the start stored in the dataset, and it is deterministic: run again, it gives the same result.
So each number is a single measurement, with no spread to report.
A robot that starts half a metre to the side, or facing another way, can see the scene in a different order and build a different map, and an episode can then succeed where it failed before, or the other way round.
The perturbed evaluation repeats the evaluation from slightly different starts, to see how much the results move and to draw a band around each curve.

\paragraph{How.}
For a given seed, every episode starts at a random point of the walkable floor within 2.5\,m of its stored start, facing a random direction.
The rules are those of the start perturbation used in training.
The new start must be on the same floor, reachable from the stored start by a short path, at least 0.3\,m from the nearest obstacle (or as clear as the stored start, when that is tighter), and it must leave the goal at a path distance within 30\% of the original.
When no point passes these checks, the episode keeps its stored start.
The point depends only on the seed and on the episode, so for one seed every method and every budget starts each episode from exactly the same place, and running the same seed again gives the same starts.
Over the first seed the start moved by 1.15\,m on average.

\paragraph{What runs.}
Three policies: the policy of the main experiments at 4.0M steps, and the staged arms with start perturbation and with refusal reference 300, both at 1.5M steps.
Three baselines with the guard on: the budget cut, all fine and all coarse, plus all fine and all coarse without a memory cap.
The episodes are those of the main experiments (HM3D 29, MP3D 45, Gibson 147) and the budgets the ten of the main figure, from 1 to 64\,MB.
Three seeds were run, each with the same set of methods, budgets and episodes.

\paragraph{How the results will be shown.}
For every method, dataset and budget, the three seeds give three success rates.
The figure of the main experiments will be drawn again with a band around each curve that spans the seeds, and with the evaluation from the stored starts as a reference line.
A method whose band stays above another's at a budget is ahead there whatever the start; where the bands overlap, the two cannot be told apart at this level of variation.

\paragraph{Results.}
Table~\ref{tab:pert_summary} gives, for every method and dataset, the episodes solved summed over the ten budgets, from the stored starts and from each seed, with the range over the seeds and the share of single outcomes (one episode at one budget) that differ from the stored start.
Tables~\ref{tab:pert_HM3D} to~\ref{tab:pert_Gibson} give the same per budget.
The stored-start numbers of the two staged policies come from their checkpoint evaluations, those of the policy of the main experiments and of the baselines from the evaluation of the main experiments.
Rerun with the current code, the stored-start baselines give the same numbers as in the main experiments.

\paragraph{The policies.}
A perturbed start changes between 3\% and 15\% of the single outcomes of a policy, and the sum over the ten budgets differs by up to 63 episodes between seeds on Gibson (out of 1470) and up to 19 on MP3D (out of 450).
This spread is as large as the differences between the three policies, so the perturbed evaluation does not separate them.
The start perturbation policy varies least on Gibson (1382 to 1410, against 1345 to 1390 for the policy of the main experiments and 1353 to 1416 for refusal reference 300), and it keeps between 131 and 133 of the 147 Gibson episodes at 1\,MB on every seed.
Part of the drop is in the starts themselves, not in the memory.
At 64\,MB the policies and the budget cut solve between 138 and 146 of the 147 Gibson episodes from the perturbed starts, against 147 from the stored ones.

\paragraph{The policies against the budget cut.}
At small budgets the policies stay well ahead of the budget cut on every seed.
At 1\,MB on Gibson they solve 104 to 133 episodes against 88 to 96, and at 2\,MB 126 to 139 against 97 to 105.
From 8\,MB up the ranges overlap and the methods cannot be told apart, as from the stored starts.
Summed over the budgets, the margin over the budget cut is smaller than from the stored starts, 58 to 67 episodes on MP3D instead of 85 to 89, and 87 to 166 on Gibson instead of 182 to 192. The margin is smallest on the third seed, where the budget cut does best.

\paragraph{Why all coarse gains so much.}
On MP3D and Gibson, all coarse solves two to three times as many episodes from perturbed starts as from the stored starts (on Gibson 769 to 836 instead of 269), and on HM3D, where 20 of the 29 episodes were not chosen this way, only slightly more.
The episodes of MP3D, Gibson and the nine sensitive HM3D episodes were chosen because all coarse fails and all fine succeeds on them from their stored start.
A start a metre away no longer has to pass that test, and many of these episodes become easy for a coarse map.
The perturbed evaluation therefore runs on episodes that are, on average, less sensitive to resolution than the stored ones, which also explains part of the smaller margin of the policies over the budget cut.
It measures how stable each method is to the start; the comparison of methods on resolution-sensitive episodes stays the one from the stored starts.

% BEGIN TABLE pert_summary
% END TABLE pert_summary

\clearpage
% BEGIN TABLE pert_HM3D
% END TABLE pert_HM3D

% BEGIN TABLE pert_MP3D
% END TABLE pert_MP3D

% BEGIN TABLE pert_Gibson
% END TABLE pert_Gibson
"""

TAIL = r"""
\end{document}
"""


def overview(prefix, runs, label, caption):
    """Total of every run at each checkpoint; bold the best per checkpoint, underline the best of the table."""
    marks = base.MARKS
    vals = {}
    for arm, _ in runs:
        for m in marks:
            g = [stg.group_score(prefix + arm, m, lab) for lab, _, _ in base.GROUPS]
            vals[arm, m] = None if None in g else sum(g)
    col_best = {m: max((v for (_, mm), v in vals.items() if mm == m and v is not None), default=None) for m in marks}
    top = max((v for v in vals.values() if v is not None), default=None)

    def show(v, m):
        if v is None:
            return "--"
        if v == top:
            return rf"\underline{{\textbf{{{v}}}}}"
        return rf"\textbf{{{v}}}" if v == col_best[m] else str(v)

    lines = [r"\begin{table}[H]", r"\centering", rf"\caption{{{caption}}}", rf"\label{{{label}}}", r"\small",
             r"\begin{tabular}{>{\raggedright\arraybackslash}p{6cm}" + "r" * len(marks) + "}", r"\toprule",
             " & ".join(["Run"] + [f"{m / 1e6:g}M" for m in marks]) + r" \\", r"\midrule"]
    for arm, title in runs:
        lines.append(" & ".join([title] + [show(vals[arm, m], m) for m in marks]) + r" \\")
        if arm == "base":
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines)


def base_overview():
    runs = [("base", "Base run")] + [(arm, title) for arm, title, _, _ in base.ARMS if arm != "base"]
    return overview(base.PREFIX, runs, "tab:base_overview",
                    f"Single-stage base run: episodes solved by every run, summed over the three datasets and the seven budgets (out of {stg.TOTAL}), at each checkpoint. "
                    "Bold: the best run at each checkpoint; underlined: the best value in the table.")


def staged_overview():
    runs = [("base", "Control")] + [(arm, stg.arm_text(arm, own)[0]) for arm, own in stg.ARMS]
    return overview(stg.PREFIX, runs, "tab:staged_overview",
                    f"Staged recipe: episodes solved by every run, summed over the three datasets and the seven budgets (out of {stg.TOTAL}), at each checkpoint. "
                    "Bold: the best run at each checkpoint; underlined: the best value in the table. "
                    "The run without admission observations is blank up to 2M, since those checkpoints were first evaluated without the mask it trains with. "
                    "Checkpoints past 4M are in the tables of the runs that have them.")


def total(tag, m):
    g = [stg.group_score(tag, m, lab) for lab, _, _ in base.GROUPS]
    return None if None in g else sum(g)


def same_change():
    marks = [1_000_000, 2_000_000]
    lines = [r"\begin{table}[H]", r"\centering",
             r"\caption{The same change on the two recipes: episodes solved minus those of the control run of the same recipe at the same checkpoint, "
             r"summed over the three datasets and the seven budgets. Blank: not evaluated at that checkpoint.}",
             r"\label{tab:same_change}", r"\small",
             r"\begin{tabular}{lrrrr}", r"\toprule",
             r" & \multicolumn{2}{c}{Single stage} & \multicolumn{2}{c}{Staged} \\",
             r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
             "Change & " + " & ".join(f"{m / 1e6:g}M" for m in marks * 2) + r" \\", r"\midrule"]
    for arm, own in stg.ARMS:
        if arm not in stg.DESC:
            continue
        row = [stg.arm_text(arm, own)[0]]
        for prefix in (base.PREFIX, stg.PREFIX):
            for m in marks:
                v, c = total(prefix + arm, m), total(prefix + "base", m)
                row.append("--" if v is None or c is None else f"{v - c:+d}")
        lines.append(" & ".join(row) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines)


def arm_tables():
    """name -> table maker for every per-run table."""
    out = {}
    for arm, title, _, override in base.ARMS:
        out[base.PREFIX + arm] = (lambda a=arm, t=title, o=override: base.table(a, t, o, base.PREFIX))
    out[stg.PREFIX + "base"] = lambda: base.table("base", "Control run", None, stg.PREFIX)
    for arm, own in stg.ARMS:
        title, _, override = stg.arm_text(arm, own)
        out[stg.PREFIX + arm] = (lambda a=arm, t=title, o=override: base.table(a, t, o, stg.PREFIX))
    return out


# ---- perturbed evaluation -------------------------------------------------------------
EVALS = base.ROOT
PERT_BUDGETS = [1, 2, 3, 4, 5, 6, 8, 16, 32, 64]
PERT_SEEDS = [1, 2, 3]
PERT_RADIUS = "2.5"
PERT_SETS = {"HM3D": ["val20", "sens9"], "MP3D": ["mp3d45_c0", "mp3d45_c1"],
             "Gibson": ["gib147_c0", "gib147_c1", "gib147_c2"]}
PERT_N = {label: n for label, _, n in base.GROUPS}
# method -> (label, arm folder, perturbed method name, stored-start folders per dataset)
PERT_METHODS = {
    "paper": ("Paper policy, 4.0M", "policy_guard_on", "paper_4m",
              {"HM3D": ["2026-10-11_ckpt4000000_val20", "2026-10-11_ckpt4000000_sens9"],
               "MP3D": ["2026-10-11_ckpt4000000_mp3d45"],
               "Gibson": [f"2026-10-11_ckpt4000000_gibson147_c{c}" for c in range(3)]}),
    "perturb": ("Start perturbation, 1.5M", "policy_guard_on", "stg_perturb_1500000",
                {d: [f"ckpt_eval_stg_perturb_1500000_{x}" for x in sets] for d, sets in PERT_SETS.items()}),
    "refuse300": ("Refusal reference 300, 1.5M", "policy_guard_on", "stg_rw_refuse_ref300_1500000",
                  {d: [f"ckpt_eval_stg_rw_refuse_ref300_1500000_{x}" for x in sets] for d, sets in PERT_SETS.items()}),
}
_REF = {"HM3D": ["2026-10-05_final_val20_s1", "2026-10-05_final_sens9_s1"], "MP3D": ["2026-10-05_final_mp3d45_s1"],
        "Gibson": [f"2026-10-07_final_gibson147_c{c}" for c in range(3)]}
for _m, _lab, _arm in (("bcut", "Budget cut", "bcut_guard_on"), ("fine", "All fine", "fine_guard_on"),
                       ("coarse", "All coarse", "coarse_guard_on")):
    PERT_METHODS[_m] = (_lab, _arm, "baselines", _REF)


def pert_load(folders, arm):
    """(episode, budget) -> success over the folders, or None when a result is missing."""
    out = {}
    for f in folders:
        for b in PERT_BUDGETS:
            p = f"{EVALS}/{f}/{arm}/mem{b}mb.csv"
            if not os.path.exists(p):
                return None
            with open(p) as fh:
                for r in csv.DictReader(fh):
                    if r["ep_idx"].isdigit():
                        out[(int(r["ep_idx"]), b)] = int(float(r["success"]))
    return out


def pert_results(dataset):
    """method -> (stored-start outcomes, {seed: outcomes}), seeds only when complete."""
    res = {}
    for m, (_, arm, pname, stored) in PERT_METHODS.items():
        u = pert_load(stored[dataset], arm)
        seeds = {}
        for k in PERT_SEEDS:
            p = pert_load([f"pert{PERT_RADIUS}_s{k}_{pname}_{x}" for x in PERT_SETS[dataset]], arm)
            if p is not None and (u is None or p.keys() == u.keys()):
                seeds[k] = p
        res[m] = (u, seeds)
    return res


def pert_summary():
    lines = [r"\begin{table}[H]", r"\centering",
             r"\caption{Perturbed evaluation: episodes solved summed over the ten budgets, from the stored starts and from each seed of perturbed starts "
             + "(out of " + ", ".join(f"{10 * n} on {d}" for d, n in PERT_N.items()) + ")"
             + r". Range: lowest to highest over the complete seeds. Changed: share of single outcomes (one episode at one budget) that differ from the stored start, "
             r"averaged over the complete seeds. Blank: not complete yet.}",
             r"\label{tab:pert_summary}", r"\small",
             r"\begin{tabular}{lrrrrrr}", r"\toprule",
             r"Method & Stored & Seed 1 & Seed 2 & Seed 3 & Range & Changed \\"]
    for d in PERT_N:
        lines += [r"\midrule", rf"\multicolumn{{7}}{{l}}{{\textit{{{d}, {PERT_N[d]} episodes}}}} \\"]
        for m, (u, seeds) in pert_results(d).items():
            tots = {k: sum(v.values()) for k, v in seeds.items()}
            row = [PERT_METHODS[m][0], "--" if u is None else str(sum(u.values()))]
            row += [str(tots[k]) if k in tots else "--" for k in PERT_SEEDS]
            row.append(f"{min(tots.values())}--{max(tots.values())}" if len(tots) >= 2 else "--")
            if u is not None and seeds:
                ch = [100 * sum(v[x] != u[x] for x in u) / len(u) for v in seeds.values()]
                row.append(rf"{sum(ch) / len(ch):.0f}\%")
            else:
                row.append("--")
            lines.append(" & ".join(row) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines)


def pert_budget(d):
    lines = [r"\begin{table}[H]", r"\centering",
             rf"\caption{{Perturbed evaluation on {d} ({PERT_N[d]} episodes): episodes solved at each budget. "
             r"For every method, the first row is from the stored starts and the second gives the lowest and highest over the complete seeds of perturbed starts. "
             r"Blank: not complete yet.}",
             rf"\label{{tab:pert_{d}}}", r"\footnotesize", r"\setlength{\tabcolsep}{3pt}",
             r"\begin{tabular}{l" + "r" * len(PERT_BUDGETS) + "}", r"\toprule",
             rf" & \multicolumn{{{len(PERT_BUDGETS)}}}{{c}}{{Memory budget (MB)}} \\",
             rf"\cmidrule(lr){{2-{len(PERT_BUDGETS) + 1}}}",
             "Method & " + " & ".join(str(b) for b in PERT_BUDGETS) + r" \\"]
    for m, (u, seeds) in pert_results(d).items():
        stored, spread = [PERT_METHODS[m][0]], [r"\quad perturbed"]
        for b in PERT_BUDGETS:
            us = None if u is None else sum(v for (e, bb), v in u.items() if bb == b)
            ks = [sum(v for (e, bb), v in s.items() if bb == b) for s in seeds.values()]
            stored.append("--" if us is None else str(us))
            if not ks:
                spread.append("--")
            else:
                spread.append(f"{min(ks)}--{max(ks)}" if min(ks) != max(ks) else str(min(ks)))
        lines += [r"\midrule", " & ".join(stored) + r" \\", " & ".join(spread) + r" \\"]
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines)


# ---- policy against its mean fractions --------------------------------------------------
PM_TAG = "stg_rw_refuse_ref300"
PM_STEPS = 4_000_000
PM_BUDGETS = [1, 2, 3, 4, 5, 6, 8, 16, 32, 64]
PM_FRACTIONS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "cluster",
                            f"policy_mean_fractions_{PM_TAG}_{PM_STEPS}.tsv")
PM_REPLAY = os.path.join(os.path.dirname(EVALS), "eval_baselines", "const_replay", f"{PM_TAG}_{PM_STEPS}")


def pm_rows(path):
    """(scene, episode) -> (success, spl) of one result file, without the MEAN row."""
    return {(r["scene"], r["ep_idx"]): (float(r["success"]), float(r["spl"]))
            for r in csv.DictReader(open(path)) if r["ep_idx"].isdigit()}


def policy_means_table():
    q = {int(float(r["budget_mb"])): r for r in csv.DictReader(open(PM_FRACTIONS), delimiter="\t")}
    sets = [d for _, ss, _ in base.GROUPS for s in ss for d in base.set_dirs(s)]
    lines = [r"\begin{table}[H]", r"\centering",
             r"\caption{The staged run with refusal reference 300 at 4M steps against a fixed controller with its mean merge and split shares per budget, "
             r"on the three datasets (221 episodes per budget). Only: episodes solved by one of the two and not by the other. SPL: mean over all episodes.}",
             r"\label{tab:policy_means}", r"\small",
             r"\begin{tabular}{rrrrrrrrr}", r"\toprule",
             r" & \multicolumn{2}{c}{Mean share} & \multicolumn{2}{c}{Solved} & \multicolumn{2}{c}{Only} & \multicolumn{2}{c}{SPL} \\",
             r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}",
             r"MB & merge & split & policy & means & policy & means & policy & means \\", r"\midrule"]
    tot = [0, 0]
    for b in PM_BUDGETS:
        pol, rep = {}, {}
        for d in sets:
            pol.update({(d,) + k: v for k, v in pm_rows(f"{EVALS}/ckpt_eval_{PM_TAG}_{PM_STEPS}_{d}/policy_guard_on/mem{b}mb.csv").items()})
            rep.update({(d,) + k: v for k, v in pm_rows(f"{PM_REPLAY}/{d}/const_guard_on/mem{b}mb.csv").items()})
        assert pol.keys() == rep.keys(), b
        n = len(pol)
        sp, sr = int(sum(v[0] for v in pol.values())), int(sum(v[0] for v in rep.values()))
        tot[0] += sp; tot[1] += sr
        only_p = sum(1 for k in pol if pol[k][0] > rep[k][0])
        only_r = sum(1 for k in pol if rep[k][0] > pol[k][0])
        lines.append(" & ".join([str(b), f"{float(q[b]['q_m']):.4f}", f"{float(q[b]['q_s']):.4f}", str(sp), str(sr),
                                 str(only_p), str(only_r), f"{sum(v[1] for v in pol.values()) / n:.3f}",
                                 f"{sum(v[1] for v in rep.values()) / n:.3f}"]) + r" \\")
    lines += [r"\midrule", rf"All & & & {tot[0]} & {tot[1]} & & & & \\", r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines)


def blocks():
    b = arm_tables()
    b.update(base_overview=base_overview, staged_overview=staged_overview,
             compare=stg.compare_table, same_change=same_change, policy_means=policy_means_table, pert_summary=pert_summary,
             **{f"pert_{d}": (lambda d=d: pert_budget(d)) for d in PERT_N})
    return b


def marker(name):
    return f"% BEGIN TABLE {name}\n% END TABLE {name}"


def arm_section(prefix, arm, title, desc, note=None):
    out = [r"\clearpage", rf"\subsection{{{title}}}", rf"\label{{sec:{prefix}{arm}}}"]
    if desc:
        out.append(desc)
    if note:
        out.append(note)
    out += [rf"The results are in Table~\ref{{tab:{prefix}{arm}}}.", "", marker(prefix + arm), ""]
    return "\n".join(out)


def init():
    parts = [PREAMBLE, PART_BASE, BASE_DESC, "",
             rf"The results of the base run are in Table~\ref{{tab:{base.PREFIX}base}}.", "", marker(base.PREFIX + "base"), ""]
    for arm, title, desc, _ in base.ARMS:
        if arm != "base":
            parts.append(arm_section(base.PREFIX, arm, title, desc))
    parts += [PART_STAGED, STG_DESC, "",
              rf"The results of the control run are in Table~\ref{{tab:{stg.PREFIX}base}}.", "", marker(stg.PREFIX + "base"), ""]
    for arm, own in stg.ARMS:
        title, desc, _ = stg.arm_text(arm, own)
        parts.append(arm_section(stg.PREFIX, arm, title, desc, STG_NOTES.get(arm)))
    parts += [SUMMARY, POLICY_MEANS, PERTURBED, TAIL]
    with open(TEX, "w") as f:
        f.write("\n".join(parts))
    refresh()


def refresh():
    s = open(TEX).read()
    for name, make in blocks().items():
        pat = re.compile(rf"% BEGIN TABLE {re.escape(name)}\n.*?% END TABLE {re.escape(name)}", re.S)
        if not pat.search(s):
            print(f"no markers for {name}, skipped", file=sys.stderr)
            continue
        s = pat.sub(lambda _m: f"% BEGIN TABLE {name}\n{make()}\n% END TABLE {name}", s, count=1)
    open(TEX, "w").write(s)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", action="store_true", help="write the whole document")
    a = ap.parse_args()
    init() if a.init else refresh()
