#!/usr/bin/env python3
"""Write paper/reports/ablation_staged.tex, or refresh its result tables in place.

    python scripts/ablation_staged_tex.py --init    # write the whole document (text and empty tables)
    python scripts/ablation_staged_tex.py           # replace only the tables, between the markers

It also fills two tables shared with paper/reports/ablation.tex, between the markers
% BEGIN TABLE compare (single-stage base run against the staged control) and
% BEGIN TABLE staged_overview (the total of every staged arm at each checkpoint).

The ablation on the staged recipe of the 4.0M policy: a control run of the
recipe and arms that each change one thing in all three stages. The numbers
come from runs/eval_two_axes/ckpt_eval_stg_<arm>_<steps>_<set>/; the tables
are the ones of scripts/ablation_tex.py.
"""
import argparse
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ablation_tex as base  # noqa: E402

TEX = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "paper", "reports", "ablation_staged.tex")
PREFIX = "stg_"
DESC = {arm: (title, desc, override) for arm, title, desc, override in base.ARMS}

# arm -> (section title, description, override line); None takes the text of the base-run ablation
ARMS = [
    ("guard_off", None),
    ("perturb", None),
    ("rw_success", None),
    ("rw_no_dpath", None),
    ("rw_no_refuse", None),
    ("rw_no_alloc", ("Reward: no allocation term",
     "The allocation term is off in all three stages, so its weight is 0 where the recipe has 0.3 in stage 1 and 0.1 in stages 2 and 3.",
     r"\texttt{w\_score\_alloc=0}")),
    ("obs_no_admit", None),
    ("vf_real_only", None),
    ("ppo_ent0", ("PPO: no entropy bonus",
     "The entropy coefficient of the PPO loss is 0 instead of 0.01. It is set when stage 1 builds the model and every later stage keeps it.",
     r"\texttt{c\_ent=0}")),
    ("rw_refuse_ref300", None),
    ("rw_route_soft", None),
    ("perturb_refuse300", ("Start perturbation and refusal reference 300",
     "This run makes the changes of two arms at once. Every visit of a training episode starts from a perturbed point as in Section~\\ref{sec:stg_perturb}, and the refusal term is scaled by a reference of 300 as in Section~\\ref{sec:stg_rw_refuse_ref300}. "
     "After the three stages the run goes on with the stage-3 settings to 5M steps.",
     r"\texttt{start\_perturb\_radius\_m=2.5 refuse\_ref=300}")),
]

HEAD = r"""% Training ablation on the staged recipe: a control run and arms that each change one thing.
% The tables between the BEGIN TABLE / END TABLE markers are written by
% scripts/ablation_staged_tex.py from the checkpoint evaluations; the text is written by hand.
\documentclass[10pt,letterpaper]{article}
\usepackage[pagenumbers]{cvpr}
\input{preamble}
\usepackage{float}
\definecolor{cvprblue}{rgb}{0.21,0.49,0.74}
\usepackage[pagebackref,breaklinks,colorlinks,allcolors=cvprblue]{hyperref}
\def\paperID{*****}
\def\confName{CVPR}
\def\confYear{2026}

\title{Training ablation on the staged recipe}
\author{}

\begin{document}
\maketitle

\section{Purpose}
The policy of the main experiments was trained in three stages, each with its own episodes, budgets and allocation weight, and taken at 4.0M steps.
Here we train that recipe again from scratch as a control, and train one run per change in which exactly one thing differs from the recipe, in all three stages.
Every run is evaluated at the same checkpoints on the same episode sets, so the tables show what each change buys or costs.
The text describes the runs and reports the numbers; it does not interpret them.

% every section from here on starts on a new page, so its text and table stay together
\AddToHook{cmd/section/before}{\clearpage}

\section{Control run}
\label{sec:stg_base}

\paragraph{Stages.}
Each stage resumes from the last checkpoint of the one before, with the policy weights, the optimizer state and the step counter carried over.
\begin{itemize}
  \item Stage 1, 0 to 1.0M steps: the 10 training episodes, one same-floor episode from each of 10 HM3D train scenes; budgets 4, 8, 16, 32 and 64\,MB; allocation weight 0.3.
  \item Stage 2, 1.0M to 3.2M steps: the same 10 episodes; budgets 2, 4, 6, 8 and 16\,MB; allocation weight 0.1.
  \item Stage 3, 3.2M to 4.0M steps: the 10 episodes plus 7 harder ones, 17 in total; budgets 2, 4, 6, 8, 16 and 32\,MB; allocation weight 0.1.
\end{itemize}
The budget of an episode is drawn uniformly from the list of its stage, and the episodes are visited in a shuffled order.
The start of an episode is its stored start and the sensors are clean.

\paragraph{Map, actions and reward.}
As in the main experiments: the two fractions over column blocks with the default level fine (5\,cm), out-of-band voxels pinned at the coarse level, the admission guard on, and the 24-number observation of the two-axis policy.
The reward has five terms: route distance (0.5, capped at 50 cells), unreachable goal (0.5) with recovery (2.0), clearance (0.2), refused frames (0.1, reference 100) and allocation (0.3 in stage 1, 0.1 afterwards).

\paragraph{PPO.}
10 environments on 2 GPUs, 500 steps per environment per update, mini-batches of 64, 2 epochs per update, constant learning rate $2\cdot10^{-4}$, $\gamma = 0.99$, GAE $\lambda = 0.95$, clip range 0.2, value coefficient 0.25, entropy coefficient 0.01, gradient norm clipped at 0.5, seed 1, a checkpoint every 50k steps.

\paragraph{Evaluation.}
Every run is evaluated every 500k steps, on the first checkpoint at or past each mark.
The sets are HM3D (29 episodes, the 20 same-floor val episodes plus the 9 resolution-sensitive ones), MP3D (45 resolution-sensitive val episodes) and Gibson (147 resolution-sensitive val episodes), at 1, 2, 3, 4, 6, 8 and 64\,MB.
The score is the number of episodes solved, so a cell is out of the size of its set and the total is out of seven times that size.
The evaluation runs with the guard on and from the stored starts for every run, the guard-off one included.
A run that zeroes observation entries or changes the value field is evaluated with the same change.

"""

TAIL = r"""
\end{document}
"""

# the staged policy of the main experiments, at 4.0M steps: dataset -> evaluation folders
PAPER_POLICY = {"HM3D": ["2026-10-11_ckpt4000000_val20", "2026-10-11_ckpt4000000_sens9"],
                "MP3D": ["2026-10-11_ckpt4000000_mp3d45"],
                "Gibson": [f"2026-10-11_ckpt4000000_gibson147_c{c}" for c in range(3)]}

COMPARE_SECTION = r"""\section{Staged recipe against the single-stage base run}
\label{sec:compare}
The staged control trains the recipe of the policy of the main experiments again from scratch, in three stages.
From 0 to 1.0M steps it trains on the 10 same-floor episodes with budgets of 4 to 64\,MB and allocation weight 0.3, from 1.0M to 3.2M steps on the same episodes with budgets of 2 to 16\,MB and allocation weight 0.1, and from 3.2M to 4.0M steps on all 17 episodes with budgets of 2 to 32\,MB and allocation weight 0.1.
The base run of Section~\ref{sec:abl_base} trains in one stage on the 17 episodes with the ten evaluation budgets and allocation weight 0.1.
Everything else is the same, and both runs are evaluated in the same way.
The results are in Table~\ref{tab:compare}.

% BEGIN TABLE compare
% END TABLE compare

\section{Ablations on the staged recipe}
\label{sec:staged_overview}
Each arm of the staged ablation changes one thing in all three stages of the staged recipe.
The arms and their per-budget results are described in the separate report on the staged recipe; Table~\ref{tab:staged_overview} gives the total of every arm at each checkpoint.

% BEGIN TABLE staged_overview
% END TABLE staged_overview
"""

OVERVIEW_SECTION = r"""\section{Summary of all arms}
\label{sec:stg_summary}
Table~\ref{tab:staged_overview} gives the total of every run at each checkpoint, summed over the three datasets and the seven budgets.

% BEGIN TABLE staged_overview
% END TABLE staged_overview
"""

GROUP_SETS = {label: sets for label, sets, _ in base.GROUPS}
TOTAL = 7 * sum(n for _, _, n in base.GROUPS)


def group_score(tag, steps, label):
    """Episodes solved over one dataset and the seven budgets, or None when a result is missing."""
    vals = [base.cell(tag, steps, GROUP_SETS[label], b, "policy_guard_on") for b in base.BUDGETS]
    return None if None in vals else sum(vals)


def paper_policy_score(label):
    k = 0
    for folder in PAPER_POLICY[label]:
        for b in base.BUDGETS:
            f = f"{base.ROOT}/{folder}/policy_guard_on/mem{b}mb.csv"
            if not os.path.exists(f):
                return None
            k += base.solved(f)
    return k


def fmt(v):
    return "--" if v is None else str(v)


def compare_table():
    labels = [label for label, _, _ in base.GROUPS]
    head = " & ".join(labels + ["Total"])
    sizes = ", ".join(f"{label} {7 * n}" for label, _, n in base.GROUPS)
    lines = [
        r"\begin{table}[H]", r"\centering",
        r"\caption{Single-stage base run against the staged control: episodes solved per dataset, summed over the seven budgets, at each checkpoint "
        rf"(out of {sizes}, total {TOTAL}). Last row: the staged policy of the main experiments at 4.0M steps, on the same episodes and budgets.}}",
        r"\label{tab:compare}", r"\small",
        r"\begin{tabular}{l" + "r" * 8 + "}", r"\toprule",
        r" & \multicolumn{4}{c}{Single stage} & \multicolumn{4}{c}{Staged} \\",
        r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}",
        f"Steps & {head} & {head} \\\\", r"\midrule",
    ]
    for m in base.MARKS:
        row = [f"{m / 1e6:g}M"]
        for tag in ("abl_base", "stg_base"):
            g = [group_score(tag, m, label) for label in labels]
            row += [fmt(v) for v in g] + [fmt(None if None in g else sum(g))]
        lines.append(" & ".join(row) + r" \\")
    p = [paper_policy_score(label) for label in labels]
    lines += [r"\midrule",
              " & ".join(["Paper policy"] + ["--"] * 4 + [fmt(v) for v in p] + [fmt(None if None in p else sum(p))]) + r" \\",
              r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines)


def overview_table():
    marks = base.MARKS
    runs = [("base", "Control")] + [(arm, arm_text(arm, own)[0]) for arm, own in ARMS]
    vals = {}
    for arm, _ in runs:
        for m in marks:
            g = [group_score(PREFIX + arm, m, label) for label, _, _ in base.GROUPS]
            vals[arm, m] = None if None in g else sum(g)
    col_best = {m: max((v for (a, mm), v in vals.items() if mm == m and v is not None), default=None) for m in marks}
    top = max((v for v in vals.values() if v is not None), default=None)

    def show(v, m):
        if v is None:
            return "--"
        if v == top:
            return rf"\underline{{\textbf{{{v}}}}}"
        return rf"\textbf{{{v}}}" if v == col_best[m] else str(v)

    lines = [
        r"\begin{table}[H]", r"\centering",
        rf"\caption{{Staged recipe: episodes solved by every run, summed over the three datasets and the seven budgets (out of {TOTAL}), at each checkpoint. "
        r"Bold: the best run at each checkpoint; underlined: the best value in the table. "
        r"The run without admission observations is blank up to 2M, since those checkpoints were first evaluated without the mask it trains with.}",
        r"\label{tab:staged_overview}", r"\small",
        r"\begin{tabular}{l" + "r" * len(marks) + "}", r"\toprule",
        " & ".join(["Run"] + [f"{m / 1e6:g}M" for m in marks]) + r" \\", r"\midrule",
    ]
    for arm, title in runs:
        lines.append(" & ".join([title] + [show(vals[arm, m], m) for m in marks]) + r" \\")
        if arm == "base":
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines)


EXTRA = {"compare": compare_table, "staged_overview": overview_table}


def refresh_extra(path):
    """Fill the shared tables of one document, where it has their markers."""
    s = open(path).read()
    for name, make in EXTRA.items():
        pat = re.compile(rf"% BEGIN TABLE {name}\n.*?% END TABLE {name}", re.S)
        if pat.search(s):
            s = pat.sub(lambda _m: f"% BEGIN TABLE {name}\n{make()}\n% END TABLE {name}", s, count=1)
    open(path, "w").write(s)


def arm_text(arm, own):
    return own if own else DESC[arm]


def init():
    parts = [HEAD, rf"The results of the control run are in Table~\ref{{tab:{PREFIX}base}}." + "\n\n"
             + base.block("base", "Control run", None, PREFIX) + "\n"]
    for arm, own in ARMS:
        title, desc, override = arm_text(arm, own)
        parts += [rf"\section{{{title}}}", rf"\label{{sec:{PREFIX}{arm}}}", desc,
                  rf"The results are in Table~\ref{{tab:{PREFIX}{arm}}}.", "",
                  base.block(arm, title, override, PREFIX), ""]
    parts.append(OVERVIEW_SECTION)
    parts.append(TAIL)
    with open(TEX, "w") as f:
        f.write("\n".join(parts))
    refresh_extra(TEX)


def refresh():
    s = open(TEX).read()
    for arm, title, override in [("base", "Control run", None)] + [(a, *arm_text(a, o)[::2]) for a, o in ARMS]:
        pat = re.compile(rf"% BEGIN TABLE {arm}\n.*?% END TABLE {arm}", re.S)
        if not pat.search(s):
            print(f"no markers for {arm}, skipped", file=sys.stderr)
            continue
        s = pat.sub(lambda _m: base.block(arm, title, override, PREFIX), s, count=1)
    open(TEX, "w").write(s)
    for path in (TEX, base.TEX):
        refresh_extra(path)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", action="store_true", help="write the whole document")
    a = ap.parse_args()
    init() if a.init else refresh()
