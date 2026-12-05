#!/usr/bin/env python3
"""Write paper/reports/ablation.tex, or refresh its result tables in place.

    python scripts/ablation_tex.py --init    # write the whole document (text and empty tables)
    python scripts/ablation_tex.py           # replace only the tables, between the markers
                                             # % BEGIN TABLE <arm> ... % END TABLE <arm>

The numbers come from the checkpoint evaluations under
runs/eval_two_axes/ckpt_eval_abl_<arm>_<steps>_<set>/ (scripts/ckpt_eval_summary.py).
A cell with no result yet is printed as --.
"""
import argparse
import csv
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ckpt_eval_summary import ROOT, set_dirs  # noqa: E402

TEX = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "paper", "reports", "ablation.tex")
PREFIX = "abl_"
BUDGETS = [1, 2, 3, 4, 6, 8, 64]
MARKS = [500_000 * k for k in range(1, 9)]
# checkpoints past 4M, shown in a run's own table when it has been evaluated there
LATE_MARKS = [4_500_000, 5_000_000]
# label, sets that make it up, episodes
GROUPS = [("HM3D", ["val20", "sens9"], 29), ("MP3D", ["mp3d45"], 45), ("Gibson", ["gib147"], 147)]

# arm -> (section title, description, override line shown in the caption)
ARMS = [
    ("base", "Base run", None, None),
    ("rw_no_dpath", "Reward: no route term",
     "The route term is off. The reward no longer pays for a merge that lengthens or breaks the planned route.",
     r"\texttt{w\_dpath=0}"),
    ("rw_no_unreach", "Reward: no unreachable term",
     "The standing cost while the goal is unreachable on the map and the bonus for reopening the route are both off.",
     r"\texttt{w\_unreach=0 w\_unreach\_recov=0}"),
    ("rw_no_clear", "Reward: no clearance term",
     "The clearance term is off. The reward no longer reacts to the free margin along the route.",
     r"\texttt{w\_clear=0}"),
    ("rw_no_refuse", "Reward: no refusal term",
     "The refusal term is off. The reward no longer charges for the task value the guard refuses from a frame.",
     r"\texttt{w\_refuse=0}"),
    ("rw_no_alloc", "Reward: no allocation term",
     "The allocation term is off. Nothing in the reward asks for fine resolution where the route value is high.",
     r"\texttt{w\_score\_alloc=0}"),
    ("rw_alloc03", "Reward: allocation weight 0.3",
     "The allocation weight is 0.3 instead of the 0.1 of the base run. This is the value of the reward config and of the first training stage of the staged policy.",
     r"\texttt{w\_score\_alloc=0.3}"),
    ("rw_success", "Reward: sparse success term",
     "The five base terms stay at their base values and a reward of 1 is paid once, on the step the robot reaches the goal.",
     r"\texttt{w\_success=1}"),
    ("rw_no_clear_dpath", "Reward: no clearance and no route term",
     "The clearance term and the route term are both off. The reward keeps the unreachable, refusal and allocation terms.",
     r"\texttt{w\_clear=0 w\_dpath=0}"),
    ("rw_no_clear_alloc", "Reward: no clearance and no allocation term",
     "The clearance term and the allocation term are both off. The reward keeps the route, unreachable and refusal terms.",
     r"\texttt{w\_clear=0 w\_score\_alloc=0}"),
    ("rw_no_dpath_alloc", "Reward: no route and no allocation term",
     "The route term and the allocation term are both off. The reward keeps the unreachable, clearance and refusal terms.",
     r"\texttt{w\_dpath=0 w\_score\_alloc=0}"),
    ("rw_no_clear_dpath_alloc", "Reward: no clearance, route or allocation term",
     "The clearance, route and allocation terms are all off. Only the unreachable and refusal terms remain.",
     r"\texttt{w\_clear=0 w\_dpath=0 w\_score\_alloc=0}"),
    ("ppo_ent0", "PPO: no entropy bonus",
     "The entropy coefficient of the PPO loss is 0 instead of 0.01. Nothing pays the policy for a wider action distribution; exploration comes only from the standard deviation it already has.",
     r"\texttt{c\_ent=0}"),
    ("rw_refuse_ref300", "Reward: refusal reference 300",
     "The refusal term is scaled by a reference of 300 instead of 100. It then saturates only when the guard refuses three times as much route value in one step, so on most steps at small budgets it still changes with how much the policy frees.",
     r"\texttt{refuse\_ref=300}"),
    ("ppo_ent0_refuse300", "PPO: no entropy bonus, refusal reference 300",
     "Both changes of the two arms above together.",
     r"\texttt{c\_ent=0 refuse\_ref=300}"),
    ("budgets_low", "Training budgets weighted toward the small ones",
     "The budget of a training episode is drawn from the ten evaluation values with twice the weight on 2, 3, 4, 6 and 8 MB: these five values take 71\\% of the episodes, 1 MB 7\\%, and 16, 32 and 64 MB 7\\% each. The base run draws all ten uniformly.",
     r"\texttt{budget\_choices\_bytes=[1,2,2,3,3,4,4,6,6,8,8,16,32,64]e6}"),
    ("rw_route_soft", "Reward: unreachable term at a fifth",
     "The standing cost while the goal is unreachable on the map is 0.1 instead of 0.5 and the potential on reopening the route is 0.5 instead of 2. The term is kept, only its size changes.",
     r"\texttt{w\_unreach=0.1 w\_unreach\_recov=0.5}"),
    ("ppo_lr_decay", "PPO: learning rate falling to zero",
     "The learning rate falls linearly from 2e-4 at the start to 0 at the 4M step target instead of staying constant.",
     r"\texttt{rl\_lr\_decay=true}"),
    ("cmb_budgets_refuse300", "Recipe: budgets and refusal reference 300",
     "The budget weighting of the arm above and the refusal reference of 300 together. The first step of the recipe: what the policy is trained on, and the term that pays for a full map.",
     r"\texttt{budget\_choices\_bytes=[1,2,2,3,3,4,4,6,6,8,8,16,32,64]e6 refuse\_ref=300}"),
    ("cmb_budgets_refuse300_ent0", "Recipe: budgets, refusal reference 300, no entropy bonus",
     "The step above with the entropy coefficient of the PPO loss set to 0.",
     r"\texttt{budget\_choices\_bytes=[\ldots] refuse\_ref=300 c\_ent=0}"),
    ("cmb_budgets_refuse300_ent0_lrdecay", "Recipe: budgets, refusal reference 300, no entropy bonus, learning rate falling to zero",
     "The step above with the learning rate falling linearly to zero at the 4M step target. The full recipe.",
     r"\texttt{budget\_choices\_bytes=[\ldots] refuse\_ref=300 c\_ent=0 rl\_lr\_decay=true}"),
    ("rw_refuse300_route_soft", "Reward: refusal reference 300 and unreachable term at a fifth",
     "The two reward changes together, to decide whether both enter the recipe.",
     r"\texttt{refuse\_ref=300 w\_unreach=0.1 w\_unreach\_recov=0.5}"),
    ("obs_no_budget", "Observations: no budget input",
     "The budget entry of the observation is set to zero. The policy no longer knows the budget of the episode and has to read it from the fill and the guard signals.",
     r"\texttt{axes\_obs\_mask=[budget\_norm]}"),
    ("obs_no_admit", "Observations: no admission signals",
     "The three guard entries, the refused fraction, the admission rate and the refused splits, are set to zero.",
     r"\texttt{axes\_obs\_mask=[refuse\_ema,admit\_rate\_norm,splits\_refused]}"),
    ("obs_no_prices", "Observations: no price tags",
     "The four merge-gain quantiles and the three split-cost quantiles are set to zero. The policy no longer sees what a merge frees or a split costs.",
     r"\texttt{axes\_obs\_mask=[merge\_gain\_q*,split\_cost\_q*]}"),
    ("vf_real_only", "Value field: real route only",
     "The value field is built from the real route alone. The optimistic route, traced with the low-confidence obstacle cells dropped, is not used.",
     r"\texttt{value\_field\_optimistic=false}"),
    ("guard_off", "Guard off",
     "The admission guard is off, so the map does not hold the budget itself and frames are never cut. The reward is the one of the base run, with the same five terms and weights; the refusal term stays on but is always zero, since nothing is refused. The evaluation runs with the guard on, as for every other run, so at test time the map holds the budget the policy never had to respect in training.",
     r"\texttt{guard\_admit=false}"),
    ("noise_dn1", "Sensor noise: depth",
     "Depth is corrupted with the Redwood noise model at multiplier 1. The evaluation uses the same noise.",
     r"\texttt{depth\_noise\_mult=1}"),
    ("noise_pn1", "Sensor noise: pose",
     "The pose drifts with a translation error of 0.02\\,m per metre travelled and a heading error of 0.005\\,rad per step. The map is built in the drifting frame and success is scored on the true pose. The evaluation uses the same noise.",
     r"\texttt{pose\_noise\_xy=0.02 pose\_noise\_th=0.005}"),
    ("noise_dn1pn1", "Sensor noise: depth and pose",
     "Both noise sources of the two arms above, at the same levels. The evaluation uses the same noise.",
     r"\texttt{depth\_noise\_mult=1 pose\_noise\_xy=0.02 pose\_noise\_th=0.005}"),
    ("perturb", "Start perturbation",
     "Every visit of a training episode moves the start to a random navigable point within 2.5\\,m of the stored start, on the same floor, at least as clear of obstacles as the stored start, with the goal distance within 30\\% of the original and a random heading. The evaluation starts from the stored starts.",
     r"\texttt{start\_perturb\_radius\_m=2.5}"),
]


def solved(path):
    rows = [r for r in csv.DictReader(open(path)) if r["ep_idx"].isdigit()]
    return int(sum(float(r["success"]) for r in rows))


def cell(tag, steps, sets, budget, arm_dir):
    """Episodes solved over the sets at one budget, or None when a file is missing."""
    k = 0
    for s in sets:
        for d in set_dirs(s):
            f = f"{ROOT}/ckpt_eval_{tag}_{steps}_{d}/{arm_dir}/mem{budget}mb.csv"
            if not os.path.exists(f):
                return None
            k += solved(f)
    return k


def marks_of(tag):
    """MARKS, then every later checkpoint at which the run has an evaluation."""
    late = [m for m in LATE_MARKS if any(os.path.isdir(f"{ROOT}/ckpt_eval_{tag}_{m}_{d}")
                                         for _, sets, _ in GROUPS for s in sets for d in set_dirs(s))]
    return MARKS + late


def table(arm, title, override, prefix=PREFIX):
    tag = prefix + arm
    arm_dir = "policy_guard_on"
    cap = "Episodes solved per budget at each checkpoint."
    cap = f"{title}" + (f" ({override})." if override else ".") + " " + cap
    lines = [
        r"\begin{table}[H]", r"\centering",
        rf"\caption{{{cap}}}", rf"\label{{tab:{tag}}}", r"\small",
        r"\begin{tabular}{l" + "r" * (len(BUDGETS) + 1) + "}",
        r"\toprule",
        rf" & \multicolumn{{{len(BUDGETS)}}}{{c}}{{Memory budget (MB)}} & \\",
        rf"\cmidrule(lr){{2-{len(BUDGETS) + 1}}}",
        "Steps & " + " & ".join(str(b) for b in BUDGETS) + r" & Total \\",
    ]
    for gi, (label, sets, n) in enumerate(GROUPS):
        lines.append(r"\midrule")
        lines.append(rf"\multicolumn{{{len(BUDGETS) + 2}}}{{l}}{{\textit{{{label}, {n} episodes}}}} \\")
        for m in marks_of(tag):
            vals = [cell(tag, m, sets, b, arm_dir) for b in BUDGETS]
            tot = sum(vals) if all(v is not None for v in vals) else None
            row = [f"{m / 1e6:g}M"] + [("--" if v is None else str(v)) for v in vals]
            row.append("--" if tot is None else str(tot))
            lines.append(" & ".join(row) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines)


def block(arm, title, override, prefix=PREFIX):
    return f"% BEGIN TABLE {arm}\n{table(arm, title, override, prefix)}\n% END TABLE {arm}"


HEAD = r"""% Training ablation: one base run and sixteen arms that each change one thing.
% The tables between the BEGIN TABLE / END TABLE markers are written by
% scripts/ablation_tex.py from the checkpoint evaluations; the text is written by hand.
\documentclass[10pt,letterpaper]{article}
\usepackage[pagenumbers]{cvpr}
\input{preamble}
\usepackage{float}
\definecolor{cvprblue}{rgb}{0.21,0.49,0.74}
\usepackage[pagebackref,breaklinks,colorlinks,allcolors=cvprblue]{hyperref}
\def\paperID{*****}
\def\confName{CVPR}
\def\confYear{2026}

\title{Training ablation}
\author{}

\begin{document}
\maketitle

\section{Purpose}
The staged policy came out of a search over several training stages, each with its own episodes, budgets and reward weights.
Here we fix one recipe, the base run below, train it once from scratch to 4M steps, and train sixteen more runs that each change exactly one thing in that recipe.
Every run is evaluated at the same checkpoints on the same episode sets, so the tables show what each change buys or costs.
The text describes the runs and reports the numbers; it does not interpret them.

% every section from here on starts on a new page, so its text and table stay together
\AddToHook{cmd/section/before}{\clearpage}

\section{Base run}
\label{sec:abl_base}

\paragraph{Task and data.}
Point-goal navigation on the HM3D train split, episodes of 500 steps, as in the main experiments.
The training episodes are the 17 mixed episodes, one same-floor episode from each of 10 scenes plus 7 harder episodes, visited in a shuffled order.
The budget of every episode is sampled from 1, 2, 3, 4, 5, 6, 8, 16, 32 and 64\,MB, the ten budgets of the evaluation.
The start of an episode is its stored start and the sensors are clean.

\paragraph{Map and actions.}
The policy emits the two fractions, how much of the merge list to merge and how much of the split list to split, over column blocks with the default level fine (5\,cm).
Voxels outside the height band are pinned at the coarse level.
The admission guard is on, so the map holds the budget itself, frames are cut at the cap and the map never exceeds the budget.
The observation is the 24-number vector of the two-axis policy: fill, budget, the three guard signals, list size, fraction on path, seven value quantiles, three level fractions, four merge-gain quantiles and three split-cost quantiles.

\paragraph{Reward.}
Five terms are on, every other term is zero.
\begin{itemize}
  \item Route distance, weight 0.5, capped at 50 cells: a merge that lengthens or breaks the planned route is charged by the change in route length.
  \item Unreachable goal, weight 0.5, and recovery from unreachable, weight 2.0: a standing cost while the goal is unreachable on the map, and a bonus when the route reopens.
  \item Clearance, weight 0.2: the change in the free margin along the route caused by the step's actions.
  \item Refused frames, weight 0.1, reference 100: the task value of the voxels the guard refuses from the step's frame.
  \item Allocation, weight 0.1: fine resolution where the route value is high and coarse resolution where it is low.
\end{itemize}

\paragraph{PPO and run length.}
10 environments on 2 GPUs, 500 steps per environment per update, mini-batches of 64, 2 epochs per update, learning rate $2\cdot10^{-4}$, $\gamma = 0.99$, GAE $\lambda = 0.95$, clip range 0.2, value coefficient 0.25, entropy coefficient 0.01, gradient norm clipped at 0.5.
The run goes to 8000 episodes of 500 steps, 4M steps in total, with a checkpoint every 50k steps and seed 1.
Videos and per-block logs are off.

\paragraph{Evaluation.}
Every run is evaluated every 500k steps, on the first checkpoint at or past each mark.
The sets are the three of the main experiments: HM3D (29 episodes, the 20 same-floor val episodes plus the 9 resolution-sensitive ones), MP3D (45 resolution-sensitive val episodes) and Gibson (147 resolution-sensitive val episodes).
The budgets are 1, 2, 3, 4, 6 and 8\,MB, where the resolution choice decides the outcome, plus 64\,MB as a check that nothing breaks when memory is ample.
The score is the number of episodes solved, so a cell is out of the size of its set and the total is out of seven times that size.
The evaluation runs with the guard on and from the stored starts, for every run including the guard-off one, and the noise runs are evaluated under the noise they train with.
A run that zeroes observation entries is evaluated with the same entries zeroed.

"""

TAIL = r"""
\end{document}
"""


def section(arm, title, desc, override):
    out = [rf"\section{{{title}}}", rf"\label{{sec:{PREFIX}{arm}}}"]
    if desc:
        out.append(desc)
    out.append(rf"The results are in Table~\ref{{tab:{PREFIX}{arm}}}.")
    out.append("")
    out.append(block(arm, title, override))
    out.append("")
    return "\n".join(out)


def init():
    parts = [HEAD]
    for arm, title, desc, override in ARMS:
        if arm == "base":
            parts.append(rf"The results of the base run are in Table~\ref{{tab:{PREFIX}base}}." + "\n\n"
                         + block("base", "Base run", None) + "\n")
            continue
        parts.append(section(arm, title, desc, override))
    import ablation_staged_tex as staged
    parts.append(staged.COMPARE_SECTION)
    parts.append(TAIL)
    with open(TEX, "w") as f:
        f.write("\n".join(parts))


def refresh():
    s = open(TEX).read()
    for arm, title, _, override in ARMS:
        pat = re.compile(rf"% BEGIN TABLE {arm}\n.*?% END TABLE {arm}", re.S)
        if not pat.search(s):
            print(f"no markers for {arm}, skipped", file=sys.stderr)
            continue
        s = pat.sub(lambda _m: block(arm, title, override), s, count=1)
    open(TEX, "w").write(s)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", action="store_true", help="write the whole document")
    a = ap.parse_args()
    init() if a.init else refresh()
