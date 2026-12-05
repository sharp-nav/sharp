"""Pure reward primitives consumed by GOAREnv._compute_reward.

Weighted combinations live in configs/reward/*.yaml; GOAREnv reads the weights
and assembles the per-step scalar reward. Add a new primitive here, wire a
weight into GOAREnv._compute_reward, then expose it in a reward yaml.
"""
from __future__ import annotations


def fmm_reward(agent_helper, map_res_cm: float) -> float:
    """-mean FMM distance (metres) over all reachable cells.

    Improves when fine resolution opens blocked passages.
    """
    fmm = agent_helper.last_fmm_dist
    if fmm is None:
        return 0.0
    fill_val = float(fmm.max())
    finite   = fmm < fill_val - 0.5
    if not finite.any():
        return 0.0
    return -float(fmm[finite].mean()) * map_res_cm / 100.0
