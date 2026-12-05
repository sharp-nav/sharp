"""Non-learned budget-cut controller for action_mode=threshold.

Drop-in replacement for the PPO policy: it emits the same (c1, c2) cut points on
the score axis, so `GOAREnv` is unchanged and the whole eval harness
(`sharp/rl_eval_policy.py`) works as-is with `PPO.load` swapped for a constructor.

The rule is a single greedy cut driven by the *available budget*, re-solved from
the live map every step (so it is a feedback loop with no integrator to tune):

    headroom = f_target * budget - used_bytes

    headroom > 0  -> SPLIT the highest-scoring blocks whose predicted bytes fit
                     the headroom             (c1 = 0,   c2 = cut, no MERGE)
    headroom <= 0 -> MERGE the lowest-scoring blocks until the predicted bytes
                     freed cover the overshoot (c1 = cut, c2 = 1,  no SPLIT)

Cost model — deliberately the crude collision-free upper bound, since the
per-step re-solve absorbs the error. Bytes are ~linear in occupied voxels, so
beta = byte_size / n_voxels is read straight off the live grid (no offline fit),
and per super-block, where SPLIT/MERGE act on the finest level present:

    SPLIT adds  7 * (n_l1 + n_l2) voxels    (1 -> 8 children)
    MERGE frees 0.875 * (n_l0 or n_l1)      (8 -> 1 parent)

Two properties of the shared threshold action space to know when reading a run:

- **Ties.** The score distribution is strongly tied (with route_in_score every
  on-path block scores ~w_route), and a single cut cannot split a tie group. So
  cuts are only ever placed at tie *boundaries*: SPLIT snaps down (never spend
  more than the headroom), MERGE takes the nearer boundary but always merges at
  least one block, so `f` moves and the next step re-solves. Rounding merges
  inward instead would deadlock the loop (`f` never moves -> same cut forever).
- **The two axis endpoints are not reachable.** (c1, c2) reach the env through a
  softmax, which cannot emit exactly 0 or 1, so a block scoring exactly 0.0
  always lands in the MERGE band and one scoring exactly 1.0 always in the SPLIT
  band, whatever this controller asks for. Both are bounded: score 0 means
  off-path and already all-fine (merging it only frees memory the next cut can
  spend), and score 1 means all-L2 by construction, so its SPLIT costs at most
  one super-block's worth of voxels. The learned policy has the same two edges.

`score_per_byte=true` removes both, and the ordering deficiency behind them: the
axis becomes the rank of s_i / split_cost_i, which has no ties and no block at an
endpoint, so every prefix is a legal cut and the greedy below becomes the actual
water-filling solution instead of its projection onto the score axis
(`threshold_action.score_per_byte`, sharp/rl/README.md §8). The
tie-snapping code stays because the raw-score axis still needs it.
"""
from __future__ import annotations

import numpy as np

# Softmax round-trip is not bit-exact (a zero band is clipped before the log),
# so nudge each cut outward by more than that error.
_MARGIN = 1e-6


def logits_from_cuts(c1: float, c2: float) -> np.ndarray:
    """Invert threshold_action.thresholds_from_action: (c1, c2) -> 3 logits."""
    c1 = 0.0 if c1 <= 0.0 else min(1.0, c1 + _MARGIN)
    c2 = 1.0 if c2 >= 1.0 else max(c1, c2 - _MARGIN)
    w = np.array([c1, c2 - c1, 1.0 - c2], dtype=np.float64)
    return np.log(np.clip(w, 1e-8, None)).astype(np.float32)


def logits_from_fractions(q_m: float, q_s: float) -> np.ndarray:
    """Invert threshold_action.fractions_from_action: (q_m, q_s) -> 2 logits.
    The env clips the logits to [-10, 10] before the sigmoid, which still
    rounds q*len back to the intended prefix for any list under ~10k."""
    q = np.clip(np.array([q_m, q_s], dtype=np.float64), 1e-5, 1.0 - 1e-5)
    return np.clip(np.log(q / (1.0 - q)), -10.0, 10.0).astype(np.float32)


def _is_boundary(s: np.ndarray, j: int) -> bool:
    """Can a cut separate the first `j` entries of sorted `s` from the rest?"""
    return j <= 0 or j >= len(s) or s[j - 1] != s[j]


def _snap(s: np.ndarray, j: int, up: bool) -> int:
    step = 1 if up else -1
    while not _is_boundary(s, j):
        j += step
    return j


def _cut_at(s: np.ndarray, j: int, *, above: bool) -> float:
    """Cut separating the first `j` entries of sorted `s` (a boundary) from the
    rest. `above` — `s` ascending and the first j must fall BELOW the cut."""
    if j <= 0:
        return 0.0 if above else 1.0
    if j >= len(s):
        return 1.0 if above else float(s[-1])
    return 0.5 * float(s[j - 1] + s[j])


class BudgetCutController:
    """SB3-`predict`-compatible controller. Bind `env` before rolling out."""

    def __init__(self, cfg) -> None:
        c = getattr(cfg, 'bcut', None)
        self.f_target       = float(getattr(c, 'f_target',       0.90))
        self.split_max_frac = float(getattr(c, 'split_max_frac', 1.00))
        self.merge_max_frac = float(getattr(c, 'merge_max_frac', 0.50))
        self.env = None            # set per episode by the eval harness
        self.last_cuts = (0.0, 1.0)

    def _cuts(self) -> tuple[float, float]:
        env = self.env
        gm, scores, n = env._global_map_3D, env._th_scores, env._th_nvox
        if gm is None or scores is None or len(scores) == 0 or env._budget <= 0:
            return 0.0, 1.0
        if n is None or len(n) != len(scores):
            return 0.0, 1.0
        n = np.asarray(n, dtype=np.float64)
        scores = np.asarray(scores, dtype=np.float64)
        K = len(scores)

        used = float(gm.byte_size())
        nvox = float(sum(gm.occupancy()))
        beta = used / nvox if nvox > 0 else 0.0
        headroom = self.f_target * env._budget - used

        if headroom > 0.0:
            # Largest prefix of the descending score order whose predicted SPLIT
            # cost fits the headroom, snapped down to a tie boundary.
            order = np.argsort(-scores, kind='stable')
            desc  = scores[order]
            cum   = np.cumsum(beta * 7.0 * (n[:, 1] + n[:, 2])[order])
            cap   = int(self.split_max_frac * K)
            j = _snap(desc, min(int(np.searchsorted(cum, headroom)), cap), up=False)
            if j == 0:
                # The top tie group alone costs more than the headroom. Snapping
                # down to 0 forever would leave the budget unspent, so take the
                # whole group as long as it fits the REAL budget (not just
                # f_target): overshooting the target is recoverable by a MERGE,
                # overshooting the budget is what we are paid to avoid.
                j_hi = _snap(desc, 1, up=True)
                if j_hi <= cap and cum[j_hi - 1] <= env._budget - used:
                    j = j_hi
            return 0.0, _cut_at(desc, j, above=False)

        # Shortest prefix of the ascending score order whose predicted MERGE
        # saving covers the overshoot. Take the nearer tie boundary, but always
        # at least one block so `f` moves and the next step re-solves.
        order = np.argsort(scores, kind='stable')
        save  = beta * 0.875 * np.where(n[:, 0] > 0, n[:, 0], n[:, 1])[order]
        j = int(np.searchsorted(np.cumsum(save), -headroom)) + 1
        cap  = max(1, int(self.merge_max_frac * K))
        j_hi = _snap(scores[order], min(j, K), up=True)
        j_lo = _snap(scores[order], min(j, K), up=False)
        j = j_hi if j_hi <= cap else (j_lo if j_lo >= 1 else j_hi)
        return _cut_at(scores[order], j, above=True), 1.0

    def _fractions(self) -> tuple[float, float]:
        """Two-axis env: the same greedy on the env's two lists.

        headroom > 0  -> SPLIT the longest prefix of the split list whose cost
                         fits the headroom (q_m = 0)
        headroom <= 0 -> MERGE the shortest prefix of the merge list whose gain
                         covers the overshoot, at least one column (q_s = 0)
        Returns (q_m, q_s) as exact fractions of each list, so the env's
        round(q * len) recovers the prefix length.
        """
        env = self.env
        gm = env._global_map_3D
        order_s, order_m = env._ax_order_s, env._ax_order_m
        if gm is None or order_s is None or order_m is None or env._budget <= 0:
            return 0.0, 0.0
        beta = float(env._ax_beta)
        used = float(gm.byte_size())
        headroom = self.f_target * env._budget - used
        if headroom > 0.0:
            if len(order_s) == 0:
                return 0.0, 0.0
            cum = np.cumsum(env._ax_split_cost[order_s]) * beta
            cap = int(self.split_max_frac * len(order_s))
            j = min(int(np.searchsorted(cum, headroom, side='right')), cap)
            return 0.0, j / len(order_s)
        if len(order_m) == 0:
            return 0.0, 0.0
        cum = np.cumsum(env._ax_merge_gain[order_m]) * beta
        j = int(np.searchsorted(cum, -headroom, side='left')) + 1
        cap = max(1, int(self.merge_max_frac * len(order_m)))
        j = max(1, min(j, cap, len(order_m)))
        return j / len(order_m), 0.0

    def predict(self, obs=None, deterministic: bool = True):
        """`obs` is ignored: everything the cut needs (per-block scores, level
        counts, live byte size) is read exactly off the bound env, instead of
        through the 16-bin histogram the policy's obs compresses it to."""
        if getattr(self.env, '_two_axes', False):
            q_m, q_s = self._fractions()
            self.last_cuts = (q_m, q_s)
            return logits_from_fractions(q_m, q_s), None
        c1, c2 = self._cuts()
        self.last_cuts = (c1, c2)
        return logits_from_cuts(c1, c2), None


class ReserveController(BudgetCutController):
    """The budget cut with a fill target that moves with the admission rate.

    The map is asked to keep room for the frames that are about to come: the
    reserve is what the next `k_steps` frames would need at the current rate
    of new voxels (admitted and refused alike, averaged with the guard's EMA),
    capped at `rho_max` of the budget. The cut then aims the map at
    budget - reserve, with the same split / merge greedy as the budget cut.
    k_steps = 0 is the budget cut with f_target = 1.

        r        = EMA of voxels requested per step (admitted + refused)
        reserve  = min(k_steps * r * bytes_per_voxel, rho_max * budget)
        headroom = (budget - reserve) - used
    """

    def __init__(self, cfg) -> None:
        super().__init__(cfg)
        c = getattr(cfg, 'reserve', None)
        self.k_steps = float(getattr(c, 'k_steps', 5.0))
        self.rho_max = float(getattr(c, 'rho_max', 0.5))
        self.alpha   = float(getattr(cfg, 'guard_ema_alpha', 0.05) or 0.05)
        self.rate_ema = 0.0
        self._last_step_seen = -1
        self.last_target = 0.0

    def _update_rate(self) -> None:
        env = self.env
        gm = env._global_map_3D
        # The env zeroes the counters at the top of step(), so at predict time
        # they hold the frame the previous step inserted. Count it once.
        step = int(getattr(env, '_ep_step', 0))
        if step == self._last_step_seen:
            return
        if step <= 0:
            self.rate_ema = 0.0
        self._last_step_seen = step
        adm = gm.admission if gm is not None else {}
        req = float(adm.get('voxels_admitted', 0) + adm.get('voxels_refused', 0))
        a = self.alpha
        self.rate_ema = (1.0 - a) * self.rate_ema + a * req

    def _fractions(self) -> tuple[float, float]:
        env = self.env
        gm = env._global_map_3D
        if gm is None or env._budget <= 0:
            return 0.0, 0.0
        self._update_rate()
        per_vox = float(gm.new_voxel_bytes(True))
        reserve = min(self.k_steps * self.rate_ema * per_vox, self.rho_max * env._budget)
        self.last_target = env._budget - reserve
        self.f_target = self.last_target / env._budget
        return super()._fractions()


class RadiusController:
    """Fine near the robot, coarse far from it. Needs the env's value_mode set
    to 'radius', which gives value 1 to every column within value_radius_m of
    the robot and 0 to the rest: the split list then starts with the near
    columns and the merge list with the far ones, so the controller splits
    the near prefix and merges the far prefix of each list every step. The
    guard still refuses the splits that do not fit."""

    def __init__(self, cfg) -> None:
        self.env = None
        self.last_cuts = (0.0, 0.0)

    def _fractions(self) -> tuple[float, float]:
        env = self.env
        value, order_s, order_m = env._ax_value, env._ax_order_s, env._ax_order_m
        if value is None or order_s is None or order_m is None:
            return 0.0, 0.0
        q_s = float(np.mean(value[order_s] >= 0.5)) if len(order_s) else 0.0
        q_m = float(np.mean(value[order_m] < 0.5)) if len(order_m) else 0.0
        return q_m, q_s

    def predict(self, obs=None, deterministic: bool = True):
        q_m, q_s = self._fractions()
        self.last_cuts = (q_m, q_s)
        return logits_from_fractions(q_m, q_s), None


class RandomActionsController:
    """SPLIT, KEEP or MERGE with equal probability for every column, every
    step, from a fixed seed, so the run is repeatable. The columns that draw
    MERGE become the env's merge list and the ones that draw SPLIT its split
    list, each in a random order, and both lists are taken whole, so every
    draw is applied. A column that draws an action it cannot take (SPLIT with
    nothing left to split, MERGE with nothing left to merge) keeps its
    resolution, and the guard refuses the splits that do not fit, in the
    random order of the list. Nothing of the route value is left in which
    columns act, so it is the no-information control for the policy."""

    def __init__(self, cfg) -> None:
        self.rng = np.random.default_rng(int(getattr(cfg, 'seed', 1)))
        self.env = None
        self.last_cuts = (0.0, 0.0)

    def predict(self, obs=None, deterministic: bool = True):
        env = self.env
        order_s, order_m = env._ax_order_s, env._ax_order_m
        K = 0 if env._ax_value is None else len(env._ax_value)
        if K == 0 or order_s is None or order_m is None:
            self.last_cuts = (0.0, 0.0)
            return logits_from_fractions(0.0, 0.0), None
        draw = self.rng.integers(0, 3, size=K)      # 0 MERGE, 1 KEEP, 2 SPLIT
        perm = self.rng.permutation(K)
        can_s = np.zeros(K, dtype=bool); can_s[order_s] = True
        can_m = np.zeros(K, dtype=bool); can_m[order_m] = True
        env._ax_order_s = perm[(draw[perm] == 2) & can_s[perm]]
        env._ax_order_m = perm[(draw[perm] == 0) & can_m[perm]]
        q_m = 1.0 if len(env._ax_order_m) else 0.0
        q_s = 1.0 if len(env._ax_order_s) else 0.0
        self.last_cuts = (q_m, q_s)
        return logits_from_fractions(q_m, q_s), None


class ConstController:
    """Fixed fractions on the two lists, every step: MERGE the first q_m of the
    merge list and SPLIT the first q_s of the split list. The reference arms
    are (0, 1) on a fine-initialised map, which never merges, and (1, 0) on a
    coarse-initialised map, which never splits. Same `predict` shape as the
    budget cut; needs no env and no checkpoint."""

    def __init__(self, cfg) -> None:
        self.q_m = float(getattr(cfg, 'const_q_m', 0.0))
        self.q_s = float(getattr(cfg, 'const_q_s', 1.0))
        self.env = None
        self.last_cuts = (self.q_m, self.q_s)

    def predict(self, obs=None, deterministic: bool = True):
        return logits_from_fractions(self.q_m, self.q_s), None
