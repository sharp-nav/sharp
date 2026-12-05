# sharp/rl — GOAR RL components

Reinforcement learning components for Goal-Oriented Adaptive Resolution (GOAR).
The policy decides per-block whether to SPLIT, KEEP, or MERGE voxel resolution
in the 3D global map at every navigation step.

---

## Layer structure

```
block_features.py   — low-level feature computation per L2 block
obs_builders.py     — assembles gym observation dicts from map state
goal_resolve.py     — resolves the episode's one goal (world point + map pixel)
rewards.py          — pure reward primitives
rl_policy_ppo.py    — actor-critic policy network (BlockPolicyPPO)
budget_cut.py       — non-learned budget cut, drop-in for the policy at eval
goar_env.py         — single GOAREnv (gymnasium.Env) wiring everything together
episode_factory.py  — episode cloning / scenario utilities (no Habitat runtime)
```

---

## Data flow

```
Habitat Env + PEANUT agent
        │
        ▼
  GOAREnv.reset()
    └── resolve_point_goal()    THE goal for this episode ←── goal_resolve.py

  GOAREnv.step()
    ├── corridor veto           MERGE -> KEEP on route blocks (protect_path_corridor)
    ├── budget guardrail        f>=guard_f_stop: SPLIT -> KEEP; f>=guard_f_panic:
    │                           also force MERGE on the worst unprotected blocks
    ├── _apply_actions()        apply SPLIT/KEEP/MERGE to global_map_3D
    ├── plan_step()             PEANUT navigation (also updates FMM)
    ├── STOP override           point goal only: the agent's STOP → FORWARD
    ├── hab_env.step()
    ├── _compute_reward()   ←── rewards.py + reward weights from cfg
    ├── success / spl       ←── point: within success_distance of the point;
    │                           semantic: habitat's own measures (STOP + radius)
    └── _build_obs()        ←── obs_builders.py (selected by cfg.obs.kind)
                                    └── block_features.py
```

### The goal, STOP and success

One goal per episode, resolved once in `reset()` and used by everything:

| `cfg.goal_mode` | Target | Distance measured by |
|-----------------|--------|----------------------|
| `point` | the goal view point nearest the start by geodesic distance | straight-line distance to that exact point |
| `semantic` | whatever PEANUT's segmentation detects | habitat's `distance_to_goal` (to the goal view points) |

**Point goal.** Success is one ground-truth check, run after every action:
`hypot(agent.x - target.x, agent.z - target.z) < cfg.success_distance` — habitat
sim positions, horizontal only (the agent plans on a single-floor BEV, so height
is not part of the task; `goal_dh_m` logs the gap). No map, no navmesh, no pose estimate, no STOP decision —
the agent's own STOP is overridden to FORWARD, so it keeps going until it arrives
or runs out of steps, and simply walking over the point counts. `success`, `spl`,
`min_distance_to_goal` (closest approach) and `terminated_reason`
(`success` | `max_steps`) all come out of the env in `info`; habitat's own
SUCCESS/SPL measures are overwritten because in point mode they score the object
goal instead.

**Object goal (`semantic`), or a point goal with `point_challenge_rule=true`.**
The Habitat challenge rule, untouched: the agent's
STOP goes through to habitat and ends the episode, and habitat's own `success`
/ `spl` / `distance_to_goal` measures are reported as-is (STOP called within
`TASK.SUCCESS.SUCCESS_DISTANCE`, 0.1 m, of a goal view point).
`terminated_reason` adds `stop` for a STOP outside that radius.

---

## Configuration

Everything is set via Hydra. Three groups drive RL behaviour:

| Group | File | What it picks |
|-------|------|---------------|
| `obs` | `configs/obs/{full,nearest}.yaml` | observation strategy |
| `reward` | `configs/reward/{default,all_fine,all_merge}.yaml` | reward weights + memory budget |
| `rl` | `configs/rl/default.yaml` | num_blocks, block_group_shift, PPO hyperparams |

Override on the CLI: `obs=nearest reward=all_merge num_blocks=32 block_group_shift=2`.

---

## Files

### `goar_env.py`
Single `GOAREnv` (gymnasium.Env). Observation strategy is dispatched on
`cfg.obs.kind`; reward is a weighted sum of named terms read from `cfg`.

| `obs.kind` | Selection |
|------------|-----------|
| `full`     | top-N/2 by score + bottom-N/2 by score (default) |
| `nearest`  | N super-blocks nearest the robot |

**Action space**: `MultiDiscrete([3]*N)` — per-block `{SPLIT=0, KEEP=1, MERGE=2}`.

Reward formula (see `_compute_reward` for exact details):

```
r = w_dist  * dist_progress
  + w_fmm   * fmm_value
  + w_dtg   * -goal_distance
  - w_over  * over    + w_slack * slack + w_recov * over * frac_merge
  + (w_fine + w_split_all) * frac_split
```

To add a new obs strategy: extend `obs_builders.py`, register it in the
`_OBS_BUILDERS` dict at the top of `goar_env.py`, add a yaml under
`configs/obs/`.

**Budget guardrail** (`guard_f_stop` / `guard_f_panic` / `guard_panic_frac`).
Last override applied to the action, on the fill `f = mem_before / budget`
measured before `_apply_actions`:

| tier | condition | effect |
|---|---|---|
| stop | `f >= guard_f_stop` | every `SPLIT` this step becomes `KEEP` |
| panic | `f >= guard_f_panic` | plus: force `MERGE` on the `guard_panic_frac` lowest-scoring blocks the corridor veto / `onpath_merge_tau` does not protect |

The panic tier nests inside the stop tier (so `guard_f_panic` below
`guard_f_stop` never fires) and needs per-block scores, i.e.
`action_mode=threshold`. Corridor-protected blocks are exempt from the forced
merge — coarsening them can close the route irreversibly, which is what the veto
exists to prevent.

It is **reactive**: it bounds the fill at which refinement stops, not the size of
a step. One allowed step from just under `guard_f_stop` can still overshoot,
because splitting an L2 block multiplies its voxels by 8 and the gate has no cost
model; and it does nothing about the voxels `update_maps` inserts after the
action. Set `guard_f_stop` with enough headroom for both.

Note for PPO: the executed action then differs from the sampled one, so the
importance ratio is computed on an action that never ran (the corridor veto
already has this property). Watch `n_split_gated` — if it is large on most steps,
the split logit has stopped meaning anything and the clamp, not the policy, is
allocating resolution. `guard_state` / `n_split_gated` / `n_merge_forced` are
logged per step in `history.csv`.

**Admission guard** (`guard_admit`). A second, independent guardrail that does
not touch the action vector at all: it enforces the byte budget inside the map,
at the moment of every allocation. `GlobalSparseGrid` is armed with the
episode's budget at `reset()` and then refuses anything that does not fit.

| site | rule |
|---|---|
| frame insertion | new voxels are written one at a time and charged as they go; the first that does not fit is dropped, along with every new voxel after it in that frame. Points landing in voxels that already exist keep accumulating, which is free. |
| free-space rays | a voxel pierced for the first time needs a new free-count entry, charged the same way. |
| `apply_block_actions` | every `MERGE` runs first, then the `SPLIT`s, so a step can spend the memory it just freed. Each `SPLIT` is priced exactly and the first that does not fit ends refinement for the step. |

The point of difference from the reactive pair above is *when* the budget is
consulted. `guard_f_stop` reads a fill fraction and hopes the next step is small;
this one asks before each allocation, so `byte_size() <= memory_budget_bytes`
holds at every instant rather than between measurements. It is what a deployed
robot does when its map is full: keep the frame it can fit, drop the rest, and
stop refining.

Two things make the exactness possible. `byte_size()` is a linear count of
entries times fixed per-entry constants, so the cost of a voxel that does not
exist yet is known before it is created; and `split_cost_bytes` mirrors
`split_block` step for step, counting the children it would add net of the
parents and free-count entries it retires. The two must be edited together.

It needs no scores and no particular `action_mode`, so it applies unchanged to a
trained checkpoint, to `controller=budget_cut` and to the fixed-resolution
baselines. With the guard off, both the insertion
order and the action order are exactly what they were before.

Read `n_voxels_refused` and `n_splits_refused` in `history.csv` the way you read
`n_split_gated`: a little means the budget is binding at the margin, a lot on
most steps means the map, not the policy, is deciding the allocation. The
per-episode totals land in `eval_results.csv` as `adm_*`.

**Two-axis action** (`two_axes`, threshold mode). One ordering cannot serve
both decisions: the best column to spend bytes on is ranked by value per byte
spent, the cheapest column to take bytes from by value lost per byte freed, and
the ends of a single axis are useless for the other decision (an all-fine column
has zero split cost, an all-coarse one zero merge gain). So the policy emits two
fractions through a sigmoid, `Box(2)`:

| output | list | rule |
|---|---|---|
| `q_m` | columns with `merge_gain > 0`, ranked by `value / merge_gain` ascending (ties: larger gain first) | MERGE the first `round(q_m * len)` |
| `q_s` | columns with `split_cost > 0`, ranked by `value / split_cost` descending (ties: cheaper first) | SPLIT the first `round(q_s * len)` |

A column on both cut prefixes is KEEP. Merges are applied first, then the splits
in list order, so the admission guard keeps the best prefix when it stops.
`value = exp(-d / value_scale_cm)` with `d` the distance from the column
footprint to the planned route (max over the real route and the optimistic one;
the last field is kept when no route can be traced, ones before any exists).
With `protect_goal_class=true` (object goal) a column whose footprint holds
the goal category on `global_map_2D` is given value 1 and `merge_gain = 0`, so
it heads the split list and is absent from the merge list, and a cut frame
writes its goal-category points before everything else (`_insert_priority`).
`protect_goal_class_admit=true` is the admission half alone (goal columns stay
on the merge list); measured on the 20 sensitive val episodes, the merge-list
half starves admission and lowers every arm, so the admission half is the one
to use. `goal_class_value=true` is the value half alone: goal columns get value
1 but keep their `merge_gain`, so they head the split list, sit at the costly
end of the merge list and count as high-score columns in `r_score_alloc`. It
only reorders the lists, so unlike `protect_goal_class` it takes no freeable
memory away from admission. Three more map-level flags apply to every controller alike
(`configs/rl/default.yaml`): `prune_keep_semantic` (the free-count pruner
skips voxels with class evidence), `split_keep_hits` (children inherit the
parent's hits / 8 instead of a reset to 1) and `frame_reserve_mult` (the
step's actions leave `mult x EMA(frame voxels per step, admitted + refused) x bytes` free for the
frame that follows, so splits cannot eat its room; refused splits show in
`splits_refused`).
Per L2 cell one action moves only the finest level present, so
`split_cost = 7 * n1` if the cell holds L1 else 7 for the L2 voxel, and
`merge_gain = n0 - new parents` if it holds L0 else `n1 - 1`, summed over the
column's in-band cells (`threshold_action.compute_axis_costs`).

The observation is `threshold_action.AXES_OBS_NAMES`: fill, budget, the guard
EMAs (`refuse_ema`, `admit_rate_norm`, `splits_refused`), column count,
fraction on path, seven value quantiles, level composition, and the price tags
`merge_gain(q)` / `split_cost(q)` at fixed fractions of each list, in units of
the budget. With `obs_goal_feats=true` three inputs follow
(`AXES_OBS_GOAL_NAMES`): `found_goal`, the fraction of columns holding the
goal category (`_goal_class_columns`) and the goal-class share of the voxels
the guard refused on the last step (`refused_class[goal_cat] /
voxels_refused`), logged as `obs_goal_col_frac` / `obs_goal_refused_frac`; a
24-input checkpoint resumed with it gets zero columns in the first layer of
both nets (`rl_train.py`). `r_score_alloc` reads the rank of value alone.
`r_clear` pays for the change in free margin along the route, `r_refuse` for the task value the
guard refused from the step's frame (`_add_frame_terms`, after `update_maps`).
The object-goal preset `reward=objnav_guard` adds, in the same place,
`r_refuse_all = -w * min(1, (voxels + free-count entries + splits refused) /
refuse_all_ref)` (route value plays no part), `r_success = w_success * success`
once at the end, and `r_step = -w_step` every step; it turns `r_refuse` off,
halves the route terms, since `pin['goal']` is PEANUT's predicted long-term
goal there, and keeps `r_score_alloc` at 0.1 with `score_alloc_fill_gate=true`:
the coarsening half, `mean((1-s)*fine)`, is scaled by the fill, so at the cap
the term is the original and with headroom nothing pays for a smaller map.
With `near_mult` / `w_headroom` (off in the preset, `configs/rl/default.yaml`) a
step is near when the planned route to that goal, after the action, is under
`approach_dist_m`: `r_refuse_all` is then weighted `(1 + near_mult)` and
`r_headroom = w_headroom * near * (1 - fill)` pays for arriving with room for
the frame that carries the object.
Two milestone knobs, off in the preset: `w_found` pays `r_found = w_found` once,
on the step `found_goal` first goes 0 -> 1, and `mask_route_on_goal_switch`
zeroes `r_dpath` and `r_unreach` on a step whose goal PEANUT moved before
detection (a re-prediction, or the local window re-centring under the goal;
`raw_goal_switch` logs those steps either way). Per-step telemetry (`history_debug.csv`) also
carries the goal evidence through PEANUT's goal test (`goal_px_raw`,
`goal_px_eroded`, `goal_px_excl`, `found_goal`), the planner's STOP proposal
(`planner_stop`) and the goal-class voxels refused or pruned this step;
`scripts/objnav_failure_causes.py` turns those into one cause per failed episode.

**Height-band pin** (`pin_out_of_band`, column mode). In-band or out-of-band is
decided once per L2 cell, by whether the cell's 20 cm extent overlaps
`[bev_z_lo_cm, bev_z_hi_cm]`, and the same rule drives three things: the grid
inserts every fresh out-of-band voxel at L2 (`GlobalSparseGrid.set_pin_band`),
`super_block_membership` leaves out-of-band cells out of every column's action
set and counts, and a frame is written in-band first, by route value, then
out-of-band (`priority_fn`), so a cut frame drops the ceiling before the
doorway. `oob_voxels` / `oob_frac` in `history.csv` say what the pinned voxels
cost. `controller=budget_cut` runs the same greedy on the two lists.

### `drone_mode.py`
A hovering agent for the same environment, on when `drone_height` is set.
The scene mesh replaces the navmesh (`sharp/drone_space.py` rasterises the
slab the drone body occupies on a 5 cm grid, grown by the radius, cached
under `drone_grid_root`); habitat's move filter is swapped for a check on
that grid, so a blocked step leaves the agent in place and the mapper
records a collision as on the ground. The agent base stays on the floor and
the cameras fly at the height, so odometry and unprojection are unchanged.
The obstacle band of the planner, the column score and the height-band pin
follow the body (`drone_body_1`). The goal view point is the one nearest the
start by fast marching on the drone grid, and an episode whose start or
goal is blocked at the height ends at once with `drone_infeasible`.
`drone_height_2` moves the drone to a second height once the remaining
distance to the goal falls below `drone_change_frac` of the initial one
and the current cell is free there; `drone_change_mode` says what the map
does at the change: `reslice` compacts the fine voxels of the old band and
repaints every 2D pixel from the voxels, `restart` empties both maps, `keep`
only projects new frames at the new height. The per-episode CSV carries the
`drone_*` columns (feasibility, change step, steps and collisions after the
change, memory at the change). `cluster/drone_eval.sbatch` runs the arms,
`scripts/drone_eval_report.py` tabulates them.

### `obs_builders.py`
Pure functions that return `(obs_dict, block_ixs, valid_mask, super_to_l2)`.

- `build_block_obs(...)` — top-N/2 score + bottom-N/2 score (used by `obs=full`)
- `build_block_obs_nearest(...)` — N nearest super-blocks (used by `obs=nearest`)

### `rewards.py`
Stateless reward primitives used by `GOAREnv._compute_reward`:

| Function | Signal |
|----------|--------|
| `fmm_reward(agent_helper, map_res_cm)` | -mean FMM over reachable cells |

The distance terms (`r_dist` progress, `r_dtg`) are computed inline in
`_compute_reward(cur_dist)` from `_goal_distance()`, after the sim step so the
progress term sees what the action actually did.

### `block_features.py`
Per-block feature computation called by `obs_builders.py`. Each L2 block gets a
6-dim vector:
`[shortcut_score, free_neigh_frac, obstacle_density, level_frac, dist_to_goal_norm, dist_to_robot_norm]`

Block selection score = `shortcut_score × free_neigh_frac` (high → on
goal path with door-like geometry → SPLIT candidate).

### `rl_policy_ppo.py`
`BlockPolicyPPO` — DeepSets-style actor-critic. Same MLP weights applied
independently to each block; budget channel broadcast to all blocks. Used
through SB3's PPO, not directly.

### `budget_cut.py`
`BudgetCutController` — the non-learned reference point for `action_mode=threshold`,
selected with `controller=budget_cut` in `sharp/rl_eval_policy.py` (no checkpoint
needed). Exposes SB3's `predict(obs, deterministic=)` and emits the same 3 logits
the policy does, so `GOAREnv` and the eval harness are untouched; bind the
per-episode env to `.env` before rolling out.

One greedy cut per step, sized by the remaining budget: SPLIT the highest-scoring
blocks whose predicted bytes fit the headroom to `bcut.f_target`, or MERGE the
lowest-scoring ones until the overshoot is freed. Cost model is
`beta = byte_size / n_voxels` off the live grid times the collision-free voxel
delta (`7*(n_l1+n_l2)` for SPLIT, `0.875*n_finest` for MERGE); the per-step
re-solve is the feedback, so there is no integrator. Cuts sit only on tie
boundaries — see the module docstring for that and for the two score-axis
endpoints the softmax cannot express.

`score_per_byte=true` (`threshold_action.score_per_byte`) replaces the axis with
the rank of `s_i / split_cost_i`, which is the threshold the knapsack dual
actually calls for; the greedy above then *is* water-filling rather than its
projection onto the score axis, and ties/endpoints disappear. It re-ranks the
axis for every consumer, the PPO policy included — see
the water-filling formalization below (§3/§8) and the flag's comment in
`configs/rl/default.yaml`.

### `goal_resolve.py`
`resolve_point_goal(episode, sim, map_size_cm, map_resolution)` → `(row, col,
world_pos)`: the goal view point nearest the start by geodesic distance, returned
as both the sim-world position and the full-map pixel, derived from the same
point. Returns `(-1, -1, None)` for an episode with no view points (the env falls
back to semantic mode for that episode). Nothing else may define a goal.

### `episode_factory.py`
Pure data utilities (no Habitat runtime dependency):

- `clone_with_overrides(ep, ...)` — deep-copy an episode with a new start
  position / rotation
- `build_episode(dataset, scenario)` — construct an episode from a YAML
  scenario file

---

## Water-filling formalization

Why `budget_cut.py` is a sort-and-fill, why it snaps to tie boundaries, and why
`score_per_byte` exists. Referenced from the code as §N.

### 1. Notation

Per step, over the `K` occupied super-blocks:

```
s_i ∈ [0,1]   score of block i         task value of adding resolution there
a_i ≥ 0       SPLIT cost, bytes        β · 7 · (n_1i + n_2i)
m_i ≥ 0       MERGE saving, bytes      β · 0.875 · (n_0i if n_0i>0 else n_1i)
u             used bytes               gm.byte_size()
B             budget                   memory_budget_bytes
β             bytes per voxel          u / Σ_levels n     (one scalar, whole map)
T = φ·B       target                   φ = bcut.f_target
H = T − u     headroom                 signed
x_i           action                   +1 SPLIT, 0 KEEP, −1 MERGE
```

### 2. The exact problem

```
maximize    Σ_i s_i · x_i
subject to  Σ_i ( a_i·[x_i=+1] − m_i·[x_i=−1] )  ≤  H
            x_i ∈ {+1, 0, −1}
```

A multiple-choice 0/1 knapsack — NP-hard in general, and not water-filling as
posed. The connection is in the dual.

### 3. The dual: where water-filling lives

Relax the constraint with multiplier `λ ≥ 0` (units: value per byte) and drop the
merge side. The Lagrangian separates over blocks, so its maximizer is immediate:

```
L(x, λ) = Σ_i ( s_i − λ·a_i ) x_i + λH        x_i = +1  ⟺  s_i / a_i > λ
```

That is water-filling: `λ` is the water level, each block a vessel whose floor
sits at `a_i / s_i`, and the level rises until the poured volume equals `H`. The
optimal rule is a **single threshold on the density `s_i / a_i`** — not on `s_i`
— and strong duality makes it exactly optimal for the fractional relaxation
(Dantzig's greedy), within one item of the integer optimum.

### 4. What the action space can express

The env bands blocks by monotone thresholds on its own score array
(`threshold_action.actions_from_scores`). With `c1 = 0` the reachable SPLIT sets
are exactly the superlevel sets `S(c) = { i : s_i ≥ c }` — i.e. **prefixes** of
the descending score order. This is the whole constraint, and the PPO policy in
`action_mode=threshold` is under it identically.

### 5. Optimality within the class

`value(S_j) = Σ_{k≤j} s_(k)` and `cost(S_j) = Σ_{k≤j} a_(k)` are both
non-decreasing in `j` (`s_i ≥ 0`, `a_i ≥ 0`), so the feasible prefixes form a
down-set and:

> the largest affordable prefix is optimal within the class.

Which is one sort and one `searchsorted` (`budget_cut.py`), not a dual bisection
over `λ`. The realized water level is `c2 = ½(s_(j) + s_(j+1))`.

### 6. Ties restrict the achievable levels

Superlevel sets cannot separate equal scores, so the legal cut positions are only
`J = { j : j = 0 or j = K or s_(j) ≠ s_(j+1) }`. With `route_in_score` the
distribution is two spikes, so `|J|` is small and a request for 5 % of the map
can only be granted as 30 %. `budget_cut._snap` projects onto `J`, downward on
the SPLIT side (never exceed `H`), with the fallback that a top tie group busting
`H` is still taken if it fits the real budget `B` — otherwise the budget would
never be spent at all.

### 7. The MERGE direction is the covering mirror

```
minimize   Σ_i s_i·[x_i=−1]     subject to   Σ_i m_i·[x_i=−1] ≥ D = −H
```

Min-cost cover, threshold `s_i / m_i < λ'`. Reachable sets are sublevel sets, so
the **shortest** feasible prefix is optimal, with `j ≥ 1` forced so `f` moves and
the loop cannot stall.

### 8. What cutting on `s` costs — and the fix

The `s` and `s/a` thresholds coincide iff all `a_i` are equal. Here they are not:
a super-block holding one L2 voxel costs 7 voxels to split, one holding 200 L1
voxels costs 1400. With `H = 1.0 MB`:

```
A        : s = 0.90, a = 1.00 MB   → density 0.9 /MB
B1..B9   : s = 0.80, a = 0.10 MB   → density 8.0 /MB

largest affordable prefix of the SCORE order: {A}       1.00 MB, value 0.90
                        the DENSITY order:    {B1..B9}  0.90 MB, value 7.20
```

The class **cannot skip a high-scoring expensive block** — any superlevel set
containing `B1` also contains `A`.

**Implemented as `score_per_byte`** (`threshold_action.score_per_byte`): the axis
becomes the *rank* of `s_i / a_i`. A threshold rule only selects superlevel sets,
so any monotone map is action-equivalent; the rank map additionally has no ties
(every prefix legal, §6 machinery inert) and puts no block at exactly 0.0 or 1.0
(the two cut positions a softmax cannot emit). Cost is counted in voxels since β
cancels out of an ordering. The exact merge-side axis would be `s_i / m_i`; the
flag uses the split-side density for both directions, which agree up to a factor
~8 for L1-dominant blocks.

### 9. The dynamic layer

`u_{t+1} = u_t + Δ_action + Δ_insert − Δ_prune`, with `Δ_insert` (new voxels from
`update_maps`) dominant and exogenous. The controller re-solves from measured
bytes each step — a one-step receding-horizon controller with certainty
equivalence — which is why no integrator, dead-band or gain appears: β's error,
the dict-shell steps, the pruning and the corridor veto all show up as a level
that is slightly wrong for one step and corrected the next.

### 10. What this says about the policy

PPO emits `(c1, c2)` through the same banding, so its reachable set per step is
identical: prefixes of the same order. It cannot improve the allocation
*ordering*; it can only choose a different *level* than the largest affordable
one. That leaves two ways for learning to win — anticipation (underspend now for
a doorway the route will need later; avoid an irreversible merge) and a better
implicit objective than `Σ s_i` if that proxy is wrong for success/SPL.
Everything else the memory-side reward terms teach is the closed form above.
