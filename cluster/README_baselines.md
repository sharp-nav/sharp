# Non-learned baselines: how to run them

Every baseline replaces the learned policy by a fixed rule that outputs the two
fractions (merge fraction q_m, split fraction q_s) at every step, on the same
map, planner, admission guard and budgets as the policy. The rules live in
`sharp/rl/budget_cut.py`; the evaluation arms that wire a rule to the environment
are the numbered arms in `cluster/rl_eval_two_axes.sbatch`; the launcher
`cluster/launch_baselines.sh` turns (baseline, parameter, episode set, budget)
into one evaluation task each and runs the tasks through a worker pool of
single-GPU jobs. All commands below are run from the repository root on a login
node; they only submit jobs.

| baseline | rule | arm | swept parameter |
|---|---|---|---|
| `bcut` | budget cut: fill the map up to a fraction tau of the budget, merge the lowest-value voxels above it | 2 | `bcut.f_target` (tau) |
| `reserve` | budget cut whose fill target leaves room for the next k frames at the current admission rate | 7 | `reserve.k_steps` (k) |
| `radius` | fine within r m of the robot, coarse beyond | 8 | `value_radius_m` (r) |
| `forget` | as `radius`, and every voxel beyond r m is erased | 9 | `value_radius_m`, `forget_radius_m` (r) |
| `const_grid` | the same constant (q_m, q_s) at every step | 13 | `const_q_m`, `const_q_s` |
| `const_replay` | the policy's mean (q_m, q_s) per budget, from `cluster/policy_mean_fractions.tsv` | 13 | none |
| `medium` | every voxel at 10 cm, capped; one uncapped run at 64 MB | 10, 11 | none |
| `fine` | every voxel at 5 cm, capped; one uncapped run at 64 MB | 3, 5 | none |
| `coarse` | every voxel at 20 cm, capped; one uncapped run at 64 MB | 4, 6 | none |
| `mapadapt` | the MAP-ADAPT mapper (`third_party/mapadapt`), whole frames refused at the budget; one uncapped run at 64 MB | 17, 16 | none |

Random actions (SPLIT, KEEP or MERGE drawn at random for every column at every
step, seeded; arm 14, and arm 15 without a budget) have their own launcher,
`cluster/launch_randact.sh`.

Budgets: 1 2 3 4 5 6 8 16 32 64 MB. Episode sets: `val20` and `sens9` (HM3D,
29 episodes together), `mp3d45` (MP3D, 45 episodes, run as 2 chunks), `gib147`
(Gibson, 147 episodes, 3 chunks). The chosen parameter of every swept baseline,
per budget, is in `cluster/baselines_best_params.tsv`.

## 1. Reproduce the final comparison (best parameters)

One task per (baseline, set chunk, budget), with the parameter chosen per
budget read from the file. 651 tasks, about 650 GPU hours.

```bash
MODE=pool POOL_JOBS=12 POOL_GPUS=1 BEST_FROM=cluster/baselines_best_params.tsv \
  bash cluster/launch_baselines.sh bcut reserve radius forget const_grid medium fine coarse
```

The policy-means baseline needs the mean fractions of the policy being
compared (section 4), then:

```bash
MODE=pool POOL_JOBS=4 POOL_GPUS=1 bash cluster/launch_baselines.sh const_replay
```

## 2. Reproduce every sweep

Sweeps run on HM3D only (886 tasks, about 400 GPU hours). The chosen parameter
per budget is then taken from these results and run on the other two datasets
(section 2b).

```bash
MODE=pool POOL_JOBS=12 POOL_GPUS=1 SETS="val20 sens9" \
  bash cluster/launch_baselines.sh bcut reserve radius forget const_grid medium fine coarse
```

Grids (override with the variable): `BCUT_TAUS="0.3 0.4 0.5 0.6 0.7 0.8 0.9 0.95 1.0"`,
`RESERVE_KS="1 2 5 10 20 50"`, `RADIUS_RS="1 2 3 5"`, `FORGET_RS="2 3 5"`,
`CONST_QMS="0.005 0.01 0.02 0.05 0.1 0.3"` x `CONST_QSS="0 0.1 0.5"`.

2b. Once the HM3D results are on scratch, the chosen parameters on MP3D and Gibson:

```bash
MODE=pool POOL_JOBS=12 POOL_GPUS=1 BEST_ON=HM3D SETS="mp3d45 gib147" \
  bash cluster/launch_baselines.sh bcut reserve radius forget const_grid
MODE=pool POOL_JOBS=12 POOL_GPUS=1 SETS="mp3d45 gib147" \
  bash cluster/launch_baselines.sh medium fine coarse
```

`BEST_ON=HM3D` asks `scripts/baselines_tex.py --chosen HM3D` for the
parameter with the most solved episodes per budget (tie-break mean SPL). To
freeze that choice into the repository:

```bash
python scripts/baselines_tex.py --chosen HM3D \
  > cluster/baselines_best_params.tsv
```

## 3. One evaluation by hand

The launcher only writes task lines. A single task, for example the budget
cut with tau 0.9 at 4 MB on the val20 set, is this `sbatch`:

```bash
ARMS=2 BUDGETS_MB=4 EPISODE_INDICES="$(cat cluster/eval_episodes_val20_samefloor.txt)" \
  CSV_ROOT=$SHARP_RUNS/eval_baselines/bcut/tau0.9/val20 RUN_SUFFIX=_bl_bcut_tau0.9_val20 \
  sbatch --array=0 --time=03:59:00 cluster/rl_eval_two_axes.sbatch visualize=0 bcut.f_target=0.9
```

(`sbatch` exports the calling shell's environment to the job, so the
variables go in front of it.)

`ARMS` picks the arm of the table above, `BUDGETS_MB` the budget, and anything
after the script name is a Hydra override passed to `sharp/rl_eval_policy.py`.
MP3D and Gibson sets need `habitat=mp3d dataset_split=val` or
`habitat=gibson dataset_split=val` among the overrides. The learned policy is
arm 0 with `CKPT_ON=<checkpoint .zip>`.

## 4. Policy means

`const_replay` replays the mean (q_m, q_s) the policy emitted per budget. The
means come from the per-step logs of the policy's own evaluation runs on val20
and sens9:

```bash
python scripts/policy_mean_fractions.py --stamps "<val20 eval stamp> <sens9 eval stamp>" \
  --out cluster/policy_mean_fractions.tsv
```

where a stamp is the folder name under `runs/eval_two_axes/` that holds that
evaluation's `policy_guard_on/mem<B>mb.csv` files.

## 5. Results and tables

Every task writes
`$SHARP_RUNS/eval_baselines/<baseline>/<param>/<set>/<arm dir>/mem<B>mb.csv`
(one row per episode: success, SPL, distance to goal, steps, memory). The
run directory with the per-step log is under `runs/rl_eval/eval_<B>mb_two_axes_<arm dir>_bl_<baseline>_<param>_<set>/`.

```bash
PY=python
$PY scripts/baselines_tex.py --select-on HM3D         # markdown tables: sweeps, comparison, chosen parameters
$PY scripts/baselines_tex.py --tex --select-on HM3D   # refresh the tables in paper/reports/baselines.tex
```

The comparison table takes the policy rows and the fine and coarse reference
rows from fixed folders under `runs/eval_two_axes/` (the `DATASETS` table at
the top of the script names, per dataset, the policy evaluation folders and the
fixed-resolution reference folders); point them at the evaluation of the
policy being compared.

## 6. Watching a launch

```bash
squeue -u $USER -n baseline_pool                       # the pool jobs
wc -l cluster/logs/baseline_tasks_pool_<stamp>.txt.claims   # tasks claimed so far, of the table's lines
TASKS=cluster/logs/baseline_tasks_pool_<stamp>.txt bash cluster/launch_baselines.sh --resume 4   # more jobs on the same table
```

Pool jobs run in 3:59 slices (on our cluster they start within the hour, and
longer jobs wait days) and resubmit themselves while tasks remain. A worker
stops taking tasks when less than `POOL_MARGIN_MIN` minutes (default 90) are
left. A task that is still running at the time limit is lost: its line stays
in the `.claims` file but no CSV exists. To rerun such tasks, put their lines
in a new table and submit it with a longer slice on an account whose 24 h
queue is free:

```bash
POOL_MARGIN_MIN=300 POOL_TIME=08:00:00 TASKS=<new table> POOL_GPUS=1 ACCOUNT=<account> \
  bash cluster/launch_baselines.sh --resume 2
```

A Gibson chunk (49 episodes) at 1 or 2 MB takes 3 to 4.5 hours for the weak
baselines, since most episodes run the full 500 steps; everything else fits in
a slice.

## 7. Object goal navigation

The baselines act on the map only, so the same launcher runs them on the
object-goal task: the sets `objnav_val60` and `objnav_test84` (the final
splits, below), `objnav20` (the first 20 sensitive val episodes),
`objnav30` (30 of the stratified 100 covering all its 20 scenes, 2 chunks: the
sweep set), `objnav100` (the stratified 100, 5 chunks) and `objnav334` (all
334, 17 chunks) are in `SET_DEF`, and `set_overrides` gives every task of those sets
`goal_mode=semantic` plus the shared map flags of
`cluster/submit_objnav_eval.sh` (`OBJNAV_FLAGS`). The override column of the
task line carries them, after the point-goal defaults of `rl_eval_one.sh` (the
last value of a key wins on the Hydra command line, as the arms already rely
on for `pin_out_of_band`), so a resumed pool cannot run a set in the wrong
task. Results go under the same root, in the set's own folder. Budgets: the
earlier sets ran the six `2 4 8 16 32 64`; the final splits run all ten.

In pool mode (where `QOS_BASE` is needed, the resubmitted pool jobs fall back
to the default QoS) a 20-episode object-goal task takes 25 to 150 minutes
(every episode may run 500 steps with the detector), so the pool runs 12 h
slices with a 150 min margin.

The sets `objnav_val60` and `objnav_test84` are the final HM3D splits of
`cluster/README_splits.md` run as object-goal episodes: the same episode
indices as the point-goal validation and test lists, each with its own object
category. Validation is 4 episodes in each of 15 scenes and is where every
parameter is chosen; test is 84 episodes in the other 5 scenes and is run only
at the chosen values. Both run at the ten budgets `1 2 3 4 5 6 8 16 32 64`
(the launcher's default), as one chunk: one job per (baseline, parameter,
budget).

On the `objnav100` runs an episode took 5.8 minutes on average and up to 12.5
(at 64 MB), so a 60-episode job takes about 6 hours and at
most about 12.5; the time limits below leave room for the budgets not run yet.

The sweeps, every baseline at every parameter value, on `objnav_val60`
(443 jobs, about 2600 GPU hours), as job arrays:

```bash
MODE=array ACCOUNT=<account> TIME=19:59:00 MAXPAR=200 NICE=0 SETS=objnav_val60 \
  bash cluster/launch_baselines.sh bcut reserve radius forget const_grid medium fine coarse
```

One array per baseline, at most `MAXPAR` tasks of each running at once. The
launcher submits the arrays held, moves them to the `$QOS_BASE/24` QoS
when `QOS_BASE=<account>/gpu` is set (for clusters whose submit plugin would
otherwise put them in a restrictive default QoS) and
releases them; it prints the QoS each array ended up in. `GPUS=1` lets a task
take any card instead of an RTX 2080 Ti. `const_grid` is 180 of the jobs;
`CONST_QMS="0.01 0.05 0.3" CONST_QSS="0 0.5"` cuts it to 60. A job that hits
the time limit leaves no CSV: rerun the same command with the baseline and its
grid variable restricted to the missing values (an existing CSV is overwritten).

The same sweep in jobs under 4 hours, which run in the larger `gpu/4` QoS and
start sooner: `CHUNKS=4` splits the set into 4 chunks of 15 episodes (1772
jobs; the slowest measured task would take 3.2 hours, while 3 chunks of 20
would pass 4 hours). The GPU hours are the same; only the time to finish
changes.

```bash
CHUNKS=4 MODE=array ACCOUNT=<account> TIME=03:59:00 MAXPAR=400 NICE=0 SETS=objnav_val60 \
  bash cluster/launch_baselines.sh bcut reserve radius forget const_grid medium fine coarse
```

The results of a chunked set are in the folders `<set>_c<i>`, and
`scripts/baselines_tex.py` reads either layout (the whole-set folder wins when
both exist). Use `CHUNKS=6` (14 episodes) for `objnav_test84`.

The paper keeps one parameter per baseline for both tasks: the values chosen
on the point-goal validation episodes (`cluster/baselines_best_params.tsv`,
section 2) are used unchanged for object goal, so the object-goal sweep above
is not needed to reproduce it. Run those parameters, and the parameter-free
baselines, on `objnav_test84` (93 jobs of 84 episodes, about 750 GPU hours):

```bash
MODE=array ACCOUNT=<account> TIME=23:59:00 MAXPAR=200 NICE=0 SETS=objnav_test84 \
  BEST_FROM=cluster/baselines_best_params.tsv bash cluster/launch_baselines.sh bcut reserve radius forget const_grid
MODE=array ACCOUNT=<account> TIME=23:59:00 MAXPAR=200 NICE=0 SETS=objnav_test84 \
  bash cluster/launch_baselines.sh medium fine coarse
```

The object-goal table of the paper pools 354 resolution-sensitive episodes,
which are the sets `objsens_hm3d96`, `objsens_mp3d67` and `objsens_gib191`
(lists `cluster/eval_episodes_{hm3d_objnav_sensitive_test96,mp3d_objnav_sensitive67,gibson_objnav_sensitive191}.txt`);
pass them as `SETS` in the two commands above.

To choose object-goal parameters of your own instead, write them with
`scripts/baselines_tex.py --chosen ObjNav-val > <file>` once the sweep has
finished at all ten budgets, and pass that file as `BEST_FROM`.

The earlier sets `objnav30` (sweeps) and `objnav100` (comparison) were used
before the final splits; `objnav30` is a subset of `objnav100`, so its choice
was not held out.

`scripts/baselines_tex.py` knows the sets as the datasets `ObjNav-val`,
`ObjNav-test` (no policy row until their policy evaluation folders are named),
`ObjNav20`, `ObjNav30` (sweeps only, no policy row) and `ObjNav100`; the policy row reads the policy evaluation folders named in
its `DATASETS` table (update them to the policy being compared), and their
fine and coarse rows come from the `fine` and `coarse` baselines above, since
no separate reference evaluation exists for the object goal.
`RUNS_ROOT` lets the script read a mounted copy of scratch, with the
machine's own python (pandas) instead of `PY`.
