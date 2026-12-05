# Evaluation splits

All evaluation sets are lists of episode indices, one line of comma-separated integers, in `cluster/`. An index is the position of the episode in the Habitat dataset file named below, loaded in file order (`shuffle_episodes: false`, `dataset_split: val`), and is what `episode_indices=` takes in every evaluation launcher. The lists are the same for every method, so results on the same list are comparable episode by episode.

## HM3D

Dataset: the HM3D object-goal validation episodes, `$SHARP_DATA/data/habitat-challenge-data/objectgoal_hm3d/val/val.json.gz` (2000 episodes, 20 scenes). For point-goal navigation the goal of an episode is the goal view point closest to the start by geodesic distance; for object-goal navigation the same episode keeps its object category and view points. Only episodes whose goal lies on the floor of the start are used. A resolution-sensitive episode is one that the unlimited map with every voxel at 5 cm solves and the unlimited map with every voxel at 20 cm does not.

The 20 validation scenes are split into 15 validation scenes and 5 test scenes. Every number used for a choice (checkpoint of a run, parameter of a baseline) comes from the validation set; the test set is only reported.

### Validation: `cluster/eval_episodes_hm3d_val60.txt` (60 episodes)

Four episodes in each of the 15 validation scenes, taken from the evaluated same-floor episodes of the scene (the val20 and sens9 lists and the sensitive draws of `cluster/eval_episodes_hm3d_val_sensitive60.txt`); at least three of the four are resolution-sensitive.

| scene | episodes |
|---|---|
| 4ok3usBNeis | 0, 22, 44, 59 |
| 5cdEh9F2hJL | 99, 114, 132, 165 |
| DYehNKdT76V | 297, 342, 352, 367 |
| Nfvxx8J5NCo | 495, 504, 508, 535 |
| TEEsavR23oF | 694, 699, 714, 775 |
| XB4GS9ShBRE | 793, 808, 831, 885 |
| bxsVRursffK | 894, 904, 935, 943 |
| cvZr5TUy5C5 | 990, 1013, 1025, 1046 |
| mL8ThkuaVTM | 1093, 1113, 1132, 1164 |
| mv2HUxq3B53 | 1188, 1207, 1225, 1254 |
| q3zU7Yy5E5s | 1386, 1421, 1449, 1479 |
| qyAac8rV8Zk | 1485, 1499, 1505, 1543 |
| svBbv1Pavdk | 1584, 1587, 1593, 1618 |
| wcojb4TFT35 | 1683, 1716, 1750, 1757 |
| ziup5kvtCCR | 1782, 1815, 1817, 1856 |

### Test: `cluster/eval_episodes_hm3d_test84.txt` (84 episodes)

Every resolution-sensitive same-floor episode of the 5 test scenes that was not used anywhere before; no further choice inside the scenes. Test scenes: 6s7QHgap2fW, Dd4bFSTQ8gi, QaLdnwvtxbs, p53SfW6mjZe, zt1RVoi7PcG (also in `cluster/hm3d_test_scenes.txt`).

| scene | episodes |
|---|---|
| 6s7QHgap2fW | 201, 203, 207, 212, 217, 222, 227, 230, 233, 235, 236, 243, 245, 263, 265, 275, 280, 291 |
| Dd4bFSTQ8gi | 398, 405, 408, 414, 416, 420, 424, 427, 436, 442, 445, 448, 454, 455, 468, 473, 475, 482, 485, 488 |
| QaLdnwvtxbs | 599, 617, 620, 622, 634, 636, 648, 653, 664, 676 |
| p53SfW6mjZe | 1290, 1291, 1293, 1296, 1297, 1299, 1308, 1311, 1317, 1322, 1328, 1336, 1337, 1346, 1347, 1357, 1362, 1368, 1378, 1379, 1383, 1385 |
| zt1RVoi7PcG | 1884, 1908, 1920, 1923, 1927, 1936, 1941, 1957, 1958, 1962, 1966, 1967, 1980, 1995 |

Eight other evaluated episodes lie in the test scenes (val20 and sens9 episodes 198, 264, 396, 594, 1288, 1320, 1353, 1881) and belong to no set.

## MP3D and Gibson (held out)

Never used for any choice. Point-goal validation episodes of the two datasets, resolution-sensitive ones only:

- MP3D: `cluster/eval_episodes_mp3d_test38.txt`, 38 episodes in 6 scenes, dataset `$SHARP_DATA/data/pointnav_mp3d_v1/val/val.json.gz` (launcher override `habitat=mp3d dataset_split=val`).
- Gibson: `cluster/eval_episodes_gibson_test121.txt`, 121 episodes in 14 scenes, dataset `$SHARP_DATA/data/pointnav_gibson_v2/val/val.json.gz` (`habitat=gibson dataset_split=val`).

These are the episodes of the scan lists `cluster/eval_episodes_mp3d_sensitive45.txt` and `cluster/eval_episodes_gibson_sensitive147.txt` that the unlimited all-coarse map also fails under the current evaluation (500 steps); it solves 7 of the 45 MP3D and 26 of the 147 Gibson scan episodes, which are left out. The runs are still launched on the scan lists (chunks `mp3d45_c*`, `gib147_c*`) and the paper scripts keep only the test episodes.

These point-goal datasets carry no object goals, so an object-goal evaluation on MP3D needs its own episode list (for example from the MP3D object-goal validation episodes); it is then a different set from the point-goal one and should be named as such.

### Gibson object goal (held out)

Dataset `$SHARP_DATA/data/objectnav_gibson_semexp/val/` (launcher override `habitat=gibson_objnav`, `configs/habitat/gibson_objnav.yaml`): the 1000 validation episodes of Semantic Exploration (Chaplot et al. 2020, `objectnav_gibson_v1.1`), 200 in each of the 5 validation scenes of Gibson's tiny split (Collierville, Corozal, Darden, Markleeville, Wiconisco), with their start pose and goal class (chair, sofa, plant, bed, toilet, tv_monitor; HM3D's names and task ids). Index i is their episode i % 200 of the i // 200-th scene in that order.

Their episodes carry no goal geometry; they score on their own top-down maps (`val_info.pbz2`: success = ending within 1 m in a straight line of a goal-class cell, walls included). `scripts/build_gibson_objnav.py` turns those maps into Habitat goals with the HM3D rule: one goal per connected group of goal-class cells, view points every 10 cm within 1 m of it on the navmesh and only where the agent's depth camera, turned towards it, has a free line of sight to it; success is STOP within 0.1 m of a view point, and the point goal is the nearest view point, as on HM3D. Build with `sbatch cluster/build_gibson_objnav.sbatch` (inputs listed there; the Habitat scenes come from `gibson_habitat_trainval.zip` under the Gibson license). All 1000 episodes have a reachable goal; start-to-goal geodesic medians are 2.4 to 4.2 m per scene. A contact sheet of the goals (`scripts/render_gibson_goal_check.py`) shows the object for most instances; a few instances look mislabelled in their maps (e.g. Collierville sofa #2, Markleeville sofa #5).

The resolution-sensitive episodes are selected with object goals, the procedure of `cluster/eval_episodes_objnav_sensitive334.txt` (not that of HM3D test 84, which was selected with point goals): `cluster/winnability_sweep.sbatch` with `GOAL_MODE=semantic` (all-coarse first, all-fine after an all-coarse failure, unlimited memory, 500 steps, ground-truth pose, no actuation noise), the object-goal map flags `prune_keep_semantic=true frame_reserve_mult=1.5 protect_goal_class_admit=true` and the override `habitat=gibson_objnav`, run from the object-goal line (branch `cuvslam`, where those flags exist).

### MP3D object goal (held out)

Dataset `$SHARP_DATA/data/objectnav_mp3d_6cat/val/` (launcher override `habitat=mp3d_objnav`, `configs/habitat/mp3d_objnav.yaml`): Habitat's MP3D ObjectNav validation episodes (`objectnav_mp3d_v1`, 2195 episodes in 11 scenes, 21 classes), keeping

- the agent's 6 goal classes (chair, sofa, plant, bed, toilet, tv_monitor), renumbered with HM3D's task ids;
- all 11 validation scenes, under `$SHARP_DATA/data/mp3d/` (`mp3d_habitat`; 5 of them, Z6MFQCViBuw, oLBMNvg9in8, pLe4wQe7qrG, x8F5xyUWy9e and zsNo4HB9uLZ, were restored there on 2026-11-13 from a backup of the archive after scratch had lost them; pLe4wQe7qrG has no episode of the 6 classes);
- episodes whose start has a path to a view point on the scene's navmesh (the one the simulator loads): 17 episodes of oLBMNvg9in8 have none and could not be solved at any resolution;
- same-floor episodes as on HM3D: the start and its point goal (the view point nearest by geodesic distance) at most 0.5 m apart in height (HM3D test 84: all within 0.06 m, the other-floor ones 2.7 m or more).

That leaves 423 of the 658 six-class episodes, in 10 scenes (218 have the goal on another floor, 17 are unreachable), in Habitat's order; 295 of the 423 are chairs; `info.mp3d_index` is the episode's position in Habitat's content file. Goals and view points are Habitat's own, which already require the object to be in view, so success follows HM3D. Build with `python scripts/build_mp3d_objnav.py --src $SHARP_DATA/data/objectnav_mp3d_v1 --scenes 3dv/data --out $SHARP_DATA/data/objectnav_mp3d_6cat` (nav environment, no GPU). Sensitive episodes are selected like Gibson object goal, with `habitat=mp3d_objnav`.

## Selection rules

- Checkpoint of a training run: the checkpoint with the most solved (episode, budget) runs on the validation set over the budgets 1, 2, 3, 4, 6, 8 and 64 MB, ties by mean SPL, then the earlier checkpoint (`scripts/select_ckpt.py --episodes cluster/eval_episodes_hm3d_val60.txt`).
- Parameter of a rule-based baseline: one value for every budget, the one with the most validation episodes solved summed over the ten budgets 1 to 64 MB, ties by mean SPL (`cluster/baselines_best_params.tsv`, produced by `scripts/baselines_tex.py --chosen HM3D-val`).
- Chunks: `hval60_c0/c1` are the two halves of the 60 sensitive validation episodes (`cluster/eval_episodes_hm3d_val_sensitive60.txt`; the 60-episode validation above is a subset of val20 + sens9 + hval60), `htest84_c0/c1/c2` the three chunks of 28 of the test list, in file order.
