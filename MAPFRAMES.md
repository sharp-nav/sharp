# Map frames format

`map_frames=true` (a Hydra override of `sharp/rl_eval_policy.py`)
records the semantic 3D voxel map and the robot pose at every step of an
episode, so the map can be replayed as it was built. Writer:
`sharp/agent/py_mapadapt/map_frames.py`. Reader: `scripts/map_frames.py`.

## Layout

One directory per rolled-out episode:

```
<run>/map_frames/b<budget MB>_ep<episode idx>_<mode>/
  meta.json
  step_0000.npz     keyframe: the whole map right after reset (first observation integrated)
  step_0001.npz     delta: what step 1 changed
  ...
  step_NNNN.npz     delta of the last step
```

There is one `.npz` per step, plus step 0. Steps are numbered without gaps.

## `meta.json`

| key | meaning |
|-----|---------|
| `base_res_cm` | L0 voxel side in cm (`GLOBAL_MAP_BASE_RES_CM`, e.g. 1) |
| `level_shifts` | `[0, 1, 2]`: level `k` voxels are `2**level_shifts[k]` L0 voxels wide |
| `voxel_centre_m` | the formula below, as a string |
| `frame` | axis and heading convention, as a string |
| `class_names` | class name per `cls` index |
| `class_colors` | RGB per `cls` index, the palette of the `by_class` PLY |
| `ep_idx`, `scene`, `target`, `goal_mode` | which episode this is |

## `step_NNNN.npz`

| array | dtype, shape | meaning |
|-------|--------------|---------|
| `level` | uint8 (N,) | resolution level of each upserted voxel |
| `key` | int32 (N, 3) | integer grid index (x, y, z) at that level |
| `cls` | int8 (N,) | dominant semantic class, index into `class_names`; `-1` = no confident class (walls, floor, clutter) |
| `rgb` | uint8 (N, 3) | mean observed colour |
| `del_level` | uint8 (M,) | level of each removed voxel |
| `del_key` | int32 (M, 3) | grid index of each removed voxel |
| `pose` | float32 (4,) | robot camera x, y, z (m) and heading θ (rad), after this step |

- **Keyframe (`step_0000`):** `level/key/cls/rgb` hold every voxel and `del_*` is empty.
- **Delta:** `level/key/cls/rgb` hold every voxel that exists after the step
  and was created or updated by it, with its full current state, not an
  increment. `del_*` holds every voxel the step removed: free-space
  pruning, or a MERGE/SPLIT that replaced a voxel at another level.
- **Uniqueness:** a voxel is identified by `(level, key)` and appears at
  most once per frame, in either the upserts or the deletes.

`cls` follows the same rule as the `by_class` PLY export: the argmax of the
voxel's accumulated semantic scores, kept only if the top score is above
1e-3 and at least 0.01 above the mean score; otherwise it is -1. Only the
first `num_sem_categories` names (10 by default) can occur.

## Geometry

Voxel centre in metres:

```
centre = (key + 0.5) * 2**level_shifts[level] * base_res_cm / 100
```

The cube spans `key * size` to `(key + 1) * size`, with
`size = 2**level_shifts[level] * base_res_cm / 100`.

Frame: the agent's world frame, the same frame the map is built in.
- **Origin and axes:** the origin is the robot's start position, on the
  floor. +x is the direction it faces at the start, +y is to its left, +z
  is up (z = 0 at the start floor).
- **Pose:** `pose[:3]` is the camera position. `pose[2]` is the camera
  height (0.88 m), which stays constant. The robot faces
  `(cos θ, sin θ)` in the x-y plane; θ = 0 at the start.
- **Source:** the pose is the agent's own estimate from GPS and compass. It
  is ground truth unless pose noise (`pose_noise_xy` / `pose_noise_th`) is
  on. The map is built from the same estimate, so the robot always sits
  where the map places it.

## Rebuilding the map at step t

```python
state = {}                                     # (level, x, y, z) -> (cls, rgb)
for step in range(t + 1):
    f = np.load(f'{ep_dir}/step_{step:04d}.npz')
    for lv, k in zip(f['del_level'], f['del_key']):
        state.pop((lv, *k), None)
    for lv, k, c, rgb in zip(f['level'], f['key'], f['cls'], f['rgb']):
        state[(lv, *k)] = (c, rgb)
# state is now exactly the map after step t; f['pose'] is the robot there.
```

Order matters: apply the deletes, then the upserts, frame by frame.
`scripts/map_frames.py` does the same with packed integer keys (`replay()`), and
`python scripts/map_frames.py <ep_dir> --every 10 [--color rgb]` writes
`<ep_dir>/ply/step_NNNN.ply`. Those are binary point clouds of the map at
that step, with the robot drawn in magenta (a post up to camera height and a
heading tick) and its trail in yellow.
