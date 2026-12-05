# py_mapadapt — Adaptive Voxel Mapping for PEANUT

A Python reimplementation of [MAP-ADAPT](../MAP-ADAPT-main/)-style adaptive-resolution 3D semantic mapping, designed as a drop-in module for the [PEANUT](../PEANUT-master/) ObjectGoal navigation pipeline.

## Map-level flags (current code)

`GlobalSparseGrid` in `voxel_map.py` carries three switches `GOAREnv.reset`
sets from `configs/rl/default.yaml`, all off by default: `prune_keep_semantic`
(the free-count pruner skips voxels with class evidence), `split_keep_hits`
(SPLIT children get the parent's hit count / 8, floor 1, instead of a reset to
1) and `reserve_bytes` (bytes `apply_block_actions` leaves untouched for the
frame inserted after it, `frame_reserve_mult` in the env). The admission
counters (`reset_admission_stats`) also report refused and pruned voxels per
semantic class.

## What this does (Milestone 1)

PEANUT builds a per-frame 3D semantic voxel grid using `splat_feat_nd` (a trilinear splatting function in `agent/utils/depth_utils.py`), then immediately collapses it to a 2D top-down map. Every voxel uses the same resolution regardless of what it contains — a wall and a teacup both get 5 cm cells.

This package replaces that single step with a **multi-level sparse hierarchical hash grid**:

- **Sparse**: only voxels that receive at least one depth point are allocated (Python dicts keyed by `(ix, iy, iz)`), instead of a dense `100 x 100 x 133` tensor that is mostly zeros.
- **Hierarchical**: three resolution levels coexist in the same structure. Level 0 (fine, 5 cm) is used for small objects (chairs, cups, toilets); level 1 (medium, 10 cm) for mid-size furniture (beds, couches, tables); level 2 (coarse, 20 cm) for background/obstacles. Each point is routed to a level based on the `argmax` of its semantic class via a [hardcoded lookup table](class_levels.py).
- **Hash-based**: `O(1)` insertion and lookup per voxel, no tree rebalancing.

At the end of each frame the grid is rendered back to a dense tensor of the exact same shape (`1, 1+C, vr, vr, D`) so that everything downstream of `splat_feat_nd` in PEANUT's `Semantic_Mapping.forward` — the height projection, channel writes, pose warp, and 2D max-merge accumulation — remains completely unchanged.

### Integration surface

The change inside PEANUT is two lines, gated by a `--use_hash_grid` flag (default off):

```python
# PEANUT-master/sharp/agent/mapping.py:109-113
if getattr(self.args, 'use_hash_grid', False):
    voxels = splat_feat_hash(
        self.init_grid * 0., self.feat, XYZ_cm_std).transpose(2, 3)
else:
    voxels = du.splat_feat_nd(
        self.init_grid * 0., self.feat, XYZ_cm_std).transpose(2, 3)
```

## Package structure

```
py_mapadapt/
├── __init__.py              # re-exports SparseHierarchicalGrid, splat_feat_hash
├── voxel_map.py             # SparseHierarchicalGrid (insert + to_dense)
├── class_levels.py          # CLASS_LEVELS table, NUM_LEVELS, OBSTACLE_LEVEL
├── peanut_adapter.py        # splat_feat_hash() — same signature as splat_feat_nd
├── tests/
│   ├── __init__.py
│   └── test_peanut_adapter.py
└── README.md
```

## Open decision: nearest-voxel vs trilinear splatting

PEANUT's original `splat_feat_nd` uses **trilinear interpolation**: each point distributes its feature vector across the 8 surrounding voxels, weighted by distance. The current hash grid uses **nearest-voxel assignment**: each point writes its full feature vector into the single closest voxel.

Implications:

| | Trilinear (original) | Nearest-voxel (current) |
|---|---|---|
| Accuracy | Smoother occupancy gradients at voxel edges | Sharper boundaries, potential aliasing on thin structures |
| Speed | 8x more scatter operations per point | 1 scatter per point |
| Compatibility | Exact match with PEANUT's downstream thresholds | Thresholds (map_pred_threshold, exp_pred_threshold, cat_pred_threshold) may need retuning |
| Multi-level interaction | Trilinear across resolution boundaries is non-trivial to define | Nearest-voxel is straightforward at any resolution |

For milestone 1 (validate integration) nearest-voxel is fine — the tests confirm that the obstacle and semantic channels are populated and the output shape matches. Whether to add trilinear splatting back (within each level) is a decision for milestone 2, informed by how the 2D map quality looks in actual Habitat episodes.

## Next milestone: persistent world-frame 3D map

Milestone 1 rebuilds the hash grid from scratch every frame and lets PEANUT's existing 2D max-merge handle persistence. This validates the integration but does not yet exploit the sparse structure for real memory savings, and the 3D map does not survive across timesteps.

Milestone 2 changes the lifecycle:

1. **Persistent grid** — a single `SparseHierarchicalGrid` instance lives for the entire episode. It accumulates observations across frames instead of being rebuilt.
2. **World-frame insertion** — point clouds are transformed from PEANUT's egocentric frame to the world/allocentric frame (using the accumulated pose from `mapping.py:160`) before insertion.  Semantic probabilities are updated via exponential moving average (`(1-alpha) * old + alpha * new`) instead of summation.
3. **Direct 2D projection** — the 3D-to-2D collapse (height-range slicing + sum over z) is done directly on the sparse structure, skipping the dense render entirely. This is where the real compute/memory win materializes.
4. **Replace PEANUT's 2D max-merge** — persistence now lives in the 3D map, so the egocentric-to-allocentric warp + max merge in `mapping.py:169-177` is no longer needed.

After milestone 2, the pipeline looks like: `RGBD frame -> world-frame point cloud -> persistent hash grid -> sparse 2D projection -> PEANUT planner`. That is the foundation for milestone 3 (RL-driven resolution decisions).
