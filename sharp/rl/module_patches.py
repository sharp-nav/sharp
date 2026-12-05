"""Habitat / PyTorch version-compat monkeypatches, applied before any Env build.

These patches used to live at the top of sharp/rl_train.py. They are extracted here
so BOTH the trainer (single import) and every parallel rollout worker
(sharp/rl/vec_env.make_env, re-imported fresh under spawn/forkserver) can apply the
same fixes before constructing a Habitat Env. apply_module_patches() is idempotent
— a sentinel guards each patch so repeated calls (or a re-import in a worker) never
stack wrappers.

The three patches:
  1. ObjectGoalNavEpisode.__init__ — our Habitat build passes extra kwargs that
     newer releases dropped; silently filter unknown fields so deserialisation of
     the episode dataset does not crash.
  2. habitat_simulator.overwrite_config — suppress physics fields absent from the
     scene configs we use.
  3. torch.load — this SB3 build calls torch.load(..., weights_only=...), but the
     env's older torch does not accept that kwarg; drop it (only when the running
     torch genuinely lacks the parameter, so newer torch behaviour is untouched).
"""
from __future__ import annotations

import inspect

_APPLIED = False


def apply_module_patches() -> None:
    """Apply all Habitat/PyTorch compatibility patches. Safe to call more than once."""
    global _APPLIED
    if _APPLIED:
        return

    # 1. ObjectGoalNavEpisode.__init__ unknown-field dropper.
    from habitat.datasets.object_nav.object_nav_dataset import ObjectGoalNavEpisode
    if not getattr(ObjectGoalNavEpisode.__init__, '_mapadapt_compat', False):
        _orig_init = ObjectGoalNavEpisode.__init__
        _valid_params = set(inspect.signature(_orig_init).parameters.keys())
        _dropped_fields_seen: set = set()

        def _patched_init(self, *args, **kwargs):
            dropped = set(kwargs.keys()) - _valid_params
            new = dropped - _dropped_fields_seen
            if new:
                print('[_patched_init] dropping new fields: %s' % sorted(new))
                _dropped_fields_seen.update(new)
            kwargs = {k: v for k, v in kwargs.items() if k in _valid_params}
            _orig_init(self, *args, **kwargs)

        _patched_init._mapadapt_compat = True
        ObjectGoalNavEpisode.__init__ = _patched_init

    # 2. overwrite_config physics-field ignore-keys.
    import habitat.sims.habitat_simulator.habitat_simulator as _hab_sim
    if not getattr(_hab_sim.overwrite_config, '_mapadapt_compat', False):
        _orig_overwrite = _hab_sim.overwrite_config

        def _patched_overwrite(config_from, config_to, ignore_keys=set(), **kwargs):
            ignore_keys = ignore_keys | {
                'mass', 'angular_acceleration', 'angular_friction',
                'coefficient_of_restitution', 'linear_acceleration', 'linear_friction',
            }
            return _orig_overwrite(config_from, config_to, ignore_keys, **kwargs)

        _patched_overwrite._mapadapt_compat = True
        _hab_sim.overwrite_config = _patched_overwrite

    # 3. torch.load(weights_only=...) shim — only when the running torch lacks it.
    import torch
    if 'weights_only' not in inspect.signature(torch.load).parameters \
            and not getattr(torch.load, '_mapadapt_compat', False):
        _orig_torch_load = torch.load

        def _torch_load_compat(*args, **kwargs):
            kwargs.pop('weights_only', None)
            return _orig_torch_load(*args, **kwargs)

        _torch_load_compat._mapadapt_compat = True
        torch.load = _torch_load_compat

    _APPLIED = True
