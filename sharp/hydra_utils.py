from omegaconf import DictConfig, OmegaConf


def flatten_habitat_opts(habitat_cfg: DictConfig) -> list:
    """Flatten cfg.habitat into Habitat's merge_from_list format: [KEY, val, KEY.NESTED, val, ...]."""
    d = OmegaConf.to_container(habitat_cfg, resolve=True)
    opts = []

    def _recurse(sub, prefix=''):
        for k, v in sub.items():
            key = f'{prefix}.{k}' if prefix else k
            if isinstance(v, dict):
                _recurse(v, key)
            else:
                opts.extend([key, v])

    _recurse(d)
    return opts


def apply_depth_noise(config, cfg):
    """Turn on habitat-sim's Redwood depth noise when cfg.depth_noise_mult > 0 (config defrosted)."""
    if cfg.depth_noise_mult > 0:
        from habitat import Config
        config.SIMULATOR.DEPTH_SENSOR.NOISE_MODEL = 'RedwoodDepthNoiseModel'
        config.SIMULATOR.DEPTH_SENSOR.NOISE_MODEL_KWARGS = Config(
            {'noise_multiplier': float(cfg.depth_noise_mult)})


def apply_actuation_noise(config, cfg):
    """Noisy actuation when cfg.actuation_noise_mult > 0 (config defrosted):
    habitat-sim's PyRobot model of a LoCoBot under the proportional controller,
    the setting of the Habitat 2020 PointNav challenge (there with multiplier
    0.5). FORWARD and the turns then end somewhere near the commanded pose:
    at multiplier 1 a FORWARD is off by about 8 cm along, 15 cm sideways and
    9 degrees (one sigma), a turn by about 7.5 degrees; the multiplier scales
    that. The noise is drawn from numpy's global generator."""
    mult = float(getattr(cfg, 'actuation_noise_mult', 0.0) or 0.0)
    if mult > 0:
        from habitat import Config
        config.SIMULATOR.ACTION_SPACE_CONFIG = 'pyrobotnoisy'
        config.SIMULATOR.NOISE_MODEL = Config(
            {'ROBOT': 'LoCoBot', 'CONTROLLER': 'Proportional', 'NOISE_MULTIPLIER': mult})
