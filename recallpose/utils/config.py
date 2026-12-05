"""YAML configs with ``_base_`` inheritance and ``--set key.sub=value`` overrides.

Relative paths in a config are resolved against the repository root.
"""

from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[2]


def _merge(base, over):
    out = dict(base)
    for k, v in over.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load_config(path, overrides=()):
    path = Path(path)
    cfg = yaml.safe_load(path.read_text()) or {}
    base = cfg.pop('_base_', None)
    if base:
        cfg = _merge(load_config(path.parent / base), cfg)
    for item in overrides:
        key, value = item.split('=', 1)
        node = cfg
        *parents, leaf = key.split('.')
        for p in parents:
            node = node.setdefault(p, {})
        node[leaf] = yaml.safe_load(value)
    return cfg


def with_paths(cfg, overrides=()):
    """Attach ``configs/paths.yaml`` as ``cfg['paths']`` (absolute) and data roots as ``cfg['data']``."""
    paths = load_config(REPO / 'configs/paths.yaml', [o.split('paths.', 1)[1] for o in overrides
                                                      if o.startswith('paths.')])
    cfg['paths'] = {k: resolve(v) for k, v in paths.items()}
    cfg.setdefault('data', {}).update(mmfi_root=str(cfg['paths']['mmfi_root']),
                                      xroom_root=str(cfg['paths']['xroom_root']))
    return cfg


def resolve(p):
    p = Path(p)
    return p if p.is_absolute() else REPO / p


def work_dir(cfg):
    d = Path(cfg['paths']['work_dir']) / cfg['name']
    d.mkdir(parents=True, exist_ok=True)
    return d
