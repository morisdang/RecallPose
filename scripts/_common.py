"""Shared CLI plumbing: config, seeding, device."""

import argparse
import random
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from recallpose.utils.config import load_config, resolve, with_paths, work_dir  # noqa: E402


def parser(description):
    ap = argparse.ArgumentParser(description=description)
    ap.add_argument('--config', required=True, help='e.g. configs/recallpose/e04.yaml')
    ap.add_argument('--set', action='extend', nargs='+', default=[], metavar='KEY=VALUE',
                    help='override config keys, e.g. --set seed=43 paths.mmfi_root=/data/MMFi')
    return ap


def setup(args):
    cfg = with_paths(load_config(args.config, [s for s in args.set if not s.startswith('paths.')]), args.set)
    return cfg, work_dir(cfg), torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


__all__ = ['parser', 'setup', 'seed_everything', 'resolve']
