"""Frozen Wi-Fi pose backbones and the feature boundary RecallPose adapts on.

The backbone code is the public repositories cloned by setup.sh into third_party/; checkpoints are
``<checkpoints>/<family>.pt`` (MM-Fi E01-E03, Protocol 3). Each backbone keeps its own preprocessing; the
captured feature is the input of its final pose head.
"""

import sys
from pathlib import Path

import numpy as np
import scipy.io as scio
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
SHIM = HERE / 'shim'               # pure-PyTorch selective scan for C-MambaPose
THIRD_PARTY = HERE / 'third_party'

# family -> (repository in third_party/, input representation, encode batch size)
FAMILIES = {
    'graphposefi': ('GraphPose-Fi', 'amplitude_graphposefi', 64),
    'dtpose': ('DT-Pose', 'amplitude_main', 64),
    'hpeli': ('DT-Pose', 'amplitude_main', 64),
    'metafi': ('DT-Pose', 'amplitude_main', 64),
    'repos': ('RePos', 'repos_window5', 64),
    'cmambapose': ('cmampose', 'complex_decoupled', 32),
}
REPOS_CONTEXT = 5   # RePos encodes frame t from frames t-4..t, so frames 0..3 have no prediction


def _minmax(x):
    return (x - np.min(x)) / (np.max(x) - np.min(x) + 1e-8)


def _fill_columns(amp, dtype):
    d = np.array(amp, dtype=dtype)
    d[np.isinf(d)] = np.nan
    for i in range(d.shape[2]):
        col = d[:, :, i]
        m = np.isnan(col)
        if m.any():
            col[m] = col[~m].mean() if (~m).any() else 0.0
    return d


def prep_amplitude_main(amp, phase):
    return _minmax(np.nan_to_num(amp, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32))


def prep_amplitude_graphposefi(amp, phase):
    d = _fill_columns(amp, np.float64)
    return ((d - d.min()) / (d.max() - d.min())).astype(np.float32)


def prep_complex_decoupled(amp, phase):
    """Sanitized phase (linear trend removed per antenna/packet) as cos/sin, plus z-scored amplitude."""
    amp = np.nan_to_num(amp, nan=0.0, posinf=0.0, neginf=0.0)
    phase = np.nan_to_num(phase, nan=0.0, posinf=0.0, neginf=0.0)
    n = 114
    x = np.arange(n, dtype=np.float32)
    y = np.unwrap(phase, axis=1).transpose(1, 0, 2).reshape(n, 30)
    sx, sx2 = x.sum(), (x ** 2).sum()
    sy, sxy = y.sum(0), (x[:, None] * y).sum(0)
    m = (n * sxy - sx * sy) / (n * sx2 - sx ** 2)
    c = (sy - m * sx) / n
    clean = (y - (m[None] * x[:, None] + c[None])).reshape(n, 3, 10).transpose(1, 0, 2)
    cp = np.concatenate([np.cos(clean), np.sin(clean)], axis=0)
    return np.asarray(cp, np.float32), np.asarray((amp - amp.mean()) / (amp.std() + 1e-8), np.float32)


def prep_repos_frame(amp, phase):
    c = _fill_columns(amp, np.float32)
    lo, hi = float(c.min()), float(c.max())
    c = (c - lo) / (hi - lo) if hi - lo > 1e-8 else np.zeros_like(c)
    return c[:, :, :3].transpose(0, 2, 1)      # [3 packets, 3 rx, 114]


PREP = {'amplitude_main': prep_amplitude_main, 'amplitude_graphposefi': prep_amplitude_graphposefi,
        'complex_decoupled': prep_complex_decoupled}


def load_recording_inputs(folder, family):
    """Backbone inputs of every encodable frame of a recording -> (inputs, frame indices)."""
    files = sorted((Path(folder) / 'wifi-csi').glob('frame*.mat'))
    frames = []
    for f in files:
        raw = scio.loadmat(f)
        frames.append(prep_repos_frame(raw['CSIamp'], None) if family == 'repos'
                      else PREP[FAMILIES[family][1]](raw['CSIamp'], raw['CSIphase']))
    if family != 'repos':
        return frames, np.arange(len(frames))
    inputs = []
    for t in range(REPOS_CONTEXT - 1, len(frames)):
        w = np.stack(frames[t - REPOS_CONTEXT + 1:t + 1]).astype(np.float32)
        inputs.append(np.clip((w - w.mean()) / (w.std() + 1e-8), -10.0, 10.0))
    return inputs, np.arange(REPOS_CONTEXT - 1, len(frames))


def build_model(family, checkpoints, device):
    repo = THIRD_PARTY / FAMILIES[family][0]
    if not repo.exists():
        raise FileNotFoundError(f'{repo} missing: run bash baselines/backbones/setup.sh')
    sys.path[:0] = [str(SHIM), str(repo)]
    ckpt = torch.load(Path(checkpoints) / f'{family}.pt', map_location='cpu', weights_only=False)
    if family == 'repos':
        from evaluate_v2 import build_model_phase2
        model = build_model_phase2(ckpt.get('config', ckpt.get('cfg')))
        model.load_state_dict(ckpt.get('model_state_dict', ckpt), strict=True)
    elif family == 'graphposefi':
        from model.model import GraphPoseFiNet
        model = GraphPoseFiNet(num_keypoints=17, num_coor=3, num_person=1, dataset='mmfi-csi',
                               pretrained_weights=False, num_layers=4, agg_mode='attn2')
        model.load_state_dict(ckpt)
    elif family == 'cmambapose':
        from model.omniwipose import CMambaPose
        model = CMambaPose()
        model.load_state_dict(ckpt, strict=True)
    else:   # DT-Pose, HPE-Li, MetaFi++: full models pickled from the DT-Pose code base
        model = ckpt
    return model.to(device).eval().requires_grad_(False)


class NativeBoundary(nn.Module):
    """Frozen backbone; records the input of its final pose head as the native feature.

    layout: joint [17,D] | global [D] (HPE-Li++) | joint_slots [17,12,D] (MetaFi++ antenna/time slots).
    """

    def __init__(self, family, checkpoints, device):
        super().__init__()
        self.family = family
        self.model = build_model(family, checkpoints, device)
        self.layout = {'hpeli': 'global', 'metafi': 'joint_slots'}.get(family, 'joint')
        m = self.model
        if family == 'graphposefi':
            head = m.graformer
        elif family == 'cmambapose':
            head = m.decoder.graformer
        elif family == 'dtpose':
            head = m.fc
        elif family == 'hpeli':
            head = m.regression[-1]
        elif family == 'metafi':
            head = m.decode
        elif m.use_iter_refiner:
            head = m.iter_refiner.coord_heads[-1]
        elif m.use_rigid:
            head = m.rigid_pose.refiner.out
        elif m.use_refiner or m.use_dual_refiner:
            head = m.pose_refiner.out
        elif m.joint_decoder.use_improved_gcn:
            head = m.joint_decoder.gcn_transformer
        else:
            head = m.joint_decoder.pose_head
        self.captured = None
        self.hook = head.register_forward_pre_hook(lambda mod, args: setattr(self, 'captured', args[0].detach()))

    @torch.no_grad()
    def extract(self, inputs, device):
        """inputs: list of per-frame backbone inputs -> features [N,...] and frozen absolute poses [N,17,3]."""
        feats, poses = [], []
        bs = FAMILIES[self.family][2]
        for s in range(0, len(inputs), bs):
            chunk = inputs[s:s + bs]
            if self.family == 'cmambapose':
                pose = self.model(torch.from_numpy(np.stack([c[0] for c in chunk])).to(device),
                                  torch.from_numpy(np.stack([c[1] for c in chunk])).to(device))[0]
            else:
                csi = torch.from_numpy(np.stack(chunk)).to(device)
                out = self.model(csi.unsqueeze(-1) if self.family == 'graphposefi' else csi)
                pose = out['pose'] if self.family == 'repos' else out[0]
            f = self.captured
            if self.layout == 'joint_slots':
                f = f.permute(0, 2, 3, 1)
            feats.append(f.float().cpu())
            poses.append(pose.reshape(-1, 17, 3).float().cpu())
        return torch.cat(feats), torch.cat(poses)

    def pooled(self, feature):
        """Per-joint view of a feature: broadcast (global) or slot-mean (joint_slots)."""
        if self.layout == 'global':
            return feature.unsqueeze(-2).expand(*feature.shape[:-1], 17, feature.shape[-1])
        if self.layout == 'joint_slots':
            return feature.mean(-2)
        return feature
