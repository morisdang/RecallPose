"""CSI and pose window encoders for retrieval, trained with InfoNCE on source data only."""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class WindowEncoder(nn.Module):
    """[B, W, C] window -> unit-norm embedding."""

    def __init__(self, cin, width=128, out=64, steps=33):
        super().__init__()
        self.body = nn.Sequential(nn.Conv1d(cin, width, 5, padding=2), nn.GELU(),
                                  nn.Conv1d(width, width, 5, padding=2), nn.GELU(),
                                  nn.Conv1d(width, width, 3, padding=1), nn.GELU())
        self.head = nn.Linear(width * steps, out)

    def forward(self, x):
        return F.normalize(self.head(self.body(x.transpose(1, 2)).flatten(1)), dim=-1)


def stretch(x, factor):
    """Linear time resampling of [B, W, C] around the window centre."""
    W = x.shape[1]
    t = ((torch.arange(W, device=x.device, dtype=torch.float32) - W / 2) * factor + W / 2).clamp(0, W - 1)
    lo = t.floor().long()
    hi = (lo + 1).clamp(max=W - 1)
    a = (t - lo)[None, :, None]
    return (1 - a) * x[:, lo] + a * x[:, hi]


def augment_csi(x):
    """Per-band gain, band dropout and additive noise."""
    gain = torch.empty(x.shape[0], 1, x.shape[2], device=x.device).uniform_(0.7, 1.3)
    keep = (torch.rand(x.shape[0], 1, x.shape[2], device=x.device) > 0.1).float()
    return x * gain * keep + 0.1 * torch.randn_like(x)


def _windows(values, rows, starts, W):
    return values[rows[:, None], starts[:, None] + torch.arange(W, device=values.device)]


def train_encoders(csi, pose, half_period, window=33, steps=400, batch=256, lr=1e-3,
                   weight_decay=1e-2, temperature=0.1):
    """InfoNCE between CSI windows and time-aligned pose windows of the same source recording.

    csi  [N, T, 57] lagged band levels;  pose [N, T, 51] deviation from the action mean pose;
    half_period [N]: the hard negative is the same recording shifted by about half a motion cycle.
    """
    dev = csi.device
    enc_c, enc_p = WindowEncoder(csi.shape[-1]).to(dev), WindowEncoder(pose.shape[-1]).to(dev)
    optimizer = torch.optim.AdamW([*enc_c.parameters(), *enc_p.parameters()], lr=lr, weight_decay=weight_decay)
    n, positions = csi.shape[0], csi.shape[1] - window + 1
    targets = torch.arange(batch, device=dev)
    total = 0.0
    for _ in range(steps):
        rows = torch.randint(0, n, (batch,), device=dev)
        starts = torch.randint(0, positions, (batch,), device=dev)
        sign = 2 * torch.randint(0, 2, (batch,), device=dev) - 1
        shift = (half_period[rows] + torch.randint(-2, 3, (batch,), device=dev)).clamp_min(3)
        negatives = (starts + sign * shift).clamp(0, positions - 1)
        factor = float(np.random.uniform(0.85, 1.15))
        zc = enc_c(stretch(augment_csi(_windows(csi, rows, starts, window)), factor))
        zp = enc_p(stretch(_windows(pose, rows, starts, window), factor))
        zn = enc_p(stretch(_windows(pose, rows, negatives, window), factor))
        logits = torch.cat([zc @ zp.T, (zc * zn).sum(-1, keepdim=True)], 1)
        loss = F.cross_entropy(logits / temperature, targets)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total += float(loss.detach())
    print(f'retrieval encoders: mean InfoNCE loss {total / steps:.3f}', flush=True)
    return enc_c.eval(), enc_p.eval()
