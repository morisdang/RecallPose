"""Test-time adaptation comparators on the frozen source estimator (PoseNet).

AdaBN    : re-estimate every BatchNorm's running statistics on target CSI, one layer at a time [adabn2016].
TTT-CSI  : masked-CSI reconstruction branch on the shared encoder; the encoder is updated on target CSI
           through the reconstruction loss [ttt2020].
SFDA-HPE : pose-distribution head (per-axis bins of pelvis-relative XYZ) with source / intermediate / target
           copies, agreement losses and an EMA intermediate model [sfdahpe2023].

All modules stay in eval mode (BatchNorm buffers and dropout fixed) while gradients flow.
"""

import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT_PREFIXES = ('backbone.root_localizer.', 'backbone.relative_residual_head.')


# ----------------------------------------------------------------------------- AdaBN
def batchnorm_order(model, csi):
    """BatchNorm modules in first-call order of one forward pass (spatial encoder first, then root)."""
    order, handles = [], []
    for name, m in model.named_modules():
        if isinstance(m, nn.modules.batchnorm._BatchNorm):
            handles.append(m.register_forward_pre_hook(
                lambda mod, inp, name=name: order.append(name) if name not in order else None))
    with torch.no_grad():
        model(csi)
    for h in handles:
        h.remove()
    return order


def root_contexts(model, frames, window=33, stride=16):
    """Distinct normalized root contexts that the windowed forward pass of one recording produces."""
    seen, out = set(), []
    T = len(frames)
    for start in range(0, T, stride):
        end = min(start + window, T)
        ctx = model.root_localizer.context_windows(frames[start:end][None, ..., 0])
        for t in range(end - start):
            key = tuple(start + max(0, t + o) for o in range(1 - model.root_localizer.context_frames, 1))
            if key not in seen:
                seen.add(key)
                out.append(ctx[t])
    return torch.stack(out)


@torch.no_grad()
def adabn(model, recordings, chunk=64):
    """recordings: list of [T,3,114,10,1] CSI tensors on the model device. Updates BN buffers in place.

    Each BatchNorm in forward order receives the exact population mean and variance of its input over
    all target frames (spatial encoder) or root contexts (root localizer), computed with the layers
    before it already recalibrated.
    """
    model.eval()
    contexts = [root_contexts(model, r) for r in recordings]
    modules = dict(model.named_modules())
    for name in batchnorm_order(model, recordings[0][None, :33]):
        bn = modules[name]
        n, mean, m2 = 0, None, None

        def collect(mod, inp):
            nonlocal n, mean, m2
            x = inp[0].detach().double()
            axes = tuple(a for a in range(x.ndim) if a != 1)
            var_b, mean_b = torch.var_mean(x, dim=axes, correction=0)
            n_b = x.numel() // x.shape[1]
            if n == 0:
                n, mean, m2 = n_b, mean_b, var_b * n_b
            else:
                total = n + n_b
                delta = mean_b - mean
                mean = mean + delta * (n_b / total)
                m2 = m2 + var_b * n_b + delta.square() * (n * n_b / total)
                n = total

        handle = bn.register_forward_pre_hook(collect)
        if name.startswith('root_localizer.'):
            for c in contexts:
                for s in range(0, len(c), chunk):
                    model.root_localizer.predict_windows(c[s:s + chunk])
        else:
            for r in recordings:
                for s in range(0, len(r), chunk):
                    model.encode_frames(r[s:s + chunk])
        handle.remove()
        bn.running_mean.copy_(mean.to(bn.running_mean))
        bn.running_var.copy_((m2 / n).to(bn.running_var))
    return model


# ----------------------------------------------------------------------------- TTT-CSI
def mask_csi(x, generator, width):
    """Zero one random block of ``width`` subcarriers per frame (all antennas and packets). x: [N,3,114,10]."""
    starts = torch.randint(0, x.shape[2] + 1 - width, (x.shape[0],), generator=generator).to(x.device)
    sub = torch.arange(x.shape[2], device=x.device)[None]
    mask = ((sub >= starts[:, None]) & (sub < starts[:, None] + width))[:, None, :, None].expand_as(x)
    return x.masked_fill(mask, 0), mask


class ReconstructionHead(nn.Module):
    def __init__(self, joints=17, dim=256, csi_shape=(3, 114, 10)):
        super().__init__()
        self.csi_shape = csi_shape
        self.decoder = nn.Sequential(nn.Linear(joints * dim, 512), nn.GELU(), nn.Linear(512, math.prod(csi_shape)))

    def forward(self, joint_features):
        return self.decoder(joint_features.flatten(1)).reshape(-1, *self.csi_shape)


class TTTMethod(nn.Module):
    def __init__(self, backbone, mask_width=23):
        super().__init__()
        self.backbone, self.mask_width = backbone, mask_width
        self.auxiliary = ReconstructionHead()
        self.eval()

    def train(self, mode=True):
        return super().train(False)

    def forward(self, x, lengths=None):
        return self.backbone(x, lengths)

    def reconstruction_loss(self, x, generator):
        """x: clean normalized frames [N,3,114,10]; MSE on the masked entries."""
        corrupted, mask = mask_csi(x, generator, self.mask_width)
        recon = self.auxiliary(self.backbone.encode_frames(corrupted.unsqueeze(-1)))
        return (recon[mask] - x.detach()[mask]).square().mean()

    def configure(self, role):
        """prepare: everything except the root localizer; target: shared encoder (csi_encoder, bn2, agg)."""
        shared = ('backbone.csi_encoder.', 'backbone.bn2.', 'backbone.agg.')
        for n, p in self.named_parameters():
            p.requires_grad_(n.startswith(shared) if role == 'target'
                             else not n.startswith('backbone.root_localizer.'))
            p.grad = None
        return [p for p in self.parameters() if p.requires_grad]


# ----------------------------------------------------------------------------- SFDA-HPE
def source_support(source_gt, step=0.05):
    """Symmetric bin bound from the largest absolute pelvis-relative source coordinate."""
    m = max(float(np.abs(g[:, 1:] - g[:, :1]).max()) for g in source_gt)
    bound = step * (math.ceil(m / step) + 1)
    return {'bound_m': bound, 'bin_count': round(2 * bound / step) + 1, 'sigma_m': step}


class DistributionHead(nn.Module):
    def __init__(self, bound_m=2.75, bin_count=111, sigma_m=0.05, in_dim=256 + 128 + 3):
        super().__init__()
        self.bound_m, self.bin_count, self.sigma_m = bound_m, bin_count, sigma_m
        self.network = nn.Sequential(nn.Linear(in_dim, 128), nn.GELU(), nn.Linear(128, 3 * bin_count))
        self.register_buffer('bins', torch.linspace(-bound_m, bound_m, bin_count))

    def logits(self, state):
        f = torch.cat((state.joint_features, state.temporal_features, state.frame_relative), dim=-1)
        return self.network(f).reshape(*f.shape[:-1], 3, self.bin_count)

    def coordinates(self, probability):
        rel = (probability * self.bins).sum(-1)
        return torch.cat((torch.zeros_like(rel[..., :1, :]), rel[..., 1:, :]), dim=-2)


class SFDAMethod(nn.Module):
    """Native CSI features and root; articulation decoded from the XYZ distribution head."""

    def __init__(self, backbone, **support):
        super().__init__()
        self.backbone = backbone
        self.head = DistributionHead(**support)
        self.eval()

    def train(self, mode=True):
        return super().train(False)

    def distribution(self, x, lengths=None):
        state = self.backbone.encode(x, lengths)
        return self.head.logits(state), state

    def forward(self, x, lengths=None):
        logits, state = self.distribution(x, lengths)
        rel = self.head.coordinates(logits.softmax(-1))
        mask = state.valid_time_mask[..., None, None]
        return (rel + state.root.unsqueeze(2)) * mask, state

    def configure(self, role):
        """prepare/source: head; intermediate: feature extractor; target: both."""
        for n, p in self.named_parameters():
            extractor = n.startswith('backbone.') and not n.startswith(ROOT_PREFIXES)
            head = n.startswith('head.')
            p.requires_grad_((head and role in ('prepare', 'source', 'target'))
                             or (extractor and role in ('intermediate', 'target')))
        return [p for p in self.parameters() if p.requires_grad]

    def source_loss(self, x, lengths, gt, valid):
        with torch.no_grad():
            state = self.backbone.encode(x, lengths)
        logits = self.head.logits(state)
        y = (gt - gt[:, :, :1])[valid][:, 1:]
        truth = torch.softmax(-0.5 * ((y[..., None] - self.head.bins) / self.head.sigma_m).square(), dim=-1)
        ce = -(truth * logits.log_softmax(-1)[valid][:, 1:]).sum(-1).mean()
        coord = torch.linalg.vector_norm(self.head.coordinates(logits.softmax(-1))[valid][:, 1:] - y, dim=-1).mean()
        return ce + coord


def _agreement(left, right, bins):
    return (((left - right) * bins).sum(-1).square()).mean()


def _residual_kl(student, teacher):
    teacher = teacher.detach()
    index = torch.arange(student.shape[-1], device=student.device)
    s_peak, t_peak = student.detach().argmax(-1, keepdim=True), teacher.argmax(-1, keepdim=True)
    common = ((index - s_peak).abs() > 1) & ((index - t_peak).abs() > 1)
    s_log = student - student.masked_fill(~common, -torch.inf).logsumexp(-1, keepdim=True)
    t_log = teacher - teacher.masked_fill(~common, -torch.inf).logsumexp(-1, keepdim=True)
    t_mass = t_log.masked_fill(~common, -torch.inf).exp()
    return (t_mass * (t_log - s_log).masked_fill(~common, 0.0)).sum(-1).mean()


def protect_losses(source, intermediate, valid, bins):
    s, i = source[valid][:, 1:], intermediate[valid][:, 1:]
    left = _agreement(s.softmax(-1), i.detach().softmax(-1), bins) + 0.7 * _residual_kl(s, i)
    right = _agreement(i.softmax(-1), s.detach().softmax(-1), bins) + 0.7 * _residual_kl(i, s)
    return left, right


def target_loss(target, intermediate, valid, bins):
    log_q = target[valid][:, 1:].log_softmax(-1)
    q = log_q.exp()
    teacher = intermediate.detach()[valid][:, 1:].softmax(-1)
    coordinate = _agreement(q, teacher, bins)
    sv = F.normalize(q.permute(0, 2, 1, 3), dim=-1)
    tv = F.normalize(teacher.permute(0, 2, 1, 3), dim=-1)
    sim = sv @ tv.transpose(-2, -1) / 0.1
    labels = torch.arange(sim.shape[-1], device=q.device).expand(*sim.shape[:-1])
    projection = F.cross_entropy(sim.reshape(-1, sim.shape[-1]), labels.reshape(-1))
    conditional = -(q * log_q).sum(-1).mean()
    log_marginal = log_q.logsumexp(0) - math.log(q.shape[0])
    diversity = -(log_marginal.exp() * log_marginal).sum(-1).mean()
    return coordinate + 0.5 * projection + 0.85 * (conditional - diversity)


@torch.no_grad()
def ema_update(intermediate, target, alpha=0.999):
    tp = dict(target.named_parameters())
    for n, p in intermediate.named_parameters():
        if not n.startswith(ROOT_PREFIXES):
            p.mul_(alpha).add_(tp[n], alpha=1.0 - alpha)
