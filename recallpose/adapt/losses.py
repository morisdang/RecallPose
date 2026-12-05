"""Stage-2 losses toward the retrieved teacher (weights in configs/adapt/base.yaml)."""

import torch
import torch.nn.functional as F

from ..models.pose_net import SKELETON_EDGES


def teacher_l1(relative, teacher, valid):
    """Mean over valid frames of the per-frame L1 (mean over joints and axes) to the teacher pose."""
    err = (relative - teacher.detach()).abs().mean(dim=(-1, -2))
    v = valid.to(err.dtype)
    return ((err * v).sum(-1) / v.sum(-1).clamp_min(1.0)).mean()


def masked_smooth_l1(prediction, target, valid):
    loss = F.smooth_l1_loss(prediction, target.detach(), reduction='none')
    w = valid.to(loss.dtype)
    while w.ndim < loss.ndim:
        w = w.unsqueeze(-1)
    w = w.expand_as(loss)
    return (loss * w).sum() / w.sum().clamp_min(1.0)


def bone_lengths(pose):
    return torch.stack([(pose[..., c, :] - pose[..., p, :]).norm(dim=-1) for p, c in SKELETON_EDGES], -1)


def stage2_loss(out, weights):
    valid = out['valid']
    pose = teacher_l1(out['relative'], out['teacher_relative'], valid)
    root = masked_smooth_l1(out['root_motion'], out['teacher_root_motion'], valid)
    target = bone_lengths(out['pose_anchor'])[:, None].expand(-1, valid.shape[1], -1)
    bone = masked_smooth_l1(bone_lengths(out['relative']), target, valid)
    total = weights['pose'] * pose + weights['root'] * root + weights['bone'] * bone
    return total, {'pose': float(pose), 'root': float(root), 'bone': float(bone)}
