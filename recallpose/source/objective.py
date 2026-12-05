"""Source-model objective: pelvis-relative articulation and absolute root, supervised separately."""

import torch

from ..models.pose_net import SKELETON_EDGES

DEFAULT_WEIGHTS = {'frame_relative': 1.0, 'final_relative': 1.0, 'root_position': 2.0,
                   'relative_velocity': 0.5, 'motion_amplitude': 0.25, 'bone': 0.1,
                   'residual_anchor': 0.01}


def masked_mean(values, mask):
    mask = mask.to(values.dtype)
    while mask.ndim < values.ndim:
        mask = mask.unsqueeze(-1)
    mask = mask.expand_as(values)
    return (values * mask).sum() / mask.sum().clamp_min(1.0)


def source_loss(pose, frame_pose, gt, valid, weights=None):
    """pose, frame_pose, gt: [B,T,J,3] (m); valid: [B,T] bool."""
    w = {**DEFAULT_WEIGHTS, **(weights or {})}
    norm = torch.linalg.vector_norm
    rel = pose - pose[:, :, :1]
    frame_rel = frame_pose - frame_pose[:, :, :1]
    gt_rel = gt - gt[:, :, :1]
    root_err = pose[:, :, 0] - gt[:, :, 0]
    terms = {
        'frame_relative': masked_mean(norm(frame_rel - gt_rel, dim=-1), valid),
        'final_relative': masked_mean(norm(rel - gt_rel, dim=-1), valid),
        'root_position': masked_mean((root_err.abs() + root_err.square()).mean(-1), valid),
        'residual_anchor': masked_mean(norm(rel - frame_rel, dim=-1), valid),
    }
    edges = torch.tensor(SKELETON_EDGES, device=pose.device)
    bone = lambda p: norm(p[:, :, edges[:, 0]] - p[:, :, edges[:, 1]], dim=-1)  # noqa: E731
    terms['bone'] = masked_mean((bone(pose) - bone(gt)).abs(), valid)
    if pose.shape[1] > 1:
        v_mask = valid[:, 1:] & valid[:, :-1]
        v, gv = torch.diff(rel, dim=1), torch.diff(gt_rel, dim=1)
        terms['relative_velocity'] = masked_mean(norm(v - gv, dim=-1), v_mask)
        terms['motion_amplitude'] = masked_mean((norm(v, dim=-1) - norm(gv, dim=-1)).abs(), v_mask)
    return sum(w[k] * t for k, t in terms.items()), {k: float(t) for k, t in terms.items()}
