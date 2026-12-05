"""RecallPose adapter on the native features of another backbone (same equations as recallpose/models/recallpose.py).

The relative pose is the window mean of the backbone's frozen relative pose plus a bounded residual from the
environment-adapted native feature and the teacher motion; the root is the frozen root plus a bounded residual
from the feature, the retrieved source-feature memory and the frozen/teacher root displacements.
"""

import torch
import torch.nn.functional as F
from torch import nn

from recallpose.models.pose_net import SKELETON_EDGES


def _head(cin, hidden, cout, dropout):
    net = nn.Sequential(nn.Linear(cin, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, cout))
    nn.init.zeros_(net[-1].weight)
    nn.init.zeros_(net[-1].bias)
    return net


class BackboneAdapter(nn.Module):
    def __init__(self, dim, layout, hidden=128, dropout=0.1):
        super().__init__()
        self.dim, self.layout = dim, layout
        self.environment_norm = nn.LayerNorm(dim)
        self.environment = _head(dim, hidden, dim, dropout)
        self.pose_norm = nn.LayerNorm(dim)
        self.pose_head = _head(dim + 3, hidden, 3, dropout)
        self.root_norm = nn.LayerNorm(2 * dim + 6)
        self.root_head = _head(2 * dim + 6, hidden, 3, dropout)

    def pooled(self, feature):
        if self.layout == 'global':
            return feature.unsqueeze(-2).expand(*feature.shape[:-1], 17, self.dim)
        if self.layout == 'joint_slots':
            return feature.mean(-2)
        return feature

    def forward(self, native, frozen, memory, pose_anchor, root_anchor, teacher_relative, teacher_root, valid):
        """native [B,T,...]; frozen [B,T,17,3] absolute; memory [B,T,17,D] (per-joint view); anchors from the window's first
        frozen frame; valid [B,T] bool. Returns relative pose, root and absolute pose."""
        adapted = native + 0.1 * torch.tanh(self.environment(self.environment_norm(native)))
        feature = self.pooled(adapted) * valid[:, :, None, None]
        teacher_motion = (teacher_relative - pose_anchor[:, None]).detach() * 10.0
        delta = 0.5 * torch.tanh(self.pose_head(torch.cat((self.pose_norm(feature), teacher_motion), -1)))
        delta = delta - delta[:, :, :1]
        vm = valid[:, :, None, None].to(frozen.dtype)
        base = frozen - frozen[:, :, :1]
        base = ((base * vm).sum(1, keepdim=True) / vm.sum(1, keepdim=True).clamp_min(1.0)).expand_as(base)
        relative = base + delta
        relative = (relative - relative[:, :, :1]) * vm
        condition = torch.cat((feature.mean(2), memory.detach().mean(2),
                               (frozen[:, :, 0] - root_anchor[:, None]).detach(),
                               (teacher_root - root_anchor[:, None]).detach()), -1)
        root = (frozen[:, :, 0] + 0.5 * torch.tanh(self.root_head(self.root_norm(condition)))) * valid[:, :, None]
        return relative, root, relative + root[:, :, None]


def adapter_loss(relative, root, teacher_relative, teacher_root, pose_anchor, valid, bone_weight=0.05):
    """L1 to the pose teacher + Smooth-L1 to the root teacher + Smooth-L1 bone lengths against the anchor pose."""
    vf = valid.float()
    per_frame = (relative - teacher_relative.detach()).abs().mean((-1, -2))
    pose = ((per_frame * vf).sum(1) / vf.sum(1).clamp_min(1)).mean()
    w = vf[:, :, None].expand_as(root)
    root_loss = (F.smooth_l1_loss(root, teacher_root.detach(), reduction='none') * w).sum() / w.sum().clamp_min(1)
    pred = torch.stack([(relative[:, :, c] - relative[:, :, p]).norm(dim=-1) for p, c in SKELETON_EDGES], -1)
    target = torch.stack([(pose_anchor[:, c] - pose_anchor[:, p]).norm(dim=-1) for p, c in SKELETON_EDGES], -1)
    bone = F.smooth_l1_loss(pred, target[:, None].expand_as(pred), reduction='none')
    w = vf[:, :, None].expand_as(bone)
    return pose + root_loss + bone_weight * (bone * w).sum() / w.sum().clamp_min(1)
