"""RecallPose target adapter around a frozen source pose estimator.

Per target window the adapter receives, from retrieval (``recallpose.retrieval``):

* ``teacher``   [B,T,J,3]  retrieved source pose (pelvis-relative), the pseudo-label,
* ``bank_root`` [B,T,3]    retrieved absolute pelvis track,
* ``retrieved_features`` [B,T,D] frozen-backbone features of the retrieved source clips,

The anchors are the frozen estimator's pelvis-relative pose and pelvis at the first
frame of the window.

Only the environment adapter and the two residual heads are trained.  The parameter
names match the released checkpoints (``target_adapter_best.pt``).
"""

import torch
import torch.nn as nn


def _mlp(in_dim, hidden, out_dim, dropout):
    head = nn.Sequential(nn.Linear(in_dim, hidden), nn.GELU(), nn.Dropout(dropout),
                         nn.Linear(hidden, out_dim))
    nn.init.zeros_(head[-1].weight)
    nn.init.zeros_(head[-1].bias)
    return head


class RecallPose(nn.Module):
    def __init__(self, backbone, feature_dim=128, hidden_dim=128, dropout=0.1,
                 environment_scale=0.1, pose_residual_max_m=0.5, root_residual_max_m=0.5,
                 teacher_input=True, root_teacher_input=True):
        super().__init__()
        self.backbone = backbone.eval().requires_grad_(False)
        self.environment_scale = environment_scale
        self.pose_residual_max_m = pose_residual_max_m
        self.root_residual_max_m = root_residual_max_m
        self.teacher_input = teacher_input            # ablation switches (Table "w/o teacher input")
        self.root_teacher_input = root_teacher_input

        # Environment adapter on the frozen temporal features H.
        self.pose_environment_adapter_norm = nn.LayerNorm(feature_dim)
        self.pose_environment_adapter = _mlp(feature_dim, hidden_dim, feature_dim, dropout)
        # Pose residual head: [LN(H~), 10 * (teacher - anchor)] -> per-joint correction.
        self.pose_motion_residual_norm = nn.LayerNorm(feature_dim)
        self.pose_motion_residual_head = _mlp(feature_dim + 3 * teacher_input, hidden_dim, 3, dropout)
        # Root residual head: [mean_J H~, retrieved features, frozen root motion, teacher root motion].
        root_in = 2 * feature_dim + 6
        self.root_motion_residual_norm = nn.LayerNorm(root_in)
        self.root_motion_residual_head = _mlp(root_in, hidden_dim, 3, dropout)
        # 1 = use the adapter, 0 = output the frozen estimator (kept when it wins model selection).
        self.register_buffer('target_prompt_scale', torch.tensor(1.0))

    # -- checkpoint helpers -------------------------------------------------
    def adapter_state_dict(self):
        return {k: v.detach().cpu() for k, v in self.state_dict().items()
                if not k.startswith('backbone.')}

    def load_adapter_state_dict(self, state):
        missing, unexpected = self.load_state_dict(state, strict=False)
        missing = [k for k in missing if not k.startswith('backbone.')]
        if missing or unexpected:
            raise ValueError(f'adapter mismatch: missing={missing} unexpected={unexpected}')

    def train(self, mode=True):
        super().train(mode)
        self.backbone.eval()   # frozen estimator: no dropout, fixed BatchNorm statistics
        return self

    # -- forward ------------------------------------------------------------
    def adapt_features(self, state):
        h = state.temporal_features
        h = h + self.environment_scale * torch.tanh(
            self.pose_environment_adapter(self.pose_environment_adapter_norm(h)))
        return h * state.valid_time_mask[:, :, None, None].to(h.dtype)

    def forward(self, csi, lengths, teacher, bank_root, retrieved_features, state=None):
        """Return pelvis-relative pose, absolute root and the terms used by the loss.

        ``state``: the frozen backbone's :class:`PoseState` of ``csi`` when the caller already computed it.
        """
        with torch.no_grad():
            if state is None:
                state = self.backbone.encode(csi, lengths)
            frozen = self.backbone.decode_relative(state)
        pose_anchor, root_anchor = frozen[:, 0], state.root[:, 0]
        valid = state.valid_time_mask[:, :, None].to(state.temporal_features.dtype)   # [B,T,1]
        scale = self.target_prompt_scale.to(valid.dtype)
        h = self.adapt_features(state)

        # Base pose: window mean of the frozen pelvis-relative prediction.
        frozen_relative = frozen * valid[..., None]
        base = (frozen_relative * valid[..., None]).sum(1, keepdim=True) / valid.sum(1, keepdim=True)[..., None].clamp_min(1.0)

        teacher = (teacher - teacher[..., :1, :]) * valid[..., None]
        head_in = self.pose_motion_residual_norm(h)
        if self.teacher_input:   # teacher motion in decimetres, on the scale of the LN features
            head_in = torch.cat((head_in, (teacher - pose_anchor[:, None]) * 10.0), dim=-1)
        refinement = self.pose_residual_max_m * torch.tanh(self.pose_motion_residual_head(head_in))
        refinement = (refinement - refinement[:, :, :1]) * scale * valid[..., None]
        relative = (base.expand_as(frozen_relative) + refinement) * valid[..., None]
        relative = relative - relative[:, :, :1]

        frozen_root = state.root * valid
        anchor = root_anchor[:, None]
        base_displacement = frozen_root - anchor
        teacher_displacement = (bank_root - anchor) * valid
        root_in = torch.cat((
            h.mean(dim=2), retrieved_features, base_displacement,
            teacher_displacement if self.root_teacher_input else torch.zeros_like(teacher_displacement),
        ), dim=-1)
        root_residual = self.root_residual_max_m * torch.tanh(
            self.root_motion_residual_head(self.root_motion_residual_norm(root_in)))
        root_motion = (base_displacement + root_residual * scale * valid) * valid
        root = (anchor + root_motion) * valid
        return {
            'relative': relative, 'root': root, 'pose': relative + root.unsqueeze(2),
            'root_motion': root_motion, 'teacher_root_motion': teacher_displacement,
            'teacher_relative': teacher, 'valid': state.valid_time_mask,
            'pose_anchor': pose_anchor, 'frozen_relative': frozen_relative, 'frozen_root': frozen_root,
        }
