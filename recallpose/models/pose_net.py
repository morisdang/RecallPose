"""Source pose estimator: TinyNeXt CSI encoder + GraFormer + dual-path transformer + root localizer.

Input CSI amplitude is ``[B, T, A=3, S=114, P=10, 1]`` (antennas, subcarriers, packets).
``encode`` returns a :class:`PoseState`; ``decode_relative`` turns temporal features
(frozen or adapted) into pelvis-relative joints. The absolute pelvis comes from the
root localizer, which reads amplitude only.
"""

from dataclasses import dataclass

import torch
import torch.nn as nn
from torchvision.transforms import Resize

from .graformer import GraFormer, adj_mx_from_edges
from .tinynext import TinyNeXtCSI

# MM-Fi 17-joint (H36M order) skeleton; joint 0 is the pelvis.
SKELETON_EDGES = (
    (0, 1), (1, 2), (2, 3), (0, 4), (4, 5), (5, 6), (0, 7), (7, 8), (8, 9), (9, 10),
    (8, 11), (11, 12), (12, 13), (8, 14), (14, 15), (15, 16),
)


@dataclass
class PoseState:
    joint_features: torch.Tensor   # [B,T,J,256] per-frame joint features
    frame_pose: torch.Tensor       # [B,T,J,3] per-frame GraFormer pose
    frame_relative: torch.Tensor   # [B,T,J,3] frame_pose minus its pelvis
    temporal_features: torch.Tensor  # [B,T,J,D] H after the dual-path transformer
    root: torch.Tensor             # [B,T,3] absolute pelvis
    valid_time_mask: torch.Tensor  # [B,T] bool


class AntTimeAggregator(nn.Module):
    """Attention pooling over the packet axis, then over antennas (``attn2``)."""

    def __init__(self, C=192, A=3, W=4, out_dim=256):
        super().__init__()
        self.A, self.W = A, W
        self.proj = nn.Conv2d(C, out_dim, kernel_size=1, bias=False)
        self.ln = nn.LayerNorm(out_dim)
        self.time_score = nn.Conv3d(1, 1, kernel_size=(1, 1, 1), bias=True)
        self.ant_score = nn.Conv3d(1, 1, kernel_size=(1, 1, 1), bias=True)

    def forward(self, x):  # [B,C,J,A*W]
        B, _, J, L = x.shape
        assert L == self.A * self.W
        x = self.proj(x)
        x = x.view(B, x.size(1), J, self.A, self.W)
        w_t = torch.softmax(self.time_score(x.mean(dim=1, keepdim=True)), dim=-1)
        x_t = (x * w_t).sum(dim=-1)                                    # [B,D,J,A]
        w_a = self.ant_score(x_t.mean(dim=1, keepdim=True).unsqueeze(-1))
        w_a = torch.softmax(w_a.squeeze(-1), dim=-1)
        return self.ln((x_t * w_a).sum(dim=-1).permute(0, 2, 1))       # [B,J,D]


class HeatmapCNN(nn.Module):
    def __init__(self, embed_dim=256):
        super().__init__()
        layers, chans = [], (1, 32, 64, 128, 256)
        for cin, cout in zip(chans[:-1], chans[1:]):
            layers += [nn.Conv2d(cin, cout, 3, stride=2, padding=1), nn.BatchNorm2d(cout), nn.ReLU()]
        self.encoder = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool2d((2, 2))
        self.projection = nn.Sequential(
            nn.Flatten(), nn.Linear(256 * 4, embed_dim), nn.ReLU(), nn.Dropout(0.1))

    def forward(self, heatmap):
        return self.projection(self.pool(self.encoder(heatmap)))


class LearnedPhaseExtractor(nn.Module):
    """Amplitude -> learned phase -> AoA-ToF heatmap with mean 1 over its bins."""

    def __init__(self, num_receivers=3, num_packets=3, num_subcarriers=114,
                 num_aoa_bins=90, num_tof_bins=64, antenna_spacing=0.025,
                 subcarrier_spacing=312.5e3, center_frequency=5.8e9):
        super().__init__()
        self.num_aoa_bins, self.num_tof_bins = num_aoa_bins, num_tof_bins
        channels = num_receivers * num_packets
        self.phase_estimator = nn.Sequential(
            nn.Conv2d(channels, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.Conv2d(64, channels, 3, padding=1), nn.Tanh(),
        )
        wavelength = 3e8 / center_frequency
        angles = torch.linspace(-torch.pi / 2, torch.pi / 2, num_aoa_bins)
        shifts = 2 * torch.pi * antenna_spacing * torch.sin(angles) / wavelength
        steering = torch.exp(1j * torch.outer(torch.arange(num_receivers).float(), shifts))
        self.register_buffer('steering_vectors', torch.view_as_real(steering))
        max_delay = num_subcarriers / (subcarrier_spacing * num_subcarriers)
        self.register_buffer('tof_delays', torch.linspace(0, max_delay, num_tof_bins))

    def forward(self, amplitude):  # [N, W, RX, packets, S]
        N, W, R, P, S = amplitude.shape
        phase = self.phase_estimator(amplitude.permute(0, 2, 3, 4, 1).reshape(N, R * P, S, W))
        phase = phase.permute(0, 3, 1, 2).reshape(N, W, R, P, S)
        receiver_csi = (amplitude * torch.exp(1j * phase * torch.pi)).mean(dim=3)
        receiver_csi = receiver_csi.permute(0, 1, 3, 2).reshape(N * W, S, R)
        aoa = torch.matmul(receiver_csi, torch.view_as_complex(self.steering_vectors).conj())
        aoa = aoa.reshape(N, W, S, self.num_aoa_bins).permute(0, 1, 3, 2)
        pad = self.num_tof_bins - S
        aoa = nn.functional.pad(aoa, (0, pad)) if pad > 0 else aoa[..., :self.num_tof_bins]
        heatmap = torch.fft.ifft(aoa, dim=-1).abs().square().mean(dim=1)
        # Mean 1 over the AoA x ToF bins. A heatmap summing to 1 has values near 1/(bins) and a variance far
        # below the BatchNorm eps of the first HeatmapCNN layer, which then flattens the input and makes the
        # predicted root nearly constant.
        heatmap = heatmap / heatmap.mean(dim=(-2, -1), keepdim=True).clamp_min(1e-8)
        return heatmap.unsqueeze(1)


class RootLocalizer(nn.Module):
    """Absolute pelvis per frame from a causal window of ``context_frames`` CSI frames."""

    def __init__(self, num_receivers=3, num_packets=3, num_subcarriers=114,
                 context_frames=5, feature_dim=256, hidden_dim=512,
                 num_aoa_bins=90, num_tof_bins=64, window_batch_size=32):
        super().__init__()
        self.num_receivers, self.num_packets = num_receivers, num_packets
        self.context_frames, self.window_batch_size = context_frames, window_batch_size
        self.extractor = LearnedPhaseExtractor(
            num_receivers, num_packets, num_subcarriers, num_aoa_bins, num_tof_bins)
        self.heatmap_cnn = HeatmapCNN(feature_dim)
        self.mlp = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(), nn.Dropout(0.1))
        self.xy_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2), nn.ReLU(), nn.Linear(hidden_dim // 2, 2))
        self.z_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 4), nn.ReLU(), nn.Linear(hidden_dim // 4, 1))
        # Training-set pelvis statistics; used only as the value of padded frames.
        self.register_buffer('root_mean', torch.zeros(3))
        self.register_buffer('root_std', torch.ones(3))

    def context_windows(self, amplitude):
        """[B,T,RX,S,packets] -> normalized causal contexts [B*T, context, RX, packets, S] (clamped at frame 0)."""
        B, T, R, S, _ = amplitude.shape
        amplitude = torch.nan_to_num(amplitude).float()
        offsets = torch.arange(1 - self.context_frames, 1, device=amplitude.device)
        idx = (torch.arange(T, device=amplitude.device)[:, None] + offsets[None]).clamp_min(0)
        windows = amplitude[:, idx][..., :self.num_packets].permute(0, 1, 2, 3, 5, 4)
        windows = windows.reshape(B * T, self.context_frames, R, self.num_packets, S)
        mean = windows.mean(dim=(1, 2, 3, 4), keepdim=True)
        std = windows.std(dim=(1, 2, 3, 4), keepdim=True, unbiased=False).clamp_min(1e-8)
        return ((windows - mean) / std).clamp(-10.0, 10.0)

    def predict_windows(self, windows):
        """Normalized contexts [N, ...] -> pelvis [N,3]."""
        outputs = []
        for start in range(0, windows.shape[0], self.window_batch_size):
            feats = self.mlp(self.heatmap_cnn(self.extractor(windows[start:start + self.window_batch_size])))
            outputs.append(torch.cat((self.xy_head(feats), self.z_head(feats)), dim=-1))
        return torch.cat(outputs)

    def forward(self, amplitude, lengths=None):  # [B,T,RX,S,packets]
        B, T = amplitude.shape[:2]
        root = self.predict_windows(self.context_windows(amplitude)).reshape(B, T, 3)
        if lengths is not None:
            pad = (torch.arange(T)[None] >= torch.as_tensor(lengths).cpu()[:, None]).to(root.device)
            root = torch.where(pad.unsqueeze(-1), self.root_mean.view(1, 1, 3), root)
        return root


class PoseNet(nn.Module):
    """Frozen source estimator used by RecallPose (17 joints, MM-Fi CSI)."""

    def __init__(self, num_keypoints=17, num_ant=3, num_subcarriers=114, csi_window_size=10,
                 graformer_layers=4, temporal_embed_dim=128, temporal_num_heads=4,
                 temporal_spatial_layers=1, temporal_layers=2, temporal_dropout=0.1,
                 temporal_residual_scale=0.15, max_sequence_length=33,
                 root_context_frames=5, root_num_packets=3, root_feature_dim=256,
                 root_hidden_dim=512, root_num_aoa_bins=90, root_num_tof_bins=64,
                 root_window_batch_size=32):
        super().__init__()
        self.num_keypoints, self.num_ant = num_keypoints, num_ant
        self.num_subcarriers, self.csi_window_size = num_subcarriers, csi_window_size
        self.gnn_in_dim, self.temporal_embed_dim = 256, temporal_embed_dim
        self.max_sequence_length = max_sequence_length
        self.temporal_residual_scale = temporal_residual_scale

        self.csi_encoder = TinyNeXtCSI()
        self.bn2 = nn.BatchNorm2d(TinyNeXtCSI.out_channels)
        self.agg = AntTimeAggregator(C=TinyNeXtCSI.out_channels, A=num_ant, W=4, out_dim=256)
        adj = adj_mx_from_edges(num_pts=num_keypoints,
                                edges=torch.tensor(SKELETON_EDGES, dtype=torch.long), sparse=False)
        self.graformer = GraFormer(adj=adj, in_feat=256, hid_dim=128, out_dim=3,
                                   num_layers=graformer_layers, n_head=4, dropout=0.1,
                                   n_pts=num_keypoints)

        self.temporal_input = nn.Sequential(
            nn.LayerNorm(256 + 3), nn.Linear(256 + 3, temporal_embed_dim), nn.GELU())
        self.joint_embedding = nn.Parameter(torch.zeros(1, num_keypoints, temporal_embed_dim))
        self.temporal_position_embedding = nn.Parameter(
            torch.zeros(1, max_sequence_length, temporal_embed_dim))

        def encoder(n):
            layer = nn.TransformerEncoderLayer(
                d_model=temporal_embed_dim, nhead=temporal_num_heads,
                dim_feedforward=2 * temporal_embed_dim, dropout=temporal_dropout,
                activation='gelu', batch_first=True, norm_first=True)
            return nn.TransformerEncoder(layer, num_layers=n, enable_nested_tensor=False)

        self.spatial_transformer = encoder(temporal_spatial_layers)
        self.temporal_transformer = encoder(temporal_layers)
        self.temporal_norm = nn.LayerNorm(temporal_embed_dim)
        self.relative_residual_head = nn.Linear(temporal_embed_dim, 3)
        nn.init.zeros_(self.relative_residual_head.weight)
        nn.init.zeros_(self.relative_residual_head.bias)
        nn.init.trunc_normal_(self.joint_embedding, std=0.02)
        nn.init.trunc_normal_(self.temporal_position_embedding, std=0.02)

        self.root_localizer = RootLocalizer(
            num_receivers=num_ant, num_packets=root_num_packets,
            num_subcarriers=num_subcarriers, context_frames=root_context_frames,
            feature_dim=root_feature_dim, hidden_dim=root_hidden_dim,
            num_aoa_bins=root_num_aoa_bins, num_tof_bins=root_num_tof_bins,
            window_batch_size=root_window_batch_size)

    def encode_frames(self, x):
        """[N,A,S,P,1] -> per-joint features [N,J,256]. Each antenna image is resized to 136x32."""
        x = x.permute(0, 4, 1, 2, 3).contiguous()
        resize = Resize([136, 32])
        encoded = torch.cat([self.csi_encoder(resize(x[:, :, a])) for a in range(self.num_ant)], dim=3)
        return self.agg(self.bn2(encoded))

    def encode(self, x, lengths=None):
        B, T = x.shape[:2]
        if T > self.max_sequence_length:
            raise ValueError(f'sequence length {T} > {self.max_sequence_length}')
        valid = torch.ones((B, T), dtype=torch.bool, device=x.device)
        if lengths is not None:
            valid = torch.arange(T, device=x.device)[None] < torch.as_tensor(lengths, device=x.device)[:, None]
        frame_features = self.encode_frames(x.reshape(B * T, *x.shape[2:]))
        joint_features = frame_features.reshape(B, T, self.num_keypoints, self.gnn_in_dim)
        frame_pose = self.graformer(frame_features).reshape(B, T, self.num_keypoints, 3)
        frame_relative = frame_pose - frame_pose[:, :, :1]

        tokens = self.temporal_input(torch.cat((joint_features, frame_relative), dim=-1))
        tokens = tokens + self.joint_embedding.unsqueeze(1)
        tokens = tokens + self.temporal_position_embedding[:, :T].unsqueeze(2)
        D, J = self.temporal_embed_dim, self.num_keypoints
        tokens = self.spatial_transformer(tokens.reshape(B * T, J, D))
        tokens = tokens.reshape(B, T, J, D).permute(0, 2, 1, 3).reshape(B * J, T, D)
        padding_mask = None
        if lengths is not None:
            padding_mask = (torch.arange(T)[None] >= torch.as_tensor(lengths).cpu()[:, None])
            padding_mask = padding_mask.to(tokens.device).repeat_interleave(J, dim=0)
        tokens = self.temporal_norm(self.temporal_transformer(tokens, src_key_padding_mask=padding_mask))
        temporal_features = tokens.reshape(B, J, T, D).permute(0, 2, 1, 3)

        root = self.root_localizer(x[..., 0], lengths)
        return PoseState(joint_features, frame_pose, frame_relative, temporal_features, root, valid)

    def decode_relative(self, state, temporal_features=None):
        """Pelvis-relative pose = frame pose + bounded residual decoded from H."""
        h = state.temporal_features if temporal_features is None else temporal_features
        delta = self.temporal_residual_scale * torch.tanh(self.relative_residual_head(h))
        delta = (delta - delta[:, :, :1]) * state.valid_time_mask[:, :, None, None]
        refined = state.frame_relative + delta
        return refined - refined[:, :, :1]

    def forward(self, x, lengths=None):
        """Absolute pose [B,T,J,3] and the state it was decoded from."""
        state = self.encode(x, lengths)
        return self.decode_relative(state) + state.root.unsqueeze(2), state

    def reset_parameters(self):
        self.csi_encoder.reset_parameters()


def load_source_model(path, device='cpu', **kwargs):
    """Build :class:`PoseNet` and load a source checkpoint strictly."""
    model = PoseNet(**kwargs)
    state = torch.load(path, map_location='cpu', weights_only=False)
    if isinstance(state, dict) and 'model_state_dict' in state:
        state = state['model_state_dict']
    state = {k.removeprefix('module.').removeprefix('backbone.'): v for k, v in state.items()}
    model.load_state_dict(state, strict=True)
    return model.to(device).eval()
