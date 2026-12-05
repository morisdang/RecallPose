"""A-DC action classifier: autocorrelation of double-centred CSI + MLP.

Input is the packet-averaged CSI amplitude of one window, [B, 342, T] (antenna-major
channels, 3 x 114 subcarriers). For each antenna the T x 114 block is double-centred
(frame and subcarrier means removed), the per-channel autocorrelation at lags
1..L is computed, and its mean and standard deviation over channels feed an MLP.
A recording's posterior is the softmax of its window logits averaged over windows.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def double_center(series, num_antennas=3):
    B, C, T = series.shape
    blocks = series.reshape(B, num_antennas, C // num_antennas, T).transpose(-1, -2)   # [B,A,T,S]
    blocks = (blocks - blocks.mean(-2, keepdim=True) - blocks.mean(-1, keepdim=True)
              + blocks.mean((-2, -1), keepdim=True))
    return blocks.transpose(-1, -2).reshape(B, C, T)


def lag_correlation(series, lags):
    """Normalised autocorrelation at lags 1..lags of [B, C, T] complete windows."""
    T = series.shape[-1]
    series = series - series.mean(-1, keepdim=True)
    series = series / series.square().mean(-1, keepdim=True).sqrt().clamp_min(1e-6)
    n_fft = 1 << (2 * T - 1).bit_length()
    products = torch.fft.irfft(torch.fft.rfft(series, n=n_fft).abs().square(), n=n_fft)
    prefix = F.pad(series.square().cumsum(-1), (1, 0))
    k = torch.arange(1, lags + 1, device=series.device)
    left = prefix[..., T - k]
    right = (prefix[..., T:T + 1] - prefix[..., k]).clamp_min(0)
    return (products[..., k] / (left * right).clamp_min(1e-12).sqrt()).clamp(-1, 1)


class ADCClassifier(nn.Module):
    def __init__(self, lags=16, num_actions=27, hidden_dim=256, embed_dim=128, dropout=0.2, num_antennas=3,
                 double_center=True):
        super().__init__()
        self.lags, self.num_antennas = lags, num_antennas
        self.double_center = double_center      # False: plain ACF (appendix table "None")
        self.correlation_projection = nn.Sequential(
            nn.Linear(2 * lags, hidden_dim), nn.GELU(), nn.LayerNorm(hidden_dim), nn.Dropout(dropout),
            nn.Linear(hidden_dim, embed_dim), nn.GELU(), nn.LayerNorm(embed_dim), nn.Dropout(dropout),
        )
        self.classifier = nn.Linear(embed_dim, num_actions)

    def descriptor(self, series):
        series = series.float()
        if self.double_center:
            with torch.no_grad():
                series = double_center(series, self.num_antennas)
        corr = lag_correlation(series, self.lags)
        return torch.cat((corr.mean(1), corr.std(1, unbiased=False)), dim=-1)

    def forward(self, series):
        return self.classifier(self.correlation_projection(self.descriptor(series)))


@torch.no_grad()
def recording_posteriors(model, series, window=33, batch=1024, allowed=None):
    """series [N, 342, T] whole recordings -> posterior [N, 27] = softmax(mean window logits).

    ``allowed`` (action indices) restricts the posterior to an action protocol: the logits of
    the other actions are set to -1e4.
    """
    N, C, T = series.shape
    starts = range(0, T - window + 1, window)
    windows = torch.stack([series[:, :, s:s + window] for s in starts], 1).reshape(-1, C, window)
    logits = torch.cat([model(w) for w in windows.split(batch)]).reshape(N, len(starts), -1)
    logits = logits.mean(1)
    if allowed is not None:
        mask = torch.ones(logits.shape[-1], dtype=torch.bool, device=logits.device)
        mask[list(allowed)] = False
        logits = logits.masked_fill(mask, -1e4)
    return torch.softmax(logits, dim=-1)
