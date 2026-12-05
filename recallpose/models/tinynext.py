"""TinyNeXt-T feature encoder adapted to one CSI antenna image.

The building blocks come unchanged from the official TinyNeXt repository
(``tinynext_modules.py``). This wrapper changes the stem stride and the stage
transition strides so that a resized CSI image keeps enough resolution:

    [B, 1, 136, 32] -> [B, 192, 17, 4]
"""

import torch.nn as nn

from .tinynext_modules import ConvBNReLU, FormerBlock, MV2Block, SeBlock


class _StrideEmbed(nn.Sequential):
    """TinyNeXt Embed block with an explicit stride."""

    def __init__(self, in_channels, out_channels, stride):
        super().__init__(
            MV2Block(in_channel=in_channels, out_channel=out_channels,
                     stride=int(stride), expand_channel=out_channels)
        )


class TinyNeXtCSI(nn.Module):
    """Feature-only TinyNeXt-T for CSI (no classifier head)."""

    out_channels = 192

    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(
            ConvBNReLU(1, 16, kernel_size=3, stride=2),
            ConvBNReLU(16, 32, kernel_size=3, stride=1),
        )
        self.stage1 = nn.Sequential(*[
            MV2Block(in_channel=32, out_channel=32, stride=1, expand_channel=64)
            for _ in range(3)
        ])
        self.embed2 = _StrideEmbed(32, 64, stride=2)
        self.stage2 = nn.Sequential(*[
            MV2Block(in_channel=64, out_channel=64, stride=1, expand_channel=128)
            for _ in range(3)
        ])
        self.embed3 = _StrideEmbed(64, 96, stride=2)
        self.stage3 = nn.Sequential(*[FormerBlock(dim=96, mlp_ratio=2.0) for _ in range(6)])
        self.embed4 = _StrideEmbed(96, 192, stride=1)
        self.stage4 = nn.Sequential(*[
            SeBlock(in_chs=192, mlp_ratio=2.0, reduction=4) for _ in range(2)
        ])
        self.final_norm = nn.BatchNorm2d(self.out_channels)

    def forward(self, x):
        for block in (self.stem, self.stage1, self.embed2, self.stage2,
                      self.embed3, self.stage3, self.embed4, self.stage4):
            x = block(x)
        return self.final_norm(x)

    def reset_parameters(self):
        """Xavier-normal convolutions and linears, unit BatchNorm (training from scratch)."""
        for module in self.modules():
            if isinstance(module, (nn.Conv2d, nn.Linear)):
                nn.init.xavier_normal_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
