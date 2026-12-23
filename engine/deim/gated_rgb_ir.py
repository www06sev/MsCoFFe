"""Reference forward implementation of the paper's channel-gated RGB residual."""

import torch
from torch import nn

from ..core import register
from .deim_dual_stream import DualStreamDEIM


@register()
class GatedRGBIRDEIM(DualStreamDEIM):
    def __init__(self, backbone, encoder, decoder, backbone_rgb=None, fusion_channels=None):
        super().__init__(backbone, encoder, decoder, backbone_rgb, fusion_channels)
        self.channel_gates = nn.ModuleList()
        for channels in self.fusion_channels:
            hidden = max(1, channels // 16)
            self.channel_gates.append(nn.Sequential(
                nn.AdaptiveAvgPool2d(1),
                nn.Conv2d(2 * channels, hidden, kernel_size=1),
                nn.ReLU(),
                nn.Conv2d(hidden, channels, kernel_size=1),
            ))

    def _fuse_level(self, level, ir, rgb):
        gate = self.channel_gates[level](torch.cat((ir, rgb), dim=1))
        return ir + (1.0 + 0.5 * torch.tanh(gate)) * self.zero_convs[level](rgb)
