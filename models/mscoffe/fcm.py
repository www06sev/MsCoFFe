"""
FCM -- Feature Complementary Mapping.

Motivation
----------
Small objects are easily washed out when a deep feature map is refined by a
single homogeneous branch.  FCM splits the channels asymmetrically
(3/4 "context" + 1/4 "detail"), refines the context branch with a deeper
3x3-3x3-1x1 stack and the detail branch with a cheap 1x1 projection, and then
lets the two branches gate each other:

    out = SpatialGate(detail) * context + ChannelGate(context) * detail

The cross-gating is the point: spatial evidence from the shallow branch tells
the deep branch *where* to respond, while channel statistics from the deep
branch tell the shallow branch *what* to keep.

Shape
-----
    in : [B, C1, H, W]
    out: [B, C2, H, W]   (C2 defaults to C1)
"""

import torch
import torch.nn as nn

from .common import Conv

__all__ = ['FCM']


class ChannelGate(nn.Module):
    """Depth-wise conv -> global average pool -> sigmoid, giving [B, C, 1, 1]."""

    def __init__(self, dim):
        super().__init__()
        self.dwconv = nn.Conv2d(dim, dim, 3, 1, 1, groups=dim)
        self.Apt = nn.AdaptiveAvgPool2d(1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x2 = self.dwconv(x)
        x5 = self.Apt(x2)
        return self.sigmoid(x5)


class SpatialGate(nn.Module):
    """1x1 conv -> BN -> sigmoid, giving a single-channel map [B, 1, H, W]."""

    def __init__(self, dim):
        super().__init__()
        self.conv1 = nn.Conv2d(dim, 1, 1, 1)
        self.bn = nn.BatchNorm2d(1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x1 = self.conv1(x)
        x5 = self.bn(x1)
        return self.sigmoid(x5)


class FCM(nn.Module):
    """Feature Cross-fusion Module.

    Args:
        c1: input channels
        c2: output channels (defaults to ``c1``)

    Note:
        The ``*_aifhg`` submodule names are intentionally preserved so that
        checkpoints released with the paper load without key remapping.
    """

    def __init__(self, c1, c2=None):
        super().__init__()
        c2 = c2 if c2 is not None else c1
        dim = c1
        self.one = dim - dim // 4          # context branch channels
        self.two = dim // 4                # detail branch channels
        self.conv1_aifhg = Conv(dim - dim // 4, dim - dim // 4, 3, 1, 1)
        self.conv12_aifhg = Conv(dim - dim // 4, dim - dim // 4, 3, 1, 1)
        self.conv123_aifhg = Conv(dim - dim // 4, c2, 1, 1)
        self.conv2_aifhg = Conv(dim // 4, c2, 1, 1)
        self.spatial_aifhg = SpatialGate(c2)
        self.channel_aifhg = ChannelGate(c2)

    def forward(self, x):
        x1, x2 = torch.split(x, [self.one, self.two], dim=1)
        x3 = self.conv1_aifhg(x1)          # context branch
        x3 = self.conv12_aifhg(x3)
        x3 = self.conv123_aifhg(x3)
        x4 = self.conv2_aifhg(x2)          # detail branch
        x33 = self.spatial_aifhg(x4) * x3  # detail -> where
        x44 = self.channel_aifhg(x3) * x4  # context -> what
        return x33 + x44
