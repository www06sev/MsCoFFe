"""
MKP -- Multi-kernel Perception convolution.

Motivation
----------
Vehicles in UAV imagery span a wide range of apparent sizes within a single
frame (a few pixels near the horizon, tens of pixels below the camera).
A single receptive field is therefore a poor match for the deepest feature
map.  MKPConv stacks depth-wise kernels of increasing size (3 -> 5 -> 7)
interleaved with point-wise mixing, so the effective receptive field grows
progressively while the parameter cost stays close to a plain 3x3 conv.

Shape
-----
    in : [B, C, H, W]
    out: [B, C, H, W]   (identity mapping is preserved by the outer residual)
"""

import torch.nn as nn

from .common import Conv

__all__ = ['MKPConv']


class MKPConv(nn.Module):
    """Multi-kernel Perception convolution.

    Layout: DW3x3 -> PW1x1 -> DW5x5 -> PW1x1 -> DW7x7, plus an identity
    residual.  Odd-indexed layers are depth-wise (``groups=c``), even-indexed
    layers are point-wise ``Conv`` blocks that mix channels.

    Args:
        c1: input channels
        c2: output channels (defaults to ``c1``; must equal ``c1`` for the
            residual connection to be valid)

    Note:
        The ``*_aifhg`` submodule names are intentionally preserved so that
        checkpoints released with the paper load without key remapping.
    """

    def __init__(self, c1, c2=None, k=1, s=1, p=None, g=1, d=1, act=True):
        super().__init__()
        c2 = c2 if c2 is not None else c1
        self.conv1_aifhg = nn.Conv2d(c1, c2, 3, 1, 1, groups=min(c1, c2))
        self.conv2_aifhg = Conv(c2, c2, k=1, s=1)
        self.conv3_aifhg = nn.Conv2d(c2, c2, 5, 1, 2, groups=c2)
        self.conv4_aifhg = Conv(c2, c2, 1, 1)
        self.conv5_aifhg = nn.Conv2d(c2, c2, 7, 1, 3, groups=c2)

    def forward(self, x):
        x1 = self.conv1_aifhg(x)
        x2 = self.conv2_aifhg(x1)
        x3 = self.conv3_aifhg(x2)
        x4 = self.conv4_aifhg(x3)
        x5 = self.conv5_aifhg(x4)
        return x5 + x
