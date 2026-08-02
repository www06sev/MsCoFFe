"""
Shared primitives used by the MsCoFFe modules.

Kept self-contained so that `models.mscoffe` can be dropped into any
detection framework (DEIM / DEIMv2 / RT-DETR / Ultralytics) without
pulling framework-specific imports.
"""

import torch.nn as nn

__all__ = ['autopad', 'Conv']


def autopad(k, p=None, d=1):
    """Compute padding for 'same' spatial output."""
    if d > 1:
        k = d * (k - 1) + 1 if isinstance(k, int) else [d * (x - 1) + 1 for x in k]
    if p is None:
        p = k // 2 if isinstance(k, int) else [x // 2 for x in k]
    return p


class Conv(nn.Module):
    """Conv2d + BatchNorm2d + SiLU.

    Args:
        c1: input channels
        c2: output channels
        k : kernel size
        s : stride
        p : padding (auto when None)
        g : groups
        d : dilation
        act: True -> SiLU, nn.Module -> custom activation, False -> Identity
    """

    default_act = nn.SiLU()

    def __init__(self, c1, c2, k=1, s=1, p=None, g=1, d=1, act=True):
        super().__init__()
        self.conv = nn.Conv2d(c1, c2, k, s, autopad(k, p, d), groups=g, dilation=d, bias=False)
        self.bn = nn.BatchNorm2d(c2)
        self.act = self.default_act if act is True else act if isinstance(act, nn.Module) else nn.Identity()

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))

    def forward_fuse(self, x):
        """Forward for the BN-fused deployment path."""
        return self.act(self.conv(x))
