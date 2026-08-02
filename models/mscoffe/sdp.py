"""
SDP -- Spatial Dependency Perception fusion.

Motivation
----------
Top-down feature fusion in an FPN is usually a plain add/concat after
up-sampling, which ignores *where* the coarse level actually carries reliable
evidence.  SDPFusion instead treats fusion as local cross-attention: the
fine-resolution feature provides queries, the (up-sampled) coarse feature
provides keys/values, and attention is computed inside non-overlapping
``patch x patch`` windows.  This keeps the cost linear in H*W while letting
each fine-level position pick up the coarse-level context it needs.

    q = Conv1x1(x_low),  k = v = Conv1x1(x_high)
    A = softmax( q^T k / sqrt(d) )        per patch
    out = reshape(A v) + x_low            (residual on the un-padded input)

Padding
-------
``rearrange`` requires H and W to be exact multiples of ``patch``.  Multi-scale
training breaks that, so the inputs are padded up to the next multiple and the
attention output is cropped back. ``pad_mode`` selects the padding used:

    'replicate' -- edge replication (DEIM / DEIMv2 / RT-DETRv2 experiments)
    'zeros'     -- zero padding      (Ultralytics YOLO26 / RT-DETR-L experiments)

Both are numerically identical whenever H and W are already divisible by
``patch`` (the case at the default 640x640 input); the flag exists so that the
released checkpoints of either framework reproduce bit-for-bit.

Shape
-----
    in : x_low [B, C1, H, W], x_high [B, C1, H, W]  (same spatial size)
    out: [B, inter_dim, H, W]
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

from .common import Conv

__all__ = ['SDPFusion']


class SDPFusion(nn.Module):
    """Spatial Dependency Perception fusion of a fine and a coarse feature map.

    Args:
        c1: channels of both inputs
        c2: nominal output channels (kept for framework parsers; the effective
            output width is ``inter_dim``)
        patch: attention window size
        inter_dim: internal/query-key width (defaults to ``c1``)
        pad_mode: 'replicate' or 'zeros', see module docstring
    """

    def __init__(self, c1, c2, patch=8, inter_dim=None, pad_mode='replicate'):
        super().__init__()
        assert pad_mode in ('replicate', 'zeros'), f'unsupported pad_mode: {pad_mode}'
        self.dim = c1
        self.inter_dim = inter_dim if inter_dim is not None else c1
        self.pad_mode = pad_mode
        self.conv_q = nn.Sequential(
            nn.Conv2d(c1, self.inter_dim, 1, padding=0, bias=False),
            nn.GroupNorm(32, self.inter_dim)
        )
        self.conv_k = nn.Sequential(
            nn.Conv2d(c1, self.inter_dim, 1, padding=0, bias=False),
            nn.GroupNorm(32, self.inter_dim)
        )
        self.softmax = nn.Softmax(dim=-1)
        self.patch_size = (patch, patch) if patch is not None else (8, 8)
        self.conv1x1 = Conv(self.dim, self.inter_dim, 1)

    def _pad(self, t, pad_h, pad_w):
        if pad_h == 0 and pad_w == 0:
            return t
        if self.pad_mode == 'replicate':
            return F.pad(t, (0, pad_w, 0, pad_h), mode='replicate')
        return F.pad(t, (0, pad_w, 0, pad_h))

    def forward(self, x, x_high=None):
        """Accepts either ``forward([x_low, x_high])`` (Ultralytics packs the
        inputs of a multi-input layer into a list) or ``forward(x_low, x_high)``."""
        if x_high is None:
            x_low, x_high = x[0], x[1]
        else:
            x_low = x

        _, _, h_, w_ = x_low.size()
        p1, p2 = self.patch_size

        # Align to the patch grid; multi-scale training can yield non-divisible H/W.
        pad_h = (-h_) % p1
        pad_w = (-w_) % p2
        x_low_pad = self._pad(x_low, pad_h, pad_w)
        x_high_pad = self._pad(x_high, pad_h, pad_w)
        h_pad, w_pad = x_low_pad.shape[-2], x_low_pad.shape[-1]

        q = rearrange(self.conv_q(x_low_pad), 'b c (h p1) (w p2) -> (b h w) c (p1 p2)',
                      p1=p1, p2=p2)
        q = q.transpose(1, 2)
        k = rearrange(self.conv_k(x_high_pad), 'b c (h p1) (w p2) -> (b h w) c (p1 p2)',
                      p1=p1, p2=p2)
        attn = torch.matmul(q, k)
        attn = attn / np.power(self.inter_dim, 0.5)
        attn = self.softmax(attn)
        v = k.transpose(1, 2)
        output = torch.matmul(attn, v)
        output = rearrange(output.transpose(1, 2).contiguous(),
                           '(b h w) c (p1 p2) -> b c (h p1) (w p2)',
                           p1=p1, p2=p2,
                           h=h_pad // p1, w=w_pad // p2)

        # Crop the padding away, then add the residual on the un-padded input.
        output = output[..., :h_, :w_]
        if self.dim != self.inter_dim:
            x_low = self.conv1x1(x_low)
        return output + x_low
