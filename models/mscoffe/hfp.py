"""
HFP -- High-Frequency Perception module.

Motivation
----------
The silhouette of a small vehicle lives almost entirely in the high-frequency
part of the spectrum, which is exactly what repeated down-sampling destroys.
HFP applies a 2-D DCT, zeroes the low-frequency quadrant (the top-left
``ratio`` fraction of the coefficient grid), transforms back, and uses the
resulting high-pass response as a multiplicative attention map -- once
spatially and once channel-wise.  The two responses are summed and projected
by 3x3 conv + GroupNorm.

    x_hf   = IDCT( DCT(x) * M )            with M[:h*r, :w*r] = 0
    out    = GN( Conv3x3( x * x_hf_spatial + x * sigma(chan(x_hf)) ) )

Numerical note
--------------
``torch_dct`` builds on ``torch.fft``, and cuFFT only supports power-of-two
sizes in fp16.  The DCT round-trip is therefore always executed with autocast
disabled and inputs cast to fp32; the result is cast back to the incoming
dtype so the module is safe inside an AMP training loop.

Shape
-----
    in : [B, C1, H, W]
    out: [B, C2, H, W]   (C2 defaults to C1; any H/W is supported)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch_dct as DCT

__all__ = ['HFP', 'DctSpatialInteraction', 'DctChannelInteraction']


def _high_pass_mask(h, w, ratio):
    """Binary DCT mask that suppresses the low-frequency top-left quadrant."""
    h0 = int(h * ratio[0])
    w0 = int(w * ratio[1])
    weight = torch.ones((h, w), requires_grad=False)
    weight[:h0, :w0] = 0
    return weight


class DctSpatialInteraction(nn.Module):
    """Spatial high-frequency gate.

    Args:
        in_channels: channel count of the input
        ratio: fraction of the DCT grid (h, w) treated as low frequency
        isdct: when False, falls back to a plain 1x1 spatial attention
            (useful for ablating the frequency-domain design itself)
    """

    def __init__(self, in_channels, ratio=(0.25, 0.25), isdct=True):
        super().__init__()
        self.ratio = ratio if ratio is not None else (0.25, 0.25)
        self.isdct = isdct
        if not self.isdct:
            self.spatial1x1 = nn.Sequential(
                nn.Conv2d(in_channels, 1, kernel_size=1, bias=False)
            )

    def forward(self, x):
        _, _, h0, w0 = x.size()
        if not self.isdct:
            return x * torch.sigmoid(self.spatial1x1(x))
        # cuFFT only supports power-of-two sizes in fp16 -> force fp32 for the DCT.
        with torch.amp.autocast(device_type='cuda', enabled=False):
            x_fp32 = x.float()
            idct = DCT.dct_2d(x_fp32, norm='ortho')
            weight = _high_pass_mask(h0, w0, self.ratio).to(x.device)
            weight = weight.view(1, h0, w0).expand_as(idct)
            dct = idct * weight
            dct_ = DCT.idct_2d(dct, norm='ortho')
        return x * dct_.to(x.dtype)


class DctChannelInteraction(nn.Module):
    """Channel high-frequency gate.

    The high-pass response is pooled to a ``patch`` grid with both max- and
    average-pooling, reduced to a per-channel descriptor, and turned into a
    channel-wise sigmoid gate.

    Args:
        in_channels: channel count of the input
        patch: pooling grid used to summarise the high-pass response
        ratio: fraction of the DCT grid (h, w) treated as low frequency
        isdct: when False, falls back to plain SE-style channel attention
    """

    def __init__(self, in_channels, patch=(8, 8), ratio=(0.25, 0.25), isdct=True):
        super().__init__()
        self.in_channels = in_channels
        patch = patch if patch is not None else (8, 8)
        self.h = patch[0] if isinstance(patch, (tuple, list)) else 8
        self.w = patch[1] if isinstance(patch, (tuple, list)) else 8
        self.ratio = ratio if ratio is not None else (0.25, 0.25)
        self.isdct = isdct
        self.channel1x1 = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, 1, groups=min(32, in_channels)),
        )
        self.channel2x1 = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, 1, groups=min(32, in_channels)),
        )
        self.relu = nn.ReLU()

    def forward(self, x):
        n, c, h, w = x.size()
        if not self.isdct:
            amaxp = F.adaptive_max_pool2d(x, output_size=(1, 1))
            aavgp = F.adaptive_avg_pool2d(x, output_size=(1, 1))
            channel = self.channel1x1(self.relu(amaxp)) + self.channel1x1(self.relu(aavgp))
            return x * torch.sigmoid(self.channel2x1(channel))

        # cuFFT only supports power-of-two sizes in fp16 -> force fp32 for the DCT.
        with torch.amp.autocast(device_type='cuda', enabled=False):
            x_fp32 = x.float()
            idct = DCT.dct_2d(x_fp32, norm='ortho')
            weight = _high_pass_mask(h, w, self.ratio).to(x.device)
            weight = weight.view(1, h, w).expand_as(idct)
            dct = idct * weight
            dct_ = DCT.idct_2d(dct, norm='ortho')
        dct_ = dct_.to(x.dtype)

        amaxp = F.adaptive_max_pool2d(dct_, output_size=(self.h, self.w))
        aavgp = F.adaptive_avg_pool2d(dct_, output_size=(self.h, self.w))
        amaxp = torch.sum(self.relu(amaxp), dim=[2, 3]).view(n, c, 1, 1)
        aavgp = torch.sum(self.relu(aavgp), dim=[2, 3]).view(n, c, 1, 1)

        channel = self.channel1x1(amaxp) + self.channel1x1(aavgp)
        return x * torch.sigmoid(self.channel2x1(channel))


class HFP(nn.Module):
    """High-Frequency Perception module.

    Args:
        c1: input channels
        c2: output channels (defaults to ``c1``)
        ratio: low-frequency fraction removed by the DCT mask
        patch: pooling grid of the channel branch
        isdct: set False to ablate the DCT and keep plain spatial/channel
            attention with an identical parameter budget
    """

    def __init__(self, c1, c2=None, ratio=(0.25, 0.25), patch=(8, 8), isdct=True):
        super().__init__()
        c2 = c2 if c2 is not None else c1
        self.spatial = DctSpatialInteraction(c1, ratio=ratio, isdct=isdct)
        self.channel = DctChannelInteraction(c1, patch=patch, ratio=ratio, isdct=isdct)
        self.out = nn.Sequential(
            nn.Conv2d(c1, c2, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(32, c2)
        )

    def forward(self, x):
        spatial = self.spatial(x)
        channel = self.channel(x)
        return self.out(spatial + channel)
