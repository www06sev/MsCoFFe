"""
MsCoFFeModule -- the composite block used by the detectors.

The four sub-modules are complementary rather than sequential: MKP widens the
spatial receptive field, FCM cross-gates context against detail, HFP recovers
the high-frequency silhouette of small objects, and SDP pulls in context from
the next coarser pyramid level.  They are therefore run **in parallel** on the
same input, concatenated along the channel axis, projected back to ``c`` by a
1x1 Conv-BN-SiLU, and finally added to the input:

    y = x + Conv1x1( [ MKP(x), FCM(x), HFP(x), SDP(x, x_high) ] )

The four ``use_*`` flags select which branches are instantiated; the fusion
convolution is sized from the number of *active* branches, so any combination
is a self-contained network (no dead parameters, no key mismatch when
loading its own checkpoint).

Only the branches that are enabled contribute channels, so with a single branch
enabled the block degenerates to ``x + Conv1x1(branch(x))``.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .fcm import FCM
from .hfp import HFP
from .mkp import MKPConv
from .sdp import SDPFusion

__all__ = ['MsCoFFeModule']


class MsCoFFeModule(nn.Module):
    """Multi-scale Collaborative Frequency-Feature enhancement block.

    Args:
        c: channel width of the input and of the output (the block is
            channel-preserving so it can be dropped into any pyramid level)
        use_mkp: enable the multi-kernel perception branch
        use_fcm: enable the feature cross-fusion branch
        use_hfp: enable the high-frequency perception branch
        use_sdp: enable the spatial-dependency fusion branch
        sdp_patch: attention window of the SDP branch
        sdp_pad_mode: padding used by SDP, see :mod:`models.mscoffe.sdp`

    Forward:
        x:      feature map of the current pyramid level, [B, c, H, W]
        x_high: feature map of the next coarser level, [B, c, H', W'].  It is
            nearest-up-sampled to ``x``'s resolution before entering SDP.  When
            it is None (e.g. the coarsest level) SDP degenerates to self-fusion.
    """

    def __init__(self, c, use_mkp=True, use_fcm=True, use_hfp=True, use_sdp=True,
                 sdp_patch=8, sdp_pad_mode='replicate'):
        super().__init__()
        self.use_mkp = use_mkp
        self.use_fcm = use_fcm
        self.use_hfp = use_hfp
        self.use_sdp = use_sdp

        active = sum([use_mkp, use_fcm, use_hfp, use_sdp])
        assert active > 0, 'MsCoFFeModule: at least one sub-module must be enabled'

        if use_mkp:
            self.mkp = MKPConv(c, c)
        if use_fcm:
            self.fcm = FCM(c, c)
        if use_hfp:
            self.hfp = HFP(c, c)
        if use_sdp:
            self.sdp = SDPFusion(c, c, patch=sdp_patch, inter_dim=c, pad_mode=sdp_pad_mode)

        self.fusion_conv = nn.Sequential(
            nn.Conv2d(active * c, c, 1, bias=False),
            nn.BatchNorm2d(c),
            nn.SiLU(inplace=True),
        )

    def forward(self, x, x_high=None):
        branches = []
        if self.use_mkp:
            branches.append(self.mkp(x))
        if self.use_fcm:
            branches.append(self.fcm(x))
        if self.use_hfp:
            branches.append(self.hfp(x))
        if self.use_sdp:
            if x_high is not None:
                x_high_up = F.interpolate(x_high, size=x.shape[-2:], mode='nearest')
            else:
                x_high_up = x
            branches.append(self.sdp(x, x_high_up))

        fused = self.fusion_conv(torch.cat(branches, dim=1))
        return fused + x
