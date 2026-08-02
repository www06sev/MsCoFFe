"""
MsCoFFe: Multi-scale Collaborative Frequency-Feature Enhancement
=================================================================

Framework-agnostic reference implementation of the four modules proposed in the
paper, plus the composite block that wires them together.

    MKPConv       (models.mscoffe.mkp)  -- multi-kernel perception
    FCM           (models.mscoffe.fcm)  -- feature cross-fusion
    HFP           (models.mscoffe.hfp)  -- high-frequency perception
    SDPFusion     (models.mscoffe.sdp)  -- spatial dependency perception fusion
    MsCoFFeModule (models.mscoffe.module) -- parallel composition + residual

The modules only depend on ``torch``, ``einops`` and ``torch_dct``; they carry no
reference to any particular detection framework, which is what allows the same
source file to be used by the DEIMv2 encoder in ``engine/deim/hybrid_encoder.py``
and by the Ultralytics patch in ``integrations/ultralytics/``.
"""

from .common import Conv, autopad
from .fcm import FCM
from .hfp import HFP, DctChannelInteraction, DctSpatialInteraction
from .mkp import MKPConv
from .module import MsCoFFeModule
from .sdp import SDPFusion

__all__ = [
    'MKPConv',
    'FCM',
    'HFP',
    'SDPFusion',
    'MsCoFFeModule',
    'DctSpatialInteraction',
    'DctChannelInteraction',
    'Conv',
    'autopad',
]
