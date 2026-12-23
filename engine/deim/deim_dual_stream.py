"""
DualStreamDEIM: RGB-T 双流 DEIMv2 + 零卷积残差注入。

模型结构:
  - IR backbone (主干, "强模态") + RGB backbone (支路, "弱模态")
  - P3/P4/P5 各一个 ZeroConv2d (1x1, weight & bias 全 0 初始化)
  - 融合: feat_fused[i] = feat_ir[i] + zero_conv[i](feat_rgb[i])
  - 融合后送入现有 HybridEncoder(MsCoFFe) + DEIMTransformer Decoder

训练初期 ZeroConv 输出严格为 0，模型表现等价于纯 IR 模型；随着训练，
RGB 残差被逐渐学习注入。

输入约定:
  - 6 通道张量 [B, 6, H, W]，前 3 通道为 RGB，后 3 通道为 IR；
    由 DroneVehicleRGBT 在 __getitem__ 中 cat 形成。
"""
import copy
import torch
import torch.nn as nn

from ..core import register


__all__ = ['DualStreamDEIM', 'ZeroConv2d']


class ZeroConv2d(nn.Module):
    """1x1 卷积，权重和偏置均零初始化，初始输出严格为 0。"""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=True)
        nn.init.zeros_(self.conv.weight)
        nn.init.zeros_(self.conv.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


@register()
class DualStreamDEIM(nn.Module):
    """RGB-T 双流 DEIMv2，零卷积残差注入。

    结构:
      backbone      -> IR 主干（接受 x[:, 3:] 即 IR 三通道）
      backbone_rgb  -> RGB 支路（接受 x[:, :3] 即 RGB 三通道）；若 yaml 未提供则 deepcopy backbone
      zero_convs    -> 每个 stage 的 1x1 零初始化 conv（数量 = backbone 输出 stage 数）
      encoder       -> HybridEncoder + MsCoFFe（处理融合后的多尺度特征）
      decoder       -> DEIMTransformer

    Args:
        backbone:        IR 主干（DEIMv2 注册表中的 backbone 实例）。
        encoder:         HybridEncoder 实例。
        decoder:         DEIMTransformer 实例。
        backbone_rgb:    可选，独立 RGB 支路；为 None 时通过 deepcopy(backbone) 自动构造。
        fusion_channels: ZeroConv2d 的通道列表（应等于 backbone 输出每个 stage 的通道数）。
                         为 None 时自动从 backbone.return_idx + 默认通道推断（HGNetv2 通用 [512,1024,2048]）。
    """
    __inject__ = ['backbone', 'encoder', 'decoder', 'backbone_rgb']

    def __init__(self,
                 backbone: nn.Module,
                 encoder: nn.Module,
                 decoder: nn.Module,
                 backbone_rgb: nn.Module = None,
                 fusion_channels=None):
        super().__init__()
        self.backbone = backbone
        # 若未单独注入 RGB 支路，则深拷贝一份相同结构（参数独立）。
        if backbone_rgb is None:
            self.backbone_rgb = copy.deepcopy(backbone)
        else:
            self.backbone_rgb = backbone_rgb
        self.encoder = encoder
        self.decoder = decoder

        # 推断 ZeroConv 通道列表。
        if fusion_channels is None:
            fusion_channels = self._infer_fusion_channels(encoder)

        self.fusion_channels = list(fusion_channels)
        self.zero_convs = nn.ModuleList([
            ZeroConv2d(c, c) for c in self.fusion_channels
        ])

    @staticmethod
    def _infer_fusion_channels(encoder) -> list:
        """从 encoder 中读取 in_channels（HybridEncoder 暴露此属性）。"""
        if hasattr(encoder, 'in_channels'):
            return list(encoder.in_channels)
        raise RuntimeError(
            'DualStreamDEIM: cannot infer fusion_channels; '
            'pass fusion_channels explicitly or use an encoder exposing `in_channels`.'
        )

    # ------------------------------------------------------------------
    # 训练策略工具：阶段 1 冻结 IR 主干 + Neck/Head，仅训 RGB 支路 + ZeroConv。
    # ------------------------------------------------------------------
    def freeze_ir_and_neck(self) -> None:
        """阶段 1：冻结 IR 主干、HybridEncoder、DEIMTransformer；仅训练 RGB 支路 + ZeroConv。

        注：backbone 冻结后会被 .train() 重载强制到 eval()（保护预训练 BN stats）；
        但 encoder / decoder 即使参数冻结也保持 training 态，以避免 HybridEncoder 在
        multi-scale 训练时用静态 pos_embed 触发形状不匹配。
        """
        for m in (self.backbone, self.encoder, self.decoder):
            for p in m.parameters():
                p.requires_grad = False
        # 仅 backbone 强制 eval；encoder/decoder 保持 training。
        self.backbone.eval()
        for m in (self.backbone_rgb, self.zero_convs):
            for p in m.parameters():
                p.requires_grad = True
            m.train()

    def unfreeze_all(self) -> None:
        """阶段 2：解冻全部参数（跳过非浮点参数，防止 dtype 报错）。"""
        for p in self.parameters():
            if p.dtype.is_floating_point or p.dtype.is_complex:
                p.requires_grad = True

    def train(self, mode: bool = True):
        """重载 train()：

        - 只对 IR backbone （及 RGB backbone 若全冻）强制 eval()，以保护预训练 BN 统计量；
        - **encoder / decoder 保持 training=mode**，即使参数被冻结。
          原因：HybridEncoder 在 self.training=False 时会使用按 eval_spatial_size 预计算的
          pos_embed（静态 size），multi-scale 训练时特征图尺寸为动态会触发 shape mismatch。
        """
        super().train(mode)
        if all(not p.requires_grad for p in self.backbone.parameters()):
            self.backbone.eval()
        if all(not p.requires_grad for p in self.backbone_rgb.parameters()):
            self.backbone_rgb.eval()
        return self

    # ------------------------------------------------------------------
    # 前向
    # ------------------------------------------------------------------
    def _fuse_level(self, level, ir, rgb):
        return ir + self.zero_convs[level](rgb)

    def forward(self, x: torch.Tensor, targets=None):
        if x.dim() != 4 or x.size(1) != 6:
            raise RuntimeError(
                f'DualStreamDEIM expects 6-channel input [B,6,H,W], got {tuple(x.shape)}'
            )
        x_rgb = x[:, :3].contiguous()
        x_ir = x[:, 3:].contiguous()

        feat_ir = self.backbone(x_ir)
        feat_rgb = self.backbone_rgb(x_rgb)

        if len(feat_ir) != len(feat_rgb):
            raise RuntimeError(
                f'DualStreamDEIM: backbone output stage count mismatch: ir={len(feat_ir)}, rgb={len(feat_rgb)}'
            )
        if len(feat_ir) != len(self.zero_convs):
            raise RuntimeError(
                f'DualStreamDEIM: zero_convs ({len(self.zero_convs)}) != backbone stages ({len(feat_ir)})'
            )

        # 零卷积残差注入: feat_ir[i] = feat_ir[i] + ZeroConv(feat_rgb[i])
        fused = []
        for i, (f_ir, f_rgb) in enumerate(zip(feat_ir, feat_rgb)):
            fused.append(self._fuse_level(i, f_ir, f_rgb))

        x = self.encoder(fused)
        x = self.decoder(x, targets)
        return x

    def deploy(self):
        """部署模式（保持与 DEIM 一致的 deploy 接口；若子模块支持则递归调用）。"""
        self.eval()
        for m in self.children():
            if hasattr(m, 'convert_to_deploy') and callable(m.convert_to_deploy):
                m.convert_to_deploy()
        return self
