"""
Copyright (c) 2024 The D-FINE Authors. All Rights Reserved.
"""

import copy
import torch
from typing import Tuple


def stats(
    cfg,
    input_shape: Tuple=(1, 3, 640, 640), ) -> Tuple[int, dict]:

    base_size = cfg.train_dataloader.collate_fn.base_size

    model_for_info = copy.deepcopy(cfg.model)

    params    = sum(p.numel() for p in model_for_info.parameters())
    trainable = sum(p.numel() for p in model_for_info.parameters() if p.requires_grad)

    # ── GFLOPs via thop （hook-based，不 monkey-patch，与 MsCoFFe 完全兼容）──
    gflops_str = ""
    try:
        from thop import profile as thop_profile
        model_for_info.eval()
        _dev = next(model_for_info.parameters()).device  # 与模型同设备
        dummy = torch.randn(1, 3, base_size, base_size).to(_dev)
        with torch.no_grad():
            macs, _ = thop_profile(model_for_info, inputs=(dummy,), verbose=False)
        gflops = macs * 2 / 1e9
        gflops_str = f"  GFLOPs: {gflops:.2f}G"
    except Exception as e:
        gflops_str = f"  (GFLOPs N/A: {type(e).__name__}: {e})"
    finally:
        del model_for_info
        try:
            del dummy
        except Exception:
            pass

    stats_str = (
        f"Model Params: {params/1e6:.2f}M  "
        f"Trainable: {trainable/1e6:.2f}M  "
        f"Input: {base_size}x{base_size}"
        + gflops_str
    )
    print(stats_str)

    return params, {stats_str}
