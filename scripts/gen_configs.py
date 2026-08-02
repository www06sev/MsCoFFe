#!/usr/bin/env python3
"""One-off generator for the leaf experiment configs.

Kept in the repository so that reviewers can verify that every baseline /
MsCoFFe pair differs *only* in `output_dir` and the four MsCoFFe switches.
Re-running it regenerates configs/deimv2/* and configs/rtdetr/*
byte-for-byte.

    python scripts/gen_configs.py
"""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

SWITCH_ORDER = ['use_mkp', 'use_fcm', 'use_hfp', 'use_sdp']
SWITCH_DESC = {
    'use_mkp': 'MKPConv     -- multi-kernel perception (progressive 3/5/7 receptive field)',
    'use_fcm': 'FCM         -- feature cross-fusion (context <-> detail gating)',
    'use_hfp': 'HFP         -- high-frequency perception (DCT high-pass attention)',
    'use_sdp': 'SDPFusion   -- spatial dependency fusion (patch cross-attention with P(n+1))',
}


def switch_block(flags, extra_encoder=()):
    lines = ['HybridEncoder:']
    lines += [f'  {k}' for k in extra_encoder]
    width = max(len(k) for k in SWITCH_ORDER)
    for k in SWITCH_ORDER:
        val = 'True ' if flags[k] else 'False'
        lines.append(f'  {k:<{width}}: {val}  # {SWITCH_DESC[k]}')
    return '\n'.join(lines)


def render(header, includes, output_dir, flags, body='', extra_encoder=()):
    inc = '\n'.join(f"  '{i}'," for i in includes)
    parts = [header.rstrip(), '', '__include__: [', inc, ']', '',
             f'output_dir: {output_dir}', '']
    if body:
        parts += [body.strip(), '']
    parts += [switch_block(flags, extra_encoder), '']
    return '\n'.join(parts)


ALL_ON = {k: True for k in SWITCH_ORDER}
ALL_OFF = {k: False for k in SWITCH_ORDER}

DEIMV2_HGNET_INCLUDES = [
    '../runtime.yml',
    '../base/dataloader.yml',
    '../base/optimizer.yml',
    '../base/deimv2.yml',
    '../base/uav_150e.yml',
]
DEIMV2_DINOV3_INCLUDES = DEIMV2_HGNET_INCLUDES + ['../base/deimv2_dinov3_m.yml']
RTDETR_INCLUDES = [
    '../runtime.yml',
    '../base/dataloader.yml',
    '../base/rt_optimizer.yml',
    '../base/rtdetrv2_r50vd.yml',
    '../base/uav_150e.yml',
    '../base/rtdetrv2_r50_deim.yml',
]

DATASETS = {
    'uavdt': ('../dataset/uavdt_detection.yml', 'UAVDT (refined labels, 3 classes)'),
    'uavdt_original': ('../dataset/uavdt_original_detection.yml',
                       'UAVDT (original labels, 3 classes)'),
    'visdrone': ('../dataset/visdrone_detection.yml', 'VisDrone2019-DET (10 classes)'),
}


def header(model, dataset_desc, variant):
    return f"""# {model} | {dataset_desc}
# Variant: {variant}
#
# 150 epochs, 640x640, batch 8, single RTX 4090 (24 GB).
# The full training recipe lives in base/uav_150e.yml and is byte-identical
# across every variant, so the only difference between the baseline and the
# MsCoFFe run below is the four switches at the bottom of this file."""


def write(rel, text):
    path = ROOT / 'configs' / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    print('wrote', path.relative_to(ROOT))


def main():
    # ---- DEIMv2-HGNetv2-L (the main model of the paper) --------------------
    for ds, (ds_yml, ds_desc) in DATASETS.items():
        for variant, flags, tag in (('baseline', ALL_OFF, 'baseline'),
                                    ('mscoffe', ALL_ON, 'mscoffe')):
            name = f'deimv2_hgnetv2l_{ds}_{tag}.yml'
            desc = ('pure DEIMv2 baseline, MsCoFFe fully disabled'
                    if variant == 'baseline' else 'DEIMv2 + MsCoFFe (all four modules)')
            write(f'deimv2/{name}',
                  render(header('DEIMv2-HGNetv2-L', ds_desc, desc),
                         [ds_yml] + DEIMV2_HGNET_INCLUDES,
                         f'./outputs/deimv2_hgnetv2l_{ds}_{tag}',
                         flags))

    # ---- DEIMv2-DINOv3-M (ViT backbone, cross-backbone generality) ---------
    for ds in ('uavdt', 'visdrone'):
        ds_yml, ds_desc = DATASETS[ds]
        for flags, tag, desc in ((ALL_OFF, 'baseline', 'pure DEIMv2 baseline, MsCoFFe fully disabled'),
                                 (ALL_ON, 'mscoffe', 'DEIMv2 + MsCoFFe (all four modules)')):
            write(f'deimv2/deimv2_dinov3m_{ds}_{tag}.yml',
                  render(header('DEIMv2-DINOv3-M (ViT-Tiny+)', ds_desc, desc),
                         [ds_yml] + DEIMV2_DINOV3_INCLUDES,
                         f'./outputs/deimv2_dinov3m_{ds}_{tag}',
                         flags))

    # ---- DEIM + RT-DETRv2-R50 (cross-detector generality) -----------------
    ds_yml, ds_desc = DATASETS['uavdt']
    for flags, tag, desc in ((ALL_OFF, 'baseline', 'pure RT-DETRv2 baseline, MsCoFFe fully disabled'),
                             (ALL_ON, 'mscoffe', 'RT-DETRv2 + MsCoFFe (all four modules)')):
        write(f'rtdetr/rtdetr_r50_uavdt_{tag}.yml',
              render(header('DEIM + RT-DETRv2 (PResNet-50-d)', ds_desc, desc),
                     [ds_yml] + RTDETR_INCLUDES,
                     f'./outputs/rtdetr_r50_uavdt_{tag}',
                     flags,
                     body='# Periodic checkpointing disabled to keep the run directory small.\n'
                          'checkpoint_freq: 200'))

    # The four `use_*` flags on HybridEncoder remain available for anyone who
    # wants to reproduce branch-wise ablations by hand (e.g. with
    # `-u HybridEncoder.use_hfp=False`).  The generated configs are not
    # shipped with the release.


if __name__ == '__main__':
    main()
