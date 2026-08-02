# Pre-trained weights

This repository ships **only the code**. The backbone weights come from
upstream releases; the MsCoFFe-enhanced checkpoints trained for the paper
will be attached to the GitHub release as a binary asset once the camera-ready
is online.

## 1. Backbone weights (required before training)

Download these once and drop them into `weights/backbones/` -- or anywhere
on disk; the configs reference them with `pretrained:` which accepts either a
relative or absolute path.

| Backbone | Used by | Upstream source |
| -------- | ------- | --------------- |
| **HGNetv2-L** | `configs/deimv2/deimv2_hgnetv2l_*.yml` | [PaddlePaddle Models](https://github.com/PaddlePaddle/PaddleClas) (pretrained ImageNet-1K) |
| **ResNet-50 (vd)** | `configs/rtdetr/rtdetr_r50_*.yml` | `torchvision.models.resnet50` (loaded on first run) |
| **DINOv3-S+** | `configs/deimv2/deimv2_dinov3m_*.yml` | [facebookresearch/dinov3](https://github.com/facebookresearch/dinov3) |

The DEIMv2 engine will auto-download on first run if `pretrained:` is set to
`True` and the file is missing; the download URLs are baked into the
backbone classes in `engine/backbone/`. You can skip the download entirely
by pointing `pretrained:` at an existing file.

## 2. Detector pre-trained weights (optional, for faster convergence)

These are the *full* detector checkpoints trained on COCO by the upstream
DEIMv2 authors. Starting from them rather than from a random decoder saves
roughly 30-40 % of the total wall time on a 150-epoch UAV run.

| Config | Source |
| ------ | ------ |
| `configs/deimv2/deimv2_hgnetv2l_*.yml` | [DEIMv2 releases](https://github.com/yjh0410/DEIMv2/releases) |
| `configs/rtdetr/rtdetr_r50_*.yml` | [lyuwenyu/RT-DETR](https://github.com/lyuwenyu/RT-DETR) |
| `integrations/ultralytics/cfg/yolo26-mscoffe.yaml` | `yolo26l.pt` from `ultralytics` (COCO, loaded on first run) |

Pass the path to `train.py --resume-from` (DEIMv2) or
`train_ultralytics.py --weights` (Ultralytics). Only the layers whose shapes
match are loaded; MsCoFFe-specific layers are left randomly initialised.

## 3. MsCoFFe checkpoints trained for the paper

The checkpoints below are the ones used to produce the tables in the paper.
They will be attached to the release page of this repository once the
camera-ready is online.

| File | Dataset | Framework | Config |
| ---- | ------- | --------- | ------ |
| `deimv2_hgnetv2l_mscoffe_uavdt.pth` | UAVDT refined | DEIMv2 | `configs/deimv2/deimv2_hgnetv2l_uavdt_mscoffe.yml` |
| `deimv2_hgnetv2l_baseline_uavdt.pth` | UAVDT refined | DEIMv2 | `configs/deimv2/deimv2_hgnetv2l_uavdt_baseline.yml` |
| `deimv2_hgnetv2l_mscoffe_visdrone.pth` | VisDrone | DEIMv2 | `configs/deimv2/deimv2_hgnetv2l_visdrone_mscoffe.yml` |
| `rtdetr_r50_mscoffe_uavdt.pth` | UAVDT refined | DEIM RT-DETRv2 | `configs/rtdetr/rtdetr_r50_uavdt_mscoffe.yml` |
| `yolo26_mscoffe_uavdt.pt` | UAVDT refined | Ultralytics | `integrations/ultralytics/cfg/yolo26-mscoffe.yaml` |

**Download**:

```bash
# (placeholder -- will resolve once the release tag is published)
# wget https://github.com/<owner>/MsCoFFe/releases/download/v0.1.0/deimv2_hgnetv2l_mscoffe_uavdt.pth
# wget https://github.com/<owner>/MsCoFFe/releases/download/v0.1.0/yolo26_mscoffe_uavdt.pt
```

Verify a checkpoint before running evaluation:

```bash
python evaluate.py -c configs/deimv2/deimv2_hgnetv2l_uavdt_mscoffe.yml \
    --resume weights/deimv2_hgnetv2l_mscoffe_uavdt.pth
```

The state dict should contain keys under `mscoffe_modules.*` (DEIMv2) or
`model.10.*`, `model.14.*`, `model.15.*` ... (Ultralytics); if the keys are
missing, the file is a baseline checkpoint, not an MsCoFFe one.

## 4. License boundary

The *code* in this repository is Apache-2.0. The **checkpoints** are trained
on public data with public architectures, but the weights themselves are
derivative works of the upstream pretrained models and inherit their licence:

* HGNetv2-L checkpoints -- PaddlePaddle (Apache-2.0 compatible)
* ResNet-50 (vd) -- torchvision (BSD-3-Clause)
* DINOv3 -- Meta (CC-BY-NC-4.0; non-commercial use only)
* Ultralytics YOLO26 weights -- Ultralytics (AGPL-3.0; commercial use requires an Ultralytics licence)

Please verify that your use is compatible with the upstream licence before
redistributing any trained checkpoint.
