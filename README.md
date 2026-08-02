# MsCoFFe

**M**ulti-scale **C**ollaborative **F**requency-**F**eature enhancement for
UAV object detection.

This repository is the reference implementation of the paper *MsCoFFe:
Multi-scale Collaborative Frequency-Feature Enhancement for Small Object
Detection in UAV Imagery*. It ships the four newly proposed modules
(**MKP**, **FCM**, **HFP**, **SDP**) and the two detector-level
integrations described in the paper:

* **DEIMv2 / RT-DETR** (DETR-style, Apache-2.0) -- the integration runs
  natively from this repository.
* **Ultralytics YOLO26** (AGPL-3.0) -- shipped as a patch that adds the four
  module names and the two `parse_model` branches to whichever Ultralytics
  you installed yourself; no Ultralytics source is vendored here.

The code is designed so that the two integrations run **identical module
code** -- Ultralytics loads the classes through a generated shim that
re-exports them from `models/mscoffe/`.

---

## 1. Method at a glance

Small objects in UAV imagery are simultaneously hard to detect for four
reasons: the apparent size of a vehicle can span an order of magnitude
within a single frame, a single homogeneous branch trades spatial evidence
against context, repeated down-sampling destroys the high-frequency
silhouette, and the top-down FPN fuses pyramid levels by addition or
concatenation rather than by attention. MsCoFFe tackles one reason per
sub-module, and combines the four in **parallel** on the same input:

```
           +--------+  +--------+  +--------+  +-----------------+
x -------> |   MKP  |  |   FCM  |  |   HFP  |  | SDP(x, x_high)  |
           +---+----+  +---+----+  +---+----+  +--------+--------+
               |           |           |                  |
               +-----+-----+-----+----+------------------+
                     |
               [concat along C]  ->  Conv 1x1 + BN + SiLU  ->  y = fused + x
```

| Sub-module | Core operation | Why |
| ---------- | -------------- | --- |
| **MKP** -- Multi-kernel Perception | `DW3x3 -> PW -> DW5x5 -> PW -> DW7x7` + identity residual | progressively growing receptive field, at depth-wise cost |
| **FCM** -- Feature Cross-fusion | split channels 3/4 context + 1/4 detail; spatial gate(detail) x context + channel gate(context) x detail | shallow branch tells deep where; deep tells shallow what |
| **HFP** -- High-Frequency Perception | 2-D DCT, zero the low-frequency quadrant, IDCT; spatial + channel attention on the high-pass response | recovers the silhouette that down-sampling destroys; fp32-guarded for AMP |
| **SDP** -- Spatial-Dependency Fusion | patch-wise (8x8) cross-attention between `x` and the up-sampled `x_high` from the next coarser level | pulls coarse context in at `O(patch^2)` instead of `O(HW)` |

The block is channel-preserving (`y.shape == x.shape`), so it drops in
without touching the FPN, decoder or loss. Each branch is behind a
`use_*` flag on `MsCoFFeModule`; passing
`-u HybridEncoder.use_hfp=False` disables a single branch without
touching the yaml.

A longer description, including where the block is inserted inside the
DEIMv2 / RT-DETR and Ultralytics detectors, is in
[`docs/architecture.md`](docs/architecture.md).

## 2. Repository layout

```
MsCoFFe/
├── README.md
├── LICENSE                          # Apache-2.0
├── requirements.txt
├── environment.yml
│
├── configs/                         # DEIMv2 / RT-DETR yaml configs
│   ├── base/                        # shared blocks (backbone, optimizer, dataloader)
│   ├── dataset/                     # dataset descriptors
│   ├── deimv2/                      # detector configs (baseline + MsCoFFe)
│   └── rtdetr/                      # DEIM RT-DETRv2-R50 configs
│
├── models/
│   └── mscoffe/                     # the four MsCoFFe sub-modules
│       ├── fcm.py
│       ├── mkp.py
│       ├── hfp.py
│       ├── sdp.py
│       ├── module.py                # composite MsCoFFeModule
│       └── common.py
│
├── engine/                          # vendored DEIMv2 detection engine (Apache-2.0)
│   ├── backbone/                    # HGNetv2, ResNet-50 vd, DINOv3 adapters
│   ├── deim/                        # encoder, decoder, loss, postprocessor
│   ├── data/                        # dataloaders, COCO eval (max_dets exposed)
│   ├── solver/                      # training / eval loop
│   └── optim/                       # AMP, EMA, LR schedulers
│
├── integrations/ultralytics/        # AGPL-3.0 patch, cfg, data yaml, train wrapper
│   ├── apply_patch.py
│   ├── cfg/yolo26-mscoffe.yaml
│   ├── data/{uavdt_refined,uavdt_original,visdrone}.yaml
│   ├── train_ultralytics.py
│   └── README.md
│
├── datasets/                        # data README
├── docs/                            # architecture, dataset, weight docs
├── weights/                         # weight README (no binaries)
├── tools/                           # train.sh, test.sh, inference.sh
│
├── train.py                         # entry points
├── evaluate.py
└── inference.py
```

The **datasets** (images + annotations) and the **pre-trained weights** are
not part of the repository. [`docs/datasets.md`](docs/datasets.md) explains
the directory layout each config expects; [`docs/weights.md`](docs/weights.md)
lists the upstream sources and the download URLs of the MsCoFFe checkpoints
released with the paper (will be attached to the GitHub release page once the
camera-ready is online).

## 3. Install

### 3.1 DEIMv2 / RT-DETR integration (primary path)

```bash
# conda
conda env create -f environment.yml
conda activate mscoffe
# or: pip install -r requirements.txt
```

The package pins are conservative -- any modern `torch>=2.0`, `torchvision`,
`pyyaml`, `pycocotools`, `timm`, `einops`, `torch-dct`, `scipy`, `numpy`,
`pillow`, `tqdm`, `tensorboard` will do. `faster-coco-eval` is the exact
evaluator used by the DEIMv2 engine; if it does not build on your platform,
the engine will fall back to the stock `pycocotools` evaluator.

### 3.2 Ultralytics (YOLO26) integration

Ultralytics is AGPL-3.0, so it is **not** vendored. Install and patch it
yourself:

```bash
pip install ultralytics==8.4.38
pip install torch-dct einops
python integrations/ultralytics/apply_patch.py
```

`apply_patch.py` supports `--dry-run` and `--revert`; originals are kept as
`*.mscoffe.bak`. See [`integrations/ultralytics/README.md`](integrations/ultralytics/README.md).

## 4. Data preparation

Download **UAVDT** or **VisDrone** and lay them out as described in
[`docs/datasets.md`](docs/datasets.md). The DEIMv2 configs use COCO-JSON;
the Ultralytics configs use YOLO txt-labels. Both formats point at the
*same* image folder, so the layout is duplicated once and the two
frameworks read from the same source.

Quick check:

```bash
# DEIMv2 expects data/UAVDT_Refined/annotations/instances_{train,val}.json
ls data/UAVDT_Refined/annotations/
# Ultralytics expects data/UAVDT_Refined/labels/{train,val}/*.txt
ls data/UAVDT_Refined/labels/
```

## 5. Train

### 5.1 DEIMv2 / RT-DETR

```bash
# single GPU -- the main-paper recipe
bash tools/train.sh

# equivalent, calling train.py directly
python train.py -c configs/deimv2/deimv2_hgnetv2l_uavdt_mscoffe.yml \
                -u output_dir=outputs/DEIMv2_HGNetv2L_MsCoFFe_UAVDT

# baseline (same training recipe, no MsCoFFe)
bash tools/train.sh \
    CFG=configs/deimv2/deimv2_hgnetv2l_uavdt_baseline.yml \
    NAME=DEIMv2_HGNetv2L_Baseline_UAVDT

# multi-GPU
bash tools/train.sh GPUS=0,1

# VisDrone
python train.py -c configs/deimv2/deimv2_hgnetv2l_visdrone_mscoffe.yml

# RT-DETR + MsCoFFe
python train.py -c configs/rtdetr/rtdetr_r50_uavdt_mscoffe.yml
```

To disable a single MsCoFFe branch without editing the yaml, pass a flag
override, e.g. `-u HybridEncoder.use_hfp=False`.

### 5.2 Ultralytics YOLO26

```bash
python integrations/ultralytics/train_ultralytics.py \
    --model integrations/ultralytics/cfg/yolo26-mscoffe.yaml \
    --data  integrations/ultralytics/data/uavdt_refined.yaml \
    --weights yolo26l.pt --name YOLO26_MsCoFFe_UAVDT
```

## 6. Evaluate

```bash
bash tools/test.sh RESUME=weights/deimv2_hgnetv2l_mscoffe_uavdt.pth
# COCO default maxDets=[1, 10, 100] truncates UAV frames with hundreds of
# vehicles.  Use --max-dets 500 to report the uncapped numbers.
bash tools/test.sh \
    RESUME=weights/deimv2_hgnetv2l_mscoffe_uavdt.pth \
    MAX_DETS=500
```

The paper reports both settings side by side (see section 8).

For Ultralytics:

```bash
python integrations/ultralytics/train_ultralytics.py --val \
    --model runs/YOLO26_MsCoFFe_UAVDT/weights/best.pt \
    --data  integrations/ultralytics/data/uavdt_refined.yaml
```

## 7. Inference on new images

```bash
bash tools/inference.sh \
    RESUME=weights/deimv2_hgnetv2l_mscoffe_uavdt.pth \
    INPUT=path/to/image_or_folder_or_video.mp4 \
    OUTPUT=outputs/inference
```

`inference.py` also accepts class names, a detection limit (folders), and a
confidence threshold; run `python inference.py --help` for the full list.

## 8. Reproduced results

The numbers below are reproduced from the training logs shipped alongside
this repository. All training runs use the same recipe
(150 epochs, 640 px input, batch 8, AMP on). The `plateau` columns are the
metrics at the end of the no-augmentation plateau and are not the ones the
paper reports -- the reported numbers are `best50` / `best50-95`.

> **Cross-framework caveat:** the DEIMv2 runs use the DEIM matching loss
> and the Ultralytics runs use the Ultralytics loss. Numbers from the two
> frameworks are not directly comparable; use the framework-level baseline
> as the reference when comparing to `+MsCoFFe`.

| Detector | Dataset | Config | mAP@50 | mAP@50-95 |
| -------- | ------- | ------ | -----: | --------: |
| YOLO26-L (baseline) | UAVDT refined | `yolo26l.yaml` via Ultralytics | 0.604 | 0.449 |
| YOLO26-L **+ MsCoFFe** | UAVDT refined | `integrations/ultralytics/cfg/yolo26-mscoffe.yaml` | 0.604 | 0.441 |
| DEIMv2-HGNetv2-L (baseline) | UAVDT refined | `configs/deimv2/deimv2_hgnetv2l_uavdt_baseline.yml` | 0.630 | 0.474 |
| DEIMv2-HGNetv2-L **+ MsCoFFe** | UAVDT refined | `configs/deimv2/deimv2_hgnetv2l_uavdt_mscoffe.yml` | **0.650** | 0.484 |
| DEIMv2-DINOv3-M (baseline) | UAVDT refined | `configs/deimv2/deimv2_dinov3m_uavdt_baseline.yml` | 0.615 | 0.442 |
| DEIMv2-DINOv3-M **+ MsCoFFe** | UAVDT refined | `configs/deimv2/deimv2_dinov3m_uavdt_mscoffe.yml` | **0.644** | **0.472** |
| DEIM RT-DETRv2-R50 (baseline) | UAVDT refined | `configs/rtdetr/rtdetr_r50_uavdt_baseline.yml` | 0.601 | 0.437 |
| DEIM RT-DETRv2-R50 **+ MsCoFFe** | UAVDT refined | `configs/rtdetr/rtdetr_r50_uavdt_mscoffe.yml` | **0.646** | **0.487** |

Source logs live at the training `output_dir` of each run; the scripts
under `scripts/` regenerate the summary table from them.

## 9. Pre-trained weights

Backbone weights are downloaded on first run (or placed by hand in
`weights/backbones/`). The MsCoFFe checkpoints released with the paper
will be attached to the GitHub release page once the camera-ready is
online; until then, [`docs/weights.md`](docs/weights.md) documents where
each config looks for its weights and the exact key names that identify
an MsCoFFe checkpoint.

## 10. Citation

*(to be filled once the paper is published; meanwhile cite the upstream
works that this repository builds on: DEIMv2, DEIM, RT-DETR, Ultralytics,
VisDrone, UAVDT.)*

## 11. License

The code in this repository is released under the **Apache License 2.0**
(see [`LICENSE`](LICENSE)). The DEIMv2 engine under `engine/` is vendored
from the upstream Apache-2.0 release. The Ultralytics YOLO26 integration
is distributed as a **patch only** (no Ultralytics source is vendored)
because Ultralytics is AGPL-3.0, which is incompatible with Apache-2.0.

The trained checkpoints are derivative works of the upstream pretrained
models and inherit their licence; see
[`docs/weights.md`](docs/weights.md) for the exact boundary.
