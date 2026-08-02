# MsCoFFe for Ultralytics (YOLO26)

This folder is a **patch**, not a copy. Ultralytics is distributed under
**AGPL-3.0**, which is incompatible with the Apache-2.0 licence of this
repository, so no Ultralytics source is vendored here. Instead,
`apply_patch.py` adds MsCoFFe to whichever Ultralytics you installed yourself.

Reference version: **ultralytics 8.4.38** (the version used for the paper).

---

## 1. Install

```bash
pip install ultralytics==8.4.38
pip install torch-dct einops          # required by HFP / SDP
python integrations/ultralytics/apply_patch.py
```

Check what it will change first with `--dry-run`, and undo it any time with
`--revert` (the originals are kept as `*.mscoffe.bak`).

Verify:

```bash
python -c "from ultralytics import YOLO; YOLO('yolo26-mscoffe.yaml').info()"
# YOLO26-mscoffe summary: 434 layers, 35,343,163 parameters   (nc=80)
# stock YOLO26-L:         392 layers, 26,299,704 parameters
```

## 2. What the patch changes

| File | Change |
| --- | --- |
| `ultralytics/nn/modules/mscoffe.py` | **new** — a shim that re-exports `FCM`, `MKPConv`, `HFP`, `SDPFusion` from `models/mscoffe/` in this repo, so both frameworks run identical module code |
| `ultralytics/nn/modules/__init__.py` | one import line, four names added to `__all__` |
| `ultralytics/nn/tasks.py` | the four names added to the `ultralytics.nn.modules` import, plus two `elif` branches in `parse_model` |
| `ultralytics/cfg/models/26/yolo26-mscoffe.yaml` | **new** — the architecture (copied from `cfg/`) |

The `parse_model` branches, if you prefer to apply them by hand — insert them
directly after the `elif m is Concat:` branch:

```python
        elif m in (FCM, MKPConv, HFP):
            c1 = ch[f]
            c2 = make_divisible(min(args[0], max_channels) * width, 8)
            args = [c1, *args[1:]]
        elif m is SDPFusion:
            c1 = ch[f[0]]
            c2 = args[0] if args else c1
            if c2 != nc:
                c2 = make_divisible(min(c2, max_channels) * width, 8)
            args = [c1, c2, *args[1:]]
```

`FCM`/`MKPConv`/`HFP` keep the spatial resolution and the channel width given in
the yaml; `SDPFusion` takes two inputs (`f` is a list) and Ultralytics hands them
over as a Python list, which `SDPFusion.forward` accepts directly.

## 3. Where MsCoFFe sits in YOLO26

See `cfg/yolo26-mscoffe.yaml`. Relative to the stock YOLO26-L:

* **backbone** — `SPPF` is replaced by `MKPConv` → `FCM` on the P5 stage.
* **head** — each top-down step becomes `Upsample` → `HFP` → `SDPFusion`
  instead of `Upsample` → `Concat`. A 1×1 conv (layer 12) first brings P5 to
  512 channels, because `SDPFusion` fuses two equally wide inputs rather than
  concatenating them.
* **bottom-up PAN and the detect head are untouched.**

Note the extra `zeros` argument on the `SDPFusion` lines: it selects zero
padding, which is what the Ultralytics-side checkpoints were trained with. The
DEIM-side configs use `replicate`. Both are identical whenever H and W are
multiples of 8 (true at 640×640); the flag only exists so released checkpoints
reproduce exactly. See `models/mscoffe/sdp.py`.

## 4. Train / evaluate

```bash
# MsCoFFe
python integrations/ultralytics/train_ultralytics.py \
    --model yolo26-mscoffe.yaml \
    --data  integrations/ultralytics/data/uavdt_refined.yaml \
    --weights yolo26l.pt --name YOLO26_MsCoFFe_UAVDT

# baseline, same recipe
python integrations/ultralytics/train_ultralytics.py \
    --model yolo26l.yaml \
    --data  integrations/ultralytics/data/uavdt_refined.yaml \
    --weights yolo26l.pt --name YOLO26_Baseline_UAVDT

# evaluate
python integrations/ultralytics/train_ultralytics.py --val \
    --model runs/YOLO26_MsCoFFe_UAVDT/weights/best.pt \
    --data  integrations/ultralytics/data/uavdt_refined.yaml
```

Everything except `--model` is identical between the two training runs; all
hyper-parameters stay at the Ultralytics defaults (150 epochs, 640 px, batch 8,
AMP on). `--weights yolo26l.pt` loads the official COCO weights into the layers
that match and leaves the MsCoFFe layers randomly initialised.

The dataset yamls under `data/` follow the Ultralytics txt-label layout, which
is *not* the COCO-json layout the DEIMv2 configs use — see `datasets/README.md`
for both.

## 5. RT-DETR

The RT-DETR + MsCoFFe numbers in the paper come from the **DEIM RT-DETRv2-R50**
configuration in this repository
(`configs/rtdetr/rtdetr_r50_uavdt_mscoffe.yml`), not from Ultralytics'
`rtdetr-l`. Use `train.py` at the repository root for those runs; no patching is
needed.

## 6. Troubleshooting

* `CUDNN_STATUS_NOT_INITIALIZED` — a broken system cuDNN, unrelated to MsCoFFe.
  Pass `--disable-cudnn` to fall back to native CUDA convolutions.
* `ImportError: MsCoFFe not found at ...` — the repository moved after patching.
  Either re-run `apply_patch.py` or export `MSCOFFE_ROOT=/path/to/MsCoFFe`.
* NaNs with AMP — `HFP` already forces fp32 around the DCT (cuFFT has no fp16
  kernel for non-power-of-two sizes). If you still see them, use `--no-amp`.
