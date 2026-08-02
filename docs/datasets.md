# Datasets

MsCoFFe is trained and evaluated on three public aerial detection benchmarks.
The repository does **not** ship the images or annotations; this document
explains how to lay them out so that both the DEIMv2 and Ultralytics configs
find the files.

## Supported datasets

| Dataset | Classes | Source | Notes |
| ------- | ------- | ------ | ----- |
| **UAVDT** | 3 (`car`, `truck`, `bus`) | [official release](https://www.heyuguang.com/ai-code/uavdt) | two label sets are kept, see below |
| **VisDrone2019-DET** | 10 (`pedestrian`, `people`, `bicycle`, `car`, `van`, `truck`, `tricycle`, `awning-tricycle`, `bus`, `motor`) | [official release](http://aiskyeye.com/) | `ignored regions` (id 0) and `others` (id 11) are dropped during conversion |
| **Hangzhou_Real** (optional) | 3 (UAVDT schema) | collected in-house, not redistributed | a small, real-scene supplement used in the paper |

## UAVDT: refined vs. original labels

The UAVDT distribution ships with a handful of noisy annotations (duplicate
boxes, missed vehicles, boxes that extend outside the image). The paper
reports numbers on a **refined** label set, which is derived from the
official labels by the following deterministic steps:

1. remove duplicated annotations (same image + same bbox)
2. clip boxes to the image boundary
3. remove degenerate boxes (w < 4 or h < 4)
4. remove a small number of clearly mis-labelled categories (see
   `outputs/figures/07_uavdt_label_cleaning/` in the source repository for
   the diff log)

Both label sets are referenced by the DEIMv2 and Ultralytics configs; the
"original" configs reproduce the *before-cleaning* numbers, so readers can
compare both:

```
configs/deimv2/deimv2_hgnetv2l_uavdt_baseline.yml          -> refined
configs/deimv2/deimv2_hgnetv2l_uavdt_original_baseline.yml -> original
integrations/ultralytics/data/uavdt_refined.yaml           -> refined
integrations/ultralytics/data/uavdt_original.yaml          -> original
```

If you only want one, keep the refined set.

## Directory layout

The two frameworks expect **different** annotation formats, so the layout is
duplicated. DEIMv2 uses COCO-JSON, Ultralytics uses txt-labels:

```
data/
  UAVDT_Refined/
    images/
      train/   *.jpg
      val/     *.jpg
    labels/                          # Ultralytics (txt)
      train/   *.txt   (class x_c y_c w h, all normalised to [0, 1])
      val/     *.txt
    annotations/                     # DEIMv2 (COCO JSON)
      instances_train.json
      instances_val.json

  UAVDT_original/                    # identical shape, only the labels differ
    images/{train,val}
    labels/{train,val}
    annotations/{train,val}.json

  VisDrone2019/
    images/{train,val,test}
    labels/{train,val,test}
    annotations/instances_{train,val,test}.json

  Hangzhou_Real/                     # optional, not redistributed
    images/{train,val}
    labels/{train,val}
    annotations/instances_{train,val}.json
```

The `path:` field of every dataset yaml points at one of the directories
above; the DEIMv2 configs use a relative path resolved from the repository
root, the Ultralytics ones use `../data/...` resolved from the Ultralytics
installation. **Do not hardcode an absolute path** -- both configs are meant
to be re-run on someone else's machine.

## Preparing the labels

If you are re-generating the refined labels yourself, the conversion script
is a thin wrapper over `pycocotools`:

```python
from pycocotools.coco import COCO
coco = COCO('UAVDT_original/annotations/instances_train.json')
# drop duplicates, clip, remove degenerate boxes
# write instances_train.json under UAVDT_Refined/annotations/
```

For VisDrone, the official annotations come as `.txt` files. A converter is
not included in this repository; the canonical pipeline is to drop the
`ignored regions` (id 0) and `others` (id 11) categories, map the remaining
10 class ids to 0..9, and emit both COCO-JSON and Ultralytics-txt from the
same pass.

## Splits

| Dataset | Train | Val | Test |
| ------- | -----:| ---:| ----:|
| UAVDT_Refined | official `train` | official `val` | `val` (public benchmark reports val-mAP) |
| UAVDT_original | official `train` | official `val` | `val` |
| VisDrone2019-DET | official `train` | official `val` | official `test-dev` (no labels, submit to server) |
| Hangzhou_Real | 80/20 random split, fixed seed 42 | -- | -- |

## Citation

If you use any of these datasets, please also cite the original authors:

* UAVDT: Du, Dawei, et al. "The Unmanned Aerial Vehicle Benchmark: Object Detection and Tracking." *ECCV* 2018.
* VisDrone: Zhu, Pengfei, et al. "VisDrone-DET2019: The Vision Meets Drone Object Detection in Image Challenge." *ICCV Workshops* 2019.
