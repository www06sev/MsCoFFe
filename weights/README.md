# Weights placeholder

This directory is a mount point for pre-trained weights and checkpoints.
The binaries themselves are too large to live in the repository.

See [`docs/weights.md`](../docs/weights.md) for:

* where to download the **backbone** weights (HGNetv2-L, ResNet-50 vd, DINOv3),
* where to download the **detector** pre-trained weights (DEIMv2, RT-DETR, YOLO26),
* the download URLs of the **MsCoFFe** checkpoints released with the paper
  (will be attached to the GitHub release page once the camera-ready is online),
* the exact state-dict key names that identify an MsCoFFe checkpoint,
* the licence boundary for each family of weights.

Suggested layout:

```
weights/
  backbones/
    hgnetv2_l.pth
    resnet50_vd.pth
    dinov3_s_plus.pth
  deimv2_hgnetv2l_mscoffe_uavdt.pth
  deimv2_hgnetv2l_baseline_uavdt.pth
  deimv2_hgnetv2l_mscoffe_visdrone.pth
  rtdetr_r50_mscoffe_uavdt.pth
  yolo26_mscoffe_uavdt.pt
  yolo26l.pt
```
