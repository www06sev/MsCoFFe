# Datasets placeholder

This directory is a mount point for the three datasets used in the paper.
The images and annotations themselves are not redistributed with the
repository.

Follow [`docs/datasets.md`](../docs/datasets.md) for:

* the expected directory layout (COCO-JSON for DEIMv2, txt-labels for
  Ultralytics),
* where to download UAVDT and VisDrone,
* how the *refined* UAVDT labels were derived from the *original* ones.

The dataset yaml files that each config references live alongside the
configs:

* DEIMv2 / RT-DETR: `configs/dataset/{uavdt_detection,uavdt_original_detection,visdrone_detection,custom_detection}.yml`
* Ultralytics: `integrations/ultralytics/data/{uavdt_refined,uavdt_original,visdrone}.yaml`
