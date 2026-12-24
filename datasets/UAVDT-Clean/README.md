# UAVDT-Clean

The authors do not distribute the UAVDT-Clean annotations or their mapping to the original frames. Original imagery is available through the [UAVDT project](https://sites.google.com/view/daweidu/projects/uavdt).

The [DEIM configuration](../../configs/dataset/uavdt_detection.yml) reads COCO JSON files from `data/UAVDT_Refined/annotations/instances_train.json` and `instances_val.json` and images from `data/UAVDT_Refined/images/train/` and `images/val/`. COCO image filenames are relative to their split's image directory. Category IDs are 0 for car, 1 for truck and 2 for bus.
