# Dataset setup

For locally prepared UAVDT inputs, see the [COCO input configuration](../configs/dataset/uavdt_detection.yml). The [dataset configurations](../configs/dataset/) specify the image and annotation paths for each loader.

For paired DroneVehicle data, set `rgb_folder`, `ir_folder` and `ann_folder` for each split in the [RGB–IR data configuration](../configs/dataset/drone_vehicle_rgbt.yml). The model expects visible channels first and infrared channels second.
