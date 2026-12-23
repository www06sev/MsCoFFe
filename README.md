# MsCoFFe for UAV object detection

**[Watch the RGB–IR detection demo](#detection-demo)** · [Use MsCoFFe in DEIM](#use-mscoffe-in-deim) · [Run the RGB–IR model](#paired-input-example) · [UAVDT-Clean](#uavdt-clean)

This repository provides **Multi-stage Composite Feature Enhancement (MsCoFFe)** and its RGB–IR extension for the paper *RGB-IR Detail-Preserving Feature Fusion for Robust UAV Object Detection in Complex Aerial Scenes*.

## Detection demo

[Open the video on GitHub](./detection_demo.mp4) or [download the MP4](https://raw.githubusercontent.com/www06sev/MsCoFFe/main/detection_demo.mp4). The left and middle panels show paired visible and infrared images from the DroneVehicle validation set. The right panel shows the trained detector's vehicle predictions on the infrared image.

## Installation

From the repository root:

```bash
conda env create -f environment.yml
conda activate mscoffe
```

## Use MsCoFFe in DEIM

[The RGB detector configuration](configs/deimv2/deimv2_hgnetv2l_uavdt_mscoffe.yml) enables MsCoFFe at P3 and P4 before the feature pyramid. Each block combines four parallel branches with a learned projection and an identity skip. P3 draws deeper context from projected P4, and P4 draws it from the Transformer output at P5.

To use the [block](models/mscoffe/module.py) with your own feature maps, pass the current level first and the next deeper level second. Both inputs have the same channel width. The block resizes the deeper feature internally.

```python
import torch
from models.mscoffe import MsCoFFeModule

block = MsCoFFeModule(c=256).eval()
p3 = torch.randn(1, 256, 80, 80)
p4 = torch.randn(1, 256, 40, 40)
with torch.inference_mode():
    enhanced_p3 = block(p3, p4)  # [1, 256, 80, 80]
```

## Paired input example

The [gated RGB–IR configuration](configs/deimv2/dronevehicle_gated_rgb_ir.yml) uses separate visible and infrared backbones. At each of P3, P4 and P5, the model adds a channel-weighted visible residual to the infrared feature before encoder projection. The visible projection starts at zero. The [paired dataset configuration](configs/dataset/drone_vehicle_rgbt.yml) shows the expected image and label directories.

This example runs a forward pass with random weights. Stack matching RGB and IR frames in that order. Each modality uses three channels; for a grayscale thermal image, repeat it across the three IR channels.

```python
import torch
from engine.core import YAMLConfig

cfg = YAMLConfig("configs/deimv2/dronevehicle_gated_rgb_ir.yml")
cfg.yaml_cfg["HGNetv2"]["pretrained"] = False
model = cfg.model.eval()

rgb = torch.rand(1, 3, 640, 640)
ir = torch.rand(1, 1, 640, 640).repeat(1, 3, 1, 1)
with torch.inference_mode():
    output = model(torch.cat([rgb, ir], dim=1))
print(output["pred_logits"].shape, output["pred_boxes"].shape)
# [1, 300, 5] and [1, 300, 4] for the DroneVehicle configuration
```

For detections on real images, use a matching trained checkpoint and the detector postprocessor. This release provides the gated forward implementation. Compatibility with the checkpoint used for the demo has not been verified.

## UAVDT-Clean

The cleaned UAVDT annotations and frame mapping are pending release. [Dataset availability and input layout](datasets/UAVDT-Clean/README.md).

## Credits

The detector uses the DEIM codebase. The HFP and SDP branches build on HS-FPN. See [LICENSE](LICENSE) and [NOTICE](NOTICE) for the code and upstream notices.
