#!/usr/bin/env python3
"""
Inference / visualisation entry point for MsCoFFe.

Runs a trained checkpoint on a single image, a folder of images, or a video and
writes the annotated result next to the other outputs:

    # one image
    python inference.py -c configs/deimv2/deimv2_hgnetv2l_uavdt_mscoffe.yml \
                        -r weights/mscoffe_deimv2_uavdt.pth \
                        -i docs/demo.jpg -d cuda

    # a whole folder
    python inference.py -c <config> -r <ckpt> -i data/UAVDT_Refined/images/val \
                        -o outputs/inference/uavdt --threshold 0.4

    # a video
    python inference.py -c <config> -r <ckpt> -i clip.mp4

Class names are read from the COCO annotation file declared by the config when
that file is available locally; otherwise pass them explicitly:

    --class-names car,truck,bus

---------------------------------------------------------------------------------
Adapted from DEIMv2 (https://github.com/Intellindust-AI-Lab/DEIMv2) / D-FINE.
Licensed under Apache-2.0; see LICENSE and NOTICE.
"""

import argparse
import json
import os
import sys

import torch
import torch.nn as nn
import torchvision.transforms as T
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from engine.core import YAMLConfig

IMAGE_EXTS = ('.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff', '.webp')
VIDEO_EXTS = ('.mp4', '.avi', '.mov', '.mkv', '.webm')

# Distinguishable colours, reused cyclically when a dataset has more classes.
PALETTE = [
    (255, 59, 48), (52, 199, 89), (0, 122, 255), (255, 149, 0), (175, 82, 222),
    (255, 214, 10), (48, 209, 88), (100, 210, 255), (255, 105, 180), (162, 132, 94),
]


class DeployModel(nn.Module):
    """model + postprocessor, so that a forward pass returns final detections."""

    def __init__(self, cfg):
        super().__init__()
        self.model = cfg.model.deploy()
        self.postprocessor = cfg.postprocessor.deploy()

    def forward(self, images, orig_target_sizes):
        return self.postprocessor(self.model(images), orig_target_sizes)


def load_class_names(cfg, override=None):
    """Resolve human-readable class names, best effort."""
    if override:
        return [n.strip() for n in override.split(',') if n.strip()]

    try:
        ann_file = cfg.yaml_cfg['val_dataloader']['dataset']['ann_file']
        with open(ann_file, 'r') as f:
            categories = json.load(f)['categories']
        return {c['id']: c['name'] for c in categories}
    except Exception:
        # No annotations at hand (typical when running on your own images):
        # fall back to raw category ids.
        return None


def label_text(class_names, label_id, score):
    if isinstance(class_names, dict):
        name = class_names.get(label_id, str(label_id))
    elif class_names:
        name = class_names[label_id] if label_id < len(class_names) else str(label_id)
    else:
        name = str(label_id)
    return f'{name} {score:.2f}'


def draw_detections(image, labels, boxes, scores, threshold, class_names, font):
    """Draw one image in place; boxes are absolute xyxy in the original resolution."""
    drawer = ImageDraw.Draw(image)
    keep = scores > threshold

    for box, label, score in zip(boxes[keep], labels[keep], scores[keep]):
        label = int(label.item())
        colour = PALETTE[label % len(PALETTE)]
        x0, y0, x1, y1 = [float(v) for v in box]
        drawer.rectangle([x0, y0, x1, y1], outline=colour, width=2)

        text = label_text(class_names, label, float(score))
        tx, ty = x0, max(0.0, y0 - 12)
        drawer.rectangle(drawer.textbbox((tx, ty), text, font=font), fill=colour)
        drawer.text((tx, ty), text, fill=(255, 255, 255), font=font)

    return int(keep.sum())


def build_transform(size, vit_backbone):
    ops = [T.Resize(size), T.ToTensor()]
    if vit_backbone:
        # DINOv3 / ViT backbones are trained with ImageNet normalisation;
        # the CNN backbones of DEIM take raw [0, 1] tensors.
        ops.append(T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]))
    return T.Compose(ops)


@torch.no_grad()
def run_image(model, device, path, out_path, transform, threshold, class_names, font):
    image = Image.open(path).convert('RGB')
    w, h = image.size
    orig_size = torch.tensor([[w, h]], device=device)

    labels, boxes, scores = model(transform(image).unsqueeze(0).to(device), orig_size)
    n = draw_detections(image, labels[0].cpu(), boxes[0].cpu(), scores[0].cpu(),
                        threshold, class_names, font)

    image.save(out_path)
    print(f'{os.path.basename(path)}: {n} detections -> {out_path}')


@torch.no_grad()
def run_video(model, device, path, out_path, transform, threshold, class_names, font):
    try:
        import cv2
        import numpy as np
    except ImportError as e:
        raise SystemExit('Video inference needs opencv-python: pip install opencv-python') from e

    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise SystemExit(f'Cannot open video: {path}')

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h))

    orig_size = torch.tensor([[w, h]], device=device)
    frames = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break

        image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        labels, boxes, scores = model(transform(image).unsqueeze(0).to(device), orig_size)
        draw_detections(image, labels[0].cpu(), boxes[0].cpu(), scores[0].cpu(),
                        threshold, class_names, font)

        writer.write(cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR))
        frames += 1
        if frames % 50 == 0:
            print(f'  {frames} frames...')

    cap.release()
    writer.release()
    print(f'{frames} frames -> {out_path}')


def main(args):
    cfg = YAMLConfig(args.config)

    # The checkpoint already contains the backbone, so never download ImageNet weights.
    for backbone in ('HGNetv2', 'PResNet'):
        if backbone in cfg.yaml_cfg:
            cfg.yaml_cfg[backbone]['pretrained'] = False

    checkpoint = torch.load(args.resume, map_location='cpu', weights_only=False)
    if 'ema' in checkpoint and not args.no_ema:
        state = checkpoint['ema']['module']
    elif 'model' in checkpoint:
        state = checkpoint['model']
    else:
        state = checkpoint
    cfg.model.load_state_dict(state)

    device = torch.device(args.device)
    model = DeployModel(cfg).to(device).eval()

    size = cfg.yaml_cfg.get('eval_spatial_size', [640, 640])
    transform = build_transform(tuple(size), 'DINOv3STAs' in cfg.yaml_cfg)
    class_names = load_class_names(cfg, args.class_names)
    try:
        font = ImageFont.truetype('DejaVuSans.ttf', 13)
    except OSError:
        font = ImageFont.load_default()

    os.makedirs(args.output, exist_ok=True)

    if os.path.isdir(args.input):
        names = sorted(f for f in os.listdir(args.input)
                       if f.lower().endswith(IMAGE_EXTS))
        if not names:
            raise SystemExit(f'No images found in {args.input}')
        if args.limit:
            names = names[:args.limit]
        for name in names:
            run_image(model, device, os.path.join(args.input, name),
                      os.path.join(args.output, name), transform,
                      args.threshold, class_names, font)
    elif args.input.lower().endswith(VIDEO_EXTS):
        out_name = os.path.splitext(os.path.basename(args.input))[0] + '_det.mp4'
        run_video(model, device, args.input, os.path.join(args.output, out_name),
                  transform, args.threshold, class_names, font)
    else:
        out_name = os.path.basename(args.input)
        run_image(model, device, args.input, os.path.join(args.output, out_name),
                  transform, args.threshold, class_names, font)


def parse_args():
    parser = argparse.ArgumentParser(description='Run a MsCoFFe checkpoint on images or video')

    parser.add_argument('-c', '--config', type=str, required=True,
                        help='the yaml config that was used for training')
    parser.add_argument('-r', '--resume', type=str, required=True, help='checkpoint (.pth)')
    parser.add_argument('-i', '--input', type=str, required=True,
                        help='image file, folder of images, or video file')
    parser.add_argument('-o', '--output', type=str, default='./outputs/inference',
                        help='where the annotated results are written')
    parser.add_argument('-d', '--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--threshold', type=float, default=0.4,
                        help='score threshold for drawing a box')
    parser.add_argument('--class-names', type=str, default=None,
                        help="comma-separated names, e.g. 'car,truck,bus'; "
                             'read from the annotation json when omitted')
    parser.add_argument('--limit', type=int, default=None,
                        help='only process the first N images of a folder')
    parser.add_argument('--no-ema', action='store_true',
                        help='use the raw weights instead of the EMA weights')

    return parser.parse_args()


if __name__ == '__main__':
    main(parse_args())
