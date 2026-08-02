#!/usr/bin/env python3
"""
Train / validate a YOLO26 + MsCoFFe model with Ultralytics.

Run `apply_patch.py` once first, then:

    # MsCoFFe, UAVDT (refined labels)
    python integrations/ultralytics/train_ultralytics.py \
        --model yolo26-mscoffe.yaml \
        --data  integrations/ultralytics/data/uavdt_refined.yaml \
        --weights yolo26l.pt --name YOLO26_MsCoFFe_UAVDT

    # baseline, same recipe -- this is the comparison reported in the paper
    python integrations/ultralytics/train_ultralytics.py \
        --model yolo26l.yaml \
        --data  integrations/ultralytics/data/uavdt_refined.yaml \
        --weights yolo26l.pt --name YOLO26_Baseline_UAVDT

    # evaluate a finished run
    python integrations/ultralytics/train_ultralytics.py --val \
        --model runs/YOLO26_MsCoFFe_UAVDT/weights/best.pt \
        --data  integrations/ultralytics/data/uavdt_refined.yaml

Only the architecture differs between the two commands above; every training
hyper-parameter is left at the Ultralytics default so the comparison is fair.

---------------------------------------------------------------------------------
This script drives Ultralytics, which is AGPL-3.0 licensed and is NOT bundled
here; install it yourself (`pip install ultralytics==8.4.38`).
"""

import argparse


def parse_args():
    parser = argparse.ArgumentParser(description='YOLO26 (+MsCoFFe) training with Ultralytics')

    parser.add_argument('--model', default='yolo26-mscoffe.yaml',
                        help="model yaml or .pt, e.g. 'yolo26-mscoffe.yaml' / 'yolo26.yaml'")
    parser.add_argument('--data', required=True, help='dataset yaml')
    parser.add_argument('--weights', default=None,
                        help='optional .pt to initialise from; matching layers are loaded '
                             'and the MsCoFFe layers stay randomly initialised')
    parser.add_argument('--epochs', type=int, default=150)
    parser.add_argument('--imgsz', type=int, default=640)
    parser.add_argument('--batch', type=int, default=8)
    parser.add_argument('--device', default='0')
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--project', default='./runs')
    parser.add_argument('--name', default='yolo26_mscoffe')
    parser.add_argument('--resume', action='store_true', help='resume the run in --project/--name')
    parser.add_argument('--val', action='store_true', help='validate only (--model must be a .pt)')
    parser.add_argument('--no-amp', action='store_true',
                        help='disable mixed precision (HFP already forces fp32 for the DCT)')
    parser.add_argument('--disable-cudnn', action='store_true',
                        help='workaround for broken cuDNN installations '
                             '(CUDNN_STATUS_NOT_INITIALIZED); slower but always works')

    return parser.parse_args()


def main():
    args = parse_args()

    if args.disable_cudnn:
        import torch
        torch.backends.cudnn.enabled = False
        print('[info] cuDNN disabled, falling back to native CUDA convolutions')

    from ultralytics import YOLO

    model = YOLO(args.model)

    if args.val:
        metrics = model.val(data=args.data, imgsz=args.imgsz, batch=args.batch,
                            device=args.device, save_json=True,
                            project=args.project, name=args.name)
        print(f'mAP50-95: {metrics.box.map:.4f}   mAP50: {metrics.box.map50:.4f}')
        return

    model.info()

    train_kwargs = dict(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        project=args.project,
        name=args.name,
        save_json=True,      # COCO-style metrics, used for the tables in the paper
        amp=not args.no_amp,
        exist_ok=True,
        resume=args.resume,
    )
    if args.weights:
        train_kwargs['pretrained'] = args.weights

    model.train(**train_kwargs)
    print(f'[done] results in {args.project}/{args.name}')


if __name__ == '__main__':
    main()
