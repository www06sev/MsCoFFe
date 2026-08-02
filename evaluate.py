#!/usr/bin/env python3
"""
Evaluation entry point for MsCoFFe: runs COCO detection metrics on the
validation split declared by the config.

    python evaluate.py -c configs/deimv2/deimv2_hgnetv2l_uavdt_mscoffe.yml \
                       -r weights/mscoffe_deimv2_uavdt.pth

By default the EMA weights are used when the checkpoint contains them, which is
what the numbers reported in the paper come from; pass --no-ema to evaluate the
raw weights instead.

Small objects dominate the UAV benchmarks, so an image can easily hold more than
100 instances.  COCO's default maxDets=[1, 10, 100] then saturates and *hides*
the difference between methods.  `--max-dets 500` re-runs the same predictions
with maxDets=[1, 10, 500]; the paper reports both settings.

---------------------------------------------------------------------------------
Adapted from DEIMv2 (https://github.com/Intellindust-AI-Lab/DEIMv2).
Licensed under Apache-2.0; see LICENSE and NOTICE.
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from engine.core import YAMLConfig, yaml_utils
from engine.misc import dist_utils
from engine.solver import TASKS


def main(args) -> None:
    dist_utils.setup_distributed(args.print_rank, args.print_method, seed=args.seed)

    update_dict = yaml_utils.parse_cli(args.update)
    update_dict.update({k: v for k, v in args.__dict__.items()
                        if k not in ['update', 'no_ema', 'max_dets'] and v is not None})

    cfg = YAMLConfig(args.config, **update_dict)

    # The checkpoint carries the backbone weights; never download ImageNet weights here.
    for backbone in ('HGNetv2', 'PResNet'):
        if backbone in cfg.yaml_cfg:
            cfg.yaml_cfg[backbone]['pretrained'] = False

    if args.max_dets is not None:
        # Applied inside CocoEvaluator when it builds COCOeval params.
        cfg.yaml_cfg.setdefault('evaluator', {})
        cfg.yaml_cfg['evaluator']['max_dets'] = [1, 10, int(args.max_dets)]

    solver = TASKS[cfg.yaml_cfg['task']](cfg)

    if args.no_ema:
        solver.ema = None

    solver.val()

    dist_utils.cleanup()


def parse_args():
    parser = argparse.ArgumentParser(description='Evaluate a MsCoFFe / baseline checkpoint')

    parser.add_argument('-c', '--config', type=str, required=True,
                        help='the same yaml config that was used for training')
    parser.add_argument('-r', '--resume', type=str, required=True,
                        help='checkpoint to evaluate (.pth)')
    parser.add_argument('-d', '--device', type=str, help="e.g. 'cuda', 'cuda:0', 'cpu'")
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--output-dir', type=str,
                        help='where eval.pth is written; defaults to the config value')
    parser.add_argument('--no-ema', action='store_true',
                        help='evaluate the raw weights instead of the EMA weights')
    parser.add_argument('--max-dets', type=int, default=None,
                        help='override COCO maxDets, e.g. 500 for crowded UAV scenes')

    parser.add_argument('-u', '--update', nargs='+', default=[],
                        help='override config entries, same syntax as train.py')

    parser.add_argument('--print-method', type=str, default='builtin')
    parser.add_argument('--print-rank', type=int, default=0)
    parser.add_argument('--local-rank', type=int, help='set automatically by torchrun')

    return parser.parse_args()


if __name__ == '__main__':
    main(parse_args())
