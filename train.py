#!/usr/bin/env python3
"""
Training entry point for MsCoFFe.

    # single GPU
    python train.py -c configs/deimv2/deimv2_hgnetv2l_uavdt_mscoffe.yml

    # multi GPU
    torchrun --nproc_per_node=2 train.py -c <config>

    # resume / fine-tune from a checkpoint
    python train.py -c <config> -r outputs/<run>/last.pth
    python train.py -c <config> -t weights/mscoffe_uavdt.pth

Any config entry can be overridden from the command line with ``-u key=value``:

    python train.py -c configs/deimv2/deimv2_hgnetv2l_uavdt_mscoffe.yml \
        -u epochs=300 output_dir=./outputs/longer_run

---------------------------------------------------------------------------------
Adapted from DEIMv2 (https://github.com/Intellindust-AI-Lab/DEIMv2), which in turn
builds on DEIM and RT-DETR.  Licensed under Apache-2.0; see LICENSE and NOTICE.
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

    assert not all([args.tuning, args.resume]), \
        'Only one of --resume / --tuning may be given (or neither, to train from scratch)'

    update_dict = yaml_utils.parse_cli(args.update)
    update_dict.update({k: v for k, v in args.__dict__.items()
                        if k not in ['update', ] and v is not None})

    cfg = YAMLConfig(args.config, **update_dict)

    # A checkpoint already contains backbone weights, so skip the ImageNet download.
    if args.resume or args.tuning:
        if 'HGNetv2' in cfg.yaml_cfg:
            cfg.yaml_cfg['HGNetv2']['pretrained'] = False
        if 'PResNet' in cfg.yaml_cfg:
            cfg.yaml_cfg['PResNet']['pretrained'] = False

    if dist_utils.is_main_process():
        print('cfg:', cfg.__dict__)

    solver = TASKS[cfg.yaml_cfg['task']](cfg)

    if args.test_only:
        solver.val()
    else:
        solver.fit()

    dist_utils.cleanup()


def parse_args():
    parser = argparse.ArgumentParser(description='Train a MsCoFFe / baseline detector')

    parser.add_argument('-c', '--config', type=str, required=True,
                        help='path to a yaml config under configs/')
    parser.add_argument('-r', '--resume', type=str,
                        help='resume training (model + optimizer + epoch) from a checkpoint')
    parser.add_argument('-t', '--tuning', type=str,
                        help='load model weights only and start a fresh schedule')
    parser.add_argument('-d', '--device', type=str, help="e.g. 'cuda', 'cuda:0', 'cpu'")
    parser.add_argument('--seed', type=int, default=0, help='seed for reproducibility')
    parser.add_argument('--use-amp', action='store_true', help='mixed precision training')
    parser.add_argument('--output-dir', type=str, help='override output_dir from the config')
    parser.add_argument('--summary-dir', type=str, help='tensorboard summary directory')
    parser.add_argument('--test-only', action='store_true', default=False,
                        help='run validation only (see also evaluate.py)')

    parser.add_argument('-u', '--update', nargs='+', default=[],
                        help="override config entries, e.g. -u epoches=10 HybridEncoder.use_hfp=False")

    parser.add_argument('--print-method', type=str, default='builtin')
    parser.add_argument('--print-rank', type=int, default=0)
    parser.add_argument('--local-rank', type=int, help='set automatically by torchrun')

    return parser.parse_args()


if __name__ == '__main__':
    main(parse_args())
