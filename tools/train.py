# Copyright (c) OpenMMLab. All rights reserved.
import argparse
import copy
import json
import os
import os.path as osp
from pathlib import Path
from tempfile import NamedTemporaryFile
import time
import warnings

import mmcv
import torch
from mmcv import Config, DictAction
from mmcv.runner import get_dist_info, init_dist, set_random_seed
from mmcv.utils import get_git_hash

from mmpose import __version__
from mmpose.apis import init_random_seed, train_model
from mmpose.datasets import build_dataset
from mmpose.models import build_posenet
from mmpose.utils import collect_env, get_root_logger, setup_multi_processes
import mmcv_custom


def build_person_box_cache(path, specs, options, gpu_id, logger):
    """Fill a per-run cache of YOLO crops before constructing the datasets."""
    if options['batch_size'] <= 0:
        raise ValueError('person_box_cache.batch_size must be positive')
    names = dict.fromkeys(
        str(Path(record['image_file']).absolute())
        for spec in specs
        for record in build_dataset(dict(spec, pipeline=[], test_mode=True,
                                         with_body_boxes=False, person_bbox_file=None)).db)
    images = {}
    for name in names:
        stat = Path(name).stat()
        images[name] = [stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns]

    weights = Path(options['yolo_weights']).expanduser().resolve()
    stat = weights.stat()
    settings = dict(options, yolo_weights=str(weights),
                    weight_signature=[stat.st_size, stat.st_mtime_ns])
    cache = json.loads(path.read_text()) if path.is_file() else {}
    previous_images, previous_boxes = {}, {}
    if cache.get('detector') == settings:
        previous_images = cache.get('images', {})
        previous_boxes = cache.get('person_boxes', {})
    boxes = {name: previous_boxes[name] for name, signature in images.items()
             if previous_images.get(name) == signature and name in previous_boxes}
    missing = [name for name in names if name not in boxes]
    if cache.get('detector') == settings and not missing and len(boxes) == len(previous_boxes):
        logger.info('Reusing %d YOLO person crops from %s', len(boxes), path)
        return

    if missing:
        import cv2
        from run_vitpose import build_yolo_detector, predict_people_yolo

        logger.info('Preparing YOLO person crops for %d/%d images', len(missing), len(names))
        device = f'cuda:{gpu_id}' if torch.cuda.is_available() else 'cpu'
        args = argparse.Namespace(**options, max_persons=1, device=device)
        detector = build_yolo_detector(weights)
        for offset in range(0, len(missing), args.batch_size):
            batch = missing[offset:offset + args.batch_size]
            pixels = [cv2.imread(name, cv2.IMREAD_COLOR) for name in batch]
            for name, image in zip(batch, pixels):
                if image is None:
                    raise RuntimeError(f'Failed to read {name}')
            predictions = predict_people_yolo(detector, pixels, args)
            for name, people in zip(batch, predictions):
                person = people[0]
                boxes[name] = None if 'bbox_source' in person else person['bbox'].tolist()
            if offset % (args.batch_size * 25) == 0:
                logger.info('YOLO person crops: %d/%d', offset + len(batch), len(missing))

    with NamedTemporaryFile(mode='w', dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            json.dump(dict(detector=settings, images=images, person_boxes=boxes),
                      stream, allow_nan=False)
            stream.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
    detected = sum(box is not None for box in boxes.values())
    logger.info('Saved YOLO person crop cache to %s (%d/%d detected)', path, detected, len(boxes))


def prepare_person_box_cache(cfg, distributed, validate, logger):
    options = cfg.get('person_box_cache')
    if options is None:
        return
    splits = ('train', 'val', 'test') if validate or len(cfg.workflow) == 2 else ('train',)
    specs = [cfg.data[split] for split in splits
             if cfg.data.get(split, {}).get('with_body_boxes')]
    if not specs:
        return
    path = Path(cfg.work_dir).resolve() / 'person_boxes.json'
    rank, _ = get_dist_info()
    error = [None]
    if rank == 0:
        try:
            gpu_id = (torch.cuda.current_device() if distributed and torch.cuda.is_available()
                      else cfg.gpu_ids[0])
            build_person_box_cache(path, specs, options, gpu_id, logger)
        except Exception as exc:
            if not distributed:
                raise
            logger.exception('Could not prepare the YOLO person crops')
            error[0] = str(exc)
    if distributed:
        torch.distributed.broadcast_object_list(error, src=0)
        if error[0] is not None:
            raise RuntimeError(f'Could not prepare the YOLO person crops: {error[0]}')
    for spec in specs:
        spec.person_bbox_file = str(path)


def parse_args():
    parser = argparse.ArgumentParser(description='Train a pose model')
    parser.add_argument('config', help='train config file path')
    parser.add_argument('--work-dir', help='the dir to save logs and models')
    parser.add_argument(
        '--resume-from', help='the checkpoint file to resume from')
    parser.add_argument(
        '--no-validate',
        action='store_true',
        help='whether not to evaluate the checkpoint during training')
    group_gpus = parser.add_mutually_exclusive_group()
    group_gpus.add_argument(
        '--gpus',
        type=int,
        help='(Deprecated, please use --gpu-id) number of gpus to use '
        '(only applicable to non-distributed training)')
    group_gpus.add_argument(
        '--gpu-ids',
        type=int,
        nargs='+',
        help='(Deprecated, please use --gpu-id) ids of gpus to use '
        '(only applicable to non-distributed training)')
    group_gpus.add_argument(
        '--gpu-id',
        type=int,
        default=0,
        help='id of gpu to use '
        '(only applicable to non-distributed training)')
    parser.add_argument('--seed', type=int, default=None, help='random seed')
    parser.add_argument(
        '--deterministic',
        action='store_true',
        help='whether to set deterministic options for CUDNN backend.')
    parser.add_argument(
        '--cfg-options',
        nargs='+',
        action=DictAction,
        default={},
        help='override some settings in the used config, the key-value pair '
        'in xxx=yyy format will be merged into config file. For example, '
        "'--cfg-options model.backbone.depth=18 model.backbone.with_cp=True'")
    parser.add_argument(
        '--launcher',
        choices=['none', 'pytorch', 'slurm', 'mpi'],
        default='none',
        help='job launcher')
    parser.add_argument(
        '--local_rank', '--local-rank', dest='local_rank',
        type=int, default=0)
    parser.add_argument(
        '--autoscale-lr',
        action='store_true',
        help='automatically scale lr with the number of gpus')
    args = parser.parse_args()
    if 'LOCAL_RANK' not in os.environ:
        os.environ['LOCAL_RANK'] = str(args.local_rank)

    return args


def main():
    args = parse_args()

    cfg = Config.fromfile(args.config)

    if args.cfg_options is not None:
        cfg.merge_from_dict(args.cfg_options)

    # set multi-process settings
    setup_multi_processes(cfg)

    # set cudnn_benchmark
    if cfg.get('cudnn_benchmark', False):
        torch.backends.cudnn.benchmark = True

    # work_dir is determined in this priority: CLI > segment in file > filename
    if args.work_dir is not None:
        # update configs according to CLI args if args.work_dir is not None
        cfg.work_dir = args.work_dir
    elif cfg.get('work_dir', None) is None:
        # use config filename as default work_dir if cfg.work_dir is None
        cfg.work_dir = osp.join('./work_dirs',
                                osp.splitext(osp.basename(args.config))[0])
    if args.resume_from is not None:
        cfg.resume_from = args.resume_from
    if args.gpus is not None:
        cfg.gpu_ids = range(1)
        warnings.warn('`--gpus` is deprecated because we only support '
                      'single GPU mode in non-distributed training. '
                      'Use `gpus=1` now.')
    if args.gpu_ids is not None:
        cfg.gpu_ids = args.gpu_ids[0:1]
        warnings.warn('`--gpu-ids` is deprecated, please use `--gpu-id`. '
                      'Because we only support single GPU mode in '
                      'non-distributed training. Use the first GPU '
                      'in `gpu_ids` now.')
    if args.gpus is None and args.gpu_ids is None:
        cfg.gpu_ids = [args.gpu_id]

    if args.autoscale_lr:
        # apply the linear scaling rule (https://arxiv.org/abs/1706.02677)
        cfg.optimizer['lr'] = cfg.optimizer['lr'] * len(cfg.gpu_ids) / 8

    # init distributed env first, since logger depends on the dist info.
    if args.launcher == 'none':
        distributed = False
        if len(cfg.gpu_ids) > 1:
            warnings.warn(
                f'We treat {cfg.gpu_ids} as gpu-ids, and reset to '
                f'{cfg.gpu_ids[0:1]} as gpu-ids to avoid potential error in '
                'non-distribute training time.')
            cfg.gpu_ids = cfg.gpu_ids[0:1]
    else:
        distributed = True
        init_dist(args.launcher, **cfg.dist_params)
        # re-set gpu_ids with distributed training mode
        _, world_size = get_dist_info()
        cfg.gpu_ids = range(world_size)

    # create work_dir
    mmcv.mkdir_or_exist(osp.abspath(cfg.work_dir))
    # init the logger before other steps
    timestamp = time.strftime('%Y%m%d_%H%M%S', time.localtime())
    log_file = osp.join(cfg.work_dir, f'{timestamp}.log')
    logger = get_root_logger(log_file=log_file, log_level=cfg.log_level)
    prepare_person_box_cache(cfg, distributed, validate=not args.no_validate, logger=logger)

    # init the meta dict to record some important information such as
    # environment info and seed, which will be logged
    meta = dict()
    # log env info
    env_info_dict = collect_env()
    env_info = '\n'.join([(f'{k}: {v}') for k, v in env_info_dict.items()])
    dash_line = '-' * 60 + '\n'
    logger.info('Environment info:\n' + dash_line + env_info + '\n' +
                dash_line)
    meta['env_info'] = env_info

    # log some basic info
    logger.info(f'Distributed training: {distributed}')
    logger.info(f'Config:\n{cfg.pretty_text}')

    # set random seeds
    seed = init_random_seed(args.seed)
    logger.info(f'Set random seed to {seed}, '
                f'deterministic: {args.deterministic}')
    set_random_seed(seed, deterministic=args.deterministic)
    cfg.seed = seed
    meta['seed'] = seed

    model = build_posenet(cfg.model)
    datasets = [build_dataset(cfg.data.train)]

    if len(cfg.workflow) == 2:
        val_dataset = copy.deepcopy(cfg.data.val)
        val_dataset.pipeline = cfg.data.train.pipeline
        datasets.append(build_dataset(val_dataset))

    if cfg.checkpoint_config is not None:
        # save mmpose version, config file content
        # checkpoints as meta data
        cfg.checkpoint_config.meta = dict(
            mmpose_version=__version__ + get_git_hash(digits=7),
            config=cfg.pretty_text,
        )
    train_model(
        model,
        datasets,
        cfg,
        distributed=distributed,
        validate=(not args.no_validate),
        timestamp=timestamp,
        meta=meta)


if __name__ == '__main__':
    main()
