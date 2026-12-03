"""Fine-tune ViTPose+ Huge on arm landmarks or COCO WholeBody hand boxes."""
import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryFile

import torch


ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / 'configs/body/2d_kpt_sview_rgb_img/topdown_heatmap/coco'
STAGE1 = CONFIGS / 'ViTPose_huge_keypoint_task_256x192.py'
STAGE2 = CONFIGS / 'ViTPose_huge_keypoint_task_stage2_256x192.py'
COCO_HAND_JOINT = CONFIGS / 'ViTPose_base_coco_wholebody_hand_joint_256x192.py'


def prepare_checkpoint(source, destination, config=STAGE1,
                       new_parameter_prefix='truncation_head.', overrides=None,
                       allow_body17=False):
    """Export the 17 COCO body channels and verify the adapted model layout."""
    from mmcv import Config
    from mmpose.models import build_posenet

    payload = torch.load(source, map_location='cpu', weights_only=False)
    state = payload.get('state_dict', payload)
    state = {key: value for key, value in state.items()
             if '.mlp.experts.' not in key}
    output_keys = ('keypoint_head.final_layer.weight',
                   'keypoint_head.final_layer.bias')
    channels = {state[key].shape[0] for key in output_keys if key in state}
    allowed_channels = ({17}, {133}) if allow_body17 else ({133},)
    if any(key not in state for key in output_keys) or channels not in allowed_channels:
        expected = '17 COCO or 133 WholeBody' if allow_body17 else '133 WholeBody'
        raise ValueError(f'Expected {expected} channels in the keypoint output head')
    if channels == {133}:
        for key in output_keys:
            state[key] = state[key][:17].clone()
    else:
        # The COCO joint checkpoint also contains the hand-box head.
        state = {key: value for key, value in state.items()
                 if not key.startswith('hand_')}

    cfg = Config.fromfile(str(config))
    if overrides:
        cfg.merge_from_dict(overrides)
    model = build_posenet(cfg.model)
    expected_missing = {
        key for key in model.state_dict() if key.startswith(new_parameter_prefix)
    }
    missing, unexpected = model.load_state_dict(state, strict=False)
    if not expected_missing or set(missing) != expected_missing or unexpected:
        raise ValueError(f'Incompatible Huge weights: missing={missing}, '
                         f'unexpected={unexpected}')
    torch.save({'state_dict': state}, destination)


def best_checkpoint(directory, completed_epoch=None):
    candidates = list(directory.glob('best_EPE_epoch_*.pth'))
    logs = list(directory.glob('*.log.json'))
    if len(candidates) != 1 or len(logs) != 1:
        raise RuntimeError(f'Expected one best EPE checkpoint and training log in {directory}')
    with logs[0].open() as stream:
        scores = {row['epoch']: row['EPE'] for row in map(json.loads, stream)
                  if row.get('mode') == 'val' and 'EPE' in row}
    if not scores or (completed_epoch is not None and completed_epoch not in scores):
        raise RuntimeError(f'Training or validation is incomplete in {directory}')
    epoch = int(candidates[0].stem.rsplit('_', 1)[-1])
    if epoch not in scores:
        raise RuntimeError(f'Missing checkpoint validation EPE in {logs[0]}')
    return candidates[0], scores[epoch]


def train(config, directory, checkpoint, options, args, environment, resume_from=None):
    command = [sys.executable]
    if args.gpus > 1:
        command.extend(['-m', 'torch.distributed.launch',
                        f'--nproc_per_node={args.gpus}', f'--master_port={args.port}'])
    command.extend(['tools/train.py', str(config)])
    if args.gpus > 1:
        command.extend(['--launcher', 'pytorch'])
    command.extend(['--work-dir', str(directory), '--seed', str(args.seed)])
    if resume_from is not None:
        command.extend(['--resume-from', str(resume_from)])
    else:
        options = [*options, f'load_from={checkpoint}']
    command.extend(['--cfg-options', *options])
    subprocess.run(command, cwd=ROOT, env=environment, check=True)


def train_coco_hand_joint(checkpoint, data_root, work_dir, args, environment):
    overrides = {
        'model.backbone.embed_dim': 1280,
        'model.backbone.depth': 32,
        'model.backbone.num_heads': 16,
        'model.backbone_trainable_blocks': 0,
        'model.keypoint_head.in_channels': 1280,
        'model.hand_detection_head.in_channels': 1280,
        'optimizer.lr': 1e-4,
        'optimizer.weight_decay': 0.01,
        'optimizer.paramwise_cfg.num_layers': 32,
        'lr_config.step': [20, 25],
        'total_epochs': 30,
        'checkpoint_config.interval': 5,
        'checkpoint_config.max_keep_ckpts': 2,
        'evaluation.interval': 5,
        'data.samples_per_gpu': args.batch_size,
    }
    for split, subset in (('train', 'train'), ('val', 'val'), ('test', 'val')):
        overrides[f'data.{split}.ann_file'] = str(
            data_root / 'annotations' / f'coco_wholebody_{subset}_v1.0.json')
        overrides[f'data.{split}.img_prefix'] = str(data_root / f'{subset}2017')
        overrides[f'data.{split}.data_cfg.bbox_file'] = str(
            data_root / 'person_detection_results' /
            'COCO_val2017_detections_AP_H_56_person.json')
    initial_weights = work_dir / 'huge_body17_init.pth'
    if args.resume_from is None:
        prepare_checkpoint(checkpoint, initial_weights, COCO_HAND_JOINT,
                           new_parameter_prefix='hand_', overrides=overrides)
    options = [f'{key}={value}' for key, value in overrides.items()]
    train(COCO_HAND_JOINT, work_dir, initial_weights, options, args, environment,
          resume_from=args.resume_from)


def detect_training_person_boxes(data_root, weights, device, threshold):
    """Run YOLO once on the images shared by both training stages."""
    from mmcv import Config
    from mmpose.datasets import build_dataset
    from ultralytics import YOLO

    cfg = Config.fromfile(str(STAGE2))
    paths = {}
    for split, subset in (('train', 'train'), ('test', 'eval')):
        dataset = build_dataset(dict(cfg.data[split],
                                     keypoint_dir=str(data_root / subset),
                                     split='all', pipeline=[]))
        paths.update(dict.fromkeys(str(Path(record['image_file']).absolute())
                                   for record in dataset.db))

    detector = YOLO(str(weights), task='detect')
    print(f'Detecting people for pose training on {len(paths)} images', flush=True)
    for i, path in enumerate(paths, 1):
        boxes = detector.predict(path, classes=[0], conf=threshold, iou=0.7,
                                 imgsz=640, max_det=1, device=device,
                                 verbose=False)[0].boxes
        if boxes is not None and len(boxes):
            paths[path] = [*boxes.xyxy[0].tolist(), boxes.conf[0].item()]
        if i % 250 == 0:
            print(f'YOLO person detection: {i}/{len(paths)}', flush=True)
    detected = sum(box is not None for box in paths.values())
    print(f'Detected people in {detected}/{len(paths)} images', flush=True)
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path,
                        default=ROOT / 'work_done/ViTPose_huge/wholebody.pth')
    parser.add_argument('--data-root', type=Path)
    parser.add_argument('--work-dir', type=Path, required=True)
    parser.add_argument('--resume-from', type=Path, help='resume COCO joint training')
    parser.add_argument('--gpus', type=int, default=1)
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--port', type=int, default=29512)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--stage1-checkpoint', type=Path,
                        help='start Stage 2 from existing Stage 1 weights')
    parser.add_argument('--yolo-weights', type=Path,
                        default='/data_hdd/models/_DATA/yolodet_person/yolo11n.pt',
                        help='local YOLO person detector weights for pose crops '
                             'in both stages')
    parser.add_argument('--yolo-device', default='cuda:0')
    parser.add_argument('--yolo-bbox-thr', type=float, default=0.5)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--stage2', action='store_true',
                        help='fine-tune the last backbone block; reuse a '
                             'completed stage1 in --work-dir if present')
    mode.add_argument('--coco-hand-joint', action='store_true',
                      help='train COCO body keypoints and WholeBody hand boxes')
    args = parser.parse_args()
    if args.stage1_checkpoint is not None and not args.stage2:
        parser.error('--stage1-checkpoint requires --stage2')
    if args.yolo_weights is not None and args.coco_hand_joint:
        parser.error('--yolo-weights applies to the arm landmark training stages')
    for path in (args.stage1_checkpoint, args.yolo_weights):
        if path is not None and not path.is_file():
            parser.error(f'Checkpoint not found: {path}')
    if not 0 <= args.yolo_bbox_thr <= 1:
        parser.error('--yolo-bbox-thr must be between 0 and 1')
    if args.resume_from is not None:
        if not args.coco_hand_joint:
            parser.error('--resume-from requires --coco-hand-joint')
        args.resume_from = args.resume_from.resolve()
        if not args.resume_from.is_file():
            parser.error(f'Checkpoint not found: {args.resume_from}')
    if args.gpus < 1 or args.batch_size < 1:
        parser.error('--gpus and --batch-size must be positive')
    default_root = ('/data_hdd/xueyufei/data/coco' if args.coco_hand_joint else
                    '/data_hdd/xueyufei/annotation/2d_annotation_train/keypoint_2d')
    data_root = (args.data_root or Path(default_root)).resolve()
    checkpoint, work_dir = args.checkpoint.resolve(), args.work_dir.resolve()
    existing = work_dir.exists() and any(work_dir.iterdir())
    if existing and not args.stage2 and args.resume_from is None:
        parser.error(f'Use an empty work directory: {work_dir}')
    if (not existing and args.resume_from is None and
            args.stage1_checkpoint is None and not checkpoint.is_file()):
        parser.error(f'Checkpoint not found: {checkpoint}')
    environment = os.environ.copy()
    python_path = environment.get('PYTHONPATH')
    environment['PYTHONPATH'] = (os.pathsep.join((str(ROOT), python_path))
                                 if python_path else str(ROOT))
    environment['TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD'] = '1'
    if args.coco_hand_joint:
        for subset in ('train', 'val'):
            annotation = data_root / 'annotations' / f'coco_wholebody_{subset}_v1.0.json'
            if not annotation.is_file():
                parser.error(f'No WholeBody annotations at {annotation}')
        work_dir.mkdir(parents=True, exist_ok=True)
        train_coco_hand_joint(checkpoint, data_root, work_dir, args, environment)
        return

    for split in ('train', 'eval'):
        if not any((data_root / split).glob('*/annotation.json')):
            parser.error(f'No task annotations under {data_root / split}')
    work_dir.mkdir(parents=True, exist_ok=True)
    options = [
        f'data.train.keypoint_dir={data_root / "train"}',
        f'data.val.keypoint_dir={data_root / "train"}',
        f'data.test.keypoint_dir={data_root / "eval"}',
        f'data.samples_per_gpu={args.batch_size}',
    ]
    best_config = STAGE1
    reuse_stage1 = existing or args.stage1_checkpoint is not None
    evaluation_dir = work_dir / ('eval_after_stage2' if reuse_stage1 else 'eval')
    if reuse_stage1 and ((work_dir / 'stage2').exists() or evaluation_dir.exists()):
        parser.error('Stage 2 or its evaluation directory already exists')
    if args.stage1_checkpoint is not None:
        best, best_epe = args.stage1_checkpoint.resolve(), float('inf')
        stages = [(2, STAGE2)]
    elif existing:
        from mmcv import Config

        try:
            best, best_epe = best_checkpoint(
                work_dir / 'stage1', Config.fromfile(str(STAGE1)).total_epochs)
        except RuntimeError as error:
            parser.error(str(error))
        print(f'Reusing completed stage 1: {best} (EPE {best_epe:.4f})',
              flush=True)
        stages = [(2, STAGE2)]
    else:
        best = work_dir / 'huge_body17_init.pth'
        prepare_checkpoint(checkpoint, best, allow_body17=True)
        best_epe = float('inf')
        stages = [(1, STAGE1), (2, STAGE2)] if args.stage2 else [(1, STAGE1)]

    with ExitStack() as stack:
        if args.yolo_weights is not None:
            device = torch.device(args.yolo_device)
            boxes = detect_training_person_boxes(
                data_root, args.yolo_weights.resolve(), device,
                args.yolo_bbox_thr)
            if device.type == 'cuda':
                torch.cuda.empty_cache()
            # Child processes and distributed workers reopen this anonymous
            # memory file while the launcher keeps its descriptor alive.
            box_stream = stack.enter_context(TemporaryFile(
                mode='w+', encoding='utf-8', dir='/dev/shm'))
            json.dump(boxes, box_stream, allow_nan=False)
            box_stream.flush()
            del boxes
            box_path = f'/proc/{os.getpid()}/fd/{box_stream.fileno()}'
            options += [
                f'data.{split}.person_bbox_file={box_path}'
                for split in ('train', 'val', 'test')
            ]

        for number, config in stages:
            directory = work_dir / f'stage{number}'
            directory.mkdir()
            train(config, directory, best, options, args, environment)
            candidate, epe = best_checkpoint(directory)
            if epe < best_epe:
                best, best_config, best_epe = candidate, config, epe

        evaluation_dir.mkdir()
        command = [sys.executable, 'tools/test.py', str(best_config), str(best),
                   '--work-dir', str(evaluation_dir),
                   '--cfg-options', *options]
        with (evaluation_dir / 'evaluation.log').open('w') as stream:
            print(f'Checkpoint: {best}', file=stream, flush=True)
            result = subprocess.run(command, cwd=ROOT, env=environment,
                                    stdout=stream, stderr=subprocess.STDOUT)
    log_path = evaluation_dir / 'evaluation.log'
    print(f'Chosen checkpoint: {best}\nEvaluation log: {log_path}', flush=True)
    result.check_returncode()
    for metric in re.findall(
            r'(?:EPE|PCK|TruncationAccuracy): [^\r\n]+', log_path.read_text()):
        print(metric)


if __name__ == '__main__':
    main()
