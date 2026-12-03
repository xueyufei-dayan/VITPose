"""Predict 6-point body pose, truncation and hand boxes on GoPro frames.

Merged from the former visualize_gopro.py and predict_gopro_hand_joint.py:
one script that renders arm-skeleton + hand-box videos and images and exports
prelabels in the annotation-tool format (prelabel.json for keypoint_2d,
prelabel_detection.json for detection_2d). The submission package samples one
frame every five seconds and shares the original images.zip between both label files
in <output>/<sequence>/<camera>, defaulting to camera_front.

Person boxes come from YOLO when --yolo-weights is supplied, otherwise from
keypoints.json when available. Frames without a detection fall back to a
full-frame box (egocentric wearer).
The model's hand_detections from forward_test are already in original-image
xyxy coordinates, so this script drives the model directly instead of using
inference_top_down_pose_model, which drops hand_detections.
Keypoints within 10 px of the outside of the image are clipped to the image
edge and marked truncated before drawing and prelabel export.
Truncated shoulders require an output for the same-side elbow or a shoulder
score of at least 0.70.
"""
import argparse
import json
import math
import os
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import cv2
import numpy as np
import torch
from mmcv.parallel import MMDataParallel, collate, scatter
from mmpose.apis import init_pose_model
from mmpose.apis.inference import load_pose_checkpoint
from mmpose.core.post_processing.post_transforms import (clip_near_boundary,
                                                         filter_truncated_shoulders,
                                                         keypoints_in_frame)
from mmpose.datasets.dataset_info import DatasetInfo
from mmpose.datasets.pipelines import Compose

JOINTS = [  # (model joint, category name, category_id, short label)
    (5, 'left_shoulder_16', '16', 'L-shoulder'),
    (6, 'right_shoulder_17', '17', 'R-shoulder'),
    (7, 'left_elbow_18', '18', 'L-elbow'),
    (8, 'right_elbow_19', '19', 'R-elbow'),
    (9, 'left_wrist_20', '20', 'L-wrist'),
    (10, 'right_wrist_21', '21', 'R-wrist'),
]
ARM_LINKS = [(5, 7), (6, 8), (7, 9), (8, 10)]  # shoulder->elbow, elbow->wrist
HANDS = [('left_hand', '1'), ('right_hand', '2')]
EGO_BODY = ('egobody', '3')
SUBMISSION_INTERVAL_SECONDS = 5

LEFT_COLOR = (255, 128, 0)    # BGR orange
RIGHT_COLOR = (51, 153, 255)  # BGR blue
TRUNC_COLOR = (0, 0, 255)     # BGR red

KP_ATTR_CONFIG = {
    'level1': [{'id': jid, 'name': name} for _, name, jid, _ in JOINTS],
    'level2': [
        {'name': 'occlusion', 'note': '遮挡', 'enum': [0, 1],
         'values': [{'name': 'occlusion', 'note': '遮挡', 'default': 0}],
         'default': 'occlusion', 'options': ['occlusion'], 'default_value': 0},
        {'name': 'truncation', 'note': '截断', 'enum': [0, 1],
         'values': [{'name': 'truncation', 'note': '截断', 'default': 0}],
         'default': 'truncation', 'options': ['truncation'],
         'default_value': 0}],
    'level3': [
        {'name': 'difficulty', 'note': '难易程度', 'enum': [0, 1, 2],
         'values': [{'name': 'difficulty', 'note': '难易程度', 'default': 0}],
         'default': 'difficulty', 'options': ['difficulty'],
         'default_value': 0}],
}
DET_ATTR_CONFIG = {
    'level1': [{'id': jid, 'name': name}
               for name, jid in HANDS + [EGO_BODY]],
    'level2': [
        {'name': 'truncation', 'note': '截断', 'enum': [0, 1],
         'values': [{'name': 'truncation', 'note': '截断', 'default': 0}],
         'default': 'truncation', 'options': ['truncation'],
         'default_value': 0}],
    'level3': [],
}


def crop_center_scale(bbox_xywh, image_size):
    """Same math as TopDownCocoDataset._xywh2cs with 1.25 padding."""
    x, y, w, h = bbox_xywh
    center = np.array([x + w * 0.5, y + h * 0.5], dtype=np.float32)
    aspect = image_size[0] / image_size[1]
    w = max(w, h * aspect)
    h = max(h, w / aspect)
    scale = np.array([w, h], dtype=np.float32) * 1.25 / 200.0
    return center, scale


def make_record(path, bbox_xyxy_score, data_cfg, bbox_id, dataset_info):
    x1, y1, x2, y2, score = bbox_xyxy_score
    image_size = data_cfg['image_size']
    num_joints = data_cfg['num_joints']
    center, scale = crop_center_scale([x1, y1, x2 - x1, y2 - y1], image_size)
    return dict(
        image_file=str(path), center=center, scale=scale,
        bbox=[x1, y1, x2 - x1, y2 - y1], rotation=0,
        bbox_score=float(score), bbox_id=bbox_id,
        ann_info={'image_size': np.array(image_size),
                  'heatmap_size': np.array(data_cfg['heatmap_size']),
                  'num_joints': num_joints, 'flip_pairs': dataset_info.flip_pairs},
        joints_3d=np.zeros((num_joints, 3), dtype=np.float32),
        joints_3d_visible=np.zeros((num_joints, 3), dtype=np.float32),
        truncation=np.full(num_joints, -1, dtype=np.int64),
        hand_boxes=np.zeros((2, 4), dtype=np.float32),
        hand_label=np.full(2, -1, dtype=np.int64),
        dataset=dataset_info.dataset_name)


def visible_keypoints(keypoints, width, height, threshold):
    return keypoints_in_frame(keypoints, width, height) & (keypoints[:, 2] >= threshold)


def draw_frame(img, keypoints, truncated, hand_boxes, hand_scores,
               hand_truncated, kpt_thr, hand_score_thr, *, visible=None):
    """Draw the arm skeleton (shoulder->elbow->wrist), truncation marks and
    hand boxes; returns the image."""
    if visible is None:
        height, width = img.shape[:2]
        visible = visible_keypoints(keypoints, width, height, kpt_thr)
    for i, j in ARM_LINKS:
        if not (visible[i] and visible[j]):
            continue
        pi, pj = keypoints[i], keypoints[j]
        color = LEFT_COLOR if i in (5, 7, 9) else RIGHT_COLOR
        cv2.line(img, (int(pi[0]), int(pi[1])), (int(pj[0]), int(pj[1])),
                 color, 3)
    for joint, name, _, _ in JOINTS:
        if not visible[joint]:
            continue
        x, y = keypoints[joint, :2]
        color = LEFT_COLOR if 'left' in name else RIGHT_COLOR
        cv2.circle(img, (int(x), int(y)), 5, color, -1)
        if truncated[joint] == 1:
            cv2.drawMarker(img, (int(x), int(y)), TRUNC_COLOR,
                           cv2.MARKER_TILTED_CROSS, 16, 3)
    for side, (score, (name, _), color) in enumerate(
            zip(hand_scores, HANDS, (LEFT_COLOR, RIGHT_COLOR))):
        if not math.isfinite(score) or score < hand_score_thr:
            continue
        x1, y1, x2, y2 = hand_boxes[side]
        if not np.isfinite([x1, y1, x2, y2]).all():
            continue
        label = f'{name} {score:.2f}'
        if hand_truncated is not None and hand_truncated[side] == 1:
            label += ' T'
        cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
        cv2.putText(img, label, (int(x1), max(18, int(y1) - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    return img


def box_instance(category, box, width, height, score, truncated=False):
    """Convert a finite box with visible area to the platform's xywh format."""
    x1, y1, x2, y2 = map(float, box)
    if not all(map(math.isfinite, (x1, y1, x2, y2))):
        return None
    x, y = max(0., x1), max(0., y1)
    right, bottom = min(float(width), x2), min(float(height), y2)
    w, h = right - x, bottom - y
    if w <= 0 or h <= 0:
        return None
    name, category_id = category
    cut = (x, y, right, bottom) != (x1, y1, x2, y2)
    return dict(category=name, category_id=category_id, score=score,
                x=x, y=y, w=w, h=h, bbox=[x, y, w, h],
                attrs={'truncation': int(truncated or cut)})


def make_frame_record(path, frame_index, width, height, keypoints,
                      truncated, person_bbox_xyxy, hand_boxes, hand_scores,
                      hand_truncated, kpt_thr, hand_score_thr, fallback,
                      *, visible=None):
    """Build prelabel.json (keypoint_2d) and prelabel_detection.json
    (detection_2d) frame entries in the annotation-tool format."""
    kp_instances = []
    if visible is None:
        visible = visible_keypoints(keypoints, width, height, kpt_thr)
    for joint, name, category_id, _ in JOINTS:
        if not visible[joint]:
            continue
        x, y, score = map(float, keypoints[joint])
        kp_instances.append(dict(
            category=name, category_id=category_id,
            x=x, y=y, score=score,
            attrs={'level_2': {'occlusion': 0,
                               'truncation': int(truncated[joint] == 1)},
                   'level_3': {'difficulty': 0}}))

    det_instances = []
    body = box_instance(EGO_BODY, person_bbox_xyxy[:4], width, height,
                        None if fallback else float(person_bbox_xyxy[4]))
    if body is not None:
        det_instances.append(body)
    for side, (score, category) in enumerate(zip(hand_scores, HANDS)):
        if not math.isfinite(score) or score < hand_score_thr:
            continue
        hand = box_instance(category, hand_boxes[side], width, height,
                            float(score), hand_truncated[side] == 1)
        if hand is not None:
            det_instances.append(hand)

    record = dict(frame_index=frame_index, file_name=path.name,
                  width=width, height=height)
    timestamp = int(path.stem) if path.stem.isdigit() else None
    if timestamp is not None:
        record['timestamp_ns'] = timestamp
    kp_frame = dict(record, annotated=bool(kp_instances),
                    instances=kp_instances)
    det_frame = dict(record, annotated=bool(det_instances),
                     instances=det_instances)
    if fallback:
        det_frame['egobody_source'] = 'full-frame-fallback'
    return kp_frame, det_frame


def sample_submission_frames(images, kp_frames, det_frames, fps, stride):
    """Keep the first predicted frame in each submission interval."""
    if all(image.stem.isdecimal() for image in images):
        start_ns = int(images[0].stem)
        interval_ns = SUBMISSION_INTERVAL_SECONDS * 1_000_000_000
        interval_by_name = {
            image.name: (int(image.stem) - start_ns) // interval_ns
            for image in images
        }
    else:
        frames_per_interval = fps * SUBMISSION_INTERVAL_SECONDS
        interval_by_name = {
            image.name: int(index * stride / frames_per_interval)
            for index, image in enumerate(images)
        }
    sampled_kp, sampled_det = [], []
    seen_intervals = set()
    for kp_frame, det_frame in zip(kp_frames, det_frames):
        interval = interval_by_name[kp_frame['file_name']]
        if interval in seen_intervals:
            continue
        seen_intervals.add(interval)
        frame_index = len(sampled_kp)
        sampled_kp.append(dict(kp_frame, frame_index=frame_index))
        sampled_det.append(dict(det_frame, frame_index=frame_index))
    return sampled_kp, sampled_det


def export_prelabels(directory, image_dir, kp_frames, det_frames):
    """Write the matching original images and both annotation tasks."""
    directory.mkdir(parents=True, exist_ok=True)
    metadata = dict(version='prelabel-v1.0', label_version='prelabel',
                    exported_at=datetime.now().astimezone().isoformat(timespec='seconds'))
    with TemporaryDirectory(dir=directory) as temporary:
        staging = Path(temporary)
        for filename, task_type, config, frames in (
                ('prelabel.json', 'keypoint_2d', KP_ATTR_CONFIG, kp_frames),
                ('prelabel_detection.json', 'detection_2d', DET_ATTR_CONFIG, det_frames)):
            with (staging / filename).open('w', encoding='utf-8') as stream:
                json.dump(dict(metadata, task_type=task_type, attr_config=config,
                               frames=frames), stream, ensure_ascii=False,
                          indent=2, allow_nan=False)
        with ZipFile(staging / 'images.zip', 'w') as archive:
            for frame in kp_frames:
                name = frame['file_name']
                archive.write(image_dir / name, arcname=name)
        for filename in ('prelabel.json', 'prelabel_detection.json', 'images.zip'):
            (staging / filename).replace(directory / filename)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=Path(
        '/data_hdd/xueyufei/data/gopro/GX010176'))
    parser.add_argument('--config', required=True, type=str)
    parser.add_argument('--checkpoint', default='work_dirs/'
                        'ViTPose_task_hand_joint/stage2/best_EPE_epoch_21.pth')
    person_boxes = parser.add_mutually_exclusive_group()
    person_boxes.add_argument('--detections', type=Path,
                              help='keypoints.json with person boxes; '
                                   'default <sequence>/vitpose_output/keypoints.json '
                                   'when present')
    person_boxes.add_argument('--yolo-weights', type=Path,
                              default='/data_hdd/models/_DATA/yolodet_person/yolo11n.pt',
                              help='local Ultralytics YOLO weights (COCO person '
                                   'class 0) for detecting boxes on each frame')
    parser.add_argument('--output', type=Path, default=None,
                        help='default <input>/task_hand_joint_output; '
                             'submission files go in <output>/<sequence>/<camera>')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--stride', type=int, default=1)
    parser.add_argument('--max-frames', type=int, default=0, help='0 means all')
    parser.add_argument('--fps', type=float, default=30,
                        help='source FPS for visualization and for submission '
                             'sampling when filenames lack timestamps')
    parser.add_argument('--max-width', type=int, default=1280)
    parser.add_argument('--kpt-thr', type=float, default=0.5,
                        help='draw/prelabel threshold; the task model '
                             'outputs compressed confidence on this domain')
    parser.add_argument('--joint-outside-clip-px', type=float, default=10,
                        help='max out-of-frame distance per axis for clipping and '
                             'marking keypoints truncated (default: %(default)s; 0 disables clipping)')
    parser.add_argument('--truncated-shoulder-score-thr', type=float, default=0.70,
                        help='minimum score for a truncated shoulder without an output '
                             'on its same-side elbow (default: %(default)s; 0 disables filtering)')
    parser.add_argument('--bbox-thr', type=float, default=0.3,
                        help='minimum person-box score (also YOLO confidence)')
    parser.add_argument('--hand-score-thr', type=float, default=0.5,
                        help='minimum hand score for drawing and prelabels')
    parser.add_argument('--no-fallback', action='store_true',
                        help='skip frames without a person detection instead '
                             'of using a full-frame box')
    args = parser.parse_args()
    if (args.stride < 1 or args.max_frames < 0
            or not math.isfinite(args.fps) or args.fps <= 0):
        parser.error('stride >= 1, max-frames >= 0, finite fps > 0 required')
    if args.batch_size < 1 or args.max_width < 1:
        parser.error('batch-size and max-width must be positive')
    if not all(map(math.isfinite, (args.kpt_thr, args.bbox_thr, args.hand_score_thr))):
        parser.error('score thresholds must be finite')
    if args.yolo_weights is not None and not 0 <= args.bbox_thr <= 1:
        parser.error('--bbox-thr must be between 0 and 1 for YOLO')
    if not math.isfinite(args.joint_outside_clip_px) or args.joint_outside_clip_px < 0:
        parser.error('--joint-outside-clip-px must be a finite nonnegative distance')
    if not (math.isfinite(args.truncated_shoulder_score_thr)
            and args.truncated_shoulder_score_thr >= 0):
        parser.error('--truncated-shoulder-score-thr must be finite and nonnegative')

    image_dir = (args.input / 'camera_front'
                 if (args.input / 'camera_front').is_dir() else args.input)
    images = sorted(p for p in image_dir.iterdir()
                    if p.is_file() and p.suffix.lower() in
                    {'.png', '.jpg', '.jpeg'})[::args.stride]
    if args.max_frames:
        images = images[:args.max_frames]
    if not images:
        raise RuntimeError(f'No PNG/JPG images found in {image_dir}')

    device = torch.device(args.device)
    if device.type not in ('cpu', 'cuda'):
        parser.error('--device must be cpu or cuda[:index]')
    if device.type == 'cuda' and device.index is None:
        device = torch.device('cuda', torch.cuda.current_device())
    is_camera_dir = image_dir.name.startswith('camera_')
    sequence = image_dir.parent if is_camera_dir else image_dir
    camera = image_dir.name if is_camera_dir else 'camera_front'
    by_name = {}
    detector = None
    detector_settings = None
    if args.yolo_weights is not None:
        if not args.yolo_weights.is_file():
            parser.error(f'YOLO weights file not found: {args.yolo_weights}')
        try:
            from ultralytics import YOLO
        except ModuleNotFoundError as exc:
            if exc.name != 'ultralytics':
                raise
            parser.error('--yolo-weights requires ultralytics in the inference environment')
        detector = YOLO(str(args.yolo_weights), task='detect')
        detector_settings = dict(conf=args.bbox_thr, iou=0.7, imgsz=640,
                                 classes=[0], device=device, verbose=False)
    else:
        detection_file = args.detections or sequence / 'vitpose_output/keypoints.json'
        if args.detections is not None or detection_file.exists():
            with detection_file.open() as stream:
                detections = json.load(stream)
            for item in detections['items']:
                for frame in item['frames']:
                    by_name[Path(frame['image']).name] = frame

    # This checkpoint was produced by our own training run (legacy MMCV format).
    os.environ['TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD'] = '1'
    model = init_pose_model(args.config, device='cpu')
    load_pose_checkpoint(model, args.checkpoint, allow_missing_body_box=True)
    pipeline = Compose(model.cfg.data.test.pipeline)
    data_cfg = model.cfg.data.test.data_cfg
    dataset_info = DatasetInfo(model.cfg.data.test.dataset_info)
    if device.type == 'cuda':
        model = MMDataParallel(model.to(device), device_ids=[device.index])

    output = args.output or (args.input / 'task_hand_joint_output')
    submission_dir = output / sequence.resolve().name / camera
    prediction_dir = output / 'predictions'
    prediction_dir.mkdir(parents=True, exist_ok=True)
    writer = None
    size = None
    kp_frames, det_frames = [], []
    stats = dict(frames=0, fallback_frames=0, skipped_joints=0,
                 exported_joints=0, clipped_exported_joints=0, egobody_boxes=0, hand_boxes=0,
                 hands_skipped_low_score=0, suppressed_truncated_shoulders=0)
    pending = []  # (path, img, record, person_bbox, fallback)

    @torch.no_grad()
    def flush():
        nonlocal writer, size, stats
        if not pending:
            return
        batch = [pipeline(dict(record)) for record in
                 (entry[2] for entry in pending)]
        data = collate(batch, samples_per_gpu=len(batch))
        if device.type == 'cuda':
            # MMDataParallel scatters DataContainers onto the GPU itself.
            result = model(return_loss=False, **data)
        else:
            result = model(return_loss=False, **scatter(data, [-1])[0])
        prediction = None
        hands = result.get('hand_detections')
        joint_truncation = result.get('truncated')
        for i, (path, img, _, person_bbox, fallback) in enumerate(pending):
            keypoints = result['preds'][i]
            truncated = (joint_truncation[i] if joint_truncation is not None
                         else np.zeros(len(keypoints), dtype=np.int64))
            hand_boxes, hand_scores, hand_truncated = (), (), None
            if hands is not None:
                hand_boxes = hands['boxes'][i]
                hand_scores = hands['scores'][i]
                hand_truncated = hands['truncated'][i]
            h, w = img.shape[:2]
            clipped = None
            if args.joint_outside_clip_px:
                keypoints, clipped = clip_near_boundary(
                    keypoints, w, h, args.joint_outside_clip_px)
                truncated = truncated.copy()
                truncated[clipped] = 1
            visible = visible_keypoints(keypoints, w, h, args.kpt_thr)
            if args.truncated_shoulder_score_thr:
                allowed = filter_truncated_shoulders(
                    keypoints, truncated == 1, visible, args.kpt_thr,
                    args.truncated_shoulder_score_thr)
                stats['suppressed_truncated_shoulders'] += int(np.count_nonzero(visible & ~allowed))
                visible = allowed
            if clipped is not None:
                stats['clipped_exported_joints'] += sum(
                    1 for joint, *_ in JOINTS
                    if clipped[joint] and visible[joint])
            kp_frame, det_frame = make_frame_record(
                path, stats['frames'], w, h, keypoints, truncated,
                person_bbox, hand_boxes, hand_scores, hand_truncated,
                args.kpt_thr, args.hand_score_thr, fallback, visible=visible)
            stats['skipped_joints'] += len(JOINTS) - len(kp_frame['instances'])
            stats['exported_joints'] += len(kp_frame['instances'])
            stats['egobody_boxes'] += sum(
                1 for inst in det_frame['instances']
                if inst['category'] == 'egobody')
            stats['hand_boxes'] += sum(
                1 for inst in det_frame['instances']
                if inst['category'] in ('left_hand', 'right_hand'))
            stats['hands_skipped_low_score'] += sum(
                1 for s in hand_scores if s < args.hand_score_thr)
            if prediction is None:
                prediction = img.copy()
                kp_frames.append(kp_frame)
                det_frames.append(det_frame)
            else:
                for frame, extra in ((kp_frames[-1], kp_frame),
                                     (det_frames[-1], det_frame)):
                    frame['instances'].extend(extra['instances'])
                    frame['annotated'] = bool(frame['instances'])
            draw_frame(prediction, keypoints, truncated, hand_boxes, hand_scores,
                       hand_truncated, args.kpt_thr, args.hand_score_thr, visible=visible)
            # All detections for a source frame are queued before flushing.
            if i + 1 < len(pending) and pending[i + 1][0] == path:
                continue
            if size is None:
                scale = min(1., args.max_width / w)
                size = (max(2, int(w * scale) // 2 * 2),
                        max(2, int(h * scale) // 2 * 2))
                writer = cv2.VideoWriter(
                    str(output / 'pose.mp4'), cv2.VideoWriter_fourcc(*'mp4v'),
                    args.fps / args.stride, size)
                if not writer.isOpened():
                    raise RuntimeError('Cannot create output video')
            video_frame = cv2.resize(prediction, size)
            if path.stem.isdigit():
                timestamp_label = path.stem
                font = cv2.FONT_HERSHEY_SIMPLEX
                position = (12, 30)
                cv2.putText(video_frame, timestamp_label, position, font,
                            0.7, (0, 0, 0), 4, cv2.LINE_AA)
                cv2.putText(video_frame, timestamp_label, position, font,
                            0.7, (255, 255, 255), 1, cv2.LINE_AA)
            writer.write(video_frame)
            prediction_path = prediction_dir / path.name
            if not cv2.imwrite(str(prediction_path), prediction):
                raise RuntimeError(f'Cannot write {prediction_path}')
            prediction = None
            stats['frames'] += 1
            stats['fallback_frames'] += int(fallback)
            if stats['frames'] == 1 or stats['frames'] % 25 == 0:
                print(f"[{stats['frames']}] {path.name}", flush=True)
        pending.clear()

    try:
        for path in images:
            img = cv2.imread(str(path))
            if img is None:
                raise RuntimeError(f'Cannot read {path}')
            people = []
            h, w = img.shape[:2]
            if detector is not None:
                boxes = detector.predict(img, **detector_settings)[0].boxes
                candidates = torch.cat((boxes.xyxy, boxes.conf[:, None]), dim=1)
                candidates = candidates.cpu().numpy()
            else:
                candidates = (person['bbox_xyxy_score'] for person in
                              by_name.get(path.name, {}).get('people', []))
            for candidate in candidates:
                bbox = np.asarray(candidate, dtype=np.float32)
                x1, y1, x2, y2, score = bbox
                if (np.isfinite(bbox).all() and score >= args.bbox_thr
                        and max(0, x1) < min(w, x2)
                        and max(0, y1) < min(h, y2)):
                    people.append(bbox)
            fallback = False
            if not people:
                if args.no_fallback:
                    continue
                people = [np.array([0, 0, w, h, 1.], dtype=np.float32)]
                fallback = True
            for person in people:
                pending.append((
                    path, img,
                    make_record(path, person, data_cfg, len(pending),
                                dataset_info),
                    person, fallback))
            if len(pending) >= args.batch_size:
                flush()
        flush()
    finally:
        if writer is not None:
            writer.release()

    if not kp_frames:
        raise RuntimeError('No frames were predicted; no submission was exported')
    sampled_kp, sampled_det = sample_submission_frames(
        images, kp_frames, det_frames, args.fps, args.stride)
    export_prelabels(submission_dir, image_dir, sampled_kp, sampled_det)
    report = dict(
        input=str(args.input), config=args.config, checkpoint=str(args.checkpoint),
        submission_dir=str(submission_dir.resolve()),
        source_frames=len(images), exported_frames=stats['frames'],
        submission_frames=len(sampled_kp),
        submission_interval_seconds=SUBMISSION_INTERVAL_SECONDS,
        kpt_threshold=args.kpt_thr, bbox_threshold=args.bbox_thr,
        joint_outside_clip_px=args.joint_outside_clip_px,
        truncated_shoulder_score_thr=args.truncated_shoulder_score_thr,
        suppressed_truncated_shoulders=stats['suppressed_truncated_shoulders'],
        clipped_exported_joints=stats['clipped_exported_joints'],
        hand_score_threshold=args.hand_score_thr,
        fallback_full_frame=not args.no_fallback,
        fallback_frames=stats['fallback_frames'],
        skipped_joints=stats['skipped_joints'],
        exported_joints=stats['exported_joints'],
        egobody_boxes=stats['egobody_boxes'],
        hand_boxes=stats['hand_boxes'],
        hands_skipped_low_score=stats['hands_skipped_low_score'])
    if detector is not None:
        report['person_detector'] = dict(
            type='ultralytics_yolo', weights=str(args.yolo_weights.resolve()),
            confidence_threshold=detector_settings['conf'],
            iou_threshold=detector_settings['iou'], imgsz=detector_settings['imgsz'])
    with (output / 'export_report.json').open('w', encoding='utf-8') as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2,
                  allow_nan=False)
    print(f"Done: {stats['frames']} frames, outputs: {output.resolve()}",
          flush=True)
    print(f'Submission: {len(sampled_kp)} frames, {submission_dir.resolve()}',
          flush=True)


if __name__ == '__main__':
    main()
