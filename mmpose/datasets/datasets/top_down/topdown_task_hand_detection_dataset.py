"""Mixed keypoint_2d and detection_2d task exports for joint training."""
import json
import logging
import math
from collections import OrderedDict
from pathlib import Path

import numpy as np

from ...builder import DATASETS
from ..base import Kpt2dSviewRgbImgTopDownDataset

logger = logging.getLogger('mmpose')


@DATASETS.register_module()
class TopDownTaskHandDetectionDataset(Kpt2dSviewRgbImgTopDownDataset):
    """Read native keypoint and hand-box task exports for joint training.

    keypoint_2d tasks contribute single-person frames with six arm joints
    (export category IDs 16..21 map to model joints 5..10) and unknown hand
    labels (-1), so only the pose and truncation heads receive supervision.
    detection_2d tasks contribute left/right hand boxes with zero keypoint
    weights. By default the egobody box (when annotated) provides the person
    crop; frames without one fall back to a full-frame crop. Set either data directory to None to
    use only the other annotation type. An optional person_bbox_file supplies
    YOLO boxes for keypoint samples, keyed by absolute image path. Training
    supervision and EPE use joints within the box expanded by 20 image pixels.
    With with_body_boxes=True, detection samples use the cached proposals as
    crops and supervise body-box refinement with egobody annotations.

    Splits are made at task level: with ``val_ratio=0.2`` every fifth sorted
    task directory becomes a validation task, keeping same-video frames out
    of the opposite split. Frames that violate the single-person assumption
    (duplicated joints or hand boxes) are skipped with a warning.
    """

    JOINT_NAMES = ('left_shoulder', 'right_shoulder', 'left_elbow',
                   'right_elbow', 'left_wrist', 'right_wrist')
    HAND_SLOTS = {'left_hand': 0, 'right_hand': 1}
    PERSON_BOX_LABEL_MARGIN = 20.

    def __init__(self, keypoint_dir, detection_dir, data_cfg, pipeline,
                 dataset_info, test_mode=False, split='train',
                 val_ratio=0.2, keep_truncated=True,
                 absent_hand_as_negative=True, person_bbox_file=None,
                 with_body_boxes=False):
        if split not in ('train', 'val', 'all'):
            raise ValueError('split must be train, val or all')
        if not 0 < val_ratio < 1:
            raise ValueError('Require 0 < val_ratio < 1')
        self.split = split
        self.val_ratio = val_ratio
        self.keep_truncated = keep_truncated
        self.absent_hand_as_negative = absent_hand_as_negative
        self.with_body_boxes = with_body_boxes
        if with_body_boxes and (person_bbox_file is None or
                                keypoint_dir not in (None, 'None')):
            raise ValueError('Body box refinement requires detection-only data '
                             'and a person box cache')
        self.person_boxes = None
        if person_bbox_file is not None:
            with open(person_bbox_file) as stream:
                cache = json.load(stream)
            self.person_boxes = cache.get('person_boxes', cache)
        super().__init__(ann_file='', img_prefix='', data_cfg=data_cfg,
                         pipeline=pipeline, dataset_info=dataset_info,
                         coco_style=False, test_mode=test_mode)
        if self.ann_info['num_joints'] != 17:
            raise ValueError('This task mapping requires a 17-joint model')
        self.db = self._get_db(keypoint_dir, detection_dir)
        self.num_images = len(self.db)

    def _task_dirs(self, root, task_type):
        root = Path(root)
        if not root.is_dir():
            raise FileNotFoundError(f'Missing task root: {root}')
        dirs = sorted(p for p in root.iterdir()
                      if p.is_dir() and (p / 'annotation.json').is_file())
        if not dirs:
            raise FileNotFoundError(f'No tasks under: {root}')
        step = max(1, int(round(1.0 / self.val_ratio)))
        if self.split == 'all':
            selected = dirs
        else:
            selected = [d for i, d in enumerate(dirs)
                        if (i + 1) % step == 0] if self.split == 'val' else [
                            d for i, d in enumerate(dirs)
                            if (i + 1) % step != 0]
            if not selected:
                raise ValueError(
                    f'No {self.split} tasks under {root}; adjust val_ratio')
        for directory in selected:
            with open(directory / 'annotation.json') as stream:
                task = json.load(stream)
            if task['task_type'] != task_type:
                raise ValueError(
                    f'Expected {task_type} export in {directory}, '
                    f"found {task['task_type']}")
            yield directory, task

    def _cached_person_box(self, image):
        path = str(image.absolute())
        if path not in self.person_boxes:
            raise ValueError(f'Missing person box cache entry: {path}')
        return self.person_boxes[path]

    def _keypoint_crop(self, image, width, height, joints, visible):
        aspect = self.ann_info['image_size'][0] / self.ann_info['image_size'][1]
        if self.person_boxes is not None:
            detection = self._cached_person_box(image)
            if detection is not None:
                x1, y1, x2, y2, score = detection
                w, h = x2 - x1, y2 - y1
                center = np.array([x1 + w / 2, y1 + h / 2], dtype=np.float32)
                crop_size = np.array([max(w, h * aspect), max(h, w / aspect)],
                                     dtype=np.float32) * 1.25
                margin = self.PERSON_BOX_LABEL_MARGIN
                lower = [x1 - margin, y1 - margin]
                upper = [x2 + margin, y2 + margin]
                xy = joints[:, :2]
                mask = ((xy >= lower) & (xy <= upper)).all(axis=1)
                mask &= visible[:, 0] > 0
                return [x1, y1, w, h], center, crop_size / 200, score, mask
        center = np.array([width / 2, height / 2], dtype=np.float32)
        scale = np.array([max(width, height * aspect), max(height, width / aspect)],
                         dtype=np.float32) / 200 * 1.25
        return [0, 0, width, height], center, scale, 1., None

    def _keypoint_records(self, root, start_id):
        records = []
        fallback_count = 0
        skipped_count = 0
        root = Path(root)
        for directory, task in self._task_dirs(root, 'keypoint_2d'):
            images = directory / 'images'
            indices = set()
            for frame in sorted(task['frames'],
                                key=lambda f: f['frame_index']):
                if not frame['annotated']:
                    continue
                index = frame['frame_index']
                if index in indices:
                    raise ValueError(f'Duplicate frame_index: {index}')
                indices.add(index)
                name = Path(frame['file_name'])
                if name.is_absolute() or '..' in name.parts:
                    raise ValueError(f'Unsafe image path: {name}')
                candidates = [images / name,
                              images / f'{index:06d}_{name}']
                image = next((p for p in candidates if p.is_file()), None)
                if image is None:
                    raise FileNotFoundError(
                        f'Image missing for frame {index} in {directory}')
                width, height = int(frame['width']), int(frame['height'])
                if width <= 1 or height <= 1:
                    raise ValueError('Image dimensions must exceed one pixel')
                joints = np.zeros((17, 3), dtype=np.float32)
                visible = np.zeros((17, 3), dtype=np.float32)
                truncation = np.full(17, -1, dtype=np.int64)
                seen = set()
                duplicate = False
                for point in frame['instances']:
                    category = int(point['category_id'])
                    if category not in range(16, 22):
                        raise ValueError(f'Unknown category ID: {category}')
                    if category in seen:
                        # A duplicate arm joint means the frame breaks the
                        # single-person assumption; drop it.
                        logger.warning(
                            'Skipping keypoint frame %s of %s: duplicate '
                            'joint %s', index, directory, category)
                        duplicate = True
                        break
                    seen.add(category)
                    expected = f'{self.JOINT_NAMES[category - 16]}_{category}'
                    if point['category'] != expected:
                        raise ValueError(
                            f'Unexpected category: {point["category"]}')
                    attrs = point['attrs']['level_2']
                    if any(attrs[k] not in (0, 1)
                           for k in ('truncation', 'occlusion')):
                        raise ValueError(
                            'Truncation/occlusion must be 0 or 1')
                    x, y = float(point['x']), float(point['y'])
                    finite = math.isfinite(x) and math.isfinite(y)
                    if not (finite and 0 <= x <= width and 0 <= y <= height):
                        # Keep the rounding tolerance for untruncated points.
                        near_edge = -1 <= x <= width + 1 and -1 <= y <= height + 1
                        if not finite or not (attrs['truncation'] or near_edge):
                            raise ValueError(
                                f'Invalid coordinate ({x}, {y}) for joint '
                                f'{category} in frame {index} of {directory} '
                                f'(image size {width}x{height})')
                        logger.warning(
                            'Clipping out-of-image joint %s in frame %s of '
                            '%s', category, index, directory)
                        x = min(max(x, 0.0), width - 1)
                        y = min(max(y, 0.0), height - 1)
                    if attrs['truncation'] and not self.keep_truncated:
                        continue
                    joint = category - 11
                    joints[joint, :2] = [
                        min(x, width - 1), min(y, height - 1)]
                    visible[joint, :2] = 1
                    truncation[joint] = attrs['truncation']
                if duplicate or not visible.any():
                    continue
                bbox, center, scale, score, mask = self._keypoint_crop(
                    image, width, height, joints, visible)
                if mask is not None and not self.test_mode:
                    if not mask.any():
                        skipped_count += 1
                        continue
                    joints[~mask] = 0
                    visible[~mask] = 0
                    truncation[~mask] = -1
                fallback_count += bbox == [0, 0, width, height]
                record = dict(
                    image_file=str(image), center=center, scale=scale,
                    bbox=bbox, rotation=0, bbox_score=score,
                    pck_size=(width, height),
                    joints_3d=joints, joints_3d_visible=visible,
                    truncation=truncation,
                    hand_boxes=np.zeros((2, 4), dtype=np.float32),
                    hand_label=np.full(2, -1, dtype=np.int64),
                    dataset=self.dataset_name, bbox_id=start_id + len(records))
                if mask is not None and self.test_mode:
                    record['epe_mask'] = mask
                records.append(record)
        if self.person_boxes is not None:
            logger.info('Person crops (%s): %d/%d full-frame fallbacks, '
                        '%d skipped with no joints in the expanded box',
                        self.split, fallback_count, len(records), skipped_count)
        return records

    def _detection_records(self, root, start_id):
        records = []
        for directory, task in self._task_dirs(root, 'detection_2d'):
            images = directory / 'images'
            indices = set()
            for frame in sorted(task['frames'],
                                key=lambda f: f['frame_index']):
                if not frame['annotated']:
                    continue
                index = frame['frame_index']
                if index in indices:
                    raise ValueError(f'Duplicate frame_index: {index}')
                indices.add(index)
                name = Path(frame['file_name'])
                if name.is_absolute() or '..' in name.parts:
                    raise ValueError(f'Unsafe image path: {name}')
                candidates = [images / name,
                              images / f'{index:06d}_{name}']
                image = next((p for p in candidates if p.is_file()), None)
                if image is None:
                    raise FileNotFoundError(
                        f'Image missing for frame {index} in {directory}')
                width, height = int(frame['width']), int(frame['height'])
                hands = {0: None, 1: None}
                body_box = None
                duplicate = False
                for instance in frame['instances']:
                    category = instance['category']
                    box = instance.get('bbox')
                    if box is None or len(box) != 4:
                        raise ValueError(
                            f'Missing bbox in frame {index} of {directory}')
                    x, y, w, h = (float(v) for v in box)
                    if not (math.isfinite(x) and math.isfinite(y)
                            and math.isfinite(w) and math.isfinite(h)
                            and w > 0 and h > 0):
                        raise ValueError(
                            f'Invalid bbox in frame {index} of {directory}')
                    if category == 'egobody':
                        body_box = (x, y, w, h)
                    elif category in self.HAND_SLOTS:
                        slot = self.HAND_SLOTS[category]
                        if hands[slot] is not None:
                            logger.warning(
                                'Skipping detection frame %s of %s: duplicate %s',
                                index, directory, category)
                            duplicate = True
                            break
                        hands[slot] = (x, y, w, h)
                    else:
                        raise ValueError(
                            f'Unknown category: {category} in {directory}')
                if duplicate:
                    continue
                proposal = (self._cached_person_box(image)
                            if self.with_body_boxes else None)
                bbox_score = 1.
                if proposal is not None:
                    x1, y1, x2, y2, bbox_score = proposal
                    # The inference pipeline treats XYXY endpoints as inclusive.
                    bbox = [x1, y1, x2 - x1 + 1., y2 - y1 + 1.]
                    center, scale = self._xywh2cs(*bbox, padding=1.25)
                elif not self.with_body_boxes and body_box is not None:
                    x, y, w, h = body_box
                    x1, y1 = max(0.0, x), max(0.0, y)
                    x2 = min(width - 1.0, x1 + w)
                    y2 = min(height - 1.0, y1 + h)
                    if x2 <= x1 or y2 <= y1:
                        raise ValueError(
                            f'Empty egobody crop in frame {index}')
                    center, scale = self._xywh2cs(
                        x1, y1, x2 - x1, y2 - y1, padding=1.25)
                    bbox = [x1, y1, x2 - x1, y2 - y1]
                else:
                    aspect = (self.ann_info['image_size'][0]
                              / self.ann_info['image_size'][1])
                    crop_width = max(width, height * aspect)
                    crop_height = max(height, width / aspect)
                    center = np.array([width / 2, height / 2],
                                      dtype=np.float32)
                    scale = np.array([crop_width, crop_height],
                                     dtype=np.float32) / 200 * 1.25
                    bbox = [0, 0, width, height]
                hand_boxes = np.zeros((2, 4), dtype=np.float32)
                labels = np.full(2, -1, dtype=np.int64)
                for slot, box in hands.items():
                    if box is None:
                        # Unannotated side: a confirmed absence only when the
                        # person was annotated (the annotator marked visible
                        # hands), otherwise unknown.
                        if body_box is not None and self.absent_hand_as_negative:
                            labels[slot] = 0
                        continue
                    x, y, w, h = box
                    labels[slot] = 1
                    hand_boxes[slot] = [x, y, w, h]
                joints = np.zeros((17, 3), dtype=np.float32)
                visible = np.zeros((17, 3), dtype=np.float32)
                record = dict(
                    image_file=str(image), center=center, scale=scale,
                    bbox=bbox, rotation=0, bbox_score=bbox_score,
                    joints_3d=joints, joints_3d_visible=visible,
                    truncation=np.full(17, -1, dtype=np.int64),
                    hand_boxes=hand_boxes, hand_label=labels,
                    dataset=self.dataset_name,
                    bbox_id=start_id + len(records))
                if self.with_body_boxes:
                    target = np.zeros(4, dtype=np.float32)
                    if body_box is not None:
                        x, y, w, h = body_box
                        lo = np.clip([x, y], 0, [width, height])
                        hi = np.clip([x + w, y + h], 0, [width, height])
                        target = np.asarray([*lo, *(hi - lo)], dtype=np.float32)
                    record.update(
                        body_box=target,
                        body_box_valid=np.bool_((target[2:] > 0).all()),
                        image_size=(width, height),
                        person_proposal=(proposal[:4] if proposal is not None
                                         else [0, 0, width - 1, height - 1]))
                records.append(record)
        return records

    def _get_db(self, keypoint_dir, detection_dir):
        # MMCV's --cfg-options parser leaves None as a string.
        if keypoint_dir in (None, 'None') and detection_dir in (None, 'None'):
            raise ValueError('Provide keypoint_dir or detection_dir')
        records = []
        if keypoint_dir not in (None, 'None'):
            records.extend(self._keypoint_records(keypoint_dir, start_id=0))
        if detection_dir not in (None, 'None'):
            records.extend(self._detection_records(
                detection_dir, start_id=len(records)))
        return records

    @staticmethod
    def _iou_xyxy(pred, gt):
        lo = np.maximum(pred[:2], gt[:2])
        hi = np.minimum(pred[2:], gt[2:])
        inter = np.clip(hi - lo, 0.0, None)
        area_p = max(0.0, (pred[2] - pred[0]) * (pred[3] - pred[1]))
        area_g = max(0.0, (gt[2] - gt[0]) * (gt[3] - gt[1]))
        union = area_p + area_g - inter[0] * inter[1]
        return float(inter[0] * inter[1] / union) if union > 0 else 0.0

    def evaluate(self, results, res_folder=None, metric='EPE', pck_thr=0.05,
                 hand_score_thr=0.5, hand_iou_thr=0.5, **kwargs):
        """Evaluate keypoints, hands, and optional body box refinement.

        Duplicate IDs from distributed sampler padding are counted once.
        Unknown labels never contribute to the metrics.
        """
        metrics = [metric] if isinstance(metric, str) else metric
        body_metrics = ('BodyBoxMeanIoU', 'BodyBoxIoU50', 'ProposalBoxMeanIoU')
        supported = ('EPE', 'PCK', 'TruncationAccuracy',
                     'HandExistAccuracy', 'HandBoxIoU50', *body_metrics)
        evaluate_body = any(name in body_metrics for name in metrics)
        if evaluate_body and not self.with_body_boxes:
            raise ValueError('Body box metrics require with_body_boxes=True')
        for name in metrics:
            if name not in supported:
                raise KeyError(f'Unsupported metric: {name}')
        predictions = {}
        for batch in results:
            hand_detections = batch.get('hand_detections')
            for i, index in enumerate(batch['bbox_ids']):
                predictions.setdefault(index, (
                    batch['preds'][i],
                    batch.get('truncation_prob',
                              [None] * len(batch['preds']))[i],
                    None if hand_detections is None else {
                        key: value[i]
                        for key, value in hand_detections.items()},
                    batch['body_boxes'][i] if evaluate_body else None))
        errors, correct, classified = [], [], []
        exist_total, iou50_total = [], []
        body_ious, proposal_ious = [], []
        for record in self.db:
            if record['bbox_id'] not in predictions:
                raise ValueError(
                    f'Missing prediction for frame {record["bbox_id"]}')
            points, probability, hands, body = predictions[record['bbox_id']]
            if evaluate_body and record['body_box_valid']:
                gt = record['body_box']
                gt_xyxy = np.concatenate((gt[:2], gt[:2] + gt[2:]))
                limits = record['image_size'] * 2
                body_ious.append(self._iou_xyxy(np.clip(body, 0, limits), gt_xyxy))
                proposal = np.clip(record['person_proposal'], 0, limits)
                proposal_ious.append(self._iou_xyxy(proposal, gt_xyxy))
            label = record['hand_label']
            if hands is not None:
                scores = np.asarray(hands['scores'], dtype=np.float64)
                boxes = np.asarray(hands['boxes'], dtype=np.float64)
                for side in range(2):
                    if label[side] in (0, 1):
                        exist_total.append(
                            (scores[side] >= hand_score_thr) == label[side])
                    if label[side] == 1:
                        gt = record['hand_boxes'][side]
                        gt_xyxy = [gt[0], gt[1], gt[0] + gt[2],
                                   gt[1] + gt[3]]
                        iou50_total.append(
                            self._iou_xyxy(boxes[side], gt_xyxy)
                            >= hand_iou_thr)
            mask = record['joints_3d_visible'][:, 0] > 0
            if mask.any():
                delta = points[:, :2] - record['joints_3d'][:, :2]
                epe_mask = record.get('epe_mask', mask)
                errors.extend(np.linalg.norm(delta[epe_mask], axis=1))
                pck_size = record.get('pck_size', record['bbox'][2:])
                normalized = delta / np.array(pck_size)
                correct.extend(
                    np.linalg.norm(normalized[mask], axis=1) <= pck_thr)
                if 'TruncationAccuracy' in metrics:
                    if probability is None:
                        raise ValueError(
                            'TruncationAccuracy requires truncation_prob')
                    known = record['truncation'] >= 0
                    if (probability[known] < 0).any():
                        raise ValueError(
                            'Missing truncation predictions for labeled '
                            'joints')
                    classified.extend(
                        (probability[known] >= .5)
                        == record['truncation'][known])
        values = dict(
            EPE=float(np.mean(errors)) if errors else float('nan'),
            PCK=float(np.mean(correct)) if correct else float('nan'),
            TruncationAccuracy=(float(np.mean(classified))
                                if classified else float('nan')),
            HandExistAccuracy=(float(np.mean(exist_total))
                               if exist_total else float('nan')),
            HandBoxIoU50=(float(np.mean(iou50_total))
                          if iou50_total else float('nan')),
            BodyBoxMeanIoU=float(np.mean(body_ious)) if body_ious else float('nan'),
            BodyBoxIoU50=(float(np.mean(np.asarray(body_ious) >= .5))
                          if body_ious else float('nan')),
            ProposalBoxMeanIoU=(float(np.mean(proposal_ious))
                                if proposal_ious else float('nan')))
        return OrderedDict((name, values[name]) for name in metrics)
