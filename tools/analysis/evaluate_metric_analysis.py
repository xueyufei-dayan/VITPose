"""Evaluate hand boxes and body keypoints on COCO or 2D annotation exports.

Match a prediction only to its source person and, for hands, its source side.
Pool both hand sides for aggregate ranking. Ignore unknown hand labels.
Use the full image as the person crop for exports without a person box.
"""
import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use('Agg')
import matplotlib.pyplot as plt

HAND_IOU_THRESHOLDS = np.array([0.5])
JOINT_OKS_THRESHOLD = 0.7
TRUNCATION_THRESHOLD = 0.5
JOINT_SCORE_THRESHOLD = 0.5
PCK_THRESHOLDS = np.linspace(0, 0.5, 51)
HAND_SIDES = ('lefthand', 'righthand')
EXPORT_KINDS = ('detection_2d', 'keypoint_2d')
COCO_BODY_JOINTS = 17
COCO_WHOLEBODY_JOINTS = 133
# Indices in the COCO 17-keypoint annotation order.
REPORTED_JOINTS = {
    5: 'left_shoulder',
    6: 'right_shoulder',
    7: 'left_elbow',
    8: 'right_elbow',
    9: 'left_wrist',
    10: 'right_wrist',
}


def load_samples(annotation_file, max_images):
    with annotation_file.open(encoding='utf-8') as stream:
        dataset = json.load(stream)
    people = defaultdict(list)
    person_ids = {category['id'] for category in dataset['categories']
                  if category['name'] == 'person'}
    for ann in dataset['annotations']:
        if ann['category_id'] not in person_ids or ann.get('iscrowd', False):
            continue
        if min(ann['bbox'][2:]) <= 0:
            continue
        has_hands = any(f'{side}_valid' in ann for side in HAND_SIDES)
        if ann.get('num_keypoints', 0) or has_hands:
            people[ann['image_id']].append(ann)
    images = [(image, people[image['id']]) for image in dataset['images']
              if image['id'] in people]
    return images[:max_images]


def export_tasks(root):
    annotation = root / 'annotation.json'
    return [annotation] if annotation.is_file() else sorted(root.glob('*/annotation.json'))


def export_kind(root):
    paths = export_tasks(root)
    if not paths:
        return None
    kind = json.loads(paths[0].read_text())['task_type']
    if kind not in EXPORT_KINDS:
        raise ValueError(f'Unsupported annotation task type {kind!r} in {paths[0]}')
    return kind


def load_export_samples(root, kinds, max_images=None):
    """Convert annotation exports to the same person records as COCO."""
    root = root.resolve()
    samples = []
    counts = Counter()
    excluded = []
    for kind in kinds:
        task_root = root / kind if (root / kind).is_dir() else root
        tasks = export_tasks(task_root)
        if not tasks:
            raise FileNotFoundError(f'No extracted annotation.json files under {task_root}')
        counts[kind + '_tasks'] = len(tasks)
        for annotation in tasks:
            task = json.loads(annotation.read_text())
            if task['task_type'] != kind:
                raise ValueError(f'Expected {kind} annotations in {annotation}')
            for frame in task['frames']:
                index = frame['frame_index']
                counts[kind + '_frames'] += 1
                name = frame['file_name']
                if Path(name).is_absolute() or '..' in Path(name).parts:
                    raise ValueError(f'Invalid image path in {annotation}: {name}')
                path = annotation.parent / 'images' / name
                if not path.is_file():
                    path = path.with_name(f'{index:06d}_{name}')
                if not path.is_file():
                    raise FileNotFoundError(path)
                w, h = frame['width'], frame['height']
                ids = [int(item['category_id']) for item in frame['instances']]
                reason = None
                if not frame['annotated'] or (not ids and kind != 'keypoint_2d'):
                    reason = 'no annotation'
                elif len(set(ids)) != len(ids):
                    reason = 'duplicate categories, no person grouping'
                elif any(not (0 <= item['x'] <= w and 0 <= item['y'] <= h)
                         for item in frame['instances']):
                    reason = 'out-of-bounds coordinates'
                if reason:
                    excluded.append(dict(task=task['task_name'], frame=index, reason=reason))
                    continue
                items = dict(zip(ids, frame['instances']))
                if kind == 'detection_2d':
                    if set(ids) - {1, 2, 3}:
                        raise ValueError(f'Unexpected detection category in {path}')
                    counts['detection_full_image_fallback'] += 3 not in items
                    bbox = items[3]['bbox'] if 3 in items else [0, 0, w, h]
                    person = dict(bbox=bbox, num_keypoints=0)
                    for side, category in zip(HAND_SIDES, (1, 2)):
                        person[side + '_valid'] = category in items
                        if category in items:
                            person[side + '_box'] = items[category]['bbox']
                    for item in items.values():
                        box = item['bbox']
                        if len(box) != 4 or not np.isfinite(box).all() or min(box[2:]) <= 0:
                            raise ValueError(f'Invalid box in {path}: {box}')
                else:
                    if set(ids) - set(range(16, 22)):
                        raise ValueError(f'Unexpected keypoint category in {path}')
                    points = [[0, 0, 0] for _ in range(17)]
                    for category, point in items.items():
                        points[category - 11] = [min(point['x'], w - 1), min(point['y'], h - 1), 2]
                    person = dict(bbox=[0, 0, w, h], area=w * h,
                                  num_keypoints=len(ids), keypoints=sum(points, []),
                                  missing_joints_are_absent=True)
                names = ({1: 'lefthand_box', 2: 'righthand_box'}
                         if kind == 'detection_2d' else
                         {joint + 11: name for joint, name in REPORTED_JOINTS.items()})
                person['truncation_labels'] = {
                    names[category]: item.get('attrs', {}).get('level_2', {}).get('truncation')
                    for category, item in items.items() if category in names
                }
                counts[kind + '_eligible'] += 1
                if max_images is None or counts[kind + '_eligible'] <= max_images:
                    image = dict(file_name=str(path), expected_size=(w, h))
                    samples.append((image, [person]))
                    counts[kind + '_evaluated'] += 1
    return samples, counts, excluded


def hand_iou(box, target, width, height):
    target = np.asarray(target, dtype=float).copy()
    target[2:] += target[:2]
    boundary = [width, height, width, height]
    box = np.clip(box, 0, boundary)
    target = np.clip(target, 0, boundary)
    intersection = np.maximum(
        np.minimum(box[2:], target[2:]) - np.maximum(box[:2], target[:2]), 0)
    union = (np.prod(box[2:] - box[:2]) + np.prod(target[2:] - target[:2])
             - np.prod(intersection))
    return float(np.prod(intersection) / union) if union > 0 else 0.0


def ranked_metrics(scores, qualities, positives, thresholds):
    """COCO-style 101-point interpolation for one prediction per known slot."""
    if not positives:
        raise ValueError('The selected images contain no positives for this task.')
    if not len(scores):
        return np.zeros_like(thresholds, dtype=float), np.zeros_like(thresholds, dtype=float)
    order = np.argsort(-np.asarray(scores), kind='stable')
    matches = np.asarray(qualities)[order, None] >= thresholds
    true_positives = matches.cumsum(axis=0)
    recall = true_positives / positives
    precision = true_positives / np.arange(1, len(order) + 1)[:, None]
    precision = np.maximum.accumulate(precision[::-1], axis=0)[::-1]
    interpolated = []
    for recall_column, precision_column in zip(recall.T, precision.T):
        indices = np.searchsorted(recall_column, np.linspace(0, 1, 101))
        interpolated.append(np.append(precision_column, 0)[indices].mean())
    return np.asarray(interpolated), recall[-1]


def evaluate(args, checkpoint, samples):
    import cv2
    import mmcv
    import torch
    from mmpose.apis import inference_top_down_pose_model, init_pose_model
    from mmpose.apis.inference import load_pose_checkpoint
    from mmpose.core.post_processing.post_transforms import (clip_near_boundary,
                                                             filter_truncated_shoulders,
                                                             keypoints_in_frame)
    from mmpose.datasets import DatasetInfo

    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    joint_oks_thresholds = np.array([args.joint_oks_thr])
    clip_px = args.joint_outside_clip_px
    shoulder_score_thr = args.truncated_shoulder_score_thr
    has_hand_labels = any(f'{side}_valid' in person
                          for _, people in samples for person in people
                          for side in HAND_SIDES)
    has_keypoint_exports = any(person.get('missing_joints_are_absent', False)
                               for _, people in samples for person in people)
    model = init_pose_model(str(args.config), device=args.device)
    if has_hand_labels and not hasattr(model, 'hand_box_mlp'):
        raise ValueError('The model config must enable the hand detection head.')
    info = DatasetInfo(model.cfg.data.test.dataset_info)
    is_wholebody = (info.dataset_name == 'coco_wholebody'
                    and len(info.sigmas) == COCO_WHOLEBODY_JOINTS)
    if not is_wholebody and len(info.sigmas) != COCO_BODY_JOINTS:
        raise ValueError('Expected COCO body or COCO WholeBody keypoint order.')
    load_pose_checkpoint(model, checkpoint)
    variances = (2 * info.sigmas[:COCO_BODY_JOINTS])**2
    hand_scores, hand_overlaps, hand_labels = [], [], []
    pose_scores, pose_overlaps, keypoint_errors = [], [], []
    hands_by_side = defaultdict(list)
    joints_by_name = {}
    truncation = defaultdict(list)
    clipped_by_joint = Counter()
    truncation_working_point = defaultdict(Counter)
    raw = {}

    def capture_outputs(_module, _inputs, result):
        raw['hands'] = result.get('hand_detections')
        raw['joint_truncation'] = result.get('truncation_prob')

    with model.register_forward_hook(capture_outputs):
        for image_index, (image, people) in enumerate(samples, 1):
            path = args.img_root / image['file_name']
            pixels = mmcv.imread(str(path))
            if pixels is None:
                raise ValueError(f'Cannot read image {path}')
            height, width = pixels.shape[:2]
            if 'expected_size' in image and (width, height) != image['expected_size']:
                raise ValueError(f'Image dimensions differ from annotations: {path}')
            poses, _ = inference_top_down_pose_model(
                model, pixels, person_results=[{'bbox': ann['bbox']} for ann in people],
                format='xywh', dataset_info=info)
            hands = raw['hands']
            hand_truncation = hands.get('truncation_scores') if hands is not None else None
            joint_truncation = raw['joint_truncation']
            if has_hand_labels and hands is None:
                raise ValueError('Model forward pass did not return hand detections.')
            if len(poses) != len(people):
                raise ValueError(f'Unexpected number of pose predictions for {path}')
            for index, (ann, pose) in enumerate(zip(people, poses)):
                truncation_labels = ann.get('truncation_labels', {})
                for slot, side in enumerate(HAND_SIDES):
                    valid_key = f'{side}_valid'
                    if valid_key not in ann:
                        continue
                    present = bool(ann[valid_key])
                    overlap = -1.0
                    if present:
                        overlap = hand_iou(hands['boxes'][index, slot],
                                           ann[f'{side}_box'], width, height)
                    hand_scores.append(float(hands['scores'][index, slot]))
                    hand_overlaps.append(overlap)
                    hand_labels.append(present)
                    hands_by_side[side].append((hand_scores[-1], overlap, present))
                    name = f'{side}_box'
                    label = truncation_labels.get(name)
                    if present and label in (0, 1):
                        probability = (hand_truncation[index, slot]
                                       if hand_truncation is not None else None)
                        truncation[name].append(
                            (label, overlap >= HAND_IOU_THRESHOLDS[0], probability))

                missing_is_absent = ann.get('missing_joints_are_absent', False)
                if not ann.get('num_keypoints', 0) and not missing_is_absent:
                    continue
                target = np.asarray(ann['keypoints']).reshape(COCO_BODY_JOINTS, 3)
                visible = target[:, 2] > 0
                if not visible.any() and not missing_is_absent:
                    continue
                prediction = pose['keypoints']
                if len(prediction) != len(info.sigmas):
                    raise ValueError(f'Unexpected number of keypoints predicted for {path}')
                prediction = prediction[:COCO_BODY_JOINTS]
                clipped = None
                if missing_is_absent and clip_px:
                    prediction, clipped = clip_near_boundary(prediction, width, height, clip_px)
                distances_sq = np.square(prediction[:, :2] - target[:, :2]).sum(axis=1)
                area = ann.get('area', ann['bbox'][2] * ann['bbox'][3])
                oks = np.exp(-distances_sq / (2 * variances * max(area, 1e-6)))
                errors = np.sqrt(distances_sq) / max(ann['bbox'][2:])
                if visible.any():
                    keypoint_errors.extend(errors[visible])
                    if not has_keypoint_exports:
                        pose_scores.append(float(prediction[:, 2].mean()))
                        pose_overlaps.append(float(oks[visible].mean()))
                if missing_is_absent:
                    eligible = keypoints_in_frame(prediction, width, height)
                    if shoulder_score_thr:
                        truncated = np.zeros(len(prediction), dtype=bool)
                        if joint_truncation is not None:
                            truncated = joint_truncation[index, :len(prediction)] >= TRUNCATION_THRESHOLD
                        if clipped is not None:
                            truncated |= clipped
                        eligible = filter_truncated_shoulders(
                            prediction, truncated, eligible, args.joint_score_thr,
                            shoulder_score_thr)
                else:
                    eligible = np.ones(COCO_BODY_JOINTS, dtype=bool)
                for joint, name in REPORTED_JOINTS.items():
                    samples_for_joint = joints_by_name.setdefault(name, [])
                    is_clipped = clipped is not None and clipped[joint]
                    clipped_by_joint[name] += int(is_clipped)
                    if visible[joint] or missing_is_absent:
                        samples_for_joint.append((
                            prediction[joint, 2], oks[joint] if visible[joint] else -1.,
                            errors[joint], visible[joint], eligible[joint]))
                    if visible[joint]:
                        label = truncation_labels.get(name)
                        if label in (0, 1):
                            probability = (joint_truncation[index, joint]
                                           if joint_truncation is not None else None)
                            if is_clipped:
                                probability = 1.
                            localized = oks[joint] >= args.joint_oks_thr
                            if missing_is_absent and (clip_px or shoulder_score_thr):
                                localized = localized and eligible[joint]
                            truncation[name].append((label, localized, probability))
                            if clipped is not None:
                                counts = truncation_working_point[name]
                                counts['working_point_truncated_gt'] += int(label == 1)
                                if (localized and prediction[joint, 2] >= args.joint_score_thr
                                        and probability is not None
                                        and probability >= TRUNCATION_THRESHOLD):
                                    key = ('working_point_truncated_tp' if label == 1
                                           else 'working_point_nontruncated_flagged')
                                    counts[key] += 1

            if image_index % 250 == 0:
                print(f'{image_index}/{len(samples)} images', flush=True)

    curves = {}
    if hand_labels:
        overlaps = np.asarray(hand_overlaps)[:, None]
        accepted = np.asarray(hand_scores)[:, None] >= args.hand_score_thr
        absent = ~np.asarray(hand_labels)[:, None]
        curves['hand_accuracy'] = ((accepted & (overlaps >= HAND_IOU_THRESHOLDS))
                                   | (~accepted & absent)).mean(axis=0)
        if any(hand_labels):
            curves['hand_ap'], curves['hand_recall'] = ranked_metrics(
                hand_scores, hand_overlaps, sum(hand_labels), HAND_IOU_THRESHOLDS)
    if pose_scores:
        curves['pose_ap'], curves['pose_recall'] = ranked_metrics(
            pose_scores, pose_overlaps, len(pose_scores), joint_oks_thresholds)
    if keypoint_errors:
        curves['pck'] = (np.asarray(keypoint_errors)[:, None] <= PCK_THRESHOLDS).mean(axis=0)
    rows = breakdown(hands_by_side, joints_by_name, args.hand_score_thr,
                     args.joint_score_thr, args.joint_oks_thr)
    if has_keypoint_exports:
        joint_rows = [row for row in rows if row['type'] in REPORTED_JOINTS.values()
                      and row['positives']]
        if joint_rows:
            curves['joint_ap'] = np.array([np.mean(
                [row['ap_percent'] for row in joint_rows]) / 100])
            curves['joint_recall'] = np.array([np.mean(
                [row['recall_percent'] for row in joint_rows]) / 100])
        if clip_px:
            for row in rows:
                if row['type'] in REPORTED_JOINTS.values():
                    row['clipped_predictions'] = clipped_by_joint[row['type']]
    attributes = [truncation_row(row['type'], truncation[row['type']])
                  for row in rows] if truncation else []
    if clip_px:
        for attr in attributes:
            if attr['type'] in REPORTED_JOINTS.values():
                counts = truncation_working_point[attr['type']]
                attr.update({key: counts[key] for key in ('working_point_truncated_gt',
                            'working_point_truncated_tp', 'working_point_nontruncated_flagged')})
    return curves, rows, attributes


def breakdown(hands_by_side, joints_by_name, hand_score_thr,
              joint_score_thr=JOINT_SCORE_THRESHOLD,
              joint_oks_thr=JOINT_OKS_THRESHOLD):
    rows = []
    joint_oks_thresholds = np.array([joint_oks_thr])
    for side in HAND_SIDES if hands_by_side else ():
        samples = np.asarray(hands_by_side[side]).reshape(-1, 3)
        scores, overlaps, labels = samples.T
        accepted = scores >= hand_score_thr
        correct = ((accepted & (overlaps >= HAND_IOU_THRESHOLDS[0]))
                   | (~accepted & (labels == 0)))
        rows.append(metric_row(
            f'{side}_box', scores, overlaps, int(labels.sum()), correct,
            'slot_accuracy', HAND_IOU_THRESHOLDS))
    for joint in REPORTED_JOINTS.values() if joints_by_name else ():
        scores, overlaps, errors, present, eligible = np.asarray(
            joints_by_name[joint]).reshape(-1, 5).T
        present = present.astype(bool)
        eligible = eligible.astype(bool)
        row = metric_row(
            joint, scores[eligible], overlaps[eligible], int(present.sum()),
            errors[present] <= 0.2, 'PCK@0.20', joint_oks_thresholds)
        accepted = eligible & (scores >= joint_score_thr)
        matched = overlaps >= joint_oks_thr
        row.update(
            absent=int((~present).sum()),
            absent_predictions_in_ap=int((~present & eligible).sum()),
            absent_fp_at_score_threshold=int((~present & accepted).sum()),
            localization_fp_at_score_threshold=int((present & accepted & ~matched).sum()),
            tp_at_score_threshold=int((accepted & matched).sum()),
            fn_at_score_threshold=int((present & ~(accepted & matched)).sum()))
        rows.append(row)
    return rows


def metric_row(name, scores, overlaps, positives, correct, accuracy_metric,
               thresholds):
    ap, recall = (ranked_metrics(scores, overlaps, positives, thresholds)
                  if positives else (None, None))
    return {
        'type': name,
        'ap_percent': round(100 * ap.mean(), 4) if ap is not None else None,
        'recall_percent': round(100 * recall.mean(), 4) if recall is not None else None,
        'accuracy_percent': round(100 * correct.mean(), 4) if len(correct) else None,
        'accuracy_metric': accuracy_metric,
        'match_metric': 'IoU' if thresholds is HAND_IOU_THRESHOLDS else 'OKS',
        'match_thresholds': ','.join(
            f'{threshold:.2f}' if round(float(threshold), 2) == threshold
            else str(float(threshold)) for threshold in thresholds),
        'positives': positives,
        'evaluated': len(scores),
    }


def truncation_row(name, samples):
    """Score truncation on localized targets and expose the evaluated coverage."""
    matched = [(label, score) for label, localized, score in samples
               if localized and score is not None and 0 <= score <= 1]
    labels, scores = np.asarray(matched).reshape(-1, 2).T
    positive = labels == 1
    predicted = scores >= TRUNCATION_THRESHOLD
    tp = int((positive & predicted).sum())
    fp = int((~positive & predicted).sum())
    fn = int((positive & ~predicted).sum())
    tn = int((~positive & ~predicted).sum())

    def percent(numerator, denominator):
        return round(100 * numerator / denominator, 4) if denominator else None

    ap = None
    if positive.any():
        # Aggregate equal scores before integrating the precision-recall steps.
        order = np.argsort(-scores)
        sorted_scores = scores[order]
        ends = np.flatnonzero(np.r_[sorted_scores[1:] != sorted_scores[:-1], True])
        cumulative_tp = positive[order].cumsum()[ends]
        new_tp = np.diff(cumulative_tp, prepend=0)
        ap = percent(np.sum(new_tp * cumulative_tp / (ends + 1)), int(positive.sum()))
    return dict(
        type=name, ap_percent=ap, precision_percent=percent(tp, tp + fp),
        recall_percent=percent(tp, tp + fn),
        accuracy_percent=percent(tp + tn, len(matched)),
        coverage_percent=percent(len(matched), len(samples)),
        known_gt=len(samples), known_truncated_gt=sum(label == 1 for label, _, _ in samples),
        localized_gt=sum(int(localized) for _, localized, _ in samples),
        evaluated=len(matched), tp=tp, fp=fp, fn=fn, tn=tn)


def summary(result):
    return {key: float(values[20] if key == 'pck' else values.mean())
            for key, values in result.items()}


def checkpoint_epoch(path):
    match = re.fullmatch(r'epoch_(\d+)\.pth', path.resolve().name)
    return int(match[1]) if match else None


def plot_results(args, results, summaries, epochs):
    figure, axes = plt.subplots(2, 3, figsize=(13, 7), constrained_layout=True)
    joint_oks_thresholds = np.array([args.joint_oks_thr])
    oks_label = f'OKS@{args.joint_oks_thr:g}'
    panels = [
        ('hand_ap', 'Hand box AP50', 'IoU threshold', HAND_IOU_THRESHOLDS),
        ('hand_recall', 'Hand box recall@0.50', 'IoU threshold', HAND_IOU_THRESHOLDS),
        ('hand_accuracy', f'Hand box accuracy@0.50 (score >= {args.hand_score_thr:g})',
         'IoU threshold', HAND_IOU_THRESHOLDS),
        ('pose_ap', f'Body keypoint AP ({oks_label})', 'OKS threshold', joint_oks_thresholds),
        ('pose_recall', f'Body keypoint recall ({oks_label})', 'OKS threshold', joint_oks_thresholds),
        ('joint_ap', f'Mean per-joint AP ({oks_label})', 'OKS threshold', joint_oks_thresholds),
        ('joint_recall', f'Mean per-joint recall ({oks_label})', 'OKS threshold', joint_oks_thresholds),
        ('pck', 'Body keypoint accuracy (PCK)', 'Normalized distance threshold',
         PCK_THRESHOLDS),
    ]
    panels = [panel for panel in panels if panel[0] in results[0]]
    use_epochs = all(epoch is not None for epoch in epochs)
    for axis, (key, title, xlabel, thresholds) in zip(axes.flat, panels):
        if len(results) == 1:
            x, y = thresholds, results[0][key]
            if len(thresholds) == 1:
                axis.set_xticks(thresholds)
        else:
            x = epochs if use_epochs else np.arange(1, len(results) + 1)
            y = [item[key] for item in summaries]
            xlabel = 'Epoch' if use_epochs else 'Checkpoint'
            if key == 'pck':
                title += '@0.20'
        axis.plot(x, np.asarray(y) * 100, marker='o' if len(x) <= 25 else None,
                  markersize=4)
        axis.set(title=title, xlabel=xlabel, ylabel='Percent', ylim=(0, 102))
        axis.grid(alpha=0.25)
    for axis in list(axes.flat)[len(panels):]:
        axis.set_visible(False)
    figure.suptitle('Hand box and body keypoint evaluation')
    args.out.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.out, dpi=160)
    plt.close(figure)


def table_content(rows, truncation_rows):
    show_checkpoint = len({row['checkpoint'] for row in rows}) > 1
    columns = ['Type', 'AP', 'Recall', 'Accuracy']
    keys = ('ap_percent', 'recall_percent', 'accuracy_percent')
    truncation_by_row = {(row['checkpoint'], row['type']): row for row in truncation_rows}
    if show_checkpoint:
        columns.insert(0, 'Checkpoint')

    def display(value):
        return f'{float(value):.2f}%' if value not in (None, '') else '—'

    cells = []
    for row in rows:
        label = row['type'].replace('lefthand', 'left_hand').replace(
            'righthand', 'right_hand').replace('_', ' ').capitalize()
        cell = [label, *(display(row[key]) for key in keys)]
        prefix = [Path(row['checkpoint']).name] if show_checkpoint else []
        cells.append([*prefix, *cell])
        attributes = truncation_by_row.get((row['checkpoint'], row['type']))
        if attributes is not None:
            cells.append([*prefix, f'{label} (truncation)',
                          *(display(attributes[key]) for key in keys)])

    title = 'Hand box and body keypoint evaluation'
    if not show_checkpoint:
        title += f'  |  {Path(rows[0]["checkpoint"]).name}'
    note = 'Localization accuracy is hand slot accuracy for boxes and PCK@0.20 for joints.'
    if truncation_rows:
        note += ' Truncation classification threshold = 0.50.'
    return title, columns, cells, note


def save_table_report(rows, path, *, truncation_rows=(), joint_score_thr=None,
                      joint_oks_thr=JOINT_OKS_THRESHOLD, joint_outside_clip_px=0,
                      truncated_shoulder_score_thr=0):
    title, columns, cells, note = table_content(rows, truncation_rows)
    lines = [f'# {title}', '',
             '| ' + ' | '.join(columns) + ' |',
             '| ' + ' | '.join(['---'] * len(columns)) + ' |']
    lines.extend('| ' + ' | '.join(cell) + ' |' for cell in cells)
    lines.extend(['', note, '',
                  f'Body keypoint AP and Recall use OKS@{joint_oks_thr:g}. '
                  'Hand box AP and Recall use IoU@0.50.', ''])
    if joint_score_thr is not None:
        lines.extend([
            'For keypoint exports, missing joint annotations indicate absence. '
            'Finite-score predictions inside the image enter per-joint AP, '
            'including false positives at absent joints.',
            f'The working score threshold for the per-joint counts in metrics.csv '
            f'is {joint_score_thr:g}. PCK uses the annotated joints.',
            '',
        ])
    if joint_outside_clip_px:
        lines.extend([
            f'Keypoints up to {joint_outside_clip_px:g} px beyond the image are '
            'clipped to the outermost valid pixel on each out-of-frame axis. '
            'Clipped predictions are assigned truncation probability 1.0 and retain '
            'their original keypoint scores.',
            '',
        ])
    if truncated_shoulder_score_thr:
        lines.extend([
            'A truncated shoulder is kept if its same-side elbow is inside the '
            f'image and scores at least {joint_score_thr:g}, or the shoulder '
            f'scores at least {truncated_shoulder_score_thr:g}.',
            '',
        ])
    path.write_text('\n'.join(lines), encoding='utf-8')


def save_table_image(rows, path, *, truncation_rows=()):
    title, columns, cells, note = table_content(rows, truncation_rows)
    width = 12 if 'Checkpoint' in columns else 10
    height = 1.75 + 0.36 * len(cells)
    figure, axis = plt.subplots(figsize=(width, height), constrained_layout=True)
    axis.set_axis_off()
    axis.set_title(title, loc='left', fontsize=14, fontweight='bold', pad=10)
    table = axis.table(
        cellText=cells, colLabels=columns, cellLoc='center',
        bbox=[0, 0.45 / height, 1, 1 - 0.45 / height])
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    for (row_index, _), cell in table.get_celld().items():
        cell.set_edgecolor('white')
        if row_index == 0:
            cell.set_facecolor('#18364d')
            cell.set_text_props(color='white', weight='bold')
        else:
            cell.set_facecolor('#edf3f7' if row_index % 2 else '#f8fafc')
    axis.text(0, 0.03, note, transform=axis.transAxes, fontsize=9, color='#34495e')
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=180, format='png')
    plt.close(figure)


def add_evaluation_arguments(parser, *, require_source=False):
    source = parser.add_mutually_exclusive_group(required=require_source)
    source.add_argument('--ann-file', type=Path, help='COCO or COCO-WholeBody JSON')
    source.add_argument('--data-root', type=Path, help='root of extracted 2D annotation exports')
    parser.add_argument('--img-root', type=Path, help='image directory for --ann-file')
    parser.add_argument('--data-type', choices=('auto', *EXPORT_KINDS), default='auto',
                        help='export subset for --data-root (default: all available types)')
    parser.add_argument('--output-dir', '--output', '--work-dir', type=Path,
                        help='save report.md, metrics.png, metrics.csv and evaluation.json')
    parser.add_argument('--out', type=Path, help='output curve image')
    parser.add_argument('--table', type=Path, help='output per-side and per-joint PNG table')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--hand-score-thr', type=float, default=0.5,
                        help='confidence threshold for hand accuracy only')
    parser.add_argument('--joint-score-thr', type=float, default=JOINT_SCORE_THRESHOLD,
                        help='confidence threshold for per-joint TP, FP and FN counts')
    parser.add_argument('--joint-oks-thr', type=float, default=JOINT_OKS_THRESHOLD,
                        help='OKS match threshold for body keypoints')
    parser.add_argument('--joint-outside-clip-px', type=float, default=0,
                        help='max out-of-frame distance per axis for clipping exported keypoints '
                             'and marking them truncated (0 disables clipping)')
    parser.add_argument('--truncated-shoulder-score-thr', type=float, default=0,
                        help='minimum score for a truncated shoulder without an output '
                             'on its same-side elbow (0 disables filtering)')
    parser.add_argument('--max-images', type=int, help='limit images per selected export type or COCO input')


def run_evaluation(args, parser):
    if args.out is None and args.table is None and args.output_dir is None:
        parser.error('specify --out, --table, or --output-dir')
    if bool(args.ann_file) != bool(args.img_root):
        parser.error('--ann-file and --img-root must be used together')
    if args.ann_file and args.data_type != 'auto':
        parser.error('--data-type requires --data-root')
    if args.table and args.table.suffix.lower() != '.png':
        parser.error('--table requires a .png output path')
    if not 0 <= args.hand_score_thr <= 1:
        parser.error('--hand-score-thr must be between 0 and 1')
    if not 0 <= args.joint_score_thr <= 1:
        parser.error('--joint-score-thr must be between 0 and 1')
    if not 0 < args.joint_oks_thr <= 1:
        parser.error('--joint-oks-thr must be greater than 0 and at most 1')
    if not np.isfinite(args.joint_outside_clip_px) or args.joint_outside_clip_px < 0:
        parser.error('--joint-outside-clip-px must be a finite nonnegative distance')
    if not (np.isfinite(args.truncated_shoulder_score_thr)
            and args.truncated_shoulder_score_thr >= 0):
        parser.error('--truncated-shoulder-score-thr must be finite and nonnegative')
    if args.max_images is not None and args.max_images <= 0:
        parser.error('--max-images must be positive')

    counts, excluded = {}, []
    if args.ann_file:
        samples = load_samples(args.ann_file, args.max_images)
    else:
        if args.data_root is None:
            parser.error('specify --ann-file or --data-root')
        if args.data_type == 'auto':
            kinds = [kind for kind in EXPORT_KINDS
                     if (args.data_root / kind).is_dir()]
            if not kinds:
                kind = export_kind(args.data_root)
                kinds = [kind] if kind else []
        else:
            kinds = [args.data_type]
        if not kinds:
            parser.error('--data-root must contain detection_2d or keypoint_2d exports')
        samples, counts, excluded = load_export_samples(args.data_root, kinds, args.max_images)
        args.img_root = Path('/')
        print(json.dumps({'counts': counts, 'excluded': excluded}), flush=True)
    if not samples:
        parser.error('no evaluable images in the selected data')
    has_keypoint_exports = bool(counts.get('keypoint_2d_evaluated'))
    if args.joint_outside_clip_px and not has_keypoint_exports:
        parser.error('--joint-outside-clip-px requires keypoint_2d exports')
    if args.truncated_shoulder_score_thr and not has_keypoint_exports:
        parser.error('--truncated-shoulder-score-thr requires keypoint_2d exports')
    if args.output_dir:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        if args.table is None:
            args.table = args.output_dir / 'metrics.png'
    results, summaries, table, truncation_table = [], [], [], []
    epochs = [checkpoint_epoch(path) for path in args.checkpoints]
    for checkpoint, epoch in zip(args.checkpoints, epochs):
        result, rows, attributes = evaluate(args, checkpoint, samples)
        metrics = summary(result)
        results.append(result)
        summaries.append(metrics)
        table.extend({'checkpoint': str(checkpoint), 'epoch': epoch, **row}
                     for row in rows)
        truncation_table.extend({'checkpoint': str(checkpoint), 'epoch': epoch, **row}
                                for row in attributes)
        print(json.dumps({
            'checkpoint': str(checkpoint),
            'epoch': epoch,
            'images': len(samples),
            **metrics,
        }), flush=True)
    if not table:
        raise ValueError('No hand or keypoint labels were available for scoring.')
    if args.output_dir:
        save_table_report(table, args.output_dir / 'report.md',
                          truncation_rows=truncation_table,
                          joint_score_thr=args.joint_score_thr if has_keypoint_exports else None,
                          joint_oks_thr=args.joint_oks_thr,
                          joint_outside_clip_px=args.joint_outside_clip_px,
                          truncated_shoulder_score_thr=args.truncated_shoulder_score_thr)
        with (args.output_dir / 'metrics.csv').open('w', newline='', encoding='utf-8') as stream:
            fieldnames = list(dict.fromkeys(key for row in table for key in row))
            writer = csv.DictWriter(stream, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(table)
        metadata = {
            'source': str((args.ann_file or args.data_root).resolve()),
            'config': str(args.config.resolve()),
            'images': len(samples),
            'max_images': args.max_images,
            'hand_score_threshold': args.hand_score_thr,
            'joint_score_threshold': args.joint_score_thr,
            'joint_oks_threshold': args.joint_oks_thr,
            'counts': counts,
            'excluded': excluded,
            'rows': table,
            'truncation_score_threshold': TRUNCATION_THRESHOLD,
            'truncation_matching': {
                'hand_iou': float(HAND_IOU_THRESHOLDS[0]),
                'joint_oks': args.joint_oks_thr,
            },
            'truncation_rows': truncation_table,
        }
        if args.data_root:
            metadata.update(hand_crop='egobody where present, otherwise full image',
                            joint_crop='full image', joint_oks_area='image area',
                            joint_pck_scale='longer image side')
        if has_keypoint_exports:
            metadata.update(joint_missing_label_policy='absent',
                            joint_prediction_region='inside image',
                            joint_outside_clip_px=args.joint_outside_clip_px,
                            truncated_shoulder_score_thr=args.truncated_shoulder_score_thr)
        (args.output_dir / 'evaluation.json').write_text(
            json.dumps(metadata, indent=2) + '\n', encoding='utf-8')
    if args.out:
        plot_results(args, results, summaries, epochs)
        print(f'Saved {args.out}')
    if args.table:
        save_table_image(table, args.table, truncation_rows=truncation_table)
        print(f'Saved {args.table}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('config', type=Path)
    parser.add_argument('checkpoints', type=Path, nargs='+',
                        help='one checkpoint or a series in training order')
    add_evaluation_arguments(parser, require_source=True)
    run_evaluation(parser.parse_args(), parser)


if __name__ == '__main__':
    main()
