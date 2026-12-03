"""Evaluate COCO or exported tasks and report keypoint, hand and body box metrics.

Model evaluation uses YOLO person crops with full-image fallback for keypoint
exports and models with body box refinement. Reports include hand AP/recall
and body box IoU against egobody annotations when available.
Use --predictions to score cached native predictions with pixel matching.

Predictions JSONL: one row per frame, including empty predictions:
{"task_id": "...", "frame_index": 0, "points": [
 {"category_id": 20, "x": 100, "y": 200, "score": 0.9,
  "truncation_prob": 0.8}]}
"""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys

import matplotlib
import numpy as np
from scipy.optimize import linear_sum_assignment

matplotlib.use('Agg')
import matplotlib.pyplot as plt

HAND_IOU_THRESHOLDS = np.array([0.5])
JOINT_OKS_THRESHOLD = 0.8
TRUNCATION_THRESHOLD = 0.5
JOINT_SCORE_THRESHOLD = 0.5
JOINT_OUTSIDE_CLIP_PX = 20
DEFAULT_YOLO_WEIGHTS = Path('/data_hdd/models/_DATA/yolodet_person/yolo11n.pt')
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


NAMES = dict(zip(range(16, 22), ('left_shoulder', 'right_shoulder',
             'left_elbow', 'right_elbow', 'left_wrist', 'right_wrist')))
ARM_JOINT_LABELS = dict(
    left_shoulder='左肩', right_shoulder='右肩', left_elbow='左肘', right_elbow='右肘',
    left_wrist='左腕', right_wrist='右腕')
TRAIN_SCENE = '020a526eec354a8e821b8bd9763a6909'


def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def divide(a, b):
    return a / b if b else None


def match(gt, pred, threshold=50):
    """Minimum total distance first; distant assigned predictions count FN only."""
    if not gt or not pred:
        return 0, len(pred), len(gt), []
    distances = np.linalg.norm(
        np.asarray([[p['x'], p['y']] for p in gt])[:, None] -
        np.asarray([[p['x'], p['y']] for p in pred])[None], axis=2)
    rows, cols = linear_sum_assignment(distances)
    good = [(int(i), int(j), float(distances[i, j]))
            for i, j in zip(rows, cols) if distances[i, j] <= threshold]
    return len(good), len(pred) - len(rows), len(gt) - len(good), good


def custom_ap(curve, gt_count):
    if not gt_count:
        return None
    return float(np.mean([max((p for r, p in curve if r >= recall), default=0.)
                          for recall in np.linspace(0, 1, 101)]))


def binary_ap(labels, probabilities):
    """Non-interpolated average precision; equal scores enter together."""
    positives = sum(labels)
    if not positives:
        return None
    order = np.argsort(-np.asarray(probabilities), kind='stable')
    tp = count = 0
    previous_recall = ap = 0.
    for position, index in enumerate(order):
        tp += labels[index]
        count += 1
        if position + 1 < len(order) and probabilities[order[position + 1]] == probabilities[index]:
            continue
        recall = tp / positives
        ap += (recall - previous_recall) * tp / count
        previous_recall = recall
    return float(ap)


def truncation_ap(samples, category, score_threshold=.2, distance=50):
    labels, probabilities = [], []
    for frame in samples:
        if category not in frame['eligible']:
            continue
        gt = [p for p in frame['gt'] if p['category_id'] == category]
        pred = [p for p in frame['points'] if p['category_id'] == category
                and p['score'] >= score_threshold]
        for i, j, _ in match(gt, pred, distance)[3]:
            label, probability = gt[i].get('truncation'), pred[j].get('truncation_prob')
            if label in (0, 1) and probability is not None:
                labels.append(label)
                probabilities.append(probability)
    return binary_ap(labels, probabilities)


def evaluate_class(samples, category, score_threshold=.2, distance=50):
    eligible = [(f, [p for p in f['gt'] if p['category_id'] == category],
                 [p for p in f['points'] if p['category_id'] == category])
                for f in samples if category in f['eligible']]
    total_gt = sum(len(g) for _, g, _ in eligible)

    def counts(threshold, attributes=False):
        tp = fp = fn = 0
        attr = dict(TP=0, FP=0, FN=0, TN=0)
        known_gt = covered = 0
        errors = []
        for _, gt, predictions in eligible:
            pred = [p for p in predictions if p['score'] >= threshold]
            a, b, c, pairs = match(gt, pred, distance)
            tp += a; fp += b; fn += c
            if attributes:
                known_gt += sum(g.get('truncation') in (0, 1) for g in gt)
                for i, j, error in pairs:
                    errors.append(error)
                    label, probability = gt[i].get('truncation'), pred[j].get('truncation_prob')
                    if label not in (0, 1) or probability is None:
                        continue
                    covered += 1
                    positive = probability >= .5
                    attr['TP' if label == 1 and positive else
                         'FN' if label == 1 else 'FP' if positive else 'TN'] += 1
        return tp, fp, fn, attr, known_gt, covered, errors

    thresholds = sorted({p['score'] for _, _, ps in eligible for p in ps}, reverse=True)
    curve = []
    pr_rows = []
    for threshold in thresholds:
        tp, fp, fn, *_ = counts(threshold)
        precision = divide(tp, tp + fp)
        recall = divide(tp, tp + fn)
        curve.append((recall or 0., precision or 0.))
        pr_rows.append(dict(threshold=threshold, TP=tp, FP=fp, FN=fn,
                            Precision=precision, Recall=recall))
    tp, fp, fn, attr, known, covered, errors = counts(score_threshold, True)
    atp, afp, afn, atn = (attr[k] for k in ('TP', 'FP', 'FN', 'TN'))
    return dict(category_id=category, joint=NAMES[category], frames=len(eligible),
                GT=total_gt, predictions=sum(p['score'] >= score_threshold
                                            for _, _, ps in eligible for p in ps),
                TP=tp, FP=fp, FN=fn, Precision=divide(tp, tp + fp),
                Recall=divide(tp, tp + fn), CustomAP50=custom_ap(curve, total_gt),
                truncation_AP=truncation_ap(samples, category, score_threshold, distance),
                truncation_TP=atp, truncation_FP=afp, truncation_FN=afn,
                truncation_TN=atn, truncation_samples=covered,
                truncation_coverage=divide(covered, known),
                truncation_Precision=divide(atp, atp + afp),
                truncation_Recall=divide(atp, atp + afn),
                truncation_F1=divide(2 * atp, 2 * atp + afp + afn),
                truncation_Accuracy=divide(atp + atn, covered)), pr_rows


def load_tasks(root, missing_policy, verify_images=False):
    frames, audit, seen = [], [], set()
    paths = [root] if root.is_file() else sorted(root.glob('*/annotation.json'), reverse=True)
    for path in paths:
        task = json.loads(path.read_text())
        task_id = str(task['task_id'])
        scene = task['name'].rsplit('-camera', 1)[0]
        reason = 'duplicate task' if task_id in seen else None
        seen.add(task_id)
        if scene == TRAIN_SCENE:
            reason = 'training scene (including cross-camera)'
        audit.append(dict(path=str(path), sha256=digest(path), task_id=task_id,
                          task_name=task['task_name'], scene=scene, excluded=reason))
        if reason:
            continue
        if task['task_type'] != 'keypoint_2d':
            raise ValueError(f'Unexpected task type: {path}')
        indices = set()
        for frame in sorted(task['frames'], key=lambda f: f['frame_index']):
            if not frame['annotated']:
                continue
            index = frame['frame_index']
            if index in indices:
                raise ValueError(f'Duplicate frame {task_id}/{index}')
            indices.add(index)
            name = Path(frame['file_name'])
            if name.is_absolute() or '..' in name.parts:
                raise ValueError(f'Unsafe image path: {name}')
            images = path.parent / 'images'
            candidates = [images / name, images / f'{index:06d}_{name}']
            image = next((p for p in candidates if p.is_file()), None)
            if image is None:
                raise FileNotFoundError(str(candidates))
            width, height = frame['width'], frame['height']
            if width <= 1 or height <= 1:
                raise ValueError('Invalid image dimensions')
            if verify_images:
                from PIL import Image
                with Image.open(image) as img:
                    if img.size != (width, height):
                        raise ValueError(f'Dimension mismatch: {image}')
                    img.load()
            invalid = [p for p in frame['instances'] if not (
                np.isfinite([float(p['x']), float(p['y'])]).all()
                and 0 <= float(p['x']) <= width and 0 <= float(p['y']) <= height)]
            if invalid:
                audit.append(dict(task_id=task_id, frame_index=index, image=str(image),
                                  excluded='invalid coordinate; entire frame quarantined',
                                  invalid_points=invalid))
                continue
            gt = []
            categories = set()
            for p in frame['instances']:
                cat = int(p['category_id'])
                if cat not in NAMES or cat in categories:
                    raise ValueError(f'Invalid/duplicate joint: {image}/{cat}')
                categories.add(cat)
                if p['category'] != f'{NAMES[cat]}_{cat}':
                    raise ValueError(f'Category mismatch: {image}')
                x, y = float(p['x']), float(p['y'])
                if not (np.isfinite([x, y]).all() and 0 <= x <= width and 0 <= y <= height):
                    raise ValueError(f'Invalid coordinate: {image}')
                attrs = p['attrs']['level_2']
                if any(attrs[k] not in (0, 1) for k in ('truncation', 'occlusion')):
                    raise ValueError(f'Invalid attributes: {image}')
                gt.append(dict(category_id=cat, x=min(x, width-1), y=min(y, height-1),
                               **attrs, difficulty=p['attrs']['level_3']['difficulty']))
            if not gt:
                audit.append(dict(task_id=task_id, frame_index=index, image=str(image),
                                  excluded='no annotated joints'))
                continue
            frames.append(dict(task_id=task_id, frame_index=index, task_name=task['task_name'],
                               scene=scene, camera=task['name'].rsplit('-camera', 1)[-1].split('-')[0],
                               image=str(image), width=width, height=height,
                               image_sha256=digest(image), gt=gt,
                               eligible=list(NAMES) if missing_policy == 'absent' else sorted(categories)))
    if not frames:
        raise ValueError('No eligible evaluation frames')
    return frames, audit


def read_predictions(path, frames):
    expected = {(f['task_id'], f['frame_index']): f for f in frames}
    seen = set()
    for line in path.read_text().splitlines():
        row = json.loads(line)
        key = str(row['task_id']), row['frame_index']
        if key not in expected or key in seen:
            raise ValueError(f'Unexpected/duplicate prediction frame {key}')
        seen.add(key)
        for p in row['points']:
            if int(p['category_id']) not in NAMES:
                raise ValueError('Invalid prediction category')
            p['category_id'] = int(p['category_id'])
            if not np.isfinite([p['x'], p['y'], p['score']]).all():
                raise ValueError('Nonfinite prediction')
            prob = p.get('truncation_prob')
            if prob is not None and (not np.isfinite(prob) or not 0 <= prob <= 1):
                raise ValueError('Invalid truncation probability; use null for unknown')
        expected[key]['points'] = row['points']
    if seen != set(expected):
        raise ValueError(f'Missing prediction frames: {len(set(expected) - seen)}; '
                         'explicit empty points rows are required')


def write_csv(path, rows):
    if rows:
        with path.open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader(); writer.writerows(rows)


def write_report(output, rows, summary, source):
    """Render the native offline pixel-matching report."""
    names = {category: ARM_JOINT_LABELS[NAMES[category]]
             for category in (20, 21, 18, 19, 16, 17)}
    def percentage(value):
        return 'N/A' if value is None else f'{float(value) * 100:.2f}%'
    table, attributes = [], []
    for category, name in names.items():
        row = next(r for r in rows if int(r['category_id']) == category)
        table.append({'关键点': name, '召回率': percentage(row['Recall']),
                      'AP': percentage(row['CustomAP50'])})
        attributes.append({'关键点': name,
                           '准确率': percentage(row['truncation_Precision']),
                           '召回率': percentage(row['truncation_Recall']),
                           'AP': percentage(row['truncation_AP'])})
    table.append({'关键点': '总体',
                  '召回率': percentage(summary['micro_Recall']),
                  'AP': percentage(summary['mean_CustomAP50'])})
    tp, fp, fn = (sum(int(r['truncation_' + k]) for r in rows)
                  for k in ('TP', 'FP', 'FN'))
    attr_aps = [r['truncation_AP'] for r in rows if r['truncation_AP'] is not None]
    attributes.append({'关键点': '总体', '准确率': percentage(divide(tp, tp + fp)),
                       '召回率': percentage(divide(tp, tp + fn)),
                       'AP': percentage(float(np.mean(attr_aps)) if attr_aps else None)})
    write_csv(output / 'metrics.csv', table)
    write_csv(output / 'truncation_metrics.csv', attributes)
    lines = ['# 关键点评测报告', '', f'评测来源：{source}', '',
             f"有效帧数：{summary['frames']}；GT 点数：{summary['TP'] + summary['FN']}。", '',
             '## 关键点定位', '', '| 关键点 | 召回率 | AP |',
             '| --- | ---: | ---: |']
    lines.extend('| ' + ' | '.join(row.values()) + ' |' for row in table)
    lines.extend(['', 'AP 为 50 像素阈值下的自定义 CustomAP50；总体 AP 是六类有效 AP 的等权平均，'
                  '总体召回率由合并计数计算。距离超限只计 FN，缺失标注默认忽略。'])
    lines.extend(['', '## 截断属性', '', '| 关键点 | 准确率 | 召回率 | AP |',
                  '| --- | ---: | ---: | ---: |'])
    lines.extend('| ' + ' | '.join(row.values()) + ' |' for row in attributes)
    samples = sum(int(r['truncation_samples']) for r in rows)
    lines.extend(['', '截断准确率沿用约定，指 Precision=TP/(TP+FP)，不是含 TN 的 Accuracy。',
                  f'仅统计定位误差≤50像素且有截断预测的匹配点，本次参与分类 {samples} 点。'
                  '无截断预测或指标分母为零时显示 N/A。',
                  '截断 AP 按截断概率计算非插值 average precision，同分概率一起纳入；无正类时 N/A。总体截断 AP 为有效关节 AP 的等权平均。',
                  '原始计数、分类覆盖率、分组结果、PR 曲线及审计信息保留在同目录。'])
    (output / 'report.md').write_text('\n'.join(lines) + '\n')


def evaluate_native(args, data_root):
    frames, audit = load_tasks(data_root, args.missing_policy, args.verify_images)
    args.output.mkdir(parents=True, exist_ok=True)
    def save(name, value):
        (args.output / name).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False))
    save('manifest.json', frames)
    save('audit.json', audit)
    run = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    run['distance_threshold_px'] = 50
    run['checkpoint_sha256'] = digest(args.checkpoint) if args.checkpoint else None
    run['config_sha256'] = digest(args.config) if args.config else None
    run['code_sha256'] = digest(Path(__file__))
    run['git_revision'] = subprocess.run(['git', 'rev-parse', 'HEAD'], capture_output=True,
                                         text=True).stdout.strip()
    run['git_diff_sha256'] = hashlib.sha256(subprocess.run(
        ['git', 'diff', 'HEAD'], capture_output=True).stdout).hexdigest()
    run['numpy_version'] = np.__version__
    import scipy
    run['scipy_version'] = scipy.__version__
    save('run_config.json', run)
    if args.audit_only:
        print(f'Audited {len(frames)} frames; outputs: {args.output}')
        return
    prediction_path = args.predictions
    read_predictions(prediction_path, frames)
    run['predictions_sha256'] = digest(prediction_path)
    save('run_config.json', run)
    with (args.output / 'evaluated_frames.jsonl').open('w') as stream:
        for frame in frames:
            stream.write(json.dumps(frame, ensure_ascii=False, allow_nan=False) + '\n')
    rows, curves = [], []
    for cat in NAMES:
        result, curve = evaluate_class(frames, cat, args.score_threshold)
        rows.append(result)
        curves.extend(dict(category_id=cat, **p) for p in curve)
    write_csv(args.output / 'by_joint.csv', rows)
    write_csv(args.output / 'pr_curve.csv', curves)
    grouped = []
    for group in ('task_id', 'scene', 'camera'):
        for value in sorted({str(f[group]) for f in frames}):
            subset = [f for f in frames if str(f[group]) == value]
            for cat in NAMES:
                result, _ = evaluate_class(subset, cat, args.score_threshold)
                grouped.append(dict(group=group, value=value, **result))
    write_csv(args.output / 'by_group.csv', grouped)
    tp, fp, fn = (sum(r[k] for r in rows) for k in ('TP', 'FP', 'FN'))
    aps = [r['CustomAP50'] for r in rows if r['CustomAP50'] is not None]
    summary = dict(frames=len(frames), TP=tp, FP=fp, FN=fn,
                   micro_Precision=divide(tp, tp+fp), micro_Recall=divide(tp, tp+fn),
                   mean_CustomAP50=float(np.mean(aps)) if aps else None,
                   AP_categories=len(aps), missing_policy=args.missing_policy,
                   ignored_frame_categories=sum(6-len(f['eligible']) for f in frames))
    save('summary.json', summary)
    write_csv(args.output / 'summary.csv', [summary])
    write_report(args.output, rows, summary, str(args.predictions))
    print(json.dumps(summary, indent=2))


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
    paths = export_tasks(root) or export_tasks(root / 'eval')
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
            tasks = export_tasks(task_root / 'eval')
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
                elif kind == 'keypoint_2d' and any(
                        not (0 <= item['x'] <= w and 0 <= item['y'] <= h)
                        for item in frame['instances']):
                    reason = 'out-of-bounds coordinates'
                if reason:
                    excluded.append(dict(task=task['task_name'], frame=index, reason=reason))
                    continue
                items = dict(zip(ids, frame['instances']))
                if kind == 'detection_2d':
                    if set(ids) - {1, 2, 3}:
                        raise ValueError(f'Unexpected detection category in {path}')
                    counts['detection_missing_egobody'] += 3 not in items
                    bbox = items[3]['bbox'] if 3 in items else [0, 0, w, h]
                    person = dict(bbox=bbox, num_keypoints=0)
                    if 3 in items:
                        person['body_box'] = bbox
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
                    person = dict(num_keypoints=len(ids), keypoints=sum(points, []),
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
                    image = dict(file_name=str(path), expected_size=(w, h),
                                 export_kind=kind)
                    samples.append((image, [person]))
                    counts[kind + '_evaluated'] += 1
    return samples, counts, excluded


def box_iou(box, target, width, height):
    target = np.asarray(target, dtype=float).copy()
    target[2:] += target[:2]
    boundary = [width, height, width, height]
    box = np.clip(box, 0, boundary)
    target = np.clip(target, 0, boundary)
    intersection = np.maximum(
        np.minimum(box[2:], target[2:]) - np.maximum(box[:2], target[:2]), 0)
    union = (np.prod(np.maximum(box[2:] - box[:2], 0))
             + np.prod(np.maximum(target[2:] - target[:2], 0))
             - np.prod(intersection))
    return float(np.prod(intersection) / union) if union > 0 else 0.0


def ranked_metrics(scores, qualities, positives, thresholds, *, group_ties=False):
    """COCO-style 101-point interpolation for one prediction per known slot."""
    if not positives:
        raise ValueError('The selected images contain no positives for this task.')
    if not len(scores):
        return np.zeros_like(thresholds, dtype=float), np.zeros_like(thresholds, dtype=float)
    scores = np.asarray(scores)
    order = np.argsort(-scores, kind='stable')
    matches = np.asarray(qualities)[order, None] >= thresholds
    true_positives = matches.cumsum(axis=0)
    recall = true_positives / positives
    precision = true_positives / np.arange(1, len(order) + 1)[:, None]
    if group_ties:
        ranked_scores = scores[order]
        endpoints = np.r_[ranked_scores[1:] != ranked_scores[:-1], True]
        recall, precision = recall[endpoints], precision[endpoints]
    precision = np.maximum.accumulate(precision[::-1], axis=0)[::-1]
    interpolated = []
    for recall_column, precision_column in zip(recall.T, precision.T):
        indices = np.searchsorted(recall_column, np.linspace(0, 1, 101))
        interpolated.append(np.append(precision_column, 0)[indices].mean())
    return np.asarray(interpolated), recall[-1]


def evaluate(args, checkpoint, samples, person_detector, person_boxes):
    import cv2
    import mmcv
    import torch
    from mmpose.apis import inference_top_down_pose_model, init_pose_model
    from mmpose.apis.inference import load_pose_checkpoint
    from mmpose.core.post_processing.post_transforms import (clip_near_boundary,
                                                             filter_truncated_shoulders,
                                                             keypoints_in_frame)
    from mmpose.datasets import DatasetInfo
    from run_vitpose import predict_people_yolo

    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    yolo_args = argparse.Namespace(device=args.device, person_score_threshold=args.yolo_bbox_thr,
                                   yolo_iou_threshold=0.7, yolo_imgsz=640, max_persons=1)
    joint_oks_thresholds = np.array([args.joint_oks_thr])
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
    load_pose_checkpoint(model, checkpoint, allow_missing_body_box=True)
    with_body_boxes = hasattr(model, 'body_box_head')
    use_detection_crops = with_body_boxes or model.cfg.data.test.get('with_body_boxes', False)
    variances = (2 * info.sigmas[:COCO_BODY_JOINTS])**2
    hand_scores, hand_overlaps, hand_labels = [], [], []
    pose_scores, pose_overlaps, keypoint_errors = [], [], []
    hands_by_side = defaultdict(list)
    body_scores, body_overlaps = [], []
    joints_by_name = {}
    truncation = defaultdict(list)
    clipped_by_joint = Counter()
    truncation_working_point = defaultdict(Counter)
    raw = {}

    def capture_outputs(_module, _inputs, result):
        raw['hands'] = result.get('hand_detections')
        raw['body_boxes'] = result.get('body_boxes')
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
            keypoint_export = people[0].get('missing_joints_are_absent', False)
            box_export = use_detection_crops and image.get('export_kind') == 'detection_2d'
            box_format = 'xywh'
            if keypoint_export or box_export:
                if path not in person_boxes:
                    proposal = predict_people_yolo(person_detector, [pixels], yolo_args)[0][0]
                    person_boxes[path] = (None if 'bbox_source' in proposal
                                          else proposal['bbox'].tolist())
                box = person_boxes[path]
                if box_export:
                    box_format = 'xyxy'
                    boxes = [box[:4] if box is not None else [0, 0, width - 1, height - 1]]
                elif box is not None:
                    x1, y1, x2, y2 = box[:4]
                    boxes = [[x1, y1, x2 - x1, y2 - y1]]
                else:
                    boxes = [[0, 0, width, height]]
            else:
                boxes = [ann['bbox'] for ann in people]
            raw.clear()
            poses, _ = inference_top_down_pose_model(
                model, pixels, person_results=[{'bbox': box} for box in boxes],
                format=box_format, dataset_info=info)
            if len(poses) != len(people):
                raise ValueError(f'Unexpected number of pose predictions for {path}')
            hands = raw.get('hands')
            hand_truncation = hands.get('truncation_scores') if hands is not None else None
            joint_truncation = raw.get('joint_truncation')
            for index, (ann, pose) in enumerate(zip(people, poses)):
                truncation_labels = ann.get('truncation_labels', {})
                if box_export and with_body_boxes and 'body_box' in ann:
                    if raw['body_boxes'] is None:
                        raise ValueError('Model forward pass did not return body boxes.')
                    target_box = ann['body_box']
                    body_scores.append(box[4] if box is not None else 0.)
                    body_overlaps.append(
                        box_iou(raw['body_boxes'][index], target_box, width, height))
                for slot, side in enumerate(HAND_SIDES):
                    valid_key = f'{side}_valid'
                    if valid_key not in ann:
                        continue
                    if hands is None:
                        raise ValueError('Model forward pass did not return hand detections.')
                    present = bool(ann[valid_key])
                    overlap = -1.0
                    if present:
                        overlap = box_iou(hands['boxes'][index, slot],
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
                if missing_is_absent:
                    prediction, clipped = clip_near_boundary(
                        prediction, width, height, JOINT_OUTSIDE_CLIP_PX)
                distances_sq = np.square(prediction[:, :2] - target[:, :2]).sum(axis=1)
                box_width, box_height = boxes[index][2:]
                area = ann.get('area', box_width * box_height)
                oks = np.exp(-distances_sq / (2 * variances * max(area, 1e-6)))
                errors = np.sqrt(distances_sq) / max(box_width, box_height)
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
                            visible[joint], eligible[joint]))
                    if visible[joint]:
                        label = truncation_labels.get(name)
                        if label in (0, 1):
                            probability = (joint_truncation[index, joint]
                                           if joint_truncation is not None else None)
                            if is_clipped:
                                probability = 1.
                            localized = oks[joint] >= args.joint_oks_thr
                            if missing_is_absent:
                                localized = localized and eligible[joint]
                            truncation[name].append((label, localized, probability))
                            if missing_is_absent:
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
    if body_overlaps:
        overlaps = np.asarray(body_overlaps)
        mean_iou = overlaps.mean()
        ap, recall = ranked_metrics(body_scores, overlaps, len(overlaps),
                                    HAND_IOU_THRESHOLDS, group_ties=True)
        curves['body_box_ap'] = ap
        curves['body_box_recall'] = recall
        curves['body_box_mean_iou'] = np.array([mean_iou])
        curves['body_box_iou50'] = recall
        rows.append(dict(type='body_box', ap_percent=round(100 * ap[0], 4),
                         recall_percent=round(100 * recall[0], 4),
                         accuracy_percent=round(100 * recall[0], 4),
                         mean_iou_percent=round(100 * mean_iou, 4),
                         accuracy_metric='IoU50', match_metric='IoU',
                         match_thresholds='0.50', positives=len(overlaps),
                         evaluated=len(overlaps)))
    if has_keypoint_exports:
        joint_rows = [row for row in rows if row['type'] in REPORTED_JOINTS.values()
                      and row['positives']]
        if joint_rows:
            curves['joint_ap'] = np.array([np.mean(
                [row['ap_percent'] for row in joint_rows]) / 100])
            curves['joint_recall'] = np.array([np.mean(
                [row['recall_percent'] for row in joint_rows]) / 100])
        for row in rows:
            if row['type'] in REPORTED_JOINTS.values():
                row['clipped_predictions'] = clipped_by_joint[row['type']]
    attributes = [truncation_row(row['type'], truncation[row['type']])
                  for row in rows if row['type'] in REPORTED_JOINTS.values()
                  or row['type'] in ('lefthand_box', 'righthand_box')] if truncation else []
    if has_keypoint_exports:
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
        row = metric_row(
            f'{side}_box', scores, overlaps, int(labels.sum()), correct,
            'slot_accuracy', HAND_IOU_THRESHOLDS)
        if labels.any():
            row['mean_iou_percent'] = round(100 * overlaps[labels.astype(bool)].mean(), 4)
        rows.append(row)
    for joint in REPORTED_JOINTS.values() if joints_by_name else ():
        scores, overlaps, present, eligible = np.asarray(
            joints_by_name[joint]).reshape(-1, 4).T
        present = present.astype(bool)
        eligible = eligible.astype(bool)
        accepted = eligible & (scores >= joint_score_thr)
        matched = overlaps >= joint_oks_thr
        correct = (present & accepted & matched) | (~present & ~accepted)
        row = metric_row(
            joint, scores[eligible], overlaps[eligible], int(present.sum()),
            correct, f'slot_accuracy_OKS@{joint_oks_thr:.2f}', joint_oks_thresholds)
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
    match = re.fullmatch(r'(?:best_.+_)?epoch_(\d+)\.pth', path.resolve().name)
    return int(match[1]) if match else None


def plot_results(args, results, summaries, epochs):
    joint_oks_thresholds = np.array([args.joint_oks_thr])
    oks_label = f'OKS@{args.joint_oks_thr:g}'
    panels = [
        ('hand_ap', 'Hand box AP50', 'IoU threshold', HAND_IOU_THRESHOLDS),
        ('hand_recall', 'Hand box recall@0.50', 'IoU threshold', HAND_IOU_THRESHOLDS),
        ('hand_accuracy', f'Hand box accuracy@0.50 (score >= {args.hand_score_thr:g})',
         'IoU threshold', HAND_IOU_THRESHOLDS),
        ('body_box_mean_iou', 'Body box mean IoU', '', [0]),
        ('body_box_ap', 'Body box AP50 (YOLO score)', 'IoU threshold', HAND_IOU_THRESHOLDS),
        ('body_box_iou50', 'Body box recall and accuracy', 'IoU threshold', HAND_IOU_THRESHOLDS),
        ('pose_ap', f'Body keypoint AP ({oks_label})', 'OKS threshold', joint_oks_thresholds),
        ('pose_recall', f'Body keypoint recall ({oks_label})', 'OKS threshold', joint_oks_thresholds),
        ('joint_ap', f'Mean per-joint AP ({oks_label})', 'OKS threshold', joint_oks_thresholds),
        ('joint_recall', f'Mean per-joint recall ({oks_label})', 'OKS threshold', joint_oks_thresholds),
        ('pck', 'Body keypoint accuracy (PCK)', 'Normalized distance threshold',
         PCK_THRESHOLDS),
    ]
    panels = [panel for panel in panels if any(panel[0] in result for result in results)]
    columns = min(3, len(panels))
    rows = (len(panels) + columns - 1) // columns
    figure, axes = plt.subplots(rows, columns, squeeze=False,
                                figsize=(4.3 * columns, 3.5 * rows),
                                constrained_layout=True)
    use_epochs = all(epoch is not None for epoch in epochs)
    for axis, (key, title, xlabel, thresholds) in zip(axes.flat, panels):
        if len(results) == 1:
            x, y = thresholds, results[0][key]
            if len(thresholds) == 1:
                axis.set_xticks(thresholds if xlabel else [])
        else:
            x = epochs if use_epochs else np.arange(1, len(results) + 1)
            y = [item.get(key, np.nan) for item in summaries]
            xlabel = 'Epoch' if use_epochs else 'Checkpoint'
            if key == 'pck':
                title += '@0.20'
        axis.plot(x, np.asarray(y) * 100, marker='o' if len(x) <= 25 else None,
                  markersize=4)
        axis.set(title=title, xlabel=xlabel, ylabel='Percent', ylim=(0, 102))
        axis.grid(alpha=0.25)
    for axis in list(axes.flat)[len(panels):]:
        axis.set_visible(False)
    figure.suptitle('Keypoint and box evaluation')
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
        label = ('Body box (egobody)' if row['type'] == 'body_box' else
                 row['type'].replace('lefthand', 'left_hand').replace(
                     'righthand', 'right_hand').replace('_', ' ').capitalize())
        cell = [label, *(display(row.get(key)) for key in keys)]
        prefix = [Path(row['checkpoint']).name] if show_checkpoint else []
        cells.append([*prefix, *cell])
        attributes = truncation_by_row.get((row['checkpoint'], row['type']))
        if attributes is not None:
            cells.append([*prefix, f'{label} (truncation)',
                          *(display(attributes.get(key)) for key in keys)])

    title = 'Keypoint and box evaluation'
    if not show_checkpoint:
        title += f'  |  {Path(rows[0]["checkpoint"]).name}'
    note = ('Joint accuracy requires an accepted OKS match on annotated slots '
            'and no accepted prediction on absent slots.')
    if truncation_rows:
        note += ' Truncation classification threshold = 0.50.'
    return title, columns, cells, note


def save_table_report(rows, path, *, truncation_rows=(), joint_score_thr=None,
                      joint_oks_thr=JOINT_OKS_THRESHOLD,
                      truncated_shoulder_score_thr=0):
    title, columns, cells, note = table_content(rows, truncation_rows)
    lines = [f'# {title}', '',
             '| ' + ' | '.join(columns) + ' |',
             '| ' + ' | '.join(['---'] * len(columns)) + ' |']
    lines.extend('| ' + ' | '.join(cell) + ' |' for cell in cells)
    lines.extend(['', note, '',
                  f'Body keypoint AP and Recall use OKS@{joint_oks_thr:g}. '
                  'Hand box AP and Recall use IoU@0.50.', ''])
    if any(row['type'] == 'body_box' for row in rows):
        lines.extend([
            'Body box AP50 ranks refined boxes by YOLO person confidence. '
            'Full-image fallback has score 0 and tied scores are evaluated together. '
            'Body box recall and accuracy both count the fraction of labeled egobody boxes '
            'with IoU ≥ 0.50.', ''])
    if joint_score_thr is not None:
        lines.extend([
            'For keypoint exports, missing joint annotations indicate absence. '
            'Finite-score predictions inside the image enter per-joint AP, '
            'including false positives at absent joints.',
            f'Joint accuracy uses a minimum confidence of {joint_score_thr:g}. '
            'Frames without a YOLO person detection use the full image as the person box.',
            '',
            f'Keypoints up to {JOINT_OUTSIDE_CLIP_PX:g} px beyond the image are '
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


def add_evaluation_arguments(parser):
    source = parser.add_mutually_exclusive_group()
    source.add_argument('--ann-file', type=Path, help='COCO or COCO-WholeBody JSON')
    source.add_argument('--data-root', type=Path,
                        help='root of extracted 2D annotation exports; uses eval/ for split directories')
    parser.add_argument('--img-root', type=Path, help='image directory for --ann-file')
    parser.add_argument('--data-type', choices=('auto', *EXPORT_KINDS), default='auto',
                        help='export subset for --data-root (default: all available types)')
    parser.add_argument('--output-dir', '--output', '--work-dir', type=Path,
                        help='save report.md, metrics.png, metrics.csv and evaluation.json')
    parser.add_argument('--out', type=Path, help='output curve image')
    parser.add_argument('--table', type=Path, help='output per-side and per-joint PNG table')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--yolo-weights', type=Path, default=DEFAULT_YOLO_WEIGHTS,
                        help='local YOLO weights for keypoint and body box evaluation')
    parser.add_argument('--yolo-bbox-thr', type=float, default=0.5,
                        help='minimum YOLO person detection confidence')
    parser.add_argument('--hand-score-thr', type=float, default=0.5,
                        help='confidence threshold for hand accuracy only')
    parser.add_argument('--joint-score-thr', type=float, default=JOINT_SCORE_THRESHOLD,
                        help='confidence threshold for per-joint TP, FP and FN counts')
    parser.add_argument('--joint-oks-thr', type=float, default=JOINT_OKS_THRESHOLD,
                        help='OKS match threshold for body keypoints')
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
    if not 0 < args.yolo_bbox_thr <= 1:
        parser.error('--yolo-bbox-thr must be greater than 0 and at most 1')
    if not 0 < args.joint_oks_thr <= 1:
        parser.error('--joint-oks-thr must be greater than 0 and at most 1')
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
    has_detection_exports = bool(counts.get('detection_2d_evaluated'))
    use_detection_crops = False
    if has_detection_exports:
        from mmcv import Config

        config = Config.fromfile(str(args.config))
        use_detection_crops = (config.model.get('body_box_head') is not None
                               or config.data.test.get('with_body_boxes', False))
    if args.truncated_shoulder_score_thr and not has_keypoint_exports:
        parser.error('--truncated-shoulder-score-thr requires keypoint_2d exports')
    person_detector = None
    person_boxes = {}
    if has_keypoint_exports or use_detection_crops:
        if not args.yolo_weights.is_file():
            parser.error(f'YOLO weights file not found: {args.yolo_weights}')
        from run_vitpose import build_yolo_detector

        person_detector = build_yolo_detector(args.yolo_weights)
    if args.output_dir:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        if args.table is None:
            args.table = args.output_dir / 'metrics.png'
    results, summaries, table, truncation_table = [], [], [], []
    epochs = [checkpoint_epoch(path) for path in args.checkpoints]
    for checkpoint, epoch in zip(args.checkpoints, epochs):
        result, rows, attributes = evaluate(
            args, checkpoint, samples, person_detector, person_boxes)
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
    if has_detection_exports:
        counts['detection_full_image_fallback'] = sum(
            (person_boxes[args.img_root / image['file_name']] is None if use_detection_crops
             else 'body_box' not in people[0])
            for image, people in samples if image.get('export_kind') == 'detection_2d')
    if args.output_dir:
        save_table_report(table, args.output_dir / 'report.md',
                          truncation_rows=truncation_table,
                          joint_score_thr=args.joint_score_thr if has_keypoint_exports else None,
                          joint_oks_thr=args.joint_oks_thr,
                          truncated_shoulder_score_thr=args.truncated_shoulder_score_thr)
        with (args.output_dir / 'metrics.csv').open('w', newline='', encoding='utf-8') as stream:
            fieldnames = list(dict.fromkeys(key for row in table for key in row
                                            if key != 'mean_iou_percent'))
            writer = csv.DictWriter(stream, fieldnames=fieldnames, extrasaction='ignore')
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
        if has_detection_exports:
            metadata['hand_crop'] = ('YOLO person box, otherwise full image' if use_detection_crops
                                     else 'egobody where present, otherwise full image')
        if any(row['type'] == 'body_box' for row in table):
            metadata['body_box_ground_truth'] = 'egobody annotations in detection_2d'
            metadata['body_box_ap_score'] = ('YOLO person confidence, 0 for full-image fallback, '
                                             'equal scores evaluated together')
        if has_keypoint_exports or use_detection_crops:
            metadata.update(yolo_weights=str(args.yolo_weights.resolve()),
                            yolo_bbox_threshold=args.yolo_bbox_thr,
                            yolo_detected_frames=sum(box is not None for box in person_boxes.values()),
                            yolo_missed_frames=sum(box is None for box in person_boxes.values()))
        if has_keypoint_exports:
            metadata.update(joint_crop='YOLO person box, otherwise full image',
                            joint_oks_area='area of the box used for inference',
                            joint_pck_scale='longer side of the box used for inference',
                            joint_missing_label_policy='absent',
                            joint_prediction_region='inside image',
                            joint_outside_clip_px=JOINT_OUTSIDE_CLIP_PX,
                            truncated_shoulder_score_thr=args.truncated_shoulder_score_thr)
        (args.output_dir / 'evaluation.json').write_text(
            json.dumps(metadata, indent=2) + '\n', encoding='utf-8')
    if args.out:
        plot_results(args, results, summaries, epochs)
        print(f'Saved {args.out}')
    if args.table:
        save_table_image(table, args.table, truncation_rows=truncation_table)
        print(f'Saved {args.table}')


def main(argv=None):
    root = str(Path(__file__).resolve().parents[1])
    if root not in sys.path:
        sys.path.insert(0, root)
    parser = argparse.ArgumentParser(description=__doc__)
    add_evaluation_arguments(parser)
    parser.add_argument('--missing-policy', choices=('unknown', 'absent'), default='unknown')
    parser.add_argument('--verify-images', action='store_true',
                        help='decode images during offline annotation audit')
    parser.add_argument('--audit-only', action='store_true')
    parser.add_argument('--predictions', type=Path, help='cached native predictions JSONL')
    parser.add_argument('--config', type=Path)
    parser.add_argument('--checkpoint', type=Path, nargs='+',
                        help='one checkpoint or a series in training order')
    parser.add_argument('--score-threshold', type=float, default=.2,
                        help='working point for offline pixel matching')
    args = parser.parse_args(argv)
    if args.audit_only or args.predictions:
        if args.output_dir is None:
            parser.error('specify --output or --output-dir')
        if args.checkpoint and len(args.checkpoint) != 1:
            parser.error('Offline native evaluation accepts one --checkpoint')
        args.checkpoint = args.checkpoint[0] if args.checkpoint else None
        if args.ann_file or args.img_root:
            parser.error('Offline native evaluation uses --data-root')
        if not np.isfinite(args.score_threshold):
            parser.error('score-threshold must be finite')
        args.output = args.output_dir
        root = args.data_root or Path('/data_hdd/xueyufei/annotation/2d_keypoints_eval')
        evaluate_native(args, root)
        return

    if not (args.config and args.checkpoint):
        parser.error('Provide --config and --checkpoint')
    if args.ann_file is None and args.data_root is None:
        from mmcv import Config

        test_config = Config.fromfile(str(args.config)).data.test
        if test_config.get('detection_dir') and (
                args.data_type == 'detection_2d' or not test_config.get('keypoint_dir')):
            args.data_root = Path(test_config.detection_dir)
        elif test_config.get('keypoint_dir'):
            args.data_root = Path(test_config.keypoint_dir)
        elif test_config.type == 'TopDownKeypointTaskDataset':
            args.data_root = Path(test_config.ann_file).parent
        elif test_config.get('ann_file') and test_config.get('img_prefix'):
            args.ann_file = Path(test_config.ann_file)
            args.img_root = Path(test_config.img_prefix)
        else:
            parser.error('specify --ann-file and --img-root or --data-root')
    args.checkpoints = args.checkpoint
    run_evaluation(args, parser)


if __name__ == '__main__':
    main()
