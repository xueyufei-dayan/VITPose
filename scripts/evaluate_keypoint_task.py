"""Evaluate COCO or exported tasks and write per-joint metric tables.

Model evaluation uses annotated crops and reports AP, Recall and Accuracy.
Use --predictions to score cached native predictions with pixel matching.

Predictions JSONL: one row per frame, including empty predictions:
{"task_id": "...", "frame_index": 0, "points": [
 {"category_id": 20, "x": 100, "y": 200, "score": 0.9,
  "truncation_prob": 0.8}]}
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from scipy.optimize import linear_sum_assignment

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


def main(argv=None):
    root = str(Path(__file__).resolve().parents[1])
    if root not in sys.path:
        sys.path.insert(0, root)
    from tools.analysis.evaluate_metric_analysis import (
        add_evaluation_arguments, run_evaluation)

    parser = argparse.ArgumentParser(description=__doc__)
    add_evaluation_arguments(parser)
    parser.add_argument('--missing-policy', choices=('unknown', 'absent'), default='unknown')
    parser.add_argument('--verify-images', action='store_true',
                        help='decode images during offline annotation audit')
    parser.add_argument('--audit-only', action='store_true')
    parser.add_argument('--predictions', type=Path, help='cached native predictions JSONL')
    parser.add_argument('--config', type=Path)
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--score-threshold', type=float, default=.2,
                        help='working point for offline pixel matching')
    args = parser.parse_args(argv)
    if args.output_dir is None:
        parser.error('specify --output or --output-dir')
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        parser.error('Use an empty output directory')
    if args.audit_only or args.predictions:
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
        if test_config.get('keypoint_dir'):
            args.data_root = Path(test_config.keypoint_dir)
        elif test_config.type == 'TopDownKeypointTaskDataset':
            args.data_root = Path(test_config.ann_file).parent
        elif test_config.get('ann_file') and test_config.get('img_prefix'):
            args.ann_file = Path(test_config.ann_file)
            args.img_root = Path(test_config.img_prefix)
        else:
            parser.error('specify --ann-file and --img-root or --data-root')
    args.checkpoints = [args.checkpoint]
    run_evaluation(args, parser)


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


if __name__ == '__main__':
    main()
