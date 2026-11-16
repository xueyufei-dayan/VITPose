"""Read single-person keypoint_2d task exports directly."""
import json
import math
from collections import OrderedDict
from pathlib import Path

import numpy as np

from ...builder import DATASETS
from ..base import Kpt2dSviewRgbImgTopDownDataset


@DATASETS.register_module()
class TopDownKeypointTaskDataset(Kpt2dSviewRgbImgTopDownDataset):
    """Read native frames/instances annotations without an intermediate format.

    Export category IDs 16..21 map to model joints 5..10. Unlabeled joints
    have zero coordinate weights and truncation=-1. Each frame is one person.
    Splits use the ordered eligible frames, with a gap before validation.
    """

    def __init__(self, ann_file, img_prefix, data_cfg, pipeline,
                 dataset_info, test_mode=False, split='train',
                 val_ratio=0.2, split_gap=5, keep_truncated=True):
        if split not in ('train', 'val', 'all'):
            raise ValueError('split must be train, val or all')
        if not 0 < val_ratio < 1 or split_gap < 0:
            raise ValueError('Require 0 < val_ratio < 1 and split_gap >= 0')
        self.split = split
        self.val_ratio = val_ratio
        self.split_gap = split_gap
        self.keep_truncated = keep_truncated
        super().__init__(ann_file, img_prefix, data_cfg, pipeline,
                         dataset_info=dataset_info, coco_style=False,
                         test_mode=test_mode)
        if self.ann_info['num_joints'] != 17:
            raise ValueError('This task mapping requires a 17-joint model')
        self.db = self._get_db()
        self.num_images = len(self.db)

    def _get_db(self):
        with open(self.ann_file) as stream:
            task = json.load(stream)
        if task['task_type'] != 'keypoint_2d':
            raise ValueError('Expected keypoint_2d task export')
        records = []
        indices = set()
        names = ['left_shoulder', 'right_shoulder', 'left_elbow',
                 'right_elbow', 'left_wrist', 'right_wrist']
        root = Path(self.img_prefix)
        for frame in sorted(task['frames'], key=lambda f: f['frame_index']):
            if not frame['annotated']:
                continue
            index = frame['frame_index']
            if index in indices:
                raise ValueError(f'Duplicate frame_index: {index}')
            indices.add(index)
            name = Path(frame['file_name'])
            if name.is_absolute() or '..' in name.parts:
                raise ValueError(f'Unsafe image path: {name}')
            candidates = [root / name, root / f'{index:06d}_{name}']
            image = next((p for p in candidates if p.is_file()), None)
            if image is None:
                raise FileNotFoundError(f'Image missing for frame {index}')
            width, height = int(frame['width']), int(frame['height'])
            if width <= 1 or height <= 1:
                raise ValueError('Image dimensions must exceed one pixel')
            joints = np.zeros((17, 3), dtype=np.float32)
            visible = np.zeros((17, 3), dtype=np.float32)
            truncation = np.full(17, -1, dtype=np.int64)
            seen = set()
            for point in frame['instances']:
                category = int(point['category_id'])
                if category not in range(16, 22):
                    raise ValueError(f'Unknown category ID: {category}')
                if category in seen:
                    raise ValueError(f'Duplicate joint in frame {index}')
                seen.add(category)
                if point['category'] != f'{names[category - 16]}_{category}':
                    raise ValueError(f'Unexpected category: {point["category"]}')
                attrs = point['attrs']['level_2']
                if any(attrs[k] not in (0, 1) for k in ('truncation', 'occlusion')):
                    raise ValueError('Truncation/occlusion must be 0 or 1')
                x, y = float(point['x']), float(point['y'])
                if not (math.isfinite(x) and math.isfinite(y)
                        and 0 <= x <= width and 0 <= y <= height):
                    raise ValueError(f'Invalid coordinate in frame {index}')
                if attrs['truncation'] and not self.keep_truncated:
                    continue
                joint = category - 11
                joints[joint, :2] = [min(x, width - 1), min(y, height - 1)]
                visible[joint, :2] = 1
                truncation[joint] = attrs['truncation']
            if not visible.any():
                continue
            # Deterministic full-frame crop; preserve the input aspect ratio.
            aspect = self.ann_info['image_size'][0] / self.ann_info['image_size'][1]
            crop_width = max(width, height * aspect)
            crop_height = max(height, width / aspect)
            records.append(dict(
                image_file=str(image), center=np.array([width / 2, height / 2],
                                                       dtype=np.float32),
                scale=np.array([crop_width, crop_height], dtype=np.float32) / 200 * 1.25,
                bbox=[0, 0, width, height], rotation=0, bbox_score=1,
                joints_3d=joints, joints_3d_visible=visible,
                truncation=truncation, dataset=self.dataset_name, bbox_id=index))
        if self.split == 'all':
            return records
        boundary = len(records) - max(1, math.ceil(len(records) * self.val_ratio))
        if boundary - self.split_gap < 1:
            raise ValueError('Not enough labeled frames for this split and gap')
        return (records[:boundary - self.split_gap] if self.split == 'train'
                else records[boundary:])

    def evaluate(self, results, res_folder=None,
                 metric='EPE', pck_thr=0.05, **kwargs):
        """Pixel EPE, PCK normalized by image size, and truncation accuracy.

        Duplicate IDs from distributed sampler padding are counted once.
        Unknown labels never contribute to the metrics.
        """
        metrics = [metric] if isinstance(metric, str) else metric
        for name in metrics:
            if name not in ('EPE', 'PCK', 'TruncationAccuracy'):
                raise KeyError(f'Unsupported metric: {name}')
        predictions = {}
        for batch in results:
            for i, index in enumerate(batch['bbox_ids']):
                predictions.setdefault(index, (
                    batch['preds'][i], batch.get('truncation_prob', [None] *
                                               len(batch['preds']))[i]))
        errors, correct, classified = [], [], []
        for record in self.db:
            if record['bbox_id'] not in predictions:
                raise ValueError(f'Missing prediction for frame {record["bbox_id"]}')
            points, probability = predictions[record['bbox_id']]
            mask = record['joints_3d_visible'][:, 0] > 0
            delta = points[:, :2] - record['joints_3d'][:, :2]
            errors.extend(np.linalg.norm(delta[mask], axis=1))
            normalized = delta / np.array(record['bbox'][2:])
            correct.extend(np.linalg.norm(normalized[mask], axis=1) <= pck_thr)
            if 'TruncationAccuracy' in metrics:
                if probability is None:
                    raise ValueError('TruncationAccuracy requires truncation_prob')
                known = record['truncation'] >= 0
                if (probability[known] < 0).any():
                    raise ValueError('Missing truncation predictions for labeled joints')
                classified.extend((probability[known] >= .5) ==
                                  record['truncation'][known])
        values = dict(EPE=float(np.mean(errors)), PCK=float(np.mean(correct)),
                      TruncationAccuracy=(float(np.mean(classified))
                                          if classified else float('nan')))
        return OrderedDict((name, values[name]) for name in metrics)
