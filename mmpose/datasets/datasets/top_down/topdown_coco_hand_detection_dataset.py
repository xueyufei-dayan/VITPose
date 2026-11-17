"""COCO-WholeBody person dataset with left/right hand box targets."""
import numpy as np

from mmpose.datasets.builder import DATASETS
from .topdown_coco_dataset import TopDownCocoDataset


@DATASETS.register_module()
class TopDownCocoHandDetectionDataset(TopDownCocoDataset):
    """Top-down COCO keypoints dataset that also reads WholeBody hand boxes.

    WholeBody's ``*_valid`` flags indicate whether a visible hand box is
    annotated. False flags supervise absence of a visible hand; missing flags
    remain unknown (label -1).
    """

    def _load_coco_keypoint_annotation_kernel(self, img_id):
        records = super()._load_coco_keypoint_annotation_kernel(img_id)
        ann_ids = self.coco.getAnnIds(imgIds=img_id, iscrowd=False)
        objs = self.coco.loadAnns(ann_ids)
        image = self.coco.loadImgs(img_id)[0]
        usable = []
        for obj in objs:
            if 'bbox' not in obj or 'keypoints' not in obj:
                continue
            if max(obj['keypoints']) == 0 or obj.get('num_keypoints', 0) == 0:
                continue
            x, y, w, h = obj['bbox']
            x1, y1 = max(0, x), max(0, y)
            x2 = min(image['width'] - 1, x1 + max(0, w - 1))
            y2 = min(image['height'] - 1, y1 + max(0, h - 1))
            if ('area' not in obj or obj['area'] > 0) and x2 > x1 and y2 > y1:
                usable.append(obj)

        # Parent records preserve annotation order after these same filters.
        for record, obj in zip(records, usable):
            boxes = np.zeros((2, 4), dtype=np.float32)
            labels = np.full(2, -1, dtype=np.int64)
            for side, key in enumerate(('lefthand', 'righthand')):
                raw_box = obj.get(f'{key}_box')
                valid_key = f'{key}_valid'
                if valid_key in obj:
                    labels[side] = 0
                if (obj.get(valid_key, False) and raw_box is not None
                        and len(raw_box) >= 4 and raw_box[2] > 0
                        and raw_box[3] > 0):
                    boxes[side] = np.asarray(raw_box[:4], dtype=np.float32)
                    labels[side] = 1
            record['hand_boxes'] = boxes  # original-image xywh
            record['hand_label'] = labels
        return records
