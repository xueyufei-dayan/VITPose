#!/usr/bin/env python3
"""Find and visualize training samples whose annotated hand boxes fall
outside the person crop fed to the network.

Draws on the original train2017 image:
  yellow  = person bbox (used to build the crop)
  red     = the 192x256 crop region seen by the network
  green   = GT left-hand box
  blue    = GT right-hand box
"""

import os

import cv2
import numpy as np
from mmcv import Config

from mmpose.datasets import build_dataset

CFG = ('configs/body/2d_kpt_sview_rgb_img/topdown_heatmap/coco/'
       'ViTPose_base_coco_wholebody_hand_joint_256x192.py')
OUT_DIR = 'visualization/hand_outside_crop'
NUM_FIND = 4
SCAN = 30000


def main():
    cfg = Config.fromfile(CFG)
    ds = build_dataset(cfg.data.train)

    found = 0
    for idx in range(SCAN):
        rec = ds.db[idx]
        labels = rec['hand_label']
        boxes = rec['hand_boxes']
        cx, cy = rec['center']
        crop_w, crop_h = rec['scale'][0] * 200, rec['scale'][1] * 200

        for side in range(2):
            if labels[side] != 1:
                continue
            x, y, w, h = boxes[side]
            ncx = (x + w / 2 - cx) / crop_w + 0.5
            ncy = (y + h / 2 - cy) / crop_h + 0.5
            # box center clearly outside the crop
            if 0.0 <= ncx <= 1.0 and 0.0 <= ncy <= 1.0:
                continue

            img = cv2.imread(os.path.join(cfg.data.train['img_prefix'],
                                          rec['image_file']))
            if img is None:
                continue
            px, py, pw, ph = rec['bbox']
            cv2.rectangle(img, (int(px), int(py)),
                          (int(px + pw), int(py + ph)), (0, 255, 255), 2)
            rx1 = int(cx - crop_w / 2)
            ry1 = int(cy - crop_h / 2)
            cv2.rectangle(img, (rx1, ry1),
                          (int(rx1 + crop_w), int(ry1 + crop_h)),
                          (0, 0, 255), 2)
            hx1, hy1 = int(x), int(y)
            cv2.rectangle(img, (hx1, hy1),
                          (int(hx1 + w), int(hy1 + h)),
                          (0, 200, 0) if side == 0 else (255, 100, 0), 2)
            tag = 'LEFT' if side == 0 else 'RIGHT'
            cv2.putText(img, f'{tag} hand  crop=({ncx:.2f},{ncy:.2f})',
                        (max(0, hx1), max(14, hy1 - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1,
                        cv2.LINE_AA)

            os.makedirs(OUT_DIR, exist_ok=True)
            out = os.path.join(
                OUT_DIR,
                f'{os.path.splitext(os.path.basename(rec["image_file"]))[0]}'
                f'_side{side}.jpg')
            cv2.imwrite(out, img)
            print(f'{out}  norm-center=({ncx:.2f},{ncy:.2f})')
            found += 1
            if found >= NUM_FIND:
                return
    print(f'found {found} examples in first {SCAN} records')


if __name__ == '__main__':
    main()
