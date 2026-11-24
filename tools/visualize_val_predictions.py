#!/usr/bin/env python3
"""Visualize model predictions saved by tools/test.py --out.

Each element of the pickle is one batch dict from forward_test:
preds (N,17,3), boxes (N,6)=[center_x,center_y,scale_x,scale_y,area,score], image_paths (N),
hand_detections {boxes (N,2,4) xyxy, scores (N,2), labels (N,2),
truncation_scores (N,2)}. Draws hand boxes (left green,
right orange), truncation status, and COCO keypoints.
"""

import argparse
import os

import cv2
import mmcv
import numpy as np

HAND_COLORS = {0: (0, 200, 0), 1: (255, 100, 0)}  # BGR: left, right
SKELETON = [(15, 13), (13, 11), (16, 14), (14, 12), (11, 12),
            (5, 11), (6, 12), (5, 6), (5, 7), (6, 8), (7, 9), (8, 10),
            (1, 2), (0, 1), (0, 2), (1, 3), (2, 4), (3, 5), (4, 6)]


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results', help='pickle dumped by tools/test.py --out')
    parser.add_argument('--output-dir', default='visualization/val_predictions')
    parser.add_argument('--num-images', type=int, default=10)
    parser.add_argument('--hand-score-thr', type=float, default=0.0)
    parser.add_argument('--person-score-thr', type=float, default=0.5)
    parser.add_argument('--kpt-score-thr', type=float, default=0.3)
    return parser.parse_args()


def draw_person(image, keypoints, box, kpt_thr, person_thr):
    score = float(box[5]) if len(box) >= 6 else 1.0
    if score < person_thr:
        return
    for i, j in SKELETON:
        p1, p2 = keypoints[i], keypoints[j]
        if p1[2] > kpt_thr and p2[2] > kpt_thr:
            cv2.line(image, tuple(np.round(p1[:2]).astype(int)),
                     tuple(np.round(p2[:2]).astype(int)), (230, 230, 230),
                     1, cv2.LINE_AA)
    for x, y, s in keypoints:
        if s > kpt_thr:
            cv2.circle(image, (int(round(x)), int(round(y))), 3,
                       (0, 0, 255), -1, cv2.LINE_AA)


def draw_hands(image, hand_det, k, thr):
    if hand_det is None:
        return
    for c in range(hand_det['boxes'].shape[1]):
        score = float(hand_det['scores'][k, c])
        if score < thr:
            continue
        x1, y1, x2, y2 = np.round(hand_det['boxes'][k, c]).astype(int)
        color = HAND_COLORS.get(int(hand_det['labels'][k, c]), (255, 255, 0))
        cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
        tag = 'L' if int(hand_det['labels'][k, c]) == 0 else 'R'
        truncation_scores = hand_det.get('truncation_scores')
        truncated = (truncation_scores is not None and
                     float(truncation_scores[k, c]) >= 0.5)
        suffix = ' T' if truncated else ''
        cv2.putText(image, f'{tag}{suffix} {score:.2f}',
                    (x1, max(14, y1 - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)


def main():
    args = parse_args()
    results = mmcv.load(args.results)

    by_image = {}
    for batch in results:
        n = len(batch['image_paths'])
        for k in range(n):
            path = batch['image_paths'][k]
            hand_det = batch.get('hand_detections')
            by_image.setdefault(path, []).append(
                (batch['preds'][k], np.asarray(batch['boxes'])[k],
                 hand_det, k))

    paths = sorted(by_image)
    paths = paths[::max(1, len(paths) // args.num_images)][:args.num_images]

    os.makedirs(args.output_dir, exist_ok=True)
    for path in paths:
        image = cv2.imread(path)
        if image is None:
            print(f'Skip unreadable image: {path}')
            continue
        for preds, boxes, hand_det, k in by_image[path]:
            person_score = float(boxes[5]) if len(boxes) >= 6 else 1.0
            if person_score < args.person_score_thr:
                continue
            draw_person(image, preds, boxes, args.kpt_score_thr,
                        args.person_score_thr)
            draw_hands(image, hand_det, k, args.hand_score_thr)
        out_path = os.path.join(
            args.output_dir, os.path.splitext(os.path.basename(path))[0]
            + '.jpg')
        cv2.imwrite(out_path, image)
        print(out_path)
    print(f'Saved {len(paths)} images to {args.output_dir}')


if __name__ == '__main__':
    main()
