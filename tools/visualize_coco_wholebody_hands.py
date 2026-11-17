#!/usr/bin/env python3
"""Visualize hand boxes from COCO-WholeBody annotations.

By default, select 10 validation images that contain at least one valid hand
box and save annotated copies under ``visualization/coco_wholebody_hands``.
"""

import argparse
import json
import os
import random
from collections import defaultdict

import cv2


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--data-root',
        default='/data_hdd/xueyufei/data/coco',
        help='COCO root containing val2017/ and the WholeBody JSON file.')
    parser.add_argument(
        '--annotation',
        default=None,
        help='Annotation JSON (defaults to coco_wholebody_val_v1.0.json).')
    parser.add_argument(
        '--image-dir',
        default=None,
        help='Image directory (defaults to <data-root>/val2017).')
    parser.add_argument(
        '--output-dir',
        default='visualization/coco_wholebody_hands',
        help='Directory for visualized images.')
    parser.add_argument('--num-images', type=int, default=10)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument(
        '--include-invalid',
        action='store_true',
        help='Draw positive-size boxes even if the corresponding valid flag is false.')
    return parser.parse_args()


def main():
    args = parse_args()
    annotation_path = args.annotation or os.path.join(
        args.data_root, 'coco_wholebody_val_v1.0.json')
    image_dir = args.image_dir or os.path.join(args.data_root, 'val2017')

    with open(annotation_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    images = {image['id']: image for image in data['images']}
    annotations_by_image = defaultdict(list)
    hand_fields = (
        ('lefthand_box', 'lefthand_valid', 'Left hand', (0, 200, 0)),
        ('righthand_box', 'righthand_valid', 'Right hand', (255, 100, 0)),
    )

    for ann in data['annotations']:
        hands = []
        for box_key, valid_key, label, color in hand_fields:
            box = ann.get(box_key)
            if not box or len(box) != 4:
                continue
            x, y, width, height = box
            if width <= 0 or height <= 0:
                continue
            if not args.include_invalid and not ann.get(valid_key, False):
                continue
            hands.append((box, label, color))
        if hands:
            annotations_by_image[ann['image_id']].extend(hands)

    candidates = sorted(annotations_by_image)
    if not candidates:
        raise RuntimeError('No valid hand boxes found in the annotation file.')
    random.Random(args.seed).shuffle(candidates)
    selected = candidates[:args.num_images]

    os.makedirs(args.output_dir, exist_ok=True)
    saved = 0
    for image_id in selected:
        image_info = images[image_id]
        image_path = os.path.join(image_dir, image_info['file_name'])
        image = cv2.imread(image_path)
        if image is None:
            print(f'Skip unreadable image: {image_path}')
            continue

        for box, label, color in annotations_by_image[image_id]:
            x, y, width, height = box
            x1, y1 = int(round(x)), int(round(y))
            x2, y2 = int(round(x + width)), int(round(y + height))
            cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
            cv2.putText(
                image, label, (x1, max(18, y1 - 5)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA)

        output_path = os.path.join(args.output_dir, image_info['file_name'])
        if not cv2.imwrite(output_path, image):
            print(f'Failed to write: {output_path}')
            continue
        saved += 1
        print(f'{output_path}: {len(annotations_by_image[image_id])} hand boxes')

    print(f'Saved {saved}/{len(selected)} images to {args.output_dir}')


if __name__ == '__main__':
    main()
