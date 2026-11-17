#!/usr/bin/env python3
"""Build a mini COCO json from 10 COCO-WholeBody train images (seed 42,
same selection as tools/visualize_coco_wholebody_hands.py) keeping person
bboxes so tools/test.py can run with use_gt_bbox=True."""

import argparse
import json
import random


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--annotation',
                        default='/data_hdd/xueyufei/data/coco/annotations/'
                                'coco_wholebody_train_v1.0.json')
    parser.add_argument('--num-images', type=int, default=10)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--from-dir', default=None,
                        help='use image file names in this directory as '
                             'the selection (e.g. a previous visualization '
                             'output folder)')
    parser.add_argument('--output', default='visualization/hand_minival.json')
    args = parser.parse_args()

    with open(args.annotation) as f:
        data = json.load(f)

    from collections import defaultdict
    anns_by_image = defaultdict(list)
    for ann in data['annotations']:
        if ann.get('iscrowd'):
            continue
        x, y, w, h = ann['bbox']
        if w > 0 and h > 0:
            anns_by_image[ann['image_id']].append(ann)

    if args.from_dir:
        import os
        names = {n for n in os.listdir(args.from_dir)
                 if n.lower().endswith(('.jpg', '.png'))}
        selected = {img['id'] for img in data['images']
                    if img['file_name'] in names}
    else:
        candidates = sorted(anns_by_image)
        random.Random(args.seed).shuffle(candidates)
        selected = set(candidates[:args.num_images])

    images = [img for img in data['images'] if img['id'] in selected]
    annotations = []
    for ann in data['annotations']:
        if ann['image_id'] in selected and not ann.get('iscrowd'):
            keep = {k: v for k, v in ann.items()
                    if k in ('id', 'image_id', 'category_id', 'bbox',
                             'keypoints', 'num_keypoints', 'iscrowd', 'area')}
            keep.setdefault('category_id', 1)
            annotations.append(keep)

    mini = {
        'images': images,
        'annotations': annotations,
        'categories': [c for c in data['categories'] if c.get('name') == 'person']
        or data['categories'][:1],
    }
    with open(args.output, 'w') as f:
        json.dump(mini, f)
    print(f'{args.output}: {len(images)} images, {len(annotations)} persons')


if __name__ == '__main__':
    main()
