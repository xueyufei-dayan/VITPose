#!/usr/bin/env python3
"""Visualize hand GT boxes after the person-crop affine transform."""

import argparse
import csv
import os
import random

import cv2
import numpy as np
import torch
from mmcv import Config

from mmpose.datasets import build_dataset


MEAN = np.asarray([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.asarray([0.229, 0.224, 0.225], dtype=np.float32)
COLORS = {
    'left': (0, 220, 0),       # BGR green
    'right': (0, 165, 255),    # BGR orange
    'ignored': (0, 0, 255),    # BGR red
}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--config',
        default=('configs/body/2d_kpt_sview_rgb_img/topdown_heatmap/coco/'
                 'ViTPose_base_coco_wholebody_hand_joint_256x192.py'))
    parser.add_argument('--output-dir', default='visualization/hand_crop_gt_100')
    parser.add_argument('--num-crops', type=int, default=100)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--scale', type=int, default=3,
                        help='Upscaling factor for individual crop images.')
    return parser.parse_args()


def unwrap(value):
    if hasattr(value, 'data') and not torch.is_tensor(value):
        value = value.data
    if torch.is_tensor(value):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def draw_crop(image, labels, box_valid, boxes_xyxy, title):
    height, width = image.shape[:2]
    canvas = np.full((height + 45, width, 3), 32, dtype=np.uint8)
    canvas[:height] = image
    cv2.putText(canvas, title, (4, height + 17), cv2.FONT_HERSHEY_SIMPLEX,
                0.42, (255, 255, 255), 1, cv2.LINE_AA)

    status_lines = []
    for side, name in enumerate(('left', 'right')):
        label = int(labels[side])
        box = boxes_xyxy[side]
        has_box = bool(np.any(np.abs(box) > 1e-5))
        if label == 0:
            status_lines.append((f'{name[0].upper()}: no hand (negative)',
                                 COLORS[name]))
            continue
        if label == -1 and not has_box:
            status_lines.append((f'{name[0].upper()}: unknown',
                                 COLORS['ignored']))
            continue

        x1, y1, x2, y2 = box.tolist()
        intersects = (x2 > 0 and y2 > 0 and x1 < width - 1
                      and y1 < height - 1)
        if label == 1 and bool(box_valid[side]):
            color = COLORS[name]
            status = f'{name[0].upper()}: positive + box loss'
        else:
            color = COLORS['ignored']
            status = (f'{name[0].upper()}: ignored '
                      f'({"partial" if intersects else "outside"} crop)')

        if intersects:
            p1 = (int(round(np.clip(x1, 0, width - 1))),
                  int(round(np.clip(y1, 0, height - 1))))
            p2 = (int(round(np.clip(x2, 0, width - 1))),
                  int(round(np.clip(y2, 0, height - 1))))
            cv2.rectangle(canvas, p1, p2, color, 2, cv2.LINE_AA)
            cv2.putText(canvas, name[0].upper(),
                        (p1[0], max(12, p1[1] - 3)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1,
                        cv2.LINE_AA)
        else:
            # Point toward the crop edge nearest the off-crop GT box.
            center = np.asarray([(x1 + x2) * 0.5, (y1 + y2) * 0.5])
            target = np.clip(center, [0, 0], [width - 1, height - 1])
            cv2.circle(canvas, tuple(np.round(target).astype(int)), 5,
                       color, -1, cv2.LINE_AA)
        status_lines.append((status, color))

    for row, (text, color) in enumerate(status_lines):
        cv2.putText(canvas, text, (4, height + 31 + row * 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.34, color, 1, cv2.LINE_AA)
    return canvas


def main():
    args = parse_args()
    if args.num_crops <= 0:
        raise ValueError('--num-crops must be positive')
    if args.scale <= 0:
        raise ValueError('--scale must be positive')

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    cfg = Config.fromfile(args.config)
    pipeline = cfg.data.train.pipeline
    collect = next(t for t in pipeline if t['type'] == 'Collect')
    for key in ('hand_box_target', 'hand_box_valid', 'hand_box_crop_xyxy',
                'hand_label'):
        if key not in collect['keys']:
            collect['keys'].append(key)

    dataset = build_dataset(cfg.data.train)
    num_samples = min(args.num_crops, len(dataset))
    indices = np.random.choice(len(dataset), num_samples, replace=False)
    os.makedirs(args.output_dir, exist_ok=True)

    contact_images = []
    manifest_path = os.path.join(args.output_dir, 'manifest.csv')
    with open(manifest_path, 'w', newline='') as manifest_file:
        writer = csv.writer(manifest_file)
        writer.writerow([
            'sample', 'dataset_index', 'image_file', 'bbox_id',
            'left_label', 'left_box_reg_valid', 'left_crop_xyxy',
            'right_label', 'right_box_reg_valid', 'right_crop_xyxy'])

        for sample_id, dataset_index in enumerate(indices):
            item = dataset[int(dataset_index)]
            record = dataset.db[int(dataset_index)]
            image_tensor = unwrap(item['img']).astype(np.float32)
            image_rgb = np.transpose(image_tensor, (1, 2, 0)) * STD + MEAN
            image_rgb = np.clip(image_rgb * 255.0, 0, 255).astype(np.uint8)
            image_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)

            labels = unwrap(item['hand_label']).astype(np.int64).reshape(2)
            box_valid = unwrap(item['hand_box_valid']).astype(bool).reshape(2)
            boxes_xyxy = unwrap(item['hand_box_crop_xyxy']).astype(
                np.float32).reshape(2, 4)
            image_file = record.get('image_file', '')
            bbox_id = record.get('bbox_id', '')
            basename = os.path.splitext(os.path.basename(image_file))[0]
            filename = f'{sample_id:03d}_idx{dataset_index}_{basename}.jpg'
            title = f'{sample_id:03d}  {basename}  bbox_id={bbox_id}'

            annotated = draw_crop(image_bgr, labels, box_valid, boxes_xyxy,
                                  title)
            cv2.imwrite(os.path.join(args.output_dir, filename),
                        cv2.resize(annotated, None, fx=args.scale,
                                   fy=args.scale,
                                   interpolation=cv2.INTER_NEAREST))
            contact_images.append(annotated)
            writer.writerow([
                sample_id, int(dataset_index), image_file, bbox_id,
                int(labels[0]), bool(box_valid[0]), boxes_xyxy[0].tolist(),
                int(labels[1]), bool(box_valid[1]), boxes_xyxy[1].tolist()])

    cols = 10
    rows = int(np.ceil(len(contact_images) / cols))
    tile_h = max(image.shape[0] for image in contact_images)
    tile_w = max(image.shape[1] for image in contact_images)
    sheet = np.full((rows * tile_h, cols * tile_w, 3), 32, dtype=np.uint8)
    for i, image in enumerate(contact_images):
        y = (i // cols) * tile_h
        x = (i % cols) * tile_w
        sheet[y:y + image.shape[0], x:x + image.shape[1]] = image
    cv2.imwrite(os.path.join(args.output_dir, 'contact_sheet.jpg'), sheet)
    print(f'Saved {len(contact_images)} crop visualizations to {args.output_dir}')
    print(f'Contact sheet: {os.path.join(args.output_dir, "contact_sheet.jpg")}')
    print(f'Sample manifest: {manifest_path}')


if __name__ == '__main__':
    main()
