"""Run GoPro pose inference with detections or an egocentric full-frame box."""
import argparse
import json
import os
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from mmpose.apis import (inference_top_down_pose_model, init_pose_model,
                         vis_pose_result)
from mmpose.datasets import DatasetInfo


PRELABEL_ATTR_CONFIG = {'level2': [{'name': 'occlusion', 'note': '遮挡', 'enum': [0, 1], 'values': [{'name': 'occlusion', 'note': '遮挡', 'default': 0}], 'default': 'occlusion', 'options': ['occlusion'], 'default_value': 0}, {'name': 'truncation', 'note': '截断', 'enum': [0, 1], 'values': [{'name': 'truncation', 'note': '截断', 'default': 0}], 'default': 'truncation', 'options': ['truncation'], 'default_value': 0}], 'level3': [{'name': 'difficulty', 'note': '难易程度', 'enum': [0, 1, 2], 'values': [{'name': 'difficulty', 'note': '难易程度', 'default': 0}], 'default': 'difficulty', 'options': ['difficulty'], 'default_value': 0}], 'level1': [{'id': '16', 'name': 'left_shoulder_16', 'note': '左肩'}, {'id': '17', 'name': 'right_shoulder_17', 'note': '右肩'}, {'id': '18', 'name': 'left_elbow_18', 'note': '左肘'}, {'id': '19', 'name': 'right_elbow_19', 'note': '右肘'}, {'id': '20', 'name': 'left_wrist_20', 'note': '左腕'}, {'id': '21', 'name': 'right_wrist_21', 'note': '右腕'}]}


def make_prelabel_frame(path, image_shape, poses, frame_index):
    """Export COCO joints 5–10 using the annotation tool's six categories."""
    instances = []
    for pose in poses:
        truncated = pose.get('truncated', [0] * 17)
        for joint, category in zip(range(5, 11), PRELABEL_ATTR_CONFIG['level1']):
            point = pose['keypoints'][joint]
            instances.append(dict(
                category=category['name'], category_id=category['id'],
                x=float(point[0]), y=float(point[1]),
                attrs={'level_2': {'occlusion': 0,
                                   'truncation': int(truncated[joint])},
                       'level_3': {'difficulty': 0}}))
    height, width = image_shape[:2]
    return dict(frame_index=frame_index, file_name=path.name,
                width=width, height=height, annotated=bool(instances),
                instances=instances)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=Path(
        '/data_hdd/xueyufei/data/gopro/GX010172'))
    parser.add_argument('--config', default='configs/body/2d_kpt_sview_rgb_img/'
                        'topdown_heatmap/coco/ViTPose_base_coco_256x192.py')
    parser.add_argument('--checkpoint', default=
                        'work_dirs/ViTPose_base_coco_256x192/epoch_70.pth')
    parser.add_argument('--detections', type=Path,
                        help='Existing vitpose_output/keypoints.json; only boxes are reused')
    parser.add_argument('--full-frame', action='store_true',
                        help='Predict own limbs from the full image, without a detector')
    parser.add_argument('--output', type=Path, default=Path('visualization/GX010172'))
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--stride', type=int, default=1)
    parser.add_argument('--max-frames', type=int, default=0, help='0 means all')
    parser.add_argument('--fps', type=float, default=30,
                        help='Source image sequence FPS')
    parser.add_argument('--max-width', type=int, default=1280)
    parser.add_argument('--kpt-thr', type=float, default=0.3)
    parser.add_argument('--bbox-thr', type=float, default=0.5)
    parser.add_argument('--save-images', action='store_true')
    args = parser.parse_args()
    if (args.stride < 1 or args.max_frames < 0 or args.fps <= 0
            or args.max_width < 2):
        parser.error('stride >= 1, max-frames >= 0, fps > 0, max-width >= 2 required')

    by_name = {}
    if not args.full_frame:
        detection_file = args.detections or args.input / 'vitpose_output/keypoints.json'
        with detection_file.open() as f:
            detections = json.load(f)
        for item in detections['items']:
            for frame in item['frames']:
                by_name[Path(frame['image']).name] = frame
    image_dir = (args.input / 'camera_front'
                 if (args.input / 'camera_front').is_dir() else args.input)
    images = sorted(p for p in image_dir.iterdir()
                    if p.is_file() and p.suffix.lower() in
                    {'.png', '.jpg', '.jpeg'})[::args.stride]
    if args.max_frames:
        images = images[:args.max_frames]
    if not images:
        raise RuntimeError(f'No PNG/JPG images found in {image_dir}')
    missing = [p.name for p in images if not args.full_frame and p.name not in by_name]
    if missing:
        raise RuntimeError(f'Missing detection records for {len(missing)} images: {missing[:3]}')

    # This checkpoint was produced by our own training run (legacy MMCV format).
    os.environ['TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD'] = '1'
    model = init_pose_model(args.config, args.checkpoint, device=args.device)
    dataset = model.cfg.data.test.type
    info = DatasetInfo(model.cfg.data.test.dataset_info)
    # Keep link colors aligned when hiding the connection between shoulders.
    visible_links = [i for i, link in enumerate(info.skeleton)
                     if set(link) != {5, 6}]
    info.skeleton = [info.skeleton[i] for i in visible_links]
    info.pose_link_color = info.pose_link_color[visible_links]
    args.output.mkdir(parents=True, exist_ok=True)
    if args.save_images:
        (args.output / 'images').mkdir(exist_ok=True)
    writer = None
    size = None
    count = 0
    frames = []
    try:
        for path in images:
            img = cv2.imread(str(path))
            if img is None:
                raise RuntimeError(f'Cannot read {path}')
            people = []
            if args.full_frame:
                h, w = img.shape[:2]
                # xyxy -> xywh uses +1, matching the training full-image box.
                people.append({'bbox': np.array([0, 0, w - 1, h - 1, 1.],
                                                dtype=np.float32)})
            for person in by_name.get(path.name, {}).get('people', []):
                bbox = np.asarray(person['bbox_xyxy_score'], dtype=np.float32)
                if bbox[4] >= args.bbox_thr:
                    people.append({'bbox': bbox})
            poses = []
            if people:
                poses, _ = inference_top_down_pose_model(
                    model, img, people, format='xyxy', dataset=dataset,
                    dataset_info=info, bbox_thr=args.bbox_thr)
            visual_poses = poses
            if args.full_frame:
                visual_poses = []
                for pose in poses:
                    visual_pose = dict(pose, keypoints=pose['keypoints'].copy())
                    visual_pose['keypoints'][:5, 2] = 0
                    visual_pose['keypoints'][11:, 2] = 0
                    visual_poses.append(visual_pose)
            vis = vis_pose_result(
                model, img, visual_poses, dataset=dataset, dataset_info=info,
                kpt_score_thr=args.kpt_thr, radius=5, thickness=3, show=False)
            for pose in poses:
                for point, truncated in zip(
                        pose['keypoints'], pose.get('truncated', [])):
                    if truncated == 1 and point[2] >= args.kpt_thr:
                        cv2.drawMarker(vis, tuple(np.rint(point[:2]).astype(int)),
                                       (0, 0, 255), cv2.MARKER_TILTED_CROSS,
                                       markerSize=16, thickness=3)
            frames.append(make_prelabel_frame(
                path, img.shape, poses, count * args.stride))
            if size is None:
                h, w = vis.shape[:2]
                scale = min(1., args.max_width / w)
                size = (max(2, int(w * scale) // 2 * 2),
                        max(2, int(h * scale) // 2 * 2))
                writer = cv2.VideoWriter(
                    str(args.output / 'pose.mp4'), cv2.VideoWriter_fourcc(*'mp4v'),
                    args.fps / args.stride, size)
                if not writer.isOpened():
                    raise RuntimeError('Cannot create output video')
            vis = cv2.resize(vis, size)
            writer.write(vis)
            if args.save_images:
                target = args.output / 'images' / (path.stem + '.jpg')
                if not cv2.imwrite(str(target), vis):
                    raise RuntimeError(f'Cannot write {target}')
            count += 1
            if count == 1 or count % 25 == 0:
                print(f'[{count}/{len(images)}] {path.name}: {len(poses)} people',
                      flush=True)
    finally:
        if writer is not None:
            writer.release()
    prelabel = dict(version='prelabel-v1.0', label_version='prelabel',
                    attr_config=PRELABEL_ATTR_CONFIG,
                    exported_at=datetime.now().astimezone().isoformat(timespec='seconds'),
                    frames=frames)
    with (args.output / 'keypoints.json').open('w', encoding='utf-8') as results:
        json.dump(prelabel, results, ensure_ascii=False, indent=2, allow_nan=False)
    print(f'Done: {count} frames, outputs: {args.output.resolve()}', flush=True)


if __name__ == '__main__':
    main()
