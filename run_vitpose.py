#!/usr/bin/env python3
"""Run YOLO + ViTPose and export keypoints and hand detections as JSON.

The default model predicts 17 COCO body keypoints. The remaining slots in
the 133-keypoint layout are zero-filled for compatibility.
"""

import argparse
import json
import math
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import torch

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
VIDEO_SUFFIXES = {".mp4", ".mov", ".avi", ".mkv", ".m4v", ".webm"}
WHOLEBODY_KEYPOINT_COUNT = 133
JOINT_OUTSIDE_CLIP_PX = 20
HAND_CATEGORIES = (("left_hand", "1", "左手"), ("right_hand", "2", "右手"))
BODY_CATEGORY = ("egobody", "3", "人体")


BODY_KEYPOINT_NAMES = (
    "nose",
    "left_eye",
    "right_eye",
    "left_ear",
    "right_ear",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
)


def parse_args():
    script_dir = Path(__file__).resolve().parent
    config_dir = script_dir / "configs/body/2d_kpt_sview_rgb_img/topdown_heatmap/coco"
    default_config = config_dir / "ViTPose_huge_stage2_coco_hand_256x192.py"
    default_checkpoint = Path("/mnt/nfs_data1/dyflow-zhaoyang/models/_DATA/vitpose_ckpts/best_BodyBoxMeanIoU_epoch_8.pth")
    mounted_checkpoint = Path("/models/vitpose_ckpts") / default_checkpoint.name
    if not default_checkpoint.is_file() and mounted_checkpoint.is_file():
        default_checkpoint = mounted_checkpoint
    default_yolo_weights = Path("/models/yolodet_person/yolo11n.pt")
    if not default_yolo_weights.is_file():
        default_yolo_weights = Path("/data_hdd/models/_DATA/yolodet_person/yolo11n.pt")
    parser = argparse.ArgumentParser(
        description="Run YOLO and ViTPose and export keypoints, hand boxes and body boxes as JSON."
    )
    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument(
        "--episode_dir", "--episode-dir", dest="episode_dir",
        help="Episode directory used to resolve attribute-file and relative output-dir.",
    )
    input_group.add_argument("--input", help="Input image, image directory, or video.")
    input_group.add_argument(
        "--attribute-json",
        help="Dataset attribute.json containing cameras.<camera-name> image paths.",
    )
    parser.add_argument(
        "--attribute-file",
        help="Attribute file relative to episode_dir, or an absolute path (default: attribute.json).",
    )
    parser.add_argument(
        "--camera-name", nargs="+", default=["camera_front"],
        help="Camera lists selected from attribute.json (default: camera_front).",
    )
    parser.add_argument("--extention", "--extension", dest="extension",
                        help="Write combined camera results to episode/vitpose_<extension>.")
    parser.add_argument("--output-root", help="Writable dataset root for per-camera output.")
    parser.add_argument("--camera-files-in-episode", action="store_true",
                        help="Write keypoints_<camera>.json under output-root/output-dir.")
    parser.add_argument(
        "--output-dir", default="vitpose_output",
        help="Output directory; relative to episode_dir when provided, otherwise the working directory.",
    )
    parser.add_argument(
        "--yolo-weights",
        default=str(default_yolo_weights),
        help="Local Ultralytics YOLO checkpoint containing a person class.",
    )
    parser.add_argument(
        "--yolo-imgsz", type=int, default=640,
        help="YOLO inference image size (default: 640).",
    )
    parser.add_argument(
        "--yolo-iou-threshold", type=float, default=0.7,
        help="YOLO NMS IoU threshold (default: 0.7).",
    )
    parser.add_argument(
        "--max-persons", type=int, default=1,
        help="Maximum number of highest-confidence person boxes per frame (default: 1).",
    )
    parser.add_argument(
        "--vitpose-weights",
        default=str(default_checkpoint),
        help="Local ViTPose checkpoint (default: best_BodyBoxMeanIoU_epoch_8.pth).",
    )
    parser.add_argument(
        "--vitpose-config",
        default=str(default_config),
        help="ViTPose model config. Set this for a custom checkpoint architecture.",
    )
    parser.add_argument("--device", default="cuda:0", help="Torch device, e.g. cuda:0 or cpu.")
    parser.add_argument(
        "--person-score-threshold", type=float, default=0.5,
        help="Minimum YOLO person-box confidence.",
    )
    parser.add_argument(
        "--assign-elbows-by-image-side",
        action="store_true",
        help=(
            "Post-process elbow labels by image x coordinate: assign the "
            "leftmost elbow detection to left_elbow and the rightmost one "
            "to right_elbow. Disabled by default."
        ),
    )
    parser.add_argument("--frame-step", type=int, default=1, help="Process every Nth video frame.")
    parser.add_argument("--max-frames", type=int, default=None, help="Optional processed-frame limit.")
    parser.add_argument("--batch-size", type=int, default=16,
                        help="Images per inference batch for directories or attribute.json.")
    parser.add_argument("--decode-workers", type=int,
                        help="Parallel image readers (default: up to 16 for directories, "
                             "4 for attribute.json).")
    parser.add_argument("--pose-precision", choices=("fp32", "fp16"), default="fp32",
                        help="CUDA pose inference precision.")
    parser.add_argument(
        "--visualize", action="store_true",
        help="Save rendered images in output-dir/vis and visualization videos in output-dir.",
    )
    parser.add_argument(
        "--visualization-fps", type=float,
        help="Output video FPS (default: 30 for images, source FPS divided by frame step for video).",
    )
    parser.add_argument(
        "--keypoint-score-threshold", type=float, default=0.3,
        help="Minimum body keypoint score for visualization (default: 0.3).",
    )
    parser.add_argument(
        "--hand-score-threshold", type=float, default=0.5,
        help="Minimum hand box score for export and visualization (default: 0.5).",
    )
    args = parser.parse_args()
    if args.decode_workers is None:
        directory_input = args.input is not None and Path(args.input).expanduser().is_dir()
        args.decode_workers = min(16, os.cpu_count() or 1) if directory_input else 4
    if args.batch_size <= 0 or args.decode_workers <= 0:
        parser.error("--batch-size and --decode-workers must be positive.")
    if len(set(args.camera_name)) != len(args.camera_name) or any(
        not re.fullmatch(r"[A-Za-z0-9_-]+", name) for name in args.camera_name
    ):
        parser.error("--camera-name requires unique camera names.")
    if args.input and (len(args.camera_name) != 1 or args.output_root):
        parser.error("Multiple cameras and --output-root require attribute.json input.")
    if args.camera_files_in_episode and not args.output_root:
        parser.error("--camera-files-in-episode requires --output-root.")
    if args.extension is not None:
        if not re.fullmatch(r"[A-Za-z0-9_-]+", args.extension):
            parser.error("--extention must contain only letters, digits, underscores or hyphens.")
        if not args.episode_dir or args.output_root or args.output_dir != "vitpose_output":
            parser.error("--extention requires --episode_dir without output overrides.")
        args.output_dir = f"vitpose_{args.extension}"
    if args.visualization_fps is not None and (
        not math.isfinite(args.visualization_fps) or args.visualization_fps <= 0
    ):
        parser.error("--visualization-fps must be finite and positive.")
    if not 0 <= args.keypoint_score_threshold <= 1:
        parser.error("--keypoint-score-threshold must be between 0 and 1.")
    if not 0 <= args.hand_score_threshold <= 1:
        parser.error("--hand-score-threshold must be between 0 and 1.")
    if args.attribute_file is not None and args.episode_dir is None:
        parser.error("--attribute-file requires --episode_dir; alternatively use --attribute-json.")
    if args.episode_dir is not None:
        episode_dir = (Path(os.environ.get("VITPOSE_DATASET_DIR", "."))
                       / Path(args.episode_dir).expanduser()).resolve()
        if not episode_dir.is_dir():
            parser.error(f"Episode directory does not exist: {episode_dir}")
        attribute_path = Path(args.attribute_file or "attribute.json").expanduser()
        args.attribute_json = str((episode_dir / attribute_path).resolve())
        args.output_dir = str((episode_dir / Path(args.output_dir).expanduser()).resolve())
    return args


def build_vitpose(config_path, weights_path, device):
    from mmpose.apis import init_pose_model
    from mmpose.apis.inference import load_pose_checkpoint

    config_path = Path(config_path).expanduser().resolve()
    weights_path = Path(weights_path).expanduser().resolve()
    if not config_path.is_file():
        raise FileNotFoundError(f"ViTPose config not found: {config_path}")
    if not weights_path.is_file():
        raise FileNotFoundError(f"ViTPose checkpoint not found: {weights_path}")
    model = init_pose_model(str(config_path), device="cpu")
    load_pose_checkpoint(model, weights_path, allow_missing_body_box=True)
    # Use the configured test dataset pipeline, which collects bbox_id for batches.
    model.cfg.test_pipeline = model.cfg.data.test.pipeline
    model.cfg.data_cfg = model.cfg.data.test.data_cfg
    return model.to(device)


def build_yolo_detector(weights_path):
    """Load a local YOLO detector and validate that it has a person class."""
    from ultralytics import YOLO

    weights_path = Path(weights_path).expanduser().resolve()
    if not weights_path.is_file():
        raise FileNotFoundError(
            f"YOLO person checkpoint not found: {weights_path}. "
            "Provide a local COCO YOLO checkpoint with --yolo-weights."
        )

    original_torch_load = torch.load

    def patched_torch_load(*args, **kwargs):
        kwargs["weights_only"] = False
        return original_torch_load(*args, **kwargs)

    torch.load = patched_torch_load
    try:
        detector = YOLO(str(weights_path))
    finally:
        torch.load = original_torch_load

    person_ids = [
        int(class_id)
        for class_id, name in detector.names.items()
        if str(name).strip().lower() == "person"
    ]
    if not person_ids:
        raise ValueError(
            f"YOLO checkpoint has no person class: {weights_path}; "
            f"classes={detector.names}"
        )
    return detector, person_ids


def predict_people_yolo(detector_info, images, args):
    """Return one set of scored person boxes per image."""
    detector, person_ids = detector_info
    results = detector.predict(
        source=images,
        conf=args.person_score_threshold,
        iou=args.yolo_iou_threshold,
        imgsz=args.yolo_imgsz,
        classes=person_ids,
        max_det=args.max_persons,
        device=args.device,
        verbose=False,
    )
    if len(results) != len(images):
        raise RuntimeError(f"YOLO returned {len(results)} results for {len(images)} images")
    detections = []
    for image, result in zip(images, results):
        height, width = image.shape[:2]
        people = []
        if result.boxes is not None and len(result.boxes):
            boxes = result.boxes.xyxy.detach().cpu().numpy().astype(np.float32)
            scores = result.boxes.conf.detach().cpu().numpy().astype(np.float32)
            valid = np.isfinite(boxes).all(axis=1) & np.isfinite(scores)
            valid &= scores >= args.person_score_threshold
            valid &= (np.maximum(boxes[:, :2], 0) < np.minimum(boxes[:, 2:], [width, height])).all(axis=1)
            order = np.argsort(scores)[::-1]
            order = order[valid[order]][:args.max_persons]
            people = [{"bbox": box} for box in np.column_stack((boxes[order], scores[order]))]
        if not people:
            # MMPose treats xyxy endpoints as inclusive when computing crop size.
            people = [{
                "bbox": np.array([0, 0, width - 1, height - 1, 1], dtype=np.float32),
                "bbox_source": "full-frame-fallback",
            }]
        detections.append(people)
    return detections


def assign_elbows_by_image_side(pose_results):
    """Assign COCO-WholeBody elbow labels using their horizontal position.

    COCO-WholeBody indices 7 and 8 represent left_elbow and right_elbow.
    Keep each elbow's coordinates, confidence and truncation together.
    """
    for pose in pose_results:
        keypoints = pose.get("keypoints")
        if keypoints is None or len(keypoints) <= 8:
            continue

        left_elbow = np.asarray(keypoints[7]).copy()
        right_elbow = np.asarray(keypoints[8]).copy()
        if not (np.isfinite(left_elbow[:2]).all() and np.isfinite(right_elbow[:2]).all()):
            continue

        if left_elbow[0] > right_elbow[0]:
            keypoints[7] = right_elbow
            keypoints[8] = left_elbow
            for field in ("truncated", "truncation_prob"):
                if field in pose:
                    values = pose[field]
                    values[7], values[8] = values[8], values[7]
    return pose_results


def infer_frames(detector, pose_model, images, args, *, group_yolo_by_shape=False):
    """Batch YOLO and pose inference while preserving per-frame detection order."""
    from mmcv.parallel import collate, scatter
    from mmpose.apis.inference import _box2cs, _xyxy2xywh
    from mmpose.core.post_processing.post_transforms import clip_near_boundary
    from mmpose.datasets import DatasetInfo
    from mmpose.datasets.pipelines import Compose

    cfg = pose_model.cfg
    if not hasattr(pose_model, "_inference_pipeline"):
        pose_model._inference_pipeline = Compose(cfg.test_pipeline)
        pose_model._inference_dataset = DatasetInfo(cfg.data.test.dataset_info)
    dataset = pose_model._inference_dataset
    if group_yolo_by_shape:
        # Ultralytics uses a different letterbox for batches of mixed sizes.
        indices_by_shape = {}
        for index, image in enumerate(images):
            indices_by_shape.setdefault(image.shape, []).append(index)
        detections = [None] * len(images)
        for indices in indices_by_shape.values():
            predictions = predict_people_yolo(detector, [images[i] for i in indices], args)
            for index, people in zip(indices, predictions):
                detections[index] = people
    else:
        detections = predict_people_yolo(detector, images, args)
    samples = []
    for image, people in zip(images, detections):
        for person in people:
            bbox = person["bbox"]
            center, scale = _box2cs(cfg, _xyxy2xywh(bbox[None])[0])
            sample = dict(
                center=center, scale=scale, bbox_score=bbox[4],
                bbox_id=len(samples), dataset=dataset.dataset_name,
                joints_3d=np.zeros((cfg.data_cfg.num_joints, 3), np.float32),
                joints_3d_visible=np.zeros((cfg.data_cfg.num_joints, 3), np.float32),
                rotation=0, img=image,
                ann_info=dict(image_size=np.array(cfg.data_cfg.image_size),
                              num_joints=cfg.data_cfg.num_joints,
                              flip_pairs=dataset.flip_pairs),
            )
            samples.append(pose_model._inference_pipeline(sample))
    device = next(pose_model.parameters()).device
    data = scatter(collate(samples, samples_per_gpu=len(samples)),
                   [-1 if device.type == "cpu" else device])[0]
    precision = (torch.autocast(device_type="cuda", dtype=torch.float16)
                 if device.type == "cuda" and args.pose_precision == "fp16" else nullcontext())
    with torch.inference_mode(), precision:
        result = pose_model(img=data["img"], img_metas=data["img_metas"],
                            return_loss=False, return_heatmap=False)

    if len(result["preds"]) != len(samples):
        raise RuntimeError("ViTPose returned a different number of poses than person boxes")
    hands = result.get("hand_detections")
    body_boxes = result.get("body_boxes")
    truncation = result.get("truncated")
    index = 0
    for image, people in zip(images, detections):
        height, width = image.shape[:2]
        for pose in people:
            pose["keypoints"] = result["preds"][index]
            if truncation is not None:
                pose["truncated"] = truncation[index].copy()
            if hands is not None:
                pose["hand_boxes"] = hands["boxes"][index]
                pose["hand_scores"] = hands["scores"][index]
                pose["hand_truncated"] = hands["truncated"][index]
            if body_boxes is not None:
                box = body_boxes[index]
                clipped = np.clip(box, 0, [width, height, width, height])
                if np.isfinite(box).all() and (clipped[2:] > clipped[:2]).all():
                    pose["body_bbox_xyxy"] = clipped
                    pose["body_bbox_clipped"] = bool((box != clipped).any())
            index += 1
        if args.assign_elbows_by_image_side:
            assign_elbows_by_image_side(people)
        for pose in people:
            keypoints, clipped = clip_near_boundary(
                pose["keypoints"], width, height, JOINT_OUTSIDE_CLIP_PX,
            )
            pose["keypoints"] = keypoints
            if clipped.any():
                if "truncated" not in pose:
                    pose["truncated"] = np.full(len(keypoints), -1, dtype=np.int64)
                pose["truncated"][clipped] = 1
    return detections


def serialize_pose_results(pose_results):
    people = []
    for person_id, pose in enumerate(pose_results):
        keypoints = np.asarray(pose["keypoints"], dtype=np.float32)
        joint_count = len(keypoints)
        if joint_count == len(BODY_KEYPOINT_NAMES):
            keypoints = np.pad(
                keypoints, ((0, WHOLEBODY_KEYPOINT_COUNT - joint_count), (0, 0))
            )
        elif joint_count != WHOLEBODY_KEYPOINT_COUNT:
            raise ValueError(f"Expected COCO body or WholeBody keypoints, got {joint_count}")
        truncated = np.full(WHOLEBODY_KEYPOINT_COUNT, -1, dtype=np.int64)
        if "truncated" in pose:
            truncated[:joint_count] = pose["truncated"]
        item = {
            "person_id": person_id,
            "bbox_xyxy_score": [round(float(value), 6) for value in np.asarray(pose["bbox"]).reshape(-1)],
            "keypoints": [[round(float(x), 4), round(float(y), 4), round(float(score), 6)] for x, y, score in keypoints],
            "truncated": truncated.tolist(),
            "body_keypoints": {
                name: [round(float(value), 6) for value in keypoints[index]]
                for index, name in enumerate(BODY_KEYPOINT_NAMES)
            },
        }
        if "bbox_source" in pose:
            item["bbox_source"] = pose["bbox_source"]
        if "body_bbox_xyxy" in pose:
            item["body_bbox_xyxy"] = [round(float(v), 6) for v in pose["body_bbox_xyxy"]]
        people.append(item)
    return people


def make_hand_frame(poses, image, file_name, frame_index, threshold):
    height, width = image.shape[:2]
    instances = []
    for pose in poses:
        hands = zip(HAND_CATEGORIES, pose.get("hand_boxes", ()),
                    pose.get("hand_scores", ()), pose.get("hand_truncated", ()))
        detections = [(category, box, score, truncated)
                      for category, box, score, truncated in hands if score >= threshold]
        if "body_bbox_xyxy" in pose:
            proposal_score = (0.0 if pose.get("bbox_source") == "full-frame-fallback"
                              else float(pose["bbox"][4]))
            detections.append((BODY_CATEGORY, pose["body_bbox_xyxy"],
                               proposal_score, pose["body_bbox_clipped"]))
        for (category, category_id, _), box, score, truncated in detections:
            if not np.isfinite(score) or not np.isfinite(box).all():
                continue
            x1, y1, x2, y2 = map(float, box)
            x, y = max(0.0, x1), max(0.0, y1)
            right, bottom = min(float(width), x2), min(float(height), y2)
            w, h = right - x, bottom - y
            if w <= 0 or h <= 0:
                continue
            clipped = (x, y, right, bottom) != (x1, y1, x2, y2)
            instances.append({
                "category": category,
                "category_id": category_id,
                "x": x, "y": y, "w": w, "h": h,
                "bbox": [x, y, w, h],
                "score": float(score),
                "attrs": {
                    "level_2": {"occlusion": 0, "truncation": int(truncated or clipped)},
                    "level_3": {"difficult": 0},
                },
            })
    return {
        "frame_index": frame_index,
        "file_name": file_name,
        "width": width,
        "height": height,
        "annotated": bool(instances),
        "instances": instances,
    }


def hand_export(frames, with_body=False):
    def attribute(name, note, values):
        return {
            "enum": values, "name": name, "note": note,
            "values": [{"name": name, "note": note, "default": 0}],
            "default": name, "options": [name], "default_value": 0,
        }

    categories = HAND_CATEGORIES + (BODY_CATEGORY,) if with_body else HAND_CATEGORIES
    return {
        "task_type": "detection_2d",
        "version": "prelabel-v1.0",
        "label_version": "prelabel",
        "attr_config": {
            "level1": [
                {"id": category_id, "name": category, "note": note}
                for category, category_id, note in categories
            ],
            "level2": [
                attribute("occlusion", "遮挡", [0, 1]),
                attribute("truncation", "截断", [0, 1]),
            ],
            "level3": [attribute("difficult", "困难程度", [0, 1, 2])],
        },
        "exported_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "frames": frames,
    }


def fit_video_frame(image, size):
    """Fit a frame to the video canvas without stretching the image."""
    height, width = image.shape[:2]
    canvas_width, canvas_height = size
    scale = min(1.0, canvas_width / width, canvas_height / height)
    if scale < 1:
        width, height = max(1, round(width * scale)), max(1, round(height * scale))
        image = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
    if (width, height) != size:
        left = (canvas_width - width) // 2
        top = (canvas_height - height) // 2
        image = cv2.copyMakeBorder(image, top, canvas_height - height - top,
                                   left, canvas_width - width - left, cv2.BORDER_CONSTANT)
    return image


class PoseVisualizer:
    # COCO indices ordered along each arm from shoulder to wrist.
    ARM_STYLES = {
        "left_hand": ((5, 7, 9), (255, 128, 0)),
        "right_hand": ((6, 8, 10), (0, 153, 255)),
    }
    BOX_LABELS = {"left_hand": "Left hand", "right_hand": "Right hand", "egobody": "Body"}

    def __init__(self, directory, args, *, video_path):
        self.directory = directory
        self.directory.mkdir(parents=True, exist_ok=True)
        self.keypoint_threshold = args.keypoint_score_threshold
        self.video_path = video_path
        self.video_fps = args.visualization_fps or 30
        self.writer = None
        self.video_size = None
        self.image_names = set()

    @staticmethod
    def draw_dashed_box(image, x1, y1, x2, y2, color, thickness=2):
        dash, gap = 3 * thickness, 2 * thickness
        for y in (y1, y2):
            for x in range(x1, x2, dash + gap):
                cv2.line(image, (x, y), (min(x + dash, x2), y), color, thickness, cv2.LINE_AA)
        for x in (x1, x2):
            for y in range(y1, y2, dash + gap):
                cv2.line(image, (x, y), (x, min(y + dash, y2)), color, thickness, cv2.LINE_AA)

    @classmethod
    def draw(cls, image, poses, hand_instances, keypoint_threshold, radius=4, thickness=2):
        from mmpose.core.post_processing.post_transforms import keypoints_in_frame

        rendered = image.copy()
        height, width = image.shape[:2]
        for pose in poses:
            truncated = pose.get("truncated")
            for indices, color in cls.ARM_STYLES.values():
                points = pose["keypoints"][list(indices)]
                visible = keypoints_in_frame(points, width, height)
                visible &= points[:, 2] >= keypoint_threshold
                for start, end in ((0, 1), (1, 2)):
                    if visible[start] and visible[end]:
                        cv2.line(rendered, tuple(points[start, :2].astype(int)),
                                 tuple(points[end, :2].astype(int)), color, thickness, cv2.LINE_AA)
                for index in np.flatnonzero(visible):
                    point = tuple(points[index, :2].astype(int))
                    if truncated is not None and truncated[indices[index]] == 1:
                        cv2.drawMarker(rendered, point, color, cv2.MARKER_TILTED_CROSS,
                                       radius * 2 + 5, thickness, cv2.LINE_AA)
                    else:
                        cv2.circle(rendered, point, radius, color, -1, cv2.LINE_AA)

        box_thickness = max(thickness, round(width / 800), 1)
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = max(0.55, min(1.6, width / 2000))
        font_thickness = max(1, round(font_scale * 1.8))
        for instance in sorted(hand_instances, key=lambda item: item["category"] != BODY_CATEGORY[0]):
            category = instance["category"]
            color = ((80, 210, 80) if category == BODY_CATEGORY[0]
                     else cls.ARM_STYLES[category][1])
            x, y, w, h = instance["bbox"]
            x1, y1 = int(x), int(y)
            x2, y2 = min(width - 1, int(x + w)), min(height - 1, int(y + h))
            if instance["attrs"]["level_2"]["truncation"] == 1:
                cls.draw_dashed_box(rendered, x1, y1, x2, y2, color, box_thickness)
            else:
                cv2.rectangle(rendered, (x1, y1), (x2, y2), color, box_thickness, cv2.LINE_AA)
            label = cls.BOX_LABELS[category]
            (text_width, text_height), _ = cv2.getTextSize(label, font, font_scale, font_thickness)
            text_x = max(0, min(x1, width - text_width - 1))
            text_y = y1 - 5 if y1 >= text_height + 5 else min(height - 1, y1 + text_height + 5)
            cv2.putText(rendered, label, (text_x, text_y), font, font_scale,
                        (0, 0, 0), font_thickness + 3, cv2.LINE_AA)
            cv2.putText(rendered, label, (text_x, text_y), font, font_scale,
                        color, font_thickness, cv2.LINE_AA)
        return rendered

    def save_image(self, image, poses, hand_instances, image_path, frame_index):
        output = self.directory / image_path.name
        if image_path.name in self.image_names or output.resolve() == image_path:
            output = self.directory / f"{frame_index:06d}" / image_path.name
            output.parent.mkdir(exist_ok=True)
        self.image_names.add(image_path.name)
        rendered = self.draw(image, poses, hand_instances, self.keypoint_threshold)
        if not cv2.imwrite(str(output), rendered):
            raise RuntimeError(f"Failed to write visualization: {output}")
        self.write_video_frame(rendered)

    def write_video_frame(self, image):
        height, width = image.shape[:2]
        if self.writer is None:
            # MP4 encoders require even dimensions.
            self.video_size = (width + width % 2, height + height % 2)
            self.writer = cv2.VideoWriter(str(self.video_path), cv2.VideoWriter_fourcc(*"mp4v"),
                                          self.video_fps, self.video_size)
            if not self.writer.isOpened():
                raise RuntimeError(f"Failed to open visualization video: {self.video_path}")

        self.writer.write(fit_video_frame(image, self.video_size))

    def close(self):
        if self.writer is not None and self.writer.isOpened():
            self.writer.release()
            print(f"Saved visualization video: {self.video_path}")


def read_image(path):
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError(f"Failed to read image: {path}")
    return image


def process_image(detector, pose_model, image_path, args, hand_frames,
                  visualizer=None, frame_index=0):
    image = read_image(image_path)
    poses = infer_frames(detector, pose_model, [image], args)[0]
    hand_frame = make_hand_frame(poses, image, image_path.name, len(hand_frames),
                                 args.hand_score_threshold)
    hand_frames.append(hand_frame)
    if visualizer is not None:
        visualizer.save_image(image, poses, hand_frame["instances"], image_path, frame_index)
    return serialize_pose_results(poses)


def process_video(detector, pose_model, video_path, args, hand_frames, visualizer=None):
    if visualizer is not None and visualizer.video_path.resolve() == video_path.resolve():
        raise ValueError("Visualization output must not overwrite the source video.")
    capture = cv2.VideoCapture(str(video_path))
    records = []
    try:
        if not capture.isOpened():
            raise RuntimeError(f"Failed to open video: {video_path}")
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        if not math.isfinite(fps) or fps <= 0:
            raise RuntimeError(f"Invalid video FPS: {video_path}")
        if visualizer is not None:
            visualizer.video_fps = args.visualization_fps or fps / args.frame_step
        source_frame = 0
        started = time.time()
        while args.max_frames is None or len(records) < args.max_frames:
            ok, image = capture.read()
            if not ok:
                break
            if source_frame % args.frame_step == 0:
                poses = infer_frames(detector, pose_model, [image], args)[0]
                hand_frame = make_hand_frame(poses, image, f"frame_{source_frame:06d}.jpg",
                                             len(hand_frames), args.hand_score_threshold)
                hand_frames.append(hand_frame)
                if visualizer is not None:
                    visualizer.write_video_frame(visualizer.draw(
                        image, poses, hand_frame["instances"], visualizer.keypoint_threshold
                    ))
                records.append({"frame_index": source_frame, "people": serialize_pose_results(poses)})
                if len(records) == 1 or len(records) % 25 == 0:
                    elapsed = max(time.time() - started, 1e-6)
                    print(f"Processed {len(records)} frames ({len(records) / elapsed:.2f} FPS)")
            source_frame += 1
        return {"video": str(video_path), "fps": fps, "frame_step": args.frame_step, "frames": records}
    finally:
        capture.release()


def _attribute_image_path(attribute_dir, entry):
    """Resolve string entries and common dictionary-style image entries."""
    metadata = {}
    if isinstance(entry, str):
        value = entry
    elif isinstance(entry, dict):
        value = next(
            (entry.get(key) for key in ("path", "image_path", "file", "file_name", "name") if entry.get(key)),
            None,
        )
        if value is None:
            raise ValueError(f"Camera entry has no image path field: {entry}")
        metadata = dict(entry)
    else:
        raise TypeError(f"Unsupported camera entry type: {type(entry).__name__}")
    path = Path(value).expanduser()
    if path.is_absolute():
        # A split-camera job mounts /data for outputs, while extract's /data
        # image paths still refer to the read-only source episode.
        episode_alias = Path("/data") / attribute_dir.name
        if path.is_relative_to(episode_alias):
            source_path = attribute_dir / path.relative_to(episode_alias)
            if source_path.is_file():
                path = source_path
    else:
        path = attribute_dir / path
    return path.resolve(), metadata


def prefetch_image_batches(selected, decode, batch_size, workers):
    """Read the next batch during inference, yielding frames in input order."""
    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending = []
        for offset in range(0, len(selected), batch_size):
            next_batch = [pool.submit(decode, entry)
                          for entry in selected[offset:offset + batch_size]]
            if pending:
                yield [future.result() for future in pending]
            pending = next_batch
        if pending:
            yield [future.result() for future in pending]


def process_image_entries(detector, pose_model, entries, decode, args, label, visualizer=None,
                          *, group_yolo_by_shape=False):
    selected = list(enumerate(entries))[::args.frame_step][:args.max_frames]
    records, hand_frames = [], []
    started = time.monotonic()
    for batch in prefetch_image_batches(selected, decode, args.batch_size, args.decode_workers):
        poses_by_frame = infer_frames(detector, pose_model, [sample[3] for sample in batch], args,
                                      group_yolo_by_shape=group_yolo_by_shape)
        for (index, path, metadata, image), poses in zip(batch, poses_by_frame):
            hand_frame = make_hand_frame(poses, image, path.name, len(hand_frames),
                                         args.hand_score_threshold)
            hand_frames.append(hand_frame)
            if visualizer is not None:
                visualizer.save_image(image, poses, hand_frame["instances"], path, index)
            record = {"frame_index": index, "image_timestamp": path.stem,
                      "image": str(path), "people": serialize_pose_results(poses)}
            if metadata:
                record["attribute"] = metadata
            records.append(record)
        print(f"[{label}] Processed {len(records)}/{len(selected)} images "
              f"({len(records) / max(time.monotonic() - started, 1e-6):.2f} FPS)", flush=True)
    return records, hand_frames


def process_attribute_camera(detector, pose_model, attribute_path, attribute, camera, args,
                             visualizer=None):
    cameras = attribute.get("cameras")
    entries = cameras.get(camera) if isinstance(cameras, dict) else None
    if not isinstance(entries, list) or not entries:
        raise ValueError(f"attribute.json cameras.{camera} must be a non-empty list.")

    def decode(entry):
        index, raw_entry = entry
        path, metadata = _attribute_image_path(attribute_path.parent, raw_entry)
        return index, path, metadata, read_image(path)

    return process_image_entries(detector, pose_model, entries, decode, args, camera, visualizer)


def write_json(path, payload, *, strict=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(payload, file, ensure_ascii=False, indent=2, allow_nan=not strict)
    print(f"Saved {path}", flush=True)


def process_attribute_input(detector, pose_model, attribute_path, output_dir, result, args):
    with attribute_path.open(encoding="utf-8") as file:
        attribute = json.load(file)
    sensor_id = attribute.get("sensor_id", attribute_path.parent.name)
    if args.output_root and (not isinstance(sensor_id, str)
                             or not re.fullmatch(r"[A-Za-z0-9_-]+", sensor_id)):
        raise ValueError(f"Invalid sensor_id for output directory: {sensor_id!r}")
    output_root = Path(args.output_root).expanduser().resolve() if args.output_root else None
    combined_hands = []
    with_body = hasattr(pose_model, "body_box_head")
    for camera in args.camera_name:
        suffix = ""
        if args.camera_files_in_episode:
            camera_dir = output_root / output_dir
            suffix = f"_{camera}"
        elif output_root is not None:
            camera_dir = output_root / f"{sensor_id}__{camera}" / "vitpose_output"
        elif not args.extension and len(args.camera_name) > 1:
            camera_dir = output_dir.with_name(f"{output_dir.name}__{camera}")
        else:
            camera_dir = output_dir
        vis_dir = camera_dir / "vis"
        video_name = "visualization.mp4"
        if args.extension or args.camera_files_in_episode:
            vis_dir /= camera
            video_name = f"visualization_{camera}.mp4"
        visualizer = (PoseVisualizer(vis_dir, args, video_path=camera_dir / video_name)
                      if args.visualize else None)
        try:
            frames, hands = process_attribute_camera(
                detector, pose_model, attribute_path, attribute, camera, args, visualizer
            )
        finally:
            if visualizer is not None:
                visualizer.close()
        item = {"attribute_json": str(attribute_path), "frame_step": args.frame_step, "frames": frames}
        if args.extension:
            result["items"].append(dict(item, camera_name=camera))
            combined_hands.append({"camera_name": camera, "frames": hands})
        else:
            write_json(camera_dir / f"keypoints{suffix}.json",
                       dict(result, sensor_id=sensor_id, camera_name=camera, items=[item]))
            write_json(camera_dir / f"hand{suffix}.json", hand_export(hands, with_body),
                       strict=True)
    if args.extension:
        write_json(output_dir / "keypoints.json", dict(
            result, schema_version=3, sensor_id=sensor_id, camera_names=args.camera_name
        ))
        hands = hand_export([], with_body)
        hands.pop("frames")
        write_json(output_dir / "hand.json", dict(
            hands, camera_names=args.camera_name, items=combined_hands
        ), strict=True)


def main():
    args = parse_args()
    if args.frame_step <= 0:
        raise ValueError("--frame-step must be positive.")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"CUDA requested ({args.device}), but CUDA is unavailable.")

    output_dir = Path(args.output_dir).expanduser()
    if not args.camera_files_in_episode:
        output_dir = output_dir.resolve()
    input_path = Path(args.input).expanduser().resolve() if args.input else None
    attribute_path = (
        Path(args.attribute_json).expanduser().resolve() if args.attribute_json else None
    )
    selected_input = attribute_path if attribute_path is not None else input_path
    if selected_input is None or not selected_input.exists():
        raise FileNotFoundError(f"Input does not exist: {selected_input}")
    if args.max_frames is not None and args.max_frames <= 0:
        raise ValueError("--max-frames must be positive.")
    if args.yolo_imgsz <= 0:
        raise ValueError("--yolo-imgsz must be positive.")
    if args.max_persons <= 0:
        raise ValueError("--max-persons must be positive.")
    if attribute_path is not None or input_path.is_dir():
        # Parallel readers already provide concurrency for batch inputs.
        cv2.setNumThreads(1)
    if input_path is not None and input_path.is_dir() and device.type == "cuda":
        # Crop-sized CPU tensor operations otherwise compete with the image readers.
        if "OMP_NUM_THREADS" not in os.environ and "MKL_NUM_THREADS" not in os.environ:
            torch.set_num_threads(min(2, torch.get_num_threads()))
    detector = build_yolo_detector(args.yolo_weights)
    pose_model = build_vitpose(args.vitpose_config, args.vitpose_weights, args.device)
    result = {
        "schema_version": 2,
        "input": str(selected_input),
        "person_detector": {
            "type": "ultralytics_yolo",
            "weights": str(Path(args.yolo_weights).expanduser().resolve()),
            "confidence_threshold": args.person_score_threshold,
            "iou_threshold": args.yolo_iou_threshold,
            "imgsz": args.yolo_imgsz,
        },
        "layout": {
            "name": "COCO-WholeBody",
            "num_keypoints": WHOLEBODY_KEYPOINT_COUNT,
            "body": [0, 16],
            "feet": [17, 22],
            "face": [23, 90],
            "left_hand": [91, 111],
            "right_hand": [112, 132],
            "body_names": list(BODY_KEYPOINT_NAMES),
        },
        "items": [],
    }

    # Save topology and colors so the JSON can also be visualized offline.
    dataset_info = pose_model.cfg.get("dataset_info")
    if dataset_info is not None:
        from mmpose.datasets import DatasetInfo
        info = DatasetInfo(dataset_info)
        colors = info.pose_kpt_color.tolist()
        colors += [[0, 0, 0]] * (WHOLEBODY_KEYPOINT_COUNT - len(colors))
        result["layout"].update({"skeleton": np.asarray(info.skeleton).tolist(),
                                "keypoint_colors_bgr": colors,
                                "link_colors_bgr": info.pose_link_color.tolist()})
    if attribute_path is not None:
        process_attribute_input(detector, pose_model, attribute_path, output_dir, result, args)
        return

    visualizer = None
    if args.visualize:
        video_name = (f"{input_path.stem}_vis.mp4"
                      if input_path.is_file() and input_path.suffix.lower() in VIDEO_SUFFIXES
                      else "visualization.mp4")
        visualizer = PoseVisualizer(output_dir / "vis", args, video_path=output_dir / video_name)
    hand_frames = []
    try:
        if input_path.is_dir():
            images = sorted(path for path in input_path.iterdir() if path.suffix.lower() in IMAGE_SUFFIXES)
            if not images:
                raise RuntimeError(f"No supported images found in: {input_path}")

            def decode(entry):
                index, path = entry
                return index, path, {}, read_image(path)

            result["frame_step"] = args.frame_step
            result["items"], hand_frames = process_image_entries(
                detector, pose_model, images, decode, args, input_path.name, visualizer,
                group_yolo_by_shape=True)
        elif input_path.suffix.lower() in IMAGE_SUFFIXES:
            people = process_image(detector, pose_model, input_path, args, hand_frames, visualizer)
            result["items"].append({"image": str(input_path), "frame_index": 0,
                                    "image_timestamp": input_path.stem, "people": people})
        elif input_path.suffix.lower() in VIDEO_SUFFIXES:
            result["items"].append(process_video(detector, pose_model, input_path, args,
                                                 hand_frames, visualizer))
        else:
            raise ValueError(f"Unsupported input type: {input_path}")
    finally:
        if visualizer is not None:
            visualizer.close()

    write_json(output_dir / "keypoints.json", result)
    write_json(output_dir / "hand.json",
               hand_export(hand_frames, hasattr(pose_model, "body_box_head")), strict=True)
    if visualizer is not None and visualizer.image_names:
        print(f"Saved visualization images: {visualizer.directory}")


if __name__ == "__main__":
    main()
