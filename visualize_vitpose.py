#!/usr/bin/env python3
"""Visualize ViTPose JSON without Torch, model weights, MMPose or a GPU."""
import argparse
import json
import math
import os
import re
from copy import copy
import shutil
import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm


@lru_cache(maxsize=1)
def require_h264_ffmpeg():
    executable = shutil.which("ffmpeg")
    if executable is None:
        raise RuntimeError("Saving MP4 requires FFmpeg with libx264; install ffmpeg in the container.")
    result = subprocess.run(
        [executable, "-hide_banner", "-encoders"], capture_output=True, text=True, check=True,
    )
    if not any(len(line.split()) > 1 and line.split()[1] == "libx264"
               for line in result.stdout.splitlines()):
        raise RuntimeError("This FFmpeg build lacks libx264; install an H.264-enabled FFmpeg build.")
    return executable



class H264VideoWriter:
    """Stream BGR frames to a browser-compatible MP4 without intermediate JPGs.

    Finalize faststart before publishing the file. On inference/encoder failure,
    discard only our temporary output and preserve an existing destination.
    """

    def __init__(self, path, fps, size, audio_source=None, audio_start=0.0, max_video_fps=30.0):
        executable = require_h264_ffmpeg()
        self.path = Path(path)
        self.width, self.height = size
        if not math.isfinite(fps) or fps <= 0 or min(size) <= 0:
            raise ValueError("Video FPS and dimensions must be finite and positive.")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd, name = tempfile.mkstemp(prefix=f".{self.path.stem}_", suffix=".mp4", dir=self.path.parent)
        os.close(fd)
        self.temporary_path = Path(name)
        self.errors = tempfile.TemporaryFile(mode="w+b")
        self.closed = False
        self.frame_count = 0
        output_fps = min(fps, max_video_fps)
        if not math.isfinite(output_fps) or output_fps <= 0:
            raise ValueError("Output FPS must be finite and positive.")
        scale = min(1.0, 1920 / self.width, 1080 / self.height)
        output_width = max(2, int(self.width * scale) // 2 * 2)
        output_height = max(2, int(self.height * scale) // 2 * 2)
        filters = (f"scale={output_width}:{output_height},setsar=1,"
                   f"fps={output_fps}")
        tqdm.write(f"Video: input {fps:.3f} FPS -> output {output_fps:.3f} FPS, "
                   f"{output_width}x{output_height} (preserving duration)")
        command = [
            executable, "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
            "-f", "rawvideo", "-pixel_format", "bgr24", "-video_size",
            f"{self.width}x{self.height}", "-framerate", str(float(fps)), "-i", "pipe:0",
        ]
        if audio_source is not None:
            command += ["-ss", str(float(audio_start)), "-i", str(audio_source), "-map", "0:v:0", "-map", "1:a:0?",
                        "-c:a", "aac", "-b:a", "128k", "-af", "apad", "-shortest"]
        else:
            command += ["-map", "0:v:0", "-an"]
        command += [
            "-c:v", "libx264", "-preset", "fast", "-crf", "23", "-threads", "4",
            "-maxrate", "4M", "-bufsize", "8M", "-profile:v", "high",
            "-level:v", "4.0" if output_fps <= 30 else "4.2",
            "-g", str(max(1, round(output_fps * 2))),
            "-keyint_min", str(max(1, round(output_fps))),
            # Resize the already-composited image, so skeleton and image stay aligned.
            "-vf", filters, "-pix_fmt", "yuv420p",
            "-tag:v", "avc1", "-movflags", "+faststart", "-f", "mp4", str(self.temporary_path),
        ]
        try:
            self.process = subprocess.Popen(
                command, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=self.errors,
            )
        except BaseException:
            self.errors.close()
            self.temporary_path.unlink(missing_ok=True)
            raise

    def write(self, frame):
        if self.closed:
            raise RuntimeError("Video writer is already closed.")
        if frame.dtype != np.uint8 or frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError("Rendered video frames must be uint8 BGR.")
        if frame.shape[:2] != (self.height, self.width):
            from run_vitpose import fit_video_frame

            frame = fit_video_frame(frame, (self.width, self.height))
        try:
            self.process.stdin.write(np.ascontiguousarray(frame).tobytes())
        except BrokenPipeError as exc:
            raise RuntimeError("FFmpeg stopped while encoding the visualization video.") from exc
        self.frame_count += 1

    def release(self, commit=True):
        if self.closed:
            return
        self.closed = True
        try:
            if not commit:
                self.process.terminate()
            try:
                self.process.stdin.close()
            except BrokenPipeError:
                pass
            try:
                return_code = self.process.wait(timeout=None if commit else 5)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
                return
            if commit:
                if return_code != 0 or self.frame_count == 0:
                    self.errors.seek(0)
                    details = self.errors.read().decode("utf-8", errors="replace")
                    raise RuntimeError(f"Failed to finalize MP4 ({return_code}): {details or 'No video frames written.'}")
                # mkstemp defaults to 0600; root-created files must be web-server readable.
                os.chmod(self.temporary_path, 0o644)
                os.replace(self.temporary_path, self.path)
        finally:
            self.errors.close()
            self.temporary_path.unlink(missing_ok=True)


def default_layout():
    """Zero-based COCO-WholeBody topology for legacy JSON without layout metadata."""
    edges = [[15, 13], [13, 11], [16, 14], [14, 12], [11, 12], [5, 11],
             [6, 12], [5, 6], [5, 7], [6, 8], [7, 9], [8, 10], [1, 2],
             [0, 1], [0, 2], [1, 3], [2, 4], [3, 5], [4, 6],
             [15, 17], [15, 18], [15, 19], [16, 20], [16, 21], [16, 22]]
    for root in (91, 112):
        for finger in range(5):
            chain = [root] + list(range(root + 1 + finger * 4, root + 5 + finger * 4))
            edges.extend([a, b] for a, b in zip(chain, chain[1:]))
    colors = [[0, 255, 0] for _ in range(133)]
    for i in (1, 3, 5, 7, 9, 11, 13, 15, 17, 18, 19, *range(91, 112)):
        colors[i] = [0, 180, 255]
    for i in (2, 4, 6, 8, 10, 12, 14, 16, 20, 21, 22, *range(112, 133)):
        colors[i] = [255, 180, 0]
    return {"skeleton": edges, "keypoint_colors_bgr": colors,
            "link_colors_bgr": [colors[b] for _, b in edges]}


def load_hand_frames(keypoints_path, camera):
    suffix = keypoints_path.stem.removeprefix("keypoints")
    hand_path = keypoints_path.with_name(f"hand{suffix}.json")
    if not hand_path.is_file():
        return None
    payload = json.loads(hand_path.read_text(encoding="utf-8"))
    if "frames" in payload:
        return payload["frames"]
    return next((item["frames"] for item in payload.get("items", [])
                 if item["camera_name"] == camera), None)


def render_frame(image, record, layout, args, hand_frame=None):
    if hand_frame is not None:
        from run_vitpose import PoseVisualizer

        poses = [dict(pose, keypoints=np.asarray(pose["keypoints"]))
                 for pose in record.get("people", [])]
        return PoseVisualizer.draw(image, poses, hand_frame["instances"],
                                   args.keypoint_score_threshold, args.radius, args.thickness)
    rendered = image.copy()
    h, w = image.shape[:2]
    for person in record.get("people", []):
        points = np.asarray(person.get("keypoints", []), dtype=float)
        if points.size == 0:
            continue
        if points.ndim != 2 or points.shape[1] != 3:
            raise ValueError("Keypoints must have shape Nx3: x, y, confidence.")
        valid = (np.isfinite(points).all(axis=1) & (points[:, 2] >= args.keypoint_score_threshold)
                 & (points[:, 0] >= 0) & (points[:, 0] < w)
                 & (points[:, 1] >= 0) & (points[:, 1] < h))
        for index, (a, b) in enumerate(layout["skeleton"]):
            if 0 <= a < len(points) and 0 <= b < len(points) and valid[a] and valid[b]:
                color = tuple(map(int, layout["link_colors_bgr"][index]))
                cv2.line(rendered, tuple(np.rint(points[a, :2]).astype(int)),
                         tuple(np.rint(points[b, :2]).astype(int)), color, args.thickness, cv2.LINE_AA)
        for i in np.flatnonzero(valid):
            color = tuple(map(int, layout["keypoint_colors_bgr"][i])) if i < len(layout["keypoint_colors_bgr"]) else (0, 255, 0)
            cv2.circle(rendered, tuple(np.rint(points[i, :2]).astype(int)), args.radius, color, -1, cv2.LINE_AA)
        box = np.asarray(person.get("body_bbox_xyxy", person.get("bbox_xyxy_score", [])),
                         dtype=float)
        if len(box) >= 4 and np.isfinite(box[:4]).all():
            x1, y1, x2, y2 = box[:4]
            a = (int(np.clip(x1, 0, w - 1)), int(np.clip(y1, 0, h - 1)))
            b = (int(np.clip(x2, 0, w - 1)), int(np.clip(y2, 0, h - 1)))
            cv2.rectangle(rendered, a, b, (0, 255, 0), args.thickness)
    label = f"frame={record.get('frame_index', 0)} persons={len(record.get('people', []))}"
    if record.get("image_timestamp") is not None:
        label += f" timestamp={record['image_timestamp']}"
    cv2.putText(rendered, label, (20, max(25, int(h * 0.1))),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2, cv2.LINE_AA)
    return rendered


def resolve_path(value, base):
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (base / path).resolve()


def sampled_step(records, item):
    indices = [int(record.get("frame_index", i)) for i, record in enumerate(records)]
    if any(i < 0 for i in indices) or any(b <= a for a, b in zip(indices, indices[1:])):
        raise ValueError("Frame indices must be nonnegative and strictly increasing.")
    deltas = {b - a for a, b in zip(indices, indices[1:])}
    step = int(item.get("frame_step", next(iter(deltas), 1)))
    if step <= 0 or any(delta != step for delta in deltas):
        raise ValueError("Nonuniform frame sampling cannot be rendered at a fixed FPS without changing timing.")
    return step


def timestamp_source_fps(records, step):
    """Infer source FPS only from uniformly spaced nanosecond epoch timestamps.

    Reject frame-number filenames and irregular sampling instead of guessing units
    or silently treating variable-rate input as uniformly spaced.
    """
    try:
        stamps = [int(r["image_timestamp"]) for r in records]
    except (KeyError, TypeError, ValueError):
        return None
    if len(stamps) < 2 or any(t < 10**17 or t >= 10**20 for t in stamps):
        return None
    deltas = np.array([b - a for a, b in zip(stamps, stamps[1:])], dtype=float)
    median = float(np.median(deltas))
    if median <= 0 or not np.all(np.abs(deltas - median) <= max(1000, median * 0.02)):
        tqdm.write("Warning: irregular image timestamps; using metadata/default FPS. "
                   "Use --image-fps to specify a constant source rate explicitly.")
        return None
    return step * (len(stamps) - 1) * 1e9 / (stamps[-1] - stamps[0])


def render_records(records, item, payload, json_path, output_dir, args, layout, name):
    if not records:
        raise ValueError(f"No inference frames to visualize: {name}")
    json_dir = json_path.parent
    hand_frames = load_hand_frames(json_path, item.get("camera_name", payload.get("camera_name")))
    if hand_frames is not None and len(hand_frames) != len(records):
        raise ValueError(f"Hand and keypoint frame counts differ: {json_path}")
    records = [{**record, "frame_index": int(record.get("frame_index", i))}
               for i, record in enumerate(records)]
    step = sampled_step(records, item)
    capture = None
    writer = None
    progress = None
    completed = False
    video_source = None
    attribute_entries = None
    if "video" in item:
        video_source = resolve_path(args.input or item["video"], json_dir)
        capture = cv2.VideoCapture(str(video_source))
        if not capture.isOpened():
            capture.release()
            raise RuntimeError(f"Cannot open source video: {video_source}; use --input to override its location.")
    try:
        if args.attribute_json:
            attribute_path = Path(args.attribute_json).expanduser().resolve()
            attribute = json.loads(attribute_path.read_text(encoding="utf-8"))
            camera = args.camera_name or payload.get("camera_name", "camera_front")
            attribute_entries = attribute["cameras"][camera]
        timestamp_fps = timestamp_source_fps(records, step) if capture is None else None
        source_fps = (args.image_fps if args.image_fps is not None else
                      timestamp_fps if timestamp_fps is not None else
                      item.get("fps", capture.get(cv2.CAP_PROP_FPS) if capture is not None else 29.97))
        source_fps = float(source_fps)
        if not math.isfinite(source_fps) or source_fps <= 0:
            raise ValueError("Source FPS must be finite and positive.")
        tqdm.write(f"Source FPS: {source_fps:.6f}; frame step: {step}; "
                   f"expected duration: {len(records) * step / source_fps:.3f}s")
        make_video = args.save_video or capture is not None
        name = Path(name).name  # A sensor ID must not escape the output directory.
        output_video = output_dir / f"{name}_vitpose.mp4"
        if video_source is not None and output_video.resolve() == video_source.resolve():
            raise ValueError("Visualization output must not overwrite the source video.")
        source_index = -1
        progress = tqdm(total=len(records), desc=f"Rendering {name}",
                        unit="frame", dynamic_ncols=True, mininterval=0.5)
        for index, record in enumerate(records):
            frame_index = record["frame_index"]
            if capture is not None:
                # Sequential decoding avoids inaccurate keyframe-based seeking.
                while source_index < frame_index:
                    ok = capture.grab()
                    source_index += 1
                    if not ok:
                        raise RuntimeError(f"Source video ended before frame {frame_index}.")
                ok, image = capture.retrieve()
                if not ok:
                    raise RuntimeError(f"Cannot decode source frame {frame_index}.")
            else:
                if attribute_entries is not None:
                    entry = attribute_entries[frame_index]
                    if isinstance(entry, dict):
                        entry = next((entry.get(k) for k in ("path", "image_path", "file", "file_name", "name") if entry.get(k)), None)
                    if not isinstance(entry, str):
                        raise ValueError(f"Invalid attribute image at frame {frame_index}.")
                    image_path = resolve_path(entry, attribute_path.parent)
                elif args.input:
                    root = Path(args.input).expanduser().resolve()
                    image_path = root / Path(record["image"]).name if root.is_dir() else root
                else:
                    image_path = resolve_path(record["image"], json_dir)
                image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
                if image is None:
                    raise RuntimeError(f"Cannot read source image: {image_path}; use --attribute-json or --input to relocate it.")
            hand_frame = hand_frames[index] if hand_frames is not None else None
            rendered = render_frame(image, record, layout, args, hand_frame)
            if make_video:
                if writer is None:
                    height, width = rendered.shape[:2]
                    writer = H264VideoWriter(output_video, source_fps / step, (width, height),
                                             audio_source=video_source, audio_start=records[0]["frame_index"] / source_fps,
                                             max_video_fps=args.max_video_fps)
                writer.write(rendered)
            else:
                image_dir = output_dir / "images"
                image_dir.mkdir(parents=True, exist_ok=True)
                output = image_dir / f"{name}_{frame_index:08d}.jpg"
                if output.resolve() == image_path.resolve():
                    raise ValueError("Visualization must not overwrite a source image.")
                if not cv2.imwrite(str(output), rendered):
                    raise RuntimeError(f"Cannot save visualization: {output}")
            progress.update(1)
        completed = True
    finally:
        if progress is not None:
            progress.close()
        if capture is not None:
            capture.release()
        if writer is not None:
            if completed:
                tqdm.write("Finalizing MP4 encoding and faststart index...")
            writer.release(commit=completed)
    print(f"Rendered {len(records)} frames: {output_video if make_video else output_dir / 'images'}")


def render_stereo(jobs, args):
    """Render corresponding episode frame indices into a single left/right view."""
    views = []
    for camera, path in sorted(jobs, key=lambda job: job[0] != "camera_left"):
        payload = json.loads(path.read_text(encoding="utf-8"))
        items = [item for item in payload.get("items", [])
                 if item.get("camera_name", payload.get("camera_name")) == camera]
        if len(items) != 1 or "video" in items[0]:
            raise ValueError(f"Stereo view requires one image-frame sequence for {camera}.")
        item = items[0]
        records = item.get("frames", [])
        indices = [int(record.get("frame_index", i)) for i, record in enumerate(records)]
        if not indices or len(set(indices)) != len(indices) or indices != sorted(indices):
            raise ValueError(f"Empty, duplicate or unordered frame indices for {camera}.")
        layout = default_layout()
        layout.update({k: v for k, v in payload.get("layout", {}).items() if k in layout})
        hand_frames = load_hand_frames(path, camera)
        if hand_frames is not None and len(hand_frames) != len(records):
            raise ValueError(f"Hand and keypoint frame counts differ: {path} ({camera})")
        views.append((camera, path, item, records, indices, layout, hand_frames))
    if views[0][4] != views[1][4]:
        raise ValueError("Stereo cameras must have identical frame indices; rerun inference with matching frame-step/max-frames.")
    indices = views[0][4]
    step = sampled_step(views[0][3], views[0][2])
    if len(indices) > 2 and any(b - a != step for a, b in zip(indices, indices[1:])):
        raise ValueError("Stereo video requires uniformly spaced frame indices.")
    fps = args.image_fps or timestamp_source_fps(views[0][3], step) or views[0][2].get("fps", 29.97)
    if not math.isfinite(float(fps)) or float(fps) <= 0:
        raise ValueError("Source FPS must be finite and positive.")
    output_dir = (Path(args.output_dir).expanduser().resolve() if args.output_dir else
                  views[0][1].parent if views[0][1] == views[1][1] else
                  Path(args.episode_dir) / "vitpose_stereo_output")
    output_dir.mkdir(parents=True, exist_ok=True)
    output = output_dir / "stereo_preview.mp4"
    attribute_path = Path(args.attribute_json) if args.attribute_json else None
    attribute = json.loads(attribute_path.read_text()) if attribute_path else None
    writer = None
    completed = False
    try:
        for i in tqdm(range(len(indices)), desc="Rendering stereo", unit="frame"):
            panels = []
            for camera, path, item, records, _, layout, hand_frames in views:
                record = records[i]
                if attribute is not None:
                    entry = attribute["cameras"][camera][indices[i]]
                    if isinstance(entry, dict):
                        entry = next((entry.get(k) for k in ("path", "image_path", "file", "file_name", "name") if entry.get(k)), None)
                    if not isinstance(entry, str):
                        raise ValueError(f"Invalid image path for {camera} frame {indices[i]}.")
                    image_path = resolve_path(entry, attribute_path.parent)
                elif args.input:
                    root = Path(args.input)
                    image_path = root / camera / Path(record["image"]).name
                else:
                    image_path = resolve_path(record["image"], path.parent)
                image = cv2.imread(str(image_path))
                if image is None:
                    raise RuntimeError(f"Cannot read source image: {image_path}")
                hand_frame = hand_frames[i] if hand_frames is not None else None
                panel = render_frame(image, record, layout, args, hand_frame)
                panels.append(panel)
            height = min(panel.shape[0] for panel in panels)
            panels = [cv2.resize(panel, (max(1, round(panel.shape[1] * height / panel.shape[0])), height))
                      for panel in panels]
            for panel, view in zip(panels, views):
                cv2.putText(panel, view[0], (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 4)
                cv2.putText(panel, view[0], (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 1)
            combined = np.concatenate(panels, axis=1)
            if args.save_video:
                if writer is None:
                    writer = H264VideoWriter(output, float(fps) / step,
                                             (combined.shape[1], combined.shape[0]),
                                             max_video_fps=args.max_video_fps)
                writer.write(combined)
            else:
                image_dir = output_dir / "images"
                image_dir.mkdir(exist_ok=True)
                if not cv2.imwrite(str(image_dir / f"stereo_{indices[i]:08d}.jpg"), combined):
                    raise RuntimeError("Cannot save stereo visualization image.")
        completed = True
    finally:
        if writer is not None:
            writer.release(commit=completed)
    print(f"Rendered {len(indices)} stereo frames: {output if args.save_video else output_dir / 'images'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episode_dir", "--episode-dir", dest="episode_dir",
                        help="Base directory for relative CLI input/output paths.")
    parser.add_argument("--keypoints-json", help="Inference JSON, including a combined multi-camera JSON.")
    parser.add_argument("--output-dir", help="Defaults to each JSON directory; with multiple cameras, appends __<camera> to this path.")
    output_group = parser.add_mutually_exclusive_group()
    output_group.add_argument("--save-video", dest="save_video", action="store_true",
                              help="Save H.264 MP4 (default); retained for existing commands.")
    output_group.add_argument("--save-images", dest="save_video", action="store_false",
                              help="Save JPGs for image inputs instead; video inputs always produce MP4.")
    parser.set_defaults(save_video=True)
    parser.add_argument("--image-fps", type=float, help="Override source FPS; otherwise infer from ns timestamps, then metadata, then 29.97.")
    parser.add_argument("--max-video-fps", type=float, default=30.0,
                        help="Web video FPS cap, without slowing playback (default: 30, maximum: 60).")
    parser.add_argument("--attribute-json", help="Override image paths using an attribute.json at a new location.")
    parser.add_argument("--camera-name", nargs="+",
                        help="Camera(s) to visualize. With --episode_dir, automatically locate inference JSONs.")
    parser.add_argument("--input", help="Override source path; stereo expects <input>/<camera>/<image filename>.")
    parser.add_argument("--separate-views", action="store_true", help="Render separate videos instead of the default combined stereo view.")
    parser.add_argument("--keypoint-score-threshold", type=float, default=0.3)
    parser.add_argument("--radius", type=int, default=4)
    parser.add_argument("--thickness", type=int, default=2)
    args = parser.parse_args()
    if not math.isfinite(args.max_video_fps) or not 0 < args.max_video_fps <= 60:
        parser.error("--max-video-fps must be in (0, 60].")
    if args.episode_dir is not None:
        episode_dir = Path(args.episode_dir).expanduser()
        if not episode_dir.is_absolute():
            episode_dir = Path(os.environ.get("VITPOSE_DATASET_DIR", ".")) / episode_dir
        episode_dir = episode_dir.resolve()
        args.episode_dir = str(episode_dir)
        if not episode_dir.is_dir():
            parser.error(f"Episode directory does not exist: {episode_dir}")
        for name in ("keypoints_json", "output_dir", "attribute_json", "input"):
            value = getattr(args, name)
            if value is not None:
                setattr(args, name, str((episode_dir / Path(value).expanduser()).resolve()))
    if args.radius <= 0 or args.thickness <= 0 or not math.isfinite(args.keypoint_score_threshold):
        parser.error("Radius/thickness must be positive and keypoint threshold must be finite.")
    jobs = resolve_visualization_jobs(args, parser)
    if args.keypoints_json and jobs == [(None, Path(args.keypoints_json).expanduser().resolve())]:
        payload = json.loads(jobs[0][1].read_text(encoding="utf-8"))
        cameras = list(dict.fromkeys(item.get("camera_name") for item in payload.get("items", [])))
        if set(cameras) == {"camera_left", "camera_right"}:
            jobs = [(camera, jobs[0][1]) for camera in cameras]
    if {camera for camera, _ in jobs} == {"camera_left", "camera_right"} and not args.separate_views:
        render_stereo(jobs, args)
        return
    for camera, path in jobs:
        camera_args = copy(args)
        camera_args.camera_name = camera
        if args.output_dir:
            output = Path(args.output_dir).expanduser().resolve()
            if len(jobs) > 1 and not args.keypoints_json:
                output = output.with_name(f"{output.name}__{camera}")
        else:
            output = path.parent
        visualize_json(path, output, camera_args)


def resolve_visualization_jobs(args, parser):
    cameras = args.camera_name or []
    if len(cameras) != len(set(cameras)):
        parser.error("--camera-name contains duplicates.")
    if any(not re.fullmatch(r"[A-Za-z0-9_-]+", camera) for camera in cameras):
        parser.error("Invalid camera name.")
    if args.keypoints_json:
        path = Path(args.keypoints_json).expanduser().resolve()
        payload = json.loads(path.read_text(encoding="utf-8"))
        available = {item.get("camera_name", payload.get("camera_name"))
                     for item in payload.get("items", [])}
        if cameras and available != {None}:
            missing = set(cameras) - available
            if missing:
                parser.error(f"Cameras not found in {path}: {', '.join(sorted(missing))}")
        elif len(cameras) > 1:
            parser.error("Multiple camera names require a combined camera JSON.")
        return [(camera, path) for camera in cameras or [None]]
    if not args.episode_dir or not cameras:
        parser.error("Provide --keypoints-json, or both --episode_dir and --camera-name.")
    episode = Path(args.episode_dir).expanduser().resolve()
    jobs = []
    for camera in cameras:
        candidates = [episode / f"vitpose_output__{camera}" / "keypoints.json",
                      episode / "vitpose_output" / f"keypoints_{camera}.json"]
        single = episode / "vitpose_output" / "keypoints.json"
        if single.is_file():
            if json.loads(single.read_text(encoding="utf-8")).get("camera_name") == camera:
                candidates.append(single)
        matches = [path for path in candidates if path.is_file()]
        if len(matches) != 1:
            parser.error(f"Expected one inference JSON for {camera}, found {len(matches)}. "
                         f"Checked: {', '.join(str(path) for path in candidates)}. "
                         "Use --keypoints-json for an explicit single-camera path.")
        payload_camera = json.loads(matches[0].read_text(encoding="utf-8")).get("camera_name")
        if payload_camera is not None and payload_camera != camera:
            parser.error(f"Camera mismatch in {matches[0]}: expected {camera}, found {payload_camera}.")
        jobs.append((camera, matches[0]))
    return jobs


def visualize_json(path, output_dir, args):
    payload = json.loads(path.read_text(encoding="utf-8"))
    output_dir.mkdir(parents=True, exist_ok=True)
    layout = default_layout()
    layout.update({k: v for k, v in payload.get("layout", {}).items() if k in layout})
    items = payload.get("items", [])
    if args.camera_name and any(item.get("camera_name") for item in items):
        items = [item for item in items if item.get("camera_name") == args.camera_name]
    if not items:
        raise ValueError("keypoints.json contains no inference results.")
    if args.save_video or any("video" in item for item in items):
        require_h264_ffmpeg()
    if all("image" in item and "frames" not in item for item in items):
        name = Path(payload.get("input", "images")).stem
        render_records(items, payload, payload, path, output_dir, args, layout, name)
    else:
        for index, item in enumerate(items):
            item_args = copy(args)
            item_args.camera_name = item.get("camera_name") or args.camera_name or payload.get("camera_name", "camera_front")
            if "attribute_json" in item:
                name = f"{payload.get('sensor_id') or Path(item['attribute_json']).parent.name}_{item_args.camera_name}"
            else:
                name = Path(item.get("video", f"sequence_{index}")).stem
            render_records(item.get("frames", []), item, payload, path, output_dir, item_args, layout, name)


if __name__ == "__main__":
    main()
