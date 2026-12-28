"""Extract labeled face crops from DFDC or FaceForensics++ videos.

The resulting manifest keeps source-video groups intact for leakage-resistant
train/validation/test splitting in train_face_detector.py.
"""

import argparse
import csv
import hashlib
import json
import re
from pathlib import Path
from typing import Iterable

import cv2


VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}


def dfdc_videos(root: Path) -> Iterable[tuple[Path, str, str, str]]:
    for metadata_path in root.rglob("metadata.json"):
        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        for filename, record in metadata.items():
            video_path = metadata_path.parent / filename
            if not video_path.is_file():
                continue
            label = str(record.get("label", "")).upper()
            if label not in {"REAL", "FAKE"}:
                continue
            source = Path(record.get("original") or filename).stem
            yield video_path, label, f"DFDC:{source}", "DFDC"


def ffpp_videos(root: Path) -> Iterable[tuple[Path, str, str, str]]:
    for video_path in root.rglob("*"):
        if not video_path.is_file() or video_path.suffix.lower() not in VIDEO_EXTENSIONS:
            continue
        parts = {part.lower() for part in video_path.parts}
        if "manipulated_sequences" in parts:
            label = "FAKE"
            # FF++ fake filenames are target_source; grouping on target keeps
            # the original target's real and manipulated clips in one split.
            source = video_path.stem.split("_")[0]
            if "deepfakedetection" in parts:
                source = video_path.stem.split("_")[0]
        elif "original_sequences" in parts:
            label = "REAL"
            source = video_path.stem.split("__")[0] if "actors" in parts else video_path.stem
        else:
            continue
        yield video_path, label, f"FaceForensics++:{source}", "FaceForensics++"


def face_crop(frame, cascade):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4, minSize=(48, 48))
    if len(faces) == 0:
        return None
    x, y, w, h = max(faces, key=lambda box: int(box[2]) * int(box[3]))
    pad_x, pad_y = int(w * 0.25), int(h * 0.25)
    left, top = max(0, x - pad_x), max(0, y - pad_y)
    right, bottom = min(frame.shape[1], x + w + pad_x), min(frame.shape[0], y + h + pad_y)
    crop = frame[top:bottom, left:right]
    if crop.size == 0:
        return None
    return cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=("dfdc", "ffpp"), required=True)
    parser.add_argument("--root", type=Path, required=True, help="Root of the extracted source dataset")
    parser.add_argument("--output", type=Path, required=True, help="Directory for cropped images and manifest.csv")
    parser.add_argument("--frames-per-video", type=int, default=8)
    parser.add_argument("--max-videos", type=int, default=0, help="Optional smoke-run limit; 0 processes all videos")
    args = parser.parse_args()
    if args.frames_per_video < 1:
        parser.error("--frames-per-video must be at least 1")
    if not args.root.is_dir():
        parser.error(f"Dataset root not found: {args.root}")

    cascade_path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
    cascade = cv2.CascadeClassifier(str(cascade_path))
    if cascade.empty():
        raise RuntimeError(f"Could not load OpenCV face cascade: {cascade_path}")
    videos = list(dfdc_videos(args.root) if args.source == "dfdc" else ffpp_videos(args.root))
    if args.max_videos > 0:
        videos = videos[:args.max_videos]

    args.output.mkdir(parents=True, exist_ok=True)
    image_dir = args.output / "faces"
    image_dir.mkdir(exist_ok=True)
    manifest_path = args.output / "manifest.csv"
    written = skipped_videos = skipped_frames = 0
    with manifest_path.open("w", newline="", encoding="utf-8") as manifest_file:
        writer = csv.DictWriter(manifest_file, fieldnames=("path", "label", "group_id", "dataset", "video_id"))
        writer.writeheader()
        for video_index, (video_path, label, group_id, dataset) in enumerate(videos):
            cap = cv2.VideoCapture(str(video_path))
            if not cap.isOpened():
                skipped_videos += 1
                continue
            frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            if frame_count <= 0:
                cap.release()
                skipped_videos += 1
                continue
            positions = sorted(set(round(i * (frame_count - 1) / max(1, args.frames_per_video - 1))
                                   for i in range(args.frames_per_video)))
            found_for_video = 0
            safe_id = re.sub(r"[^A-Za-z0-9_.-]+", "_", video_path.stem)
            safe_id += "_" + hashlib.sha1(str(video_path).encode("utf-8")).hexdigest()[:8]
            for frame_index in positions:
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
                ok, frame = cap.read()
                crop = face_crop(frame, cascade) if ok else None
                if crop is None:
                    skipped_frames += 1
                    continue
                out_name = f"{dataset.replace('+', 'p').replace(' ', '')}_{safe_id}_{frame_index:08d}.jpg"
                out_path = image_dir / out_name
                if not cv2.imwrite(str(out_path), cv2.cvtColor(cv2.resize(crop, (256, 256)), cv2.COLOR_RGB2BGR),
                                   [cv2.IMWRITE_JPEG_QUALITY, 95]):
                    skipped_frames += 1
                    continue
                writer.writerow({"path": f"faces/{out_name}", "label": label, "group_id": group_id,
                                 "dataset": dataset, "video_id": video_path.stem})
                found_for_video += 1
                written += 1
            cap.release()
            if found_for_video == 0:
                skipped_videos += 1
            if (video_index + 1) % 250 == 0:
                print(f"Processed {video_index + 1}/{len(videos)} videos; saved {written} face crops")

    print(f"Saved {written} face crops from {len(videos)} videos to {args.output}")
    print(f"Skipped videos: {skipped_videos}; skipped frames without a detected face: {skipped_frames}")
    print(f"Manifest: {manifest_path}")


if __name__ == "__main__":
    main()
