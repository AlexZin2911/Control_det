#!/usr/bin/env python3
"""Dataset/model guard utilities for YOLO pipelines.

This script provides strict preflight checks to catch common issues:
- incorrect bbox normalization
- image/label filename mismatch
- invalid class ids
- empty/corrupted label files
- accidentally using stale model weights for inference

It also includes a "frozen annotation" collector that copies one trusted label
onto N sampled frames with anti-duplicate filtering.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, List, Optional

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


@dataclass
class ValidationIssue:
    level: str  # ERROR | WARN
    code: str
    message: str
    file: Optional[str] = None


@dataclass
class DatasetReport:
    images_count: int
    labels_count: int
    matched_pairs: int
    errors: List[ValidationIssue]
    warnings: List[ValidationIssue]

    @property
    def ok(self) -> bool:
        return not self.errors

    def to_json(self) -> str:
        return json.dumps(
            {
                "images_count": self.images_count,
                "labels_count": self.labels_count,
                "matched_pairs": self.matched_pairs,
                "ok": self.ok,
                "errors": [asdict(e) for e in self.errors],
                "warnings": [asdict(w) for w in self.warnings],
            },
            ensure_ascii=False,
            indent=2,
        )


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _read_nonempty_lines(path: Path) -> List[str]:
    content = path.read_text(encoding="utf-8").strip()
    if not content:
        return []
    return [ln.strip() for ln in content.splitlines() if ln.strip()]


def validate_yolo_line(line: str, max_class_id: Optional[int] = None) -> Optional[str]:
    parts = line.split()
    if len(parts) != 5:
        return "Expected 5 columns: class_id x_center y_center width height"

    try:
        class_id = int(parts[0])
        xc, yc, w, h = map(float, parts[1:])
    except ValueError:
        return "Failed to parse int/float values"

    if class_id < 0:
        return "class_id must be >= 0"
    if max_class_id is not None and class_id > max_class_id:
        return f"class_id={class_id} exceeds max_class_id={max_class_id}"

    if not (0 <= xc <= 1 and 0 <= yc <= 1 and 0 <= w <= 1 and 0 <= h <= 1):
        return "Coordinates must be normalized into [0..1]"
    if w <= 0 or h <= 0:
        return "width/height must be > 0"

    return None


def _collect_files(dir_path: Path, allowed_exts: Iterable[str]) -> dict[str, Path]:
    return {
        p.stem: p
        for p in sorted(dir_path.iterdir())
        if p.is_file() and p.suffix.lower() in set(allowed_exts)
    }


def validate_dataset(images_dir: Path, labels_dir: Path, max_class_id: Optional[int]) -> DatasetReport:
    errors: List[ValidationIssue] = []
    warnings: List[ValidationIssue] = []

    if not images_dir.exists() or not images_dir.is_dir():
        raise FileNotFoundError(f"images_dir not found: {images_dir}")
    if not labels_dir.exists() or not labels_dir.is_dir():
        raise FileNotFoundError(f"labels_dir not found: {labels_dir}")

    images = _collect_files(images_dir, IMAGE_EXTS)
    labels = _collect_files(labels_dir, {".txt"})

    image_stems = set(images)
    label_stems = set(labels)

    missing_labels = sorted(image_stems - label_stems)
    extra_labels = sorted(label_stems - image_stems)

    for stem in missing_labels:
        errors.append(ValidationIssue("ERROR", "MISSING_LABEL", "Image has no matching label", str(images[stem])))
    for stem in extra_labels:
        errors.append(ValidationIssue("ERROR", "ORPHAN_LABEL", "Label has no matching image", str(labels[stem])))

    matched = sorted(image_stems & label_stems)
    for stem in matched:
        lbl = labels[stem]
        try:
            lines = _read_nonempty_lines(lbl)
        except UnicodeDecodeError:
            errors.append(ValidationIssue("ERROR", "LABEL_ENCODING", "Label is not valid UTF-8", str(lbl)))
            continue

        if not lines:
            errors.append(ValidationIssue("ERROR", "EMPTY_LABEL", "Label file is empty", str(lbl)))
            continue

        for idx, line in enumerate(lines, start=1):
            problem = validate_yolo_line(line, max_class_id=max_class_id)
            if problem:
                errors.append(
                    ValidationIssue(
                        "ERROR",
                        "INVALID_YOLO_LINE",
                        f"Line {idx}: {problem}",
                        str(lbl),
                    )
                )

    if len(images) < 10:
        warnings.append(ValidationIssue("WARN", "LOW_DATASET_SIZE", "Very few images (<10). Training quality may be unstable."))

    return DatasetReport(
        images_count=len(images),
        labels_count=len(labels),
        matched_pairs=len(matched),
        errors=errors,
        warnings=warnings,
    )


def compare_weights(active_model: Path, trained_model: Path, max_age_sec: int = 3600) -> dict:
    if not active_model.exists():
        raise FileNotFoundError(f"Active model not found: {active_model}")
    if not trained_model.exists():
        raise FileNotFoundError(f"Trained model not found: {trained_model}")

    active_stat = active_model.stat()
    trained_stat = trained_model.stat()

    now = datetime.now(timezone.utc).timestamp()
    trained_age_sec = int(now - trained_stat.st_mtime)

    same_hash = sha256_file(active_model) == sha256_file(trained_model)

    return {
        "active_model": str(active_model.resolve()),
        "trained_model": str(trained_model.resolve()),
        "active_mtime": datetime.fromtimestamp(active_stat.st_mtime, tz=timezone.utc).isoformat(),
        "trained_mtime": datetime.fromtimestamp(trained_stat.st_mtime, tz=timezone.utc).isoformat(),
        "active_sha256": sha256_file(active_model),
        "trained_sha256": sha256_file(trained_model),
        "same_hash": same_hash,
        "trained_age_sec": trained_age_sec,
        "is_recent": trained_age_sec <= max_age_sec,
    }


def collect_with_frozen_label(
    source_frames_dir: Path,
    out_images_dir: Path,
    out_labels_dir: Path,
    frozen_label_path: Path,
    limit: int,
) -> dict:
    if limit <= 0:
        raise ValueError("limit must be > 0")

    if not source_frames_dir.exists() or not source_frames_dir.is_dir():
        raise FileNotFoundError(f"source_frames_dir not found: {source_frames_dir}")
    if not frozen_label_path.exists():
        raise FileNotFoundError(f"frozen_label_path not found: {frozen_label_path}")

    out_images_dir.mkdir(parents=True, exist_ok=True)
    out_labels_dir.mkdir(parents=True, exist_ok=True)

    label_text = frozen_label_path.read_text(encoding="utf-8")
    if not label_text.strip():
        raise ValueError("frozen label is empty")

    frames = [p for p in sorted(source_frames_dir.iterdir()) if p.is_file() and p.suffix.lower() in IMAGE_EXTS]
    if not frames:
        raise ValueError("No image frames found")

    collected = 0
    skipped_duplicates = 0
    prev_hash: Optional[str] = None

    for frame in frames:
        frame_hash = sha256_file(frame)
        if prev_hash is not None and frame_hash == prev_hash:
            skipped_duplicates += 1
            continue

        stem = frame.stem
        out_img = out_images_dir / frame.name
        out_lbl = out_labels_dir / f"{stem}.txt"

        shutil.copy2(frame, out_img)
        out_lbl.write_text(label_text, encoding="utf-8")

        prev_hash = frame_hash
        collected += 1
        if collected >= limit:
            break

    return {
        "requested": limit,
        "collected": collected,
        "skipped_duplicates": skipped_duplicates,
        "images_dir": str(out_images_dir.resolve()),
        "labels_dir": str(out_labels_dir.resolve()),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="YOLO dataset/model guard utilities")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_val = sub.add_parser("validate", help="Validate dataset image/label consistency and YOLO bbox lines")
    p_val.add_argument("--images", required=True, type=Path)
    p_val.add_argument("--labels", required=True, type=Path)
    p_val.add_argument("--max-class-id", type=int, default=None)

    p_cmp = sub.add_parser("check-weights", help="Compare active inference model with trained model")
    p_cmp.add_argument("--active", required=True, type=Path)
    p_cmp.add_argument("--trained", required=True, type=Path)
    p_cmp.add_argument("--max-age-sec", type=int, default=3600)

    p_col = sub.add_parser("collect-frozen", help="Collect N non-duplicate frames and copy one frozen label")
    p_col.add_argument("--source-frames", required=True, type=Path)
    p_col.add_argument("--out-images", required=True, type=Path)
    p_col.add_argument("--out-labels", required=True, type=Path)
    p_col.add_argument("--frozen-label", required=True, type=Path)
    p_col.add_argument("--limit", required=True, type=int)

    args = parser.parse_args()

    if args.cmd == "validate":
        report = validate_dataset(args.images, args.labels, args.max_class_id)
        print(report.to_json())
        return 0 if report.ok else 2

    if args.cmd == "check-weights":
        info = compare_weights(args.active, args.trained, args.max_age_sec)
        print(json.dumps(info, ensure_ascii=False, indent=2))
        return 0 if info["same_hash"] else 3

    if args.cmd == "collect-frozen":
        result = collect_with_frozen_label(
            source_frames_dir=args.source_frames,
            out_images_dir=args.out_images,
            out_labels_dir=args.out_labels,
            frozen_label_path=args.frozen_label,
            limit=args.limit,
        )
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0 if result["collected"] > 0 else 4

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
