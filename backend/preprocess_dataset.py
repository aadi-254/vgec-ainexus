from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import cv2

from ml.preprocessing import preprocess_underwater_frame

SPLITS = ("train", "valid", "test")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def preprocess_dataset(input_root: Path, output_root: Path, overwrite: bool) -> None:
    if output_root.exists():
        if not overwrite:
            raise FileExistsError(f"Output exists: {output_root}. Use --overwrite to regenerate.")
        shutil.rmtree(output_root)

    output_root.mkdir(parents=True, exist_ok=True)

    for split in SPLITS:
        src_images = input_root / split / "images"
        src_labels = input_root / split / "labels"
        dst_images = output_root / split / "images"
        dst_labels = output_root / split / "labels"

        dst_images.mkdir(parents=True, exist_ok=True)
        dst_labels.mkdir(parents=True, exist_ok=True)

        for image_path in sorted(src_images.iterdir()):
            if not image_path.is_file() or image_path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue

            label_path = src_labels / f"{image_path.stem}.txt"
            if not label_path.exists():
                continue

            frame = cv2.imread(str(image_path))
            if frame is None:
                continue

            processed = preprocess_underwater_frame(frame)
            cv2.imwrite(str(dst_images / image_path.name), processed)
            shutil.copy2(label_path, dst_labels / label_path.name)

    src_yaml = input_root / "data.yaml"
    if src_yaml.exists():
        shutil.copy2(src_yaml, output_root / "data.yaml")


def main() -> None:
    parser = argparse.ArgumentParser(description="Preprocess YOLO dataset with CLAHE + WB + DCP.")
    parser.add_argument("--input", type=Path, default=Path("dataset/merged_common"))
    parser.add_argument("--output", type=Path, default=Path("dataset/merged_common_preprocessed"))
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    preprocess_dataset(args.input, args.output, args.overwrite)
    print(f"Preprocessed dataset saved to: {args.output}")


if __name__ == "__main__":
    main()
