from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
from dataclasses import dataclass
from pathlib import Path

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
SPLITS = ("train", "valid", "test")


@dataclass
class SplitStats:
    images: int = 0
    labels: int = 0
    paired: int = 0
    image_only: int = 0
    label_only: int = 0
    copied: int = 0
    skipped_empty_after_filter: int = 0
    dropped_non_common_annotations: int = 0
    invalid_annotation_lines: int = 0
    duplicate_samples_skipped: int = 0

    def to_dict(self) -> dict[str, int]:
        return {
            "images": self.images,
            "labels": self.labels,
            "paired": self.paired,
            "image_only": self.image_only,
            "label_only": self.label_only,
            "copied": self.copied,
            "skipped_empty_after_filter": self.skipped_empty_after_filter,
            "dropped_non_common_annotations": self.dropped_non_common_annotations,
            "invalid_annotation_lines": self.invalid_annotation_lines,
            "duplicate_samples_skipped": self.duplicate_samples_skipped,
        }


def parse_names_from_yaml(data_yaml: Path) -> dict[int, str]:
    if not data_yaml.exists():
        raise FileNotFoundError(f"Missing data.yaml at: {data_yaml}")

    names: dict[int, str] = {}
    in_names_block = False

    for line in data_yaml.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()

        if not in_names_block:
            if stripped.startswith("names"):
                in_names_block = True
            continue

        if not stripped:
            continue

        if re.match(r"^[A-Za-z_]+\s*:", stripped) and not re.match(r"^\d+\s*:", stripped):
            break

        match = re.match(r"^(\d+)\s*:\s*(.+?)\s*$", stripped)
        if not match:
            continue

        index = int(match.group(1))
        class_name = match.group(2).strip().strip('"\'')
        names[index] = class_name

    if not names:
        raise ValueError(f"Could not parse class names from: {data_yaml}")

    return dict(sorted(names.items()))


def collect_by_stem(folder: Path, extensions: set[str] | None = None) -> dict[str, Path]:
    by_stem: dict[str, Path] = {}

    if not folder.exists():
        return by_stem

    for file_path in sorted(folder.iterdir()):
        if not file_path.is_file():
            continue

        if extensions is not None and file_path.suffix.lower() not in extensions:
            continue

        by_stem.setdefault(file_path.stem, file_path)

    return by_stem


def ensure_unique_stem(target_images: Path, target_labels: Path, preferred_stem: str) -> str:
    candidate = preferred_stem
    counter = 1

    while True:
        image_exists = any((target_images / f"{candidate}{ext}").exists() for ext in IMAGE_EXTENSIONS)
        label_exists = (target_labels / f"{candidate}.txt").exists()

        if not image_exists and not label_exists:
            return candidate

        candidate = f"{preferred_stem}_{counter}"
        counter += 1


def filter_and_remap_annotations(label_path: Path, remap: dict[int, int]) -> tuple[list[str], int, int]:
    filtered: list[str] = []
    dropped_non_common = 0
    invalid_lines = 0

    for raw_line in label_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue

        tokens = line.split()
        try:
            source_class_id = int(tokens[0])
        except ValueError:
            invalid_lines += 1
            continue

        if source_class_id not in remap:
            dropped_non_common += 1
            continue

        tokens[0] = str(remap[source_class_id])
        filtered.append(" ".join(tokens))

    return filtered, dropped_non_common, invalid_lines


def write_merged_data_yaml(output_root: Path, class_names: list[str]) -> None:
    lines = [
        "train: train/images",
        "val: valid/images",
        "test: test/images",
        "",
        "names:",
    ]

    for idx, name in enumerate(class_names):
        lines.append(f"  {idx}: {name}")

    (output_root / "data.yaml").write_text("\n".join(lines) + "\n", encoding="utf-8")


def merge_dataset(
    source_root: Path,
    source_tag: str,
    remap: dict[int, int],
    output_root: Path,
    seen_signatures: set[str],
    dedupe_hash: bool,
) -> dict[str, dict[str, int]]:
    result: dict[str, dict[str, int]] = {}

    for split in SPLITS:
        stats = SplitStats()

        image_dir = source_root / split / "images"
        label_dir = source_root / split / "labels"
        out_image_dir = output_root / split / "images"
        out_label_dir = output_root / split / "labels"

        images = collect_by_stem(image_dir, IMAGE_EXTENSIONS)
        labels = collect_by_stem(label_dir, {".txt"})

        image_stems = set(images)
        label_stems = set(labels)

        paired_stems = sorted(image_stems & label_stems)

        stats.images = len(images)
        stats.labels = len(labels)
        stats.paired = len(paired_stems)
        stats.image_only = len(image_stems - label_stems)
        stats.label_only = len(label_stems - image_stems)

        for stem in paired_stems:
            image_path = images[stem]
            label_path = labels[stem]

            remapped_lines, dropped_non_common, invalid_lines = filter_and_remap_annotations(label_path, remap)
            stats.dropped_non_common_annotations += dropped_non_common
            stats.invalid_annotation_lines += invalid_lines

            if not remapped_lines:
                stats.skipped_empty_after_filter += 1
                continue

            label_content = "\n".join(remapped_lines) + "\n"

            if dedupe_hash:
                digest = hashlib.sha1()
                digest.update(image_path.read_bytes())
                digest.update(label_content.encode("utf-8"))
                signature = digest.hexdigest()

                if signature in seen_signatures:
                    stats.duplicate_samples_skipped += 1
                    continue

                seen_signatures.add(signature)

            unique_stem = ensure_unique_stem(out_image_dir, out_label_dir, f"{source_tag}_{stem}")

            target_image = out_image_dir / f"{unique_stem}{image_path.suffix.lower()}"
            target_label = out_label_dir / f"{unique_stem}.txt"

            shutil.copy2(image_path, target_image)
            target_label.write_text(label_content, encoding="utf-8")
            stats.copied += 1

        result[split] = stats.to_dict()

    return result


def prepare_output(output_root: Path, overwrite: bool) -> None:
    if output_root.exists():
        if not overwrite:
            raise FileExistsError(
                f"Output folder already exists: {output_root}. Use --overwrite to recreate it."
            )
        shutil.rmtree(output_root)

    for split in SPLITS:
        (output_root / split / "images").mkdir(parents=True, exist_ok=True)
        (output_root / split / "labels").mkdir(parents=True, exist_ok=True)


def build_remap(names_map: dict[int, str], target_ids_by_name: dict[str, int]) -> dict[int, int]:
    remap: dict[int, int] = {}

    for source_id, class_name in names_map.items():
        if class_name in target_ids_by_name:
            remap[source_id] = target_ids_by_name[class_name]

    return remap


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Merge two YOLO datasets by keeping only common classes and valid image-label pairs."
    )
    parser.add_argument("--outer", type=Path, default=Path("dataset"), help="Path to outer dataset root")
    parser.add_argument(
        "--inner", type=Path, default=Path("dataset/New folder"), help="Path to inner dataset root"
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("dataset/merged_common"),
        help="Path to write merged dataset",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Delete output folder first if it exists",
    )
    parser.add_argument(
        "--no-dedupe-hash",
        action="store_true",
        help="Disable sample dedupe using hash(image_bytes + remapped_labels)",
    )

    args = parser.parse_args()

    outer_names = parse_names_from_yaml(args.outer / "data.yaml")
    inner_names = parse_names_from_yaml(args.inner / "data.yaml")

    inner_name_set = set(inner_names.values())
    common_names = [name for name in outer_names.values() if name in inner_name_set]

    if not common_names:
        raise ValueError("No common class names found between outer and inner datasets.")

    target_ids_by_name = {name: idx for idx, name in enumerate(common_names)}
    outer_remap = build_remap(outer_names, target_ids_by_name)
    inner_remap = build_remap(inner_names, target_ids_by_name)

    prepare_output(args.output, overwrite=args.overwrite)

    seen_signatures: set[str] = set()
    dedupe_hash = not args.no_dedupe_hash

    outer_stats = merge_dataset(
        source_root=args.outer,
        source_tag="outer",
        remap=outer_remap,
        output_root=args.output,
        seen_signatures=seen_signatures,
        dedupe_hash=dedupe_hash,
    )
    inner_stats = merge_dataset(
        source_root=args.inner,
        source_tag="inner",
        remap=inner_remap,
        output_root=args.output,
        seen_signatures=seen_signatures,
        dedupe_hash=dedupe_hash,
    )

    write_merged_data_yaml(args.output, common_names)

    report = {
        "outer_dataset": str(args.outer),
        "inner_dataset": str(args.inner),
        "output_dataset": str(args.output),
        "common_classes": common_names,
        "common_class_count": len(common_names),
        "dedupe_hash_enabled": dedupe_hash,
        "outer_stats": outer_stats,
        "inner_stats": inner_stats,
    }

    report_path = args.output / "merge_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("Merge completed.")
    print(f"Common classes: {len(common_names)}")
    print(f"Output dataset: {args.output}")
    print(f"Report: {report_path}")


if __name__ == "__main__":
    main()
