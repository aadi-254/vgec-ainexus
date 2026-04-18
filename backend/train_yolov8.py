from __future__ import annotations

import argparse
from pathlib import Path

from ultralytics import YOLO


def main() -> None:
    backend_root = Path(__file__).resolve().parent

    parser = argparse.ArgumentParser(description="Train YOLOv8 on preprocessed underwater waste data.")
    parser.add_argument(
        "--data",
        type=Path,
        default=backend_root / "dataset/merged_common_preprocessed/data.yaml",
    )
    parser.add_argument("--model", type=str, default="yolov8s.pt", help="Use yolov8m.pt for higher accuracy")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--imgsz", type=int, default=512)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--time-hours", type=float, default=0.24)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--close-mosaic", type=int, default=0)
    parser.add_argument("--fraction", type=float, default=1.0)
    parser.add_argument("--cache", choices=["false", "disk", "ram"], default="disk")
    parser.add_argument("--cos-lr", action="store_true")
    parser.add_argument("--final-val", action="store_true")
    parser.add_argument("--project", type=Path, default=backend_root / "runs" / "train")
    parser.add_argument("--name", type=str, default="underwater_waste_gpu_30ep")
    parser.add_argument("--device", type=str, default="0")
    args = parser.parse_args()

    cache_value: bool | str
    if args.cache == "false":
        cache_value = False
    else:
        cache_value = args.cache

    model = YOLO(args.model)
    model.train(
        data=str(args.data.resolve()),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        workers=args.workers,
        project=str(args.project.resolve()),
        name=args.name,
        device=args.device,
        pretrained=True,
        time=args.time_hours,
        patience=args.patience,
        close_mosaic=args.close_mosaic,
        fraction=args.fraction,
        cache=cache_value,
        cos_lr=args.cos_lr,
    )

    if args.final_val:
        metrics = model.val(data=str(args.data.resolve()))
        print("Validation summary")
        print(f"mAP@0.5: {metrics.box.map50:.4f}")
        print(f"mAP@0.5:0.95: {metrics.box.map:.4f}")


if __name__ == "__main__":
    main()
