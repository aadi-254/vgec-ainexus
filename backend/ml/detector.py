from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO


@dataclass
class Detection:
    class_id: int
    class_name: str
    confidence: float
    box_xyxy: list[float]
    box_area_ratio: float
    mask_polygon: list[list[float]] | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "class_id": self.class_id,
            "class_name": self.class_name,
            "confidence": round(self.confidence, 4),
            "box_xyxy": [round(v, 2) for v in self.box_xyxy],
            "box_area_ratio": round(self.box_area_ratio, 6),
            "mask_polygon": self.mask_polygon,
        }


class ModelStack:
    def __init__(self, det_model_path: Path, seg_model_path: Path | None = None) -> None:
        self.detector = YOLO(str(det_model_path))
        self.segmenter = YOLO(str(seg_model_path)) if seg_model_path else None
        self.class_names = self._normalize_names(self.detector.names)

    @staticmethod
    def _normalize_names(names: object) -> dict[int, str]:
        if isinstance(names, dict):
            return {int(k): str(v) for k, v in names.items()}
        if isinstance(names, list):
            return {idx: str(name) for idx, name in enumerate(names)}
        return {}

    def predict(
        self,
        frame_bgr: np.ndarray,
        confidence: float,
        iou: float,
        use_segmentation: bool,
    ) -> list[Detection]:
        active_model = self.segmenter if use_segmentation and self.segmenter is not None else self.detector
        result = active_model.predict(source=frame_bgr, conf=confidence, iou=iou, verbose=False)[0]

        boxes = result.boxes
        if boxes is None or len(boxes) == 0:
            return []

        masks_xy = []
        if use_segmentation and getattr(result, "masks", None) is not None and result.masks is not None:
            masks_xy = result.masks.xy

        height, width = frame_bgr.shape[:2]
        frame_area = float(max(width * height, 1))

        detections: list[Detection] = []
        for idx, box in enumerate(boxes):
            cls_id = int(box.cls.item())
            conf = float(box.conf.item())
            x1, y1, x2, y2 = [float(v) for v in box.xyxy[0].tolist()]

            area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
            area_ratio = area / frame_area

            polygon: list[list[float]] | None = None
            if masks_xy and idx < len(masks_xy):
                polygon = [[float(x), float(y)] for x, y in masks_xy[idx].tolist()]

            detections.append(
                Detection(
                    class_id=cls_id,
                    class_name=self.class_names.get(cls_id, f"class_{cls_id}"),
                    confidence=conf,
                    box_xyxy=[x1, y1, x2, y2],
                    box_area_ratio=area_ratio,
                    mask_polygon=polygon,
                )
            )

        return detections


def draw_detections(frame_bgr: np.ndarray, detections: list[dict[str, object]]) -> np.ndarray:
    output = frame_bgr.copy()

    for item in detections:
        x1, y1, x2, y2 = [int(v) for v in item["box_xyxy"]]
        color = (72, 219, 251)
        cv2.rectangle(output, (x1, y1), (x2, y2), color, 2)

    return output
