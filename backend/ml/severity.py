from __future__ import annotations

from collections.abc import Mapping

CLASS_WEIGHTS: Mapping[str, float] = {
    "net": 3.0,
    "pbag": 3.0,
    "plastic": 2.8,
    "pbottle": 2.4,
    "gbottle": 2.2,
    "electronics": 2.6,
    "cellphone": 2.1,
    "tire": 2.5,
    "metal": 1.9,
    "can": 1.6,
    "misc": 1.7,
    "rod": 1.7,
    "Mask": 1.4,
    "glove": 1.2,
    "sunglasses": 1.1,
}


def compute_severity_score(class_name: str, confidence: float, box_area_ratio: float) -> float:
    weight = float(CLASS_WEIGHTS.get(class_name, 1.0))
    raw = weight * max(0.0, confidence) * max(0.0, box_area_ratio)
    scaled = raw * 20.0
    return round(min(10.0, max(1.0, scaled)), 2)


def severity_band(score: float) -> str:
    if score >= 8.0:
        return "critical"
    if score >= 6.0:
        return "high"
    if score >= 3.5:
        return "medium"
    return "low"
