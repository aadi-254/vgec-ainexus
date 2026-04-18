from __future__ import annotations

import cv2
import numpy as np


def apply_clahe(frame_bgr: np.ndarray, clip_limit: float = 2.0, tile_grid: int = 8) -> np.ndarray:
    lab = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile_grid, tile_grid))
    l = clahe.apply(l)
    enhanced = cv2.merge((l, a, b))
    return cv2.cvtColor(enhanced, cv2.COLOR_LAB2BGR)


def gray_world_white_balance(frame_bgr: np.ndarray) -> np.ndarray:
    frame = frame_bgr.astype(np.float32)
    channel_means = frame.reshape(-1, 3).mean(axis=0)
    gray_mean = float(channel_means.mean())

    scale = gray_mean / (channel_means + 1e-6)
    balanced = frame * scale
    return np.clip(balanced, 0, 255).astype(np.uint8)


def dark_channel_prior_dehaze(
    frame_bgr: np.ndarray,
    omega: float = 0.95,
    min_transmission: float = 0.1,
    patch_size: int = 15,
) -> np.ndarray:
    image = frame_bgr.astype(np.float32) / 255.0
    dark = np.min(image, axis=2)

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (patch_size, patch_size))
    dark = cv2.erode(dark, kernel)

    top_k = max(1, int(dark.size * 0.001))
    flat_dark = dark.reshape(-1)
    flat_img = image.reshape(-1, 3)
    top_indices = np.argpartition(flat_dark, -top_k)[-top_k:]
    atmospheric_light = flat_img[top_indices].mean(axis=0)

    airlight = float(np.max(atmospheric_light))
    transmission = 1.0 - omega * (dark / (airlight + 1e-6))
    transmission = np.clip(transmission, min_transmission, 1.0)

    recovered = np.empty_like(image)
    for c in range(3):
        recovered[:, :, c] = (image[:, :, c] - atmospheric_light[c]) / transmission + atmospheric_light[c]

    return np.clip(recovered * 255.0, 0, 255).astype(np.uint8)


def preprocess_underwater_frame(frame_bgr: np.ndarray) -> np.ndarray:
    # Stage 1 pipeline: CLAHE -> Gray World White Balance -> Dark Channel Prior dehaze.
    frame = apply_clahe(frame_bgr)
    frame = gray_world_white_balance(frame)
    frame = dark_channel_prior_dehaze(frame)
    return frame
