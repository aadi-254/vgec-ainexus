from __future__ import annotations

import math
import uuid
from collections import defaultdict
from pathlib import Path

import cv2
from fastapi import FastAPI, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from ml.detector import ModelStack, draw_detections
from ml.preprocessing import preprocess_underwater_frame
from ml.severity import compute_severity_score, severity_band

BASE_DIR = Path(__file__).resolve().parent
RUNS_DIR = BASE_DIR / "runs"
ANALYSIS_DIR = RUNS_DIR / "analysis"
ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)

VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}
FRAME_DETAIL_LIMIT = 200

MODEL_CACHE: dict[tuple[str, str | None], ModelStack] = {}


def resolve_model_reference(model_ref: str, segmentation: bool = False) -> str:
    if model_ref and model_ref != "auto":
        candidate = Path(model_ref)
        if candidate.is_absolute() and candidate.exists():
            return str(candidate)

        local_path = (BASE_DIR / candidate).resolve()
        if local_path.exists():
            return str(local_path)

        return model_ref

    if segmentation:
        options = [
            BASE_DIR / "models" / "best-seg.pt",
            BASE_DIR / "runs" / "segment" / "underwater_waste_seg" / "weights" / "best.pt",
            Path("yolov8s-seg.pt"),
        ]
    else:
        options = [
            BASE_DIR / "models" / "best.pt",
            BASE_DIR / "runs" / "train" / "underwater_waste_gpu_30ep_fast_resume" / "weights" / "best.pt",
            BASE_DIR / "runs" / "train" / "underwater_waste_gpu_30ep_fast" / "weights" / "best.pt",
            BASE_DIR / "runs" / "train" / "underwater_waste_gpu_local" / "weights" / "best.pt",
            BASE_DIR / "runs" / "train" / "underwater_waste_gpu" / "weights" / "best.pt",
            BASE_DIR / "runs" / "train" / "underwater_waste" / "weights" / "best.pt",
            Path("yolov8s.pt"),
        ]

    for option in options:
        if option.is_absolute() and option.exists():
            return str(option)
        if not option.is_absolute() and str(option).startswith("yolov8"):
            return str(option)

    raise HTTPException(status_code=400, detail="No usable model found. Provide det_model or train a model first.")


def get_model_stack(det_model_ref: str, seg_model_ref: str | None) -> ModelStack:
    cache_key = (det_model_ref, seg_model_ref)
    if cache_key in MODEL_CACHE:
        return MODEL_CACHE[cache_key]

    model_stack = ModelStack(det_model_ref, seg_model_ref)
    MODEL_CACHE[cache_key] = model_stack
    return model_stack


def is_valid_video_name(filename: str) -> bool:
    extension = Path(filename).suffix.lower()
    return extension in VIDEO_EXTENSIONS

app = FastAPI(title="FastAPI WebSocket Backend")
app.mount("/runs", StaticFiles(directory=str(RUNS_DIR)), name="runs")

# Allow frontend dev server access during local development.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health_check() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/api/pipeline-info")
def pipeline_info() -> dict[str, object]:
    return {
        "stage_1": "CLAHE + Gray World White Balance + Dark Channel Prior dehazing",
        "stage_2": "YOLOv8 detector (yolov8s/yolov8m/custom)",
        "stage_3": "Optional YOLOv8 segmentation model",
        "stage_4": "severity = class_weight * confidence * box_area_ratio",
    }


@app.post("/api/analyze-video")
async def analyze_video(
    video: UploadFile = File(...),
    det_model: str = Form("auto"),
    seg_model: str = Form(""),
    confidence: float = Form(0.25),
    iou: float = Form(0.45),
    frame_stride: int = Form(8),
    max_frames: int = Form(360),
    apply_preprocessing: bool = Form(True),
    use_segmentation: bool = Form(True),
    write_annotated_video: bool = Form(True),
) -> dict[str, object]:
    if not video.filename:
        raise HTTPException(status_code=400, detail="Video filename is required")
    if not is_valid_video_name(video.filename):
        raise HTTPException(status_code=400, detail="Unsupported video format")
    if not 0.01 <= confidence <= 1.0:
        raise HTTPException(status_code=400, detail="confidence must be between 0.01 and 1.0")
    if not 0.01 <= iou <= 1.0:
        raise HTTPException(status_code=400, detail="iou must be between 0.01 and 1.0")
    if frame_stride < 1:
        raise HTTPException(status_code=400, detail="frame_stride must be >= 1")
    if max_frames < 1:
        raise HTTPException(status_code=400, detail="max_frames must be >= 1")

    job_id = uuid.uuid4().hex[:12]
    suffix = Path(video.filename).suffix.lower()
    input_path = ANALYSIS_DIR / f"{job_id}_input{suffix}"
    annotated_path = ANALYSIS_DIR / f"{job_id}_annotated.mp4"

    with input_path.open("wb") as file_buffer:
        while True:
            chunk = await video.read(1024 * 1024)
            if not chunk:
                break
            file_buffer.write(chunk)
    await video.close()

    det_model_ref = resolve_model_reference(det_model, segmentation=False)
    seg_model_ref: str | None = None
    if use_segmentation:
        seg_value = seg_model.strip() if seg_model else "auto"
        seg_model_ref = resolve_model_reference(seg_value, segmentation=True)

    model_stack = get_model_stack(det_model_ref, seg_model_ref)

    capture = cv2.VideoCapture(str(input_path))
    if not capture.isOpened():
        raise HTTPException(status_code=400, detail="Could not open uploaded video")

    source_fps = float(capture.get(cv2.CAP_PROP_FPS))
    fps = source_fps if source_fps > 1 and math.isfinite(source_fps) else 24.0

    frame_width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    frame_height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

    writer = None
    if write_annotated_video and frame_width > 0 and frame_height > 0:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(annotated_path), fourcc, fps, (frame_width, frame_height))
        if not writer.isOpened():
            writer = None

    analyzed_frames = 0
    frame_index = 0
    total_detections = 0
    severity_sum = 0.0
    max_severity = 0.0
    frame_results: list[dict[str, object]] = []

    class_summary_map: dict[str, dict[str, float]] = defaultdict(
        lambda: {"count": 0, "confidence_sum": 0.0, "max_severity": 0.0}
    )

    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break

            should_process = frame_index % frame_stride == 0 and analyzed_frames < max_frames
            frame_to_write = frame

            if should_process:
                analyzed_frames += 1
                model_input = preprocess_underwater_frame(frame) if apply_preprocessing else frame
                raw_detections = model_stack.predict(model_input, confidence, iou, use_segmentation)

                enriched_detections: list[dict[str, object]] = []
                for detection in raw_detections:
                    item = detection.to_dict()
                    score = compute_severity_score(
                        str(item["class_name"]),
                        float(item["confidence"]),
                        float(item["box_area_ratio"]),
                    )
                    band = severity_band(score)

                    item["severity_score"] = score
                    item["severity_band"] = band
                    enriched_detections.append(item)

                    class_stats = class_summary_map[str(item["class_name"])]
                    class_stats["count"] += 1
                    class_stats["confidence_sum"] += float(item["confidence"])
                    class_stats["max_severity"] = max(class_stats["max_severity"], score)

                    total_detections += 1
                    severity_sum += score
                    max_severity = max(max_severity, score)

                frame_to_write = draw_detections(frame, enriched_detections)

                if len(frame_results) < FRAME_DETAIL_LIMIT:
                    frame_results.append(
                        {
                            "frame_index": frame_index,
                            "timestamp_sec": round(frame_index / fps, 3),
                            "detections": enriched_detections,
                        }
                    )

            if writer is not None:
                writer.write(frame_to_write)

            frame_index += 1
            if analyzed_frames >= max_frames:
                break
    finally:
        capture.release()
        if writer is not None:
            writer.release()

    class_summary = []
    for class_name, class_stats in class_summary_map.items():
        count = int(class_stats["count"])
        avg_conf = (class_stats["confidence_sum"] / count) if count else 0.0
        class_summary.append(
            {
                "class_name": class_name,
                "count": count,
                "avg_confidence": round(avg_conf, 4),
                "max_severity": round(float(class_stats["max_severity"]), 2),
            }
        )

    class_summary.sort(key=lambda item: item["max_severity"], reverse=True)

    avg_severity = (severity_sum / total_detections) if total_detections else 0.0

    response = {
        "job_id": job_id,
        "det_model": det_model_ref,
        "seg_model": seg_model_ref,
        "summary": {
            "frames_read": frame_index,
            "frames_analyzed": analyzed_frames,
            "total_detections": total_detections,
            "avg_severity": round(avg_severity, 2),
            "max_severity": round(max_severity, 2),
        },
        "class_summary": class_summary,
        "frames": frame_results,
        "annotated_video_url": f"/runs/analysis/{annotated_path.name}" if annotated_path.exists() else None,
    }
    return response


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket) -> None:
    await websocket.accept()
    await websocket.send_text("Connected to FastAPI WebSocket server.")

    try:
        while True:
            incoming = await websocket.receive_text()
            await websocket.send_text(f"Echo: {incoming}")
    except WebSocketDisconnect:
        return
