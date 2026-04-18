# Underwater Waste Detection Pipeline

## What We Built

This project is an end-to-end underwater waste analysis system with:

- Backend API using FastAPI 
- Frontend dashboard using React + Vite + Canvas API
- 4-stage computer vision pipeline:
  - Stage 1: CLAHE + Gray World white balance + Dark Channel Prior dehazing
  - Stage 2: YOLOv8 object detection
  - Stage 3: Severity scoring based on class weight, confidence, and box area
- Dataset merge and preprocessing tooling
- YOLOv8 GPU training script for quick and full runs

## How We Built It

### 1) Backend and Frontend Setup

- Backend service implemented in `backend/main.py`
- Frontend app implemented in `frontend/src/App.jsx`
- Local dev workflow:
  - Backend: Uvicorn on port 8000
  - Frontend: Vite dev server (usually 5173, sometimes 5174 if 5173 is occupied)

### 2) Dataset Engineering

- Script `backend/merge_common_datasets.py` merges outer and inner datasets by common class names.
- It keeps only valid image-label pairs, remaps class IDs, and can dedupe samples by content hash.
- Output dataset is written to `backend/dataset/merged_common` with a generated `data.yaml`.

### 3) Dataset Preprocessing

- Script `backend/preprocess_dataset.py` applies Stage 1 preprocessing to dataset images.
- Labels are copied unchanged.
- Output dataset is written to `backend/dataset/merged_common_preprocessed`.

### 4) Model Training

- Script `backend/train_yolov8.py` trains YOLOv8 using Ultralytics.
- Supports both quick time-limited runs and normal multi-epoch runs.
- Latest completed run artifacts are under:
  - `backend/runs/train/underwater_waste_gpu_30ep_fast_resume`
  - best weights: `backend/runs/train/underwater_waste_gpu_30ep_fast_resume/weights/best.pt`

### 5) Inference and Output

- `POST /api/analyze-video` accepts video and model parameters.
- Frontend currently hides annotated video from UI, but backend still saves it.
- Annotated outputs are saved in `backend/runs/analysis`.
- Current drawing mode is box-only (no class names, no mask color overlays).

### 6) Presentation Assets

- Script `backend/make_presentation_graph.py` generates a clean metrics chart from real run data.
- Output graph:
  - `backend/runs/train/underwater_waste_gpu_30ep_fast_resume/presentation_metrics_real.png`

## Project Structure

```text
New folder/
  backend/
    main.py
    requirements.txt
    train_yolov8.py
    merge_common_datasets.py
    preprocess_dataset.py
    make_presentation_graph.py
    ml/
      preprocessing.py
      detector.py
      severity.py
    dataset/
    runs/
  frontend/
    src/
      App.jsx
    package.json
```

## Prerequisites

- Windows
- Python 3.10+
- Node.js + npm
- NVIDIA GPU (optional but recommended for training)

## Install

From project root:

```powershell
# Backend dependencies (uses existing venv)
Set-Location "c:\Users\adity\Desktop\New folder\backend"
& "c:\Users\adity\Desktop\New folder\venv\Scripts\python.exe" -m pip install -r requirements.txt

# Frontend dependencies
Set-Location "c:\Users\adity\Desktop\New folder\frontend"
npm install
```

## Run Locally

Open two terminals.

### Terminal 1 - Backend

```powershell
Set-Location "c:\Users\adity\Desktop\New folder\backend"
& "c:\Users\adity\Desktop\New folder\venv\Scripts\python.exe" -m uvicorn main:app --host 127.0.0.1 --port 8000 --reload
```

### Terminal 2 - Frontend

```powershell
Set-Location "c:\Users\adity\Desktop\New folder\frontend"
npm run dev
```

URLs:

- Backend health: `http://127.0.0.1:8000/health`
- Frontend: `http://localhost:5173` (or Vite fallback port shown in terminal)

## API Quick Reference

Endpoint: `POST /api/analyze-video`

Main form fields:

- `video` (required)
- `det_model` (default: `auto`)
- `seg_model` (default: `""`, auto when segmentation enabled)
- `confidence` (default: `0.25`)
- `iou` (default: `0.45`)
- `frame_stride` (default: `8`)
- `max_frames` (default: `360`)
- `apply_preprocessing` (default: `true`)
- `use_segmentation` (default: `true`)
- `write_annotated_video` (default: `true`)

## Dataset Commands

### Merge by common classes

```powershell
Set-Location "c:\Users\adity\Desktop\New folder\backend"
& "c:\Users\adity\Desktop\New folder\venv\Scripts\python.exe" merge_common_datasets.py --outer "dataset" --inner "dataset/New folder" --output "dataset/merged_common" --overwrite
```

### Preprocess merged dataset

```powershell
Set-Location "c:\Users\adity\Desktop\New folder\backend"
& "c:\Users\adity\Desktop\New folder\venv\Scripts\python.exe" preprocess_dataset.py --input "dataset/merged_common" --output "dataset/merged_common_preprocessed" --overwrite
```

## Training Commands

### Quick GPU run (time-limited)

```powershell
Set-Location "c:\Users\adity\Desktop\New folder\backend"
& "c:\Users\adity\Desktop\New folder\venv\Scripts\python.exe" train_yolov8.py --data "dataset/merged_common_preprocessed/data.yaml" --model "yolov8s.pt" --epochs 30 --imgsz 512 --batch 16 --workers 0 --cache disk --cos-lr --time-hours 0.24 --patience 15 --close-mosaic 0 --device 0 --project "runs/train" --name "underwater_waste_gpu_30ep"
```

### Full 30 epoch run (no strict time cap)

Use the same command but remove `--time-hours` or set a larger value.

## Output Locations

- Annotated analyzed videos: `backend/runs/analysis`
- Training runs: `backend/runs/train`
- Latest best checkpoint:
  - `backend/runs/train/underwater_waste_gpu_30ep_fast_resume/weights/best.pt`
- Presentation graph:
  - `backend/runs/train/underwater_waste_gpu_30ep_fast_resume/presentation_metrics_real.png`

## Notes

- Backend auto model resolution currently prioritizes latest trained checkpoints first.
- Frontend does not display annotated output card, but annotated videos are still saved by backend.
- Detection rendering on annotated video is currently box-only.
