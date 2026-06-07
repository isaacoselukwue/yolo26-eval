# YOLO26 · ONNX Inference API

> **Stop deploying 2 GB PyTorch containers in production.**
> This project strips the training framework away entirely, exports the computation graph to ONNX, and serves it via a lightweight FastAPI backend — bringing the container footprint from **~2.2 GB down to ~350 MB**.

---

## Why This Exists

Most computer-vision tutorials ship a `torch`-laden container straight to production. That approach drags in CUDA stubs, Autograd, the JIT compiler, and hundreds of megabytes of symbols your inference path never touches. It is wasteful, slow to cold-start, and needlessly expensive on CPU-only hosts.

This project demonstrates the production-grade alternative:

1. **Train** with the full Ultralytics/PyTorch stack on a development machine.
2. **Export** the finalised graph to ONNX (`train.py`).
3. **Serve** exclusively via ONNX Runtime + FastAPI — zero PyTorch at runtime.

---

## Architecture

```
┌─────────────────────────────────────────────────────────┐
│                   Development Machine                   │
│                                                         │
│   ultralytics + torch  ──►  train.py  ──►  yolo26n.onnx│
└─────────────────────────────┬───────────────────────────┘
                              │  export
                              ▼
┌─────────────────────────────────────────────────────────┐
│               Production Container (~350 MB)            │
│                                                         │
│   FastAPI  ◄──►  ONNX Runtime (CPU)  ◄──  yolo26n.onnx │
│      │                                                  │
│      └──►  index.html  (frontend dashboard)             │
└─────────────────────────────────────────────────────────┘
```

### ONNX vs. PyTorch — at a Glance

| Concern | PyTorch Runtime | ONNX Runtime |
|---|---|---|
| Container size | ~2.2 GB | **~350 MB** |
| Cold-start time | 8–12 s | **< 2 s** |
| Runtime dependencies | `torch`, CUDA stubs, `ultralytics` | `onnxruntime` only |
| CPU inference speed | Baseline | **10–40 % faster** (graph optimisations) |

---

## The NMS-Free YOLO26 Approach

YOLO26 introduces a **built-in NMS-free detection head**. Traditional YOLO variants require a separate Non-Maximum Suppression post-processing step — typically implemented in PyTorch or as a hand-written CUDA kernel. YOLO26 folds this logic directly into the network graph via a learned one-to-one assignment strategy, meaning:

- The ONNX export is **fully self-contained** — no external NMS code required.
- Inference is a single `session.run()` call with no post-processing overhead.
- Latency is more predictable, with no variable-cost suppression pass.

---

## Tech Stack

| Layer | Technology | Role |
|---|---|---|
| Model | YOLO26-nano (ONNX) | Object detection backbone |
| Runtime | ONNX Runtime 1.22+ | Graph execution on CPU |
| Backend | FastAPI + Uvicorn | Async HTTP API |
| Image I/O | OpenCV-headless | Decode / resize (no system GL libs) |
| Frontend | Vanilla HTML + Tailwind CSS + Phosphor Icons | Interactive inference dashboard |
| Container | Docker (python:3.11-slim) | Reproducible, minimal deployment |
| Hosting | Render | Free-tier Docker web service |

---

## Evaluation

Below is a sample inference result produced by the deployed ONNX model — 13 objects detected in **~96 ms** on CPU:

![YOLO26 evaluation result — street scene with detected persons and bicycles](eval/image.png)

---

## Project Structure

```
yolo26-onnx/
├── models/
│   └── yolo26n.onnx            # Exported ONNX graph (generated via train.py)
├── eval/
│   └── image.png               # Sample evaluation output
├── train.py                    # Fine-tune + export script  (dev only — not in container)
├── app.py                      # FastAPI inference application
├── index.html                  # Interactive frontend dashboard
├── requirements.txt            # Lightweight prod dependencies  (no PyTorch!)
├── Dockerfile                  # Optimised slim-image build
├── .dockerignore               # Keeps training artefacts out of the build context
└── .gitignore                  # Excludes datasets, runs, and .pt files
```

---

## Running Locally

### Prerequisites

- Python 3.10+
- The exported model at `models/yolo26n.onnx` (generate it via `train.py` if missing)

### Option A — Bare Python

```bash
# Create a virtual environment
python -m venv .venv && source .venv/bin/activate   # Linux / macOS
python -m venv .venv && .venv\Scripts\activate       # Windows

# Install production dependencies only
pip install -r requirements.txt

# Launch the API
uvicorn app:app --host 0.0.0.0 --port 8000 --reload
```

Open [http://localhost:8000](http://localhost:8000) in your browser.

### Option B — Docker

```bash
docker build -t yolo26-onnx .
docker run -p 8000:8000 yolo26-onnx
```

---

## Generating the ONNX Model

> **Note:** This step requires the full training stack (`torch`, `ultralytics`). It is intentionally kept **outside** the production container.

```bash
pip install ultralytics
python train.py
```

This fine-tunes `yolo26n.pt` on COCO128 for 3 epochs and writes the exported graph to `models/yolo26n.onnx`.

---

## Deploying to Render

See the deployment walkthrough in the repository for step-by-step Render configuration. In short:

1. Push this repository to GitHub.
2. Create a new **Web Service** on [Render](https://render.com).
3. Connect the GitHub repo, select **Docker** as the runtime.
4. Render automatically detects the `Dockerfile` — no build command required.
5. The container respects `$PORT` injection, so no manual port configuration is needed.

---

## Licence

This project is released for educational purposes.