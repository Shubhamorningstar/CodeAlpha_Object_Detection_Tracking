# Real-Time Object Detection & Tracking System

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue?logo=python&logoColor=white)](https://www.python.org/)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.8%2B-green?logo=opencv)](https://opencv.org/)
[![YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-orange)](https://github.com/ultralytics/ultralytics)
[![License](https://img.shields.io/badge/License-Educational-lightgrey)](LICENSE)

A production-quality computer vision application that **detects**, **tracks**, and **counts** objects in real time from a live webcam feed — built with **YOLOv8**, **OpenCV**, and **NumPy**.

> Built as an AI/Computer Vision portfolio project demonstrating modular architecture, clean code practices, and real-time ML inference.

---

## Demo

```
┌──────────────────────────────────────────────────────────────────────┐
│  YOLOv8  Object Detection & Tracking          FPS: 28.4  Active: 3 │
│  [yolov8n.pt]                                        Total: 7        │
├──────────────────────────────────────────────────────────────────────┤
│                                                                      │
│    ┌─────────────────┐                                               │
│    │ ID:1 person 92% │  ← Bounding box + label + confidence         │
│    │                 │                                               │
│    └─────────────────┘                                               │
│              ┌──────────────────┐                                    │
│              │ ID:2 car 85%     │                                    │
│              └──────────────────┘                                    │
│                                                                      │
├──────────────────────────────────────────────────────────────────────┤
│  Press  Q  or  ESC  to quit                              ● LIVE     │
└──────────────────────────────────────────────────────────────────────┘
```

---

## Features

| Feature | Description |
|---|---|
| **Real-Time Detection** | YOLOv8 pretrained on 80 COCO classes |
| **Object Tracking** | Persistent IDs via IoU-based multi-object tracking |
| **Live HUD** | FPS counter, active object count, total tracked count |
| **Professional UI** | Header panel, footer bar, color-coded bounding boxes |
| **Configurable** | YAML config + CLI overrides — no code changes needed |
| **Structured Logging** | Console + rotating file logs (`logs/app.log`) |
| **Error Handling** | Custom exceptions for camera, model, and config failures |
| **Cross-Platform** | macOS, Windows, Linux with auto device detection (CPU/CUDA/MPS) |

---

## Architecture

```
Webcam (camera.py)
    │
    ▼
YOLOv8 Detector (detector.py)     ──►  List[Detection]
    │
    ▼
IoU Tracker (tracker.py)          ──►  List[TrackedObject]
    │
    ▼
Visualizer (visualizer.py)        ──►  Annotated Frame + HUD
    │
    ▼
OpenCV Window
```

### Project Structure

```
Object_Detection_Tracking/
│
├── config/
│   └── settings.yaml          # All tunable parameters (YAML)
│
├── src/
│   ├── __init__.py
│   ├── app.py                 # Application orchestrator
│   ├── config.py              # Typed config loader & validation
│   ├── detector.py            # YOLOv8 detection module
│   ├── tracker.py             # IoU multi-object tracker
│   ├── camera.py              # Webcam capture with error handling
│   ├── visualizer.py          # HUD & bounding box rendering
│   ├── exceptions.py          # Custom exception hierarchy
│   └── utils/
│       ├── fps.py             # Rolling-window FPS counter
│       └── logger.py          # Structured logging setup
│
├── logs/                      # Runtime logs (gitignored)
├── main.py                    # CLI entry point
├── requirements.txt
├── .gitignore
└── README.md
```

---

## How It Works

### YOLOv8 Detection

**YOLO** (You Only Look Once) performs object detection in a single neural network pass — no region proposals, no multi-stage pipeline.

```
Frame (1280×720)  →  YOLOv8 Backbone  →  Detection Head  →  Boxes + Classes + Scores
```

- **Model**: `yolov8n.pt` (nano) — 6 MB, optimized for real-time CPU inference
- **Classes**: 80 COCO categories (person, car, dog, laptop, …)
- **Threshold**: Detections below 50% confidence are discarded

### IoU-Based Tracking

Detection alone answers *what* is in a frame. Tracking answers *which* object is which over time.

```
Frame N:  Detections ──┐
                       ├── IoU Matrix ──► Greedy Match ──► Update / Create / Prune Tracks
Existing: Tracks     ──┘
```

| Step | Action |
|---|---|
| 1 | Compute IoU between every track box and every new detection |
| 2 | Greedily match highest-IoU pairs above threshold (0.3) |
| 3 | Update matched tracks; assign new IDs to unmatched detections |
| 4 | Remove tracks missing for 30+ consecutive frames |

---

## Installation

### Prerequisites

- **Python 3.8+**
- **Webcam** (built-in or USB)
- **macOS / Windows / Linux**

### Setup

```bash
# 1. Clone the repository
git clone https://github.com/yourusername/Object_Detection_Tracking.git
cd Object_Detection_Tracking

# 2. Create and activate a virtual environment
python3 -m venv venv
source venv/bin/activate        # macOS / Linux
# venv\Scripts\activate         # Windows

# 3. Install dependencies
pip install -r requirements.txt
```

> On first run, YOLOv8 automatically downloads `yolov8n.pt` (~6 MB).

---

## Usage

### Basic

```bash
python main.py
```

### CLI Options

```bash
python main.py --help

python main.py --camera 1                          # Use second webcam
python main.py --model yolov8s.pt                 # Larger, more accurate model
python main.py --confidence 0.4                    # Lower = more detections
python main.py --log-level DEBUG                  # Verbose logging
python main.py --config config/settings.yaml      # Custom config file
```

### Keyboard Controls

| Key | Action |
|---|---|
| `Q` / `q` | Quit |
| `ESC` | Quit |

### Configuration File

Edit `config/settings.yaml` to tune behavior without touching source code:

```yaml
detection:
  model_path: "yolov8n.pt"
  confidence_threshold: 0.5
  inference_size: 640          # Lower = faster

tracking:
  iou_threshold: 0.3
  max_disappeared: 30

camera:
  index: 0
  width: 1280
  height: 720
```

---

## Sample Output

### Terminal / Log

```
2026-06-09 15:30:01 | INFO     | object_detection.app | ==============================================================
2026-06-09 15:30:01 | INFO     | object_detection.app |   Real-Time Object Detection and Tracking System  v1.0.0
2026-06-09 15:30:01 | INFO     | object_detection.app | ==============================================================
2026-06-09 15:30:02 | INFO     | object_detection.detector | Loading YOLOv8 model 'yolov8n.pt' on device 'mps'
2026-06-09 15:30:03 | INFO     | object_detection.detector | Model loaded successfully (inference_size=640)
2026-06-09 15:30:03 | INFO     | object_detection.camera | Opening webcam at index 0
2026-06-09 15:30:03 | INFO     | object_detection.camera | Webcam resolution: 1280x720
2026-06-09 15:30:03 | INFO     | object_detection.camera | Webcam ready
2026-06-09 15:30:03 | INFO     | object_detection.app | Pipeline running — press Q or ESC to quit
```

### Expected Performance

| Hardware | Model | Approximate FPS |
|---|---|---|
| Apple M-series (MPS) | yolov8n.pt | 25–40 FPS |
| NVIDIA GPU (CUDA) | yolov8n.pt | 60+ FPS |
| Modern CPU | yolov8n.pt | 15–25 FPS |
| Modern CPU | yolov8s.pt | 10–18 FPS |

---

## Troubleshooting

| Issue | Solution |
|---|---|
| `Cannot open webcam` | Grant camera permission; close Zoom/Teams/Chrome |
| Low FPS | Use `yolov8n.pt`; lower `inference_size` to 480 in config |
| No detections | Lower `confidence_threshold` to 0.3 |
| IDs switching between objects | Increase `iou_threshold` to 0.4–0.5 |
| Model download fails | Download `yolov8n.pt` manually from [Ultralytics](https://github.com/ultralytics/assets/releases) |
| `ModuleNotFoundError: src` | Run `python main.py` from the project root directory |

---

## Tech Stack

| Technology | Role |
|---|---|
| **Python 3.8+** | Core language |
| **Ultralytics YOLOv8** | Deep learning object detection |
| **OpenCV** | Webcam I/O, rendering, display |
| **NumPy** | Vectorized IoU computation |
| **PyYAML** | Configuration management |

---

## Design Decisions

| Decision | Rationale |
|---|---|
| **Modular `src/` package** | Separation of concerns; each module has a single responsibility |
| **YAML configuration** | Non-developers can tune parameters without code changes |
| **Frozen dataclasses for config** | Immutable, type-safe settings with IDE autocomplete |
| **Custom exception hierarchy** | Clear error categories for debugging and user feedback |
| **Vectorized IoU** | NumPy broadcasting replaces nested Python loops for speed |
| **Cached class colors** | Avoids `np.random.seed` side effects on every draw call |
| **Context-managed camera** | Guaranteed resource cleanup via `with` statement |

---

## Future Enhancements

- [ ] Video file input (`--source video.mp4`)
- [ ] Annotated output recording
- [ ] ByteTrack / BoT-SORT integration via Ultralytics
- [ ] REST API endpoint for frame upload
- [ ] Class filtering (detect only specific COCO classes)

---

## License

Educational and portfolio use. YOLOv8 is licensed under [AGPL-3.0](https://github.com/ultralytics/ultralytics/blob/main/LICENSE).

---

## Author

Built as an **AI Computer Vision internship portfolio project**.

**Skills demonstrated**: Real-time ML inference · Object tracking · Modular Python architecture · OpenCV · Configuration management · Production logging · Error handling
