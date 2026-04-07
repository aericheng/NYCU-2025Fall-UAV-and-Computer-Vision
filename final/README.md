# Final — Integrated Autonomous Mission

## Overview

Integrates YOLOv7 object detection, ArUco marker pose estimation, face detection, and PID control into a comprehensive multi-stage autonomous flight system.

---

## System Architecture

```
Tello video stream
    ├─ ArUco Marker Detection  (DICT_4X4_250)
    │       └─ PID control: x / y / z / yaw
    ├─ YOLOv7 Object Detection  (best.pt, custom-trained)
    │       └─ Detect and localize target objects (dolls / custom classes)
    └─ Haar Cascade Face Detection
            └─ Face distance estimation (focal-length method)
```

---

## Core Modules

### YOLOv7 Inference
Uses a custom-trained `best.pt` at 640×640 input resolution:
```python
model = attempt_load("best.pt", map_location=device)
pred = non_max_suppression_kpt(model(tensor)[0], conf_thres=0.6, iou_thres=0.45)
```
GPU half-precision (`model.half()`) is used when CUDA is available.

### Face Distance Estimation
Focal-length method (no solvePnP required):
```
distance = (known_face_width_cm × focal_length) / pixel_width
```
Default target distance: 70 cm.

### ArUco PID Control

| PID | kP | kI | kD |
|-----|----|----|----|
| x (lateral)  | 0.7 | 0.0001 | 0.1 |
| y (vertical) | 0.8 | 0.0001 | 0.1 |
| z (distance) | 0.6 | 0.0001 | 0.1 |
| yaw          | 0.7 | 0.0001 | 0.1 |

Default standoff distance: z = 60 cm.

---

## Key Files

| File | Description |
|------|-------------|
| [final.py](final.py) | Final mission main script |
| [best.pt](best.pt) | YOLOv7 custom-trained model weights |
| [calibrate.xml](calibrate.xml) | Camera calibration parameters |
| [camera_cali.py](camera_cali.py) | Re-calibration script |
| [models/](models/) | YOLOv7 model definitions (experimental.py, yolo.py, etc.) |
| [utils/](utils/) | YOLOv7 utilities (letterbox, NMS, datasets, etc.) |
| [pyimagesearch/pid.py](pyimagesearch/pid.py) | PID controller |

---

## Dependencies

```bash
pip install djitellopy opencv-python numpy torch torchvision
```

## Usage

```bash
python final/final.py
```

> Press `1` to take off, `2` to land, `ESC` for emergency landing and exit.  
> CUDA is used automatically when available; falls back to CPU float inference otherwise.
