# Lab 05 — Tello Drone Connection & Camera Calibration

## Overview

First hands-on session with the DJI Tello drone. The drone's onboard camera stream is used to perform chessboard camera calibration, producing `calibrate.xml` for use in all subsequent labs.

---

## System Architecture

```
cv2.VideoCapture(0) (webcam)
         ↓
Chessboard corner detection (9×6)
         ↓
cv2.calibrateCamera
         ↓
    calibrate.xml
```

---

## Calibration Workflow

1. `cv2.VideoCapture(0)` to open the webcam stream
2. Capture frames; detect the 9×6 chessboard inner corners with `cv2.findChessboardCorners`
3. Refine detected corners with `cornerSubPix` for sub-pixel accuracy
4. Collect ≥ 10 valid sets, then run `cv2.calibrateCamera`
5. Save `intrinsic` and `distortion` to `calibrate.xml`

---

## Key Files

| File | Description |
|------|-------------|
| [Tello_Video/Tello_Video/lab5.py](Tello_Video/Tello_Video/lab5.py) | Calibration main script |
| [calibrate.xml](calibrate.xml) | Calibration result (used by later labs) |
| [Tello_Video/Tello_Video/pyimagesearch/pid.py](Tello_Video/Tello_Video/pyimagesearch/pid.py) | PID controller (same implementation reused across later labs) |

---

## Dependencies

```bash
pip install djitellopy opencv-python numpy
```

## Usage

```bash
python lab05/Tello_Video/Tello_Video/lab5.py
```

---

## Results Summary & Comparison

| Aspect | Lab 04 | Lab 05 |
|--------|--------|--------|
| Camera | USB webcam | Webcam (`cv2.VideoCapture(0)`) |
| Chessboard pattern | 9×6 | 9×6 |
| Minimum captures | > 4 | ≥ 10 |
| Sub-pixel refinement | `cornerSubPix` | `cornerSubPix` |
| Calibration output | `camera_params.xml` | `calibrate.xml` |
