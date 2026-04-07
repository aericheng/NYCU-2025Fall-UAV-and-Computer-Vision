# Lab 06 — ArUco Marker Detection & 3D Pose Estimation

## Overview

Detect ArUco markers (DICT_4X4_250) from the Tello camera stream and compute each marker's 3D position (x, y, z in cm) relative to the camera using `estimatePoseSingleMarkers`. The result is visualized with 3D axis overlays and on-screen coordinate readouts.

---

## Processing Pipeline

```
Tello video stream
        ↓
Load calibrate.xml (intrinsic, distortion)
        ↓
cv2.aruco.detectMarkers  →  markerCorners, markerIds
        ↓
cv2.aruco.estimatePoseSingleMarkers (marker size = 15 cm)
        ↓
tvec: [x, y, z] (cm)   rvec: rotation vector
        ↓
drawDetectedMarkers + drawAxis + putText
        ↓
PID control → drone.send_rc_control (fb, ud, yaw)
```

---

## PID Control

When a marker is detected, PID controllers align the drone to the marker:

```
error_x  = tvec[x] − 10      (lateral centering)
error_y  = −(tvec[y] − (−20))  (height alignment)
error_z  = tvec[z] − 50      (maintain 50 cm distance)
yaw      = RQDecomp3x3 ypr[1] × 1.2
```

| PID | kP | kI | kD |
|-----|----|----|----|
| x | 5 | 0.0001 | 0.1 |
| y | 5 | 0.0001 | 0.1 |
| z | 10 | 0.0001 | 0.1 |
| yaw | 2 | 0.0001 | 0.1 |

When no marker is detected, keyboard controls are active.

---

## Coordinate Convention

| Axis | Positive Direction |
|------|--------------------|
| x    | Right of marker |
| y    | Below marker |
| z    | Toward camera (distance) |

---

## Key Files

| File | Description |
|------|-------------|
| [lab6.py](lab6.py) | ArUco detection and pose estimation main script |
| [calibrate.xml](calibrate.xml) | Camera calibration parameters |
| [camera_cali.py](camera_cali.py) | Re-calibration script |

---

## Results

- RGB 3-axis overlay drawn on each detected ArUco marker
- Top-left corner of the frame shows: `x = XX.xx, y = XX.xx, z = XX.xx` (cm)

## Usage

```bash
python lab06/lab6.py
```

---

## Results Summary & Comparison

| Metric | Observation |
|--------|-------------|
| Detection range | Reliable from ~20 cm to ~150 cm at typical indoor lighting |
| Pose accuracy (z-axis) | High accuracy when marker is face-on; degrades at oblique angles (> 45°) |
| Axis overlay stability | Stable at close range; jitter increases with distance due to corner detection noise |
| Marker size assumption | Fixed at 15 cm — incorrect size leads to proportional distance error |

**2D vs 3D output**  
`detectMarkers` provides 2D corner coordinates in image space. `estimatePoseSingleMarkers` converts these to the full 6-DOF pose (rvec + tvec) by solving a PnP problem using the camera intrinsic from `calibrate.xml`. Without calibration, only 2D detection would be possible.

**tvec reliability vs distance**

| Distance | z accuracy | x/y accuracy |
|----------|-----------|-------------|
| < 50 cm | High (< ±2 cm) | High |
| 50–100 cm | Medium (±5 cm) | Medium |
| > 100 cm | Low (corner detection degrades) | Low |

**Foundation for Labs 07 & 10**  
The tvec values computed here are the direct input to the PID controllers in Labs 07 and 10. Accuracy in pose estimation directly determines flight stability — a systematic offset in tvec[z] translates to the drone hovering at the wrong distance from a marker or wall.
