# Lab 10 — Wall-Line Following Flight (Trapezoid Path)

## Overview

The drone aligns itself to a starting ArUco marker, then follows tape lines on a wall through a 5-phase trapezoid trajectory, and finally returns to the starting marker for an automatic landing.

---

## State Machine

```
STATE_IDLE
    ↓  press '1' (takeoff)
STATE_SEARCH_ARUCO
    Two-stage alignment to Marker #6:
      Stage 1: align XY at 60 cm standoff distance
      Stage 2: approach to 20 cm target distance
    ↓  alignment confirmed
STATE_TRACK_LINE
    ├─ Phase 0: fly RIGHT  → wait for DIAGONAL line
    ├─ Phase 1: fly UP-LEFT → wait for HORIZONTAL line
    ├─ Phase 2: fly LEFT   → wait for VERTICAL line
    ├─ Phase 3: fly DOWN   → wait for HORIZONTAL line
    └─ Phase 4: fly RIGHT  → search for landing ArUco marker
    ↓  marker confirmed for 10 consecutive frames
STATE_LAND  →  drone.land()
```

---

## Line Detection

Combines HSV color filtering (blue tape) and grayscale thresholding (black tape):

```python
mask = cv2.bitwise_or(mask_hsv, mask_gray)
```

`cv2.fitLine` extracts the dominant direction vector from the largest valid contour. Line type is classified by angle:

| Angle Range | Line Type |
|-------------|-----------|
| < 20°       | HORIZONTAL |
| 30°–60°     | DIAGONAL   |
| > 70°       | VERTICAL   |

Contours with aspect ratio < 2.5 (near-square shapes like ArUco markers) are excluded.

---

## PID Parameters (tuned from flight tests)

```
x_pid:   kP=0.75, kI=0.0001, kD=0.8
y_pid:   kP=0.72, kI=0.0036, kD=0.2
z_pid:   kP=0.8,  kI=0.0005, kD=0.2
yaw_pid: kP=0.8,  kI=0.0001, kD=0.15
```

Flight speed: 12 (RC units). A 15-second timeout forces phase transitions if the drone gets stuck.

---

## Key Files

| File | Description |
|------|-------------|
| [lab10.py](lab10.py) | Main script (trapezoid line following) |
| [lab10_v2.py](lab10_v2.py) | Improved version |
| [lab10_stair.py](lab10_stair.py) | Staircase path variant |
| [calibrate.xml](calibrate.xml) | Camera calibration parameters |

## Usage

```bash
python lab10/lab10.py
```

---

## Results Summary & Comparison

**State Machine Phase Progression**

| Phase | Direction | Termination Condition | Timeout |
|-------|-----------|-----------------------|---------|
| 0 | RIGHT | DIAGONAL line detected | 15 s |
| 1 | UP-LEFT | HORIZONTAL line detected | 15 s |
| 2 | LEFT | VERTICAL line detected | 15 s |
| 3 | DOWN | HORIZONTAL line detected | 15 s |
| 4 | RIGHT | Landing ArUco marker confirmed (10 frames) | 15 s |

**Line Detection — HSV vs Grayscale**

| Method | Target | Condition |
|--------|--------|-----------|
| HSV mask | Blue tape | H in range, S > threshold |
| Grayscale threshold | Black tape | Intensity < threshold |
| Combined (`bitwise_or`) | Either tape | Robust to tape color variation |

Using both masks in OR makes the detector resilient to tape color differences across environments without retuning parameters.

**PID Parameter Comparison vs Lab 07**

| Axis | Lab 07 kP | Lab 10 kP | Reason for change |
|------|-----------|-----------|------------------|
| x | 5 | 0.75 | Slower correction needed for line-follow stability |
| y | 5 | 0.72 | Height correction must be gradual to avoid oscillation |
| z | 10 | 0.8 | Distance target is wall-relative, not marker-relative |
| yaw | 2 | 0.8 | Stronger yaw correction required to align with line angle |

Lab 10 uses significantly lower kP values because the drone must track a moving geometric target (line angle) rather than a fixed point. Aggressive gains cause oscillation when the line angle changes continuously.

**lab10.py vs lab10_v2.py vs lab10_stair.py**

| File | Path | Key difference |
|------|------|---------------|
| `lab10.py` | Trapezoid | Baseline implementation |
| `lab10_v2.py` | Trapezoid | Improved PID tuning and phase robustness |
| `lab10_stair.py` | Staircase | Different phase sequence for staircase wall pattern |
