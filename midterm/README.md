# Midterm — Racing Course Challenge (5-Stage Autonomous Mission)

## Overview

The drone autonomously completes 5 consecutive tasks along a racing course. Each stage is triggered by a specific ArUco marker, and transitions are managed by a non-blocking state machine.

---

## Mission Stages

```
Takeoff
  ↓
[Stage 1]  Marker 1/2  — Left/right obstacle avoidance
             (descend → strafe → ascend)
  ↓
[Stage 2]  Marker 0    — Follow a hand-held marker around a chair
  ↓
[Stage 3]  Marker 3    — Approach and fly under a table
             (strafe right → move forward + rotate)
  ↓
[Stage 4]  Marker 4    — Approach, rise, and fly over a board
             (ascend → strafe-left + forward)
  ↓
[Stage 5]  Marker 5    — Align and land on the target spot
  ↓
Mission complete — auto exit
```

---

## Stage Details

### Stage 1 — Left/Right Avoidance
- Marker 1 (right-side obstacle): descend 1 s → strafe right + forward 3.5 s → ascend 1 s
- Marker 2 (left-side obstacle):  descend 1 s → strafe left  + forward 3.5 s → ascend 1 s

### Stage 2 — Hand Marker Following
Track Marker 0 (hand-held) with PID, maintaining z = 85 cm and controlling x / y / yaw.

### Stage 3 — Fly Under Table
Align to Marker 3 (z = 50 cm), then: strafe right 1 s → move forward + rotate 1.5 s.

### Stage 4 — Fly Over Board
Align to Marker 4 (z = 75 cm), then: stop 0.5 s → ascend 1.5 s → strafe-left + forward 3 s.

### Stage 5 — Land on Target
Align to Marker 5 (z = 50 cm), then: position-adjust 0.5 s → `drone.land()`.

---

## PID Control Error Definition

```python
error_x = tvec[x] − x_offset      # lateral centering
error_y = −(tvec[y] − y_offset)   # height alignment
error_z = tvec[z] − target_z      # standoff distance
```

Uses `DICT_6X6_250` (larger marker grids for more reliable detection).

---

## Key Files

| File | Description |
|------|-------------|
| [midterm.py](midterm.py) | Midterm mission main script |
| [midterm_ours.py](midterm_ours.py) | Team variant |
| [calibrate.xml](calibrate.xml) | Camera calibration parameters |

## Usage

```bash
python midterm/midterm.py
```

> Press `1` to take off and start the mission, `2` to land, `ESC` for emergency landing and exit.
