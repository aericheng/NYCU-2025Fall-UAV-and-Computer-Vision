# Lab 07 — ArUco-Based Obstacle Avoidance Flight

## Overview

The drone detects ArUco markers during flight and determines the side of the obstacle based on marker ID. It then executes a non-blocking left or right avoidance maneuver before resuming forward flight.

---

## Avoidance Logic

| Marker ID | Obstacle Type | Avoidance Action |
|-----------|---------------|-----------------|
| 5 | Right-side obstacle | Strafe right → move forward |
| 2 | Left-side obstacle  | Strafe left  → move forward |

### Non-Blocking State Machine

Avoidance is timed with `time.time()` instead of `time.sleep()`, keeping the main loop responsive:

```
avoid_phase 0: strafe ±60 for 1.0 s
avoid_phase 1: move forward at 40 for 1.5 s
done → avoid_mode = None  (resume PID tracking)
```

---

## PID Control (normal tracking)

When no obstacle is triggered, the drone aligns itself to the detected marker via PID:

```
error_x  = tvec[x] − 30      (left/right centering)
error_y  = −(tvec[y] − (−20))  (height alignment)
error_z  = tvec[z] − 50      (maintain 50 cm distance)
```

RC control sends: `send_rc_control(0, z_update, y_update, 0)`

| PID | kP | kI | kD |
|-----|----|----|----|
| y | 5 | 0.0001 | 0.1 |
| z | 10 | 0.0001 | 0.1 |

---

## Keyboard Controls

| Key | Action |
|-----|--------|
| `1` | Takeoff |
| `2` | Land |
| `3` | Emergency stop |
| `w/s/a/d` | Forward / Backward / Left / Right |
| `z/x` | Up / Down |
| `c/v` | Rotate CW / CCW |
| `ESC` | Land and exit |

---

## Key Files

| File | Description |
|------|-------------|
| [lab7.py](lab7.py) | Obstacle avoidance flight main script |
| [calibrate.xml](calibrate.xml) | Camera calibration parameters |

## Usage

```bash
python lab07/lab7.py
```

---

## Results Summary & Comparison

| Mode | Trigger | Behavior | Duration |
|------|---------|----------|----------|
| PID tracking | Marker detected, no obstacle ID | Align to marker (x/y/z/yaw) | Continuous |
| Avoidance (ID 5) | Right-side obstacle | Strafe right 60, then forward 40 | ~2.5 s |
| Avoidance (ID 2) | Left-side obstacle | Strafe left 60, then forward 40 | ~2.5 s |

**PID vs Fixed-Velocity Avoidance**

| Criterion | PID Tracking | Avoidance Maneuver |
|-----------|-------------|-------------------|
| Responsiveness | Continuous correction | Open-loop timed command |
| Precision | High (error-driven) | Low (no feedback during maneuver) |
| Use case | Steady-state alignment | Short burst to clear obstacle |

The avoidance maneuver is intentionally open-loop (no sensor feedback) because obstacle clearance only needs to move the drone far enough to pass — precise positioning is not required. PID resumes immediately after the timed sequence completes.

**Non-blocking implementation advantage**  
Using `time.time()` timestamps instead of `time.sleep()` keeps the main loop running at full frame rate during avoidance. This means the camera feed is continuously processed, allowing the drone to detect additional obstacles or fall back to PID if the marker is lost mid-maneuver.

**PID tuning notes**  
The z-axis (distance) uses kP = 10, which is twice that of x/y (kP = 5), reflecting that depth control requires faster response to avoid collision with the marker. The low kI (0.0001) across all axes prevents integral windup during slow, hovering corrections.
