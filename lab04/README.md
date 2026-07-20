# Lab 04 — Camera Calibration & Real-Time AR Projection

## Overview

Q1 calibrates a webcam using a chessboard pattern. Q2 uses the calibration result and perspective transform to project a live webcam feed onto a selected quadrilateral region of a static billboard image in real time.

---

## Q1 — Chessboard Camera Calibration

### Workflow
1. Run the program and hold a 9×6 chessboard in front of the webcam
2. Press `s` — saves the detected corner points for the current frame
3. Collect more than 4 sets, then press `k` — runs `cv2.calibrateCamera` and writes `camera_params.xml`
4. Press `q` / `ESC` to exit

### Calibration Output
- `intrinsic`: camera matrix (focal lengths fx, fy; principal point cx, cy)
- `distortion`: distortion coefficients (k1, k2, p1, p2, k3)

**Output file**: `camera_params.xml`  
**Code**: [q1.py](q1.py)

---

## Q2 — Real-Time AR Projection onto Billboard

### Workflow
1. Run the program; the `billboard.jpg` window appears
2. Click the four corners of the target region on the billboard (A→B→C→D, top-left clockwise)
3. The live webcam feed is projected into the selected quadrilateral
4. Press `r` to reset corner selection; `q` / `ESC` to exit

### Technical Details
- `cv2.getPerspectiveTransform` computes the homography H (webcam → billboard quad)
- **Inverse mapping**: all destination pixel coordinates inside the quad are pre-mapped to source coordinates once, then `cv2.remap` handles every frame efficiently
- Only the bounding box of the quad is remapped each frame (not the full image)

**Code**: [q2.py](q2.py)

---

## Results

| Task | Output |
|------|--------|
| Q1 | Chessboard corner overlay, reprojection error printed, `camera_params.xml` saved |
| Q2 | Live webcam frame projected into the clicked region on the billboard |

## Usage

```bash
python lab04/q1.py   # requires webcam
python lab04/q2.py   # requires webcam + billboard.jpg
```

---

## Results Summary & Comparison

| Task | Goal | Method | Key Result |
|------|------|--------|------------|
| Q1 Calibration | Estimate intrinsic + distortion | `cv2.calibrateCamera` with ≥5 chessboard captures | `camera_params.xml` with fx, fy, cx, cy, k1, k2, p1, p2, k3 |
| Q2 AR Projection | Map live webcam feed into billboard quad | Perspective transform + inverse remap | Real-time projection with correct perspective distortion |

**Q1 — Calibration Quality**  
Reprojection error (printed after pressing `k`) is the primary quality indicator. Values below 1.0 px are considered good; below 0.5 px is excellent. More diverse chessboard poses (tilted, rotated, near edges) reduce error and improve distortion coefficient accuracy.

**Q2 — Projection Approach: Forward vs Inverse Mapping**

| Approach | How it works | Artifact risk |
|----------|-------------|---------------|
| Forward mapping | Each source pixel → destination | Holes at destination pixels with no source |
| Inverse mapping (used) | Each destination pixel ← source | No holes; smooth result |

Inverse mapping is computed once (pre-mapped coordinates), then `cv2.remap` applies the same map every frame — this keeps the per-frame cost constant and low regardless of quad size.

**Q1 → Q2 Dependency**  
The `camera_params.xml` from Q1 is not actually required for Q2's perspective transform (which uses only the four clicked points). However, in higher-fidelity AR applications, the intrinsic matrix and distortion coefficients from Q1 would be used to undistort the source frame before projection, reducing warping artifacts near the frame edges.
