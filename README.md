# NYCU 2025 — UAV Visual Control Course

This course uses the DJI Tello drone as an experimental platform. It starts from fundamental image processing algorithms, progressively covers computer vision techniques, camera calibration, ArUco marker pose estimation, and PID control, and culminates in autonomous flight systems capable of completing complex multi-stage missions.

---

## Course Structure

| Module | Topic | Key Technologies |
|--------|-------|-----------------|
| [Lab 01](lab01/) | Basic Image Processing | Color filtering, bilinear interpolation, Sobel edge detection |
| [Lab 02](lab02/) | Histogram Processing | Histogram equalization, Otsu's thresholding |
| [Lab 03](lab03/) | Connected Component Analysis | Two-pass CCL, background subtraction for vehicle detection |
| [Lab 04](lab04/) | Camera Calibration & AR | Chessboard calibration, perspective transform live projection |
| [Lab 05](lab05/) | Tello Connection & Calibration | djitellopy, H.264 stream, camera calibration on drone |
| [Lab 06](lab06/) | ArUco Pose Estimation | ArUco marker detection, solvePnP, 3D coordinate display |
| [Lab 07](lab07/) | ArUco-based Obstacle Avoidance | PID control, non-blocking obstacle avoidance state machine |
| [Lab 08](lab08/) | Person & Face Detection | HOG pedestrian detector, Haar face detector, PnP distance estimation |
| [Lab 09](lab09/) | YOLOv7 Object Detection | Custom model training, real-time inference on video |
| [Lab 10](lab10/) | Wall-Line Following Flight | HSV color filtering, contour analysis, trapezoid-path state machine |
| [Midterm](midterm/) | Midterm Racing Course | 5-stage autonomous mission: avoidance + traversal + tracking + landing |
| [Final](final/) | Final Integrated Mission | YOLOv7 object detection, face tracking, multi-task autonomous flight |

---

## Gallery

### Lab 01 — Basic Image Processing

| Original | Blue Filter (Q1-1) | Contrast Enhancement (Q1-2) |
|----------|--------------------|-----------------------------|
| ![](lab01/output/q1_original.jpg) | ![](lab01/output/q1_1_blue_filter.jpg) | ![](lab01/output/q1_2_contrast.jpg) |

| Original | Bilinear Interpolation ×3 (Q2) |
|----------|-------------------------------|
| ![](lab01/output/q2_original.jpg) | ![](lab01/output/q2_bilinear_x3.jpg) |

| Original | Gx | Gy | Gradient Magnitude (Q3) |
|----------|----|----|------------------------|
| ![](lab01/output/q3_original.jpg) | ![](lab01/output/q3_gx.jpg) | ![](lab01/output/q3_gy.jpg) | ![](lab01/output/q3_gradient_magnitude.jpg) |

---

### Lab 02 — Histogram Equalization & Otsu Thresholding

| Original | RGB Equalized (Q1-a) | HSV-V Equalized (Q1-b) |
|----------|----------------------|------------------------|
| ![](lab02/output/q1a_original.jpg) | ![](lab02/output/q1a_rgb_equalized.jpg) | ![](lab02/output/q1b_hsv_equalized.jpg) |

| Original | Otsu Binary — threshold = 137 (Q2) |
|----------|------------------------------------|
| ![](lab02/output/q2_original.jpg) | ![](lab02/output/q2_otsu_binary.jpg) |

---

### Lab 03 — Connected Component Labeling

| Input | Otsu Binary | CCL Colored (306 components) |
|-------|-------------|------------------------------|
| ![](lab03/output/q1_input.jpg) | ![](lab03/output/q1_binary.jpg) | ![](lab03/output/q1_ccl_colored.jpg) |

**Vehicle Detection in Video (Q2)**

| Raw Frame | Foreground Mask | Detection Result |
|-----------|-----------------|-----------------|
| ![](lab03/output/q2_frame30_raw.jpg) | ![](lab03/output/q2_frame30_mask.jpg) | ![](lab03/output/q2_frame30_detection.jpg) |
| ![](lab03/output/q2_frame90_raw.jpg) | ![](lab03/output/q2_frame90_mask.jpg) | ![](lab03/output/q2_frame90_detection.jpg) |
| ![](lab03/output/q2_frame180_raw.jpg) | ![](lab03/output/q2_frame180_mask.jpg) | ![](lab03/output/q2_frame180_detection.jpg) |

---

### Lab 09 — YOLOv7 Custom Object Detection

| Frame 38 | Frame 152 | Frame 266 |
|----------|-----------|-----------|
| ![](lab09/output/yolo_detection_frame38.jpg) | ![](lab09/output/yolo_detection_frame152.jpg) | ![](lab09/output/yolo_detection_frame266.jpg) |

---

## Tech Stack

- **Language**: Python 3.9+
- **Computer Vision**: OpenCV 4.x
- **Deep Learning**: PyTorch, YOLOv7
- **Drone SDK**: djitellopy
- **Control**: PID Controller (custom implementation)

## Learning Path

```
Pure CV Algorithms (Lab 01–04)
        ↓
Tello Hardware Operations (Lab 05–06)
        ↓
Autonomous Flight Control (Lab 07–08, Lab 10)
        ↓
Deep Learning Integration (Lab 09)
        ↓
Integrated Mission Challenges (Midterm, Final)
```
