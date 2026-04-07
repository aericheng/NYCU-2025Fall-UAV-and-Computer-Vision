# Lab 08 — Pedestrian & Face Detection with Distance Estimation

## Overview

Simultaneously detects pedestrians (HOG) and faces (Haar Cascade) from a webcam feed, and estimates the distance to each detected object using camera calibration parameters and `cv2.solvePnP`.

---

## Detection Methods

### HOG Pedestrian Detector
```python
hog = cv2.HOGDescriptor()
hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
rects, weights = hog.detectMultiScale(frame, winStride=(8,8), scale=1.05)
```
Output: green bounding box + `Person: XX cm`

### Haar Cascade Face Detector
```python
face_cascade = cv2.CascadeClassifier('haarcascade_frontalface_default.xml')
face_rects = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)
```
Output: red bounding box + `Face: XX cm`

---

## PnP Distance Estimation

The four corners of a detected 2D bounding box are mapped to a known 3D object size (face: 14.5×14.5 cm; body: 45×170 cm) to solve for the camera-to-object translation vector:

```python
ret, rvec, tvec = cv2.solvePnP(objPoints, imgPoints, intrinsic, distortion,
                                flags=cv2.SOLVEPNP_ITERATIVE)
distance = tvec[2]  # z-axis distance in cm
```

---

## Key Files

| File | Description |
|------|-------------|
| [lab8.py](lab8.py) | Detection and distance estimation main script |
| [haarcascade_frontalface_default.xml](haarcascade_frontalface_default.xml) | OpenCV pre-trained face classifier |
| [calibrate.xml](calibrate.xml) | Camera calibration parameters |
| [cali.py](cali.py) | Re-calibration script |

---

## Results

- **Red box**: detected face with `Face: XX cm` label
- **Green box**: detected pedestrian with `Person: XX cm` label

## Usage

```bash
python lab08/lab8.py
```

> Press `q` to exit.

---

## Results Summary & Comparison

| Detector | Algorithm | Target | Box Color | Distance Model |
|----------|-----------|--------|-----------|---------------|
| HOG + SVM | Sliding window, scale pyramid | Pedestrian | Green | 3D body (45×170 cm) |
| Haar Cascade | Feature cascade classifier | Frontal face | Red | 3D face (14.5×14.5 cm) |

**Detection Method Comparison**

| Criterion | HOG Pedestrian | Haar Face |
|-----------|---------------|-----------|
| Speed | Slower (dense sliding window) | Faster (cascade early rejection) |
| False positive rate | Moderate (background clutter) | Low-to-medium (frontal only) |
| Partial occlusion | Poor | Poor |
| View angle sensitivity | Moderate | High (frontal only) |
| Training data needed | Pre-trained default SVM | Pre-trained XML cascade |

**Distance Estimation via PnP**  
Both methods use `cv2.solvePnP` with the 2D bounding box corners mapped to a known 3D object size. Accuracy depends heavily on the assumed object dimensions:
- Face (14.5×14.5 cm): works well when the detected box tightly fits the face
- Body (45×170 cm): the HOG bounding box often includes padding/background, so the estimated distance tends to be slightly underestimated

**HOG vs Haar Speed Trade-off**  
Haar cascades evaluate features hierarchically and reject non-face windows early, making them faster in practice. HOG computes a dense descriptor over every window at every scale, which is more computationally intensive but captures pedestrian pose variation more robustly.
