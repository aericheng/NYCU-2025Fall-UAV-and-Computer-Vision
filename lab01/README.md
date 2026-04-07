# Lab 01 — Basic Image Processing

## Overview

Three tasks covering color filtering, image scaling, and edge detection — all implemented from scratch using NumPy and OpenCV without high-level convenience APIs.

---

## Q1 — Color Filtering & Contrast Adjustment

### Q1-1: Preserve Blue Pixels, Convert Rest to Grayscale

Condition: `B > 100 AND 0.6B > G AND 0.6B > R`  
Pixels satisfying the condition keep their original BGR color; all others are converted to a 3-channel grayscale.

```
result = is_blue ? original_BGR : grayscale_BGR
```

| Input | Output |
|-------|--------|
| ![original](output/q1_original.jpg) | ![blue filter](output/q1_1_blue_filter.jpg) |

**Code**: [q1/q1_1.py](q1/q1_1.py)

---

### Q1-2: Enhance Contrast & Brightness for Non-Red Regions

Condition: `(B + G) × 0.3 > R`  
Pixels satisfying the condition are processed with a contrast/brightness formula:

```
output = (pixel − 127) × (contrast/127 + 1) + 127 + brightness
```

| Input | Output |
|-------|--------|
| ![original](output/q1_original.jpg) | ![contrast](output/q1_2_contrast.jpg) |

**Code**: [q1/q1_2.py](q1/q1_2.py)

---

## Q2 — Bilinear Interpolation (from scratch)

Implements image upscaling by 3× without using `cv2.resize`, by manually computing the weighted average of four neighboring pixels for every output pixel.

```
out(y,x) = (1−dx)(1−dy)·I(y0,x0) + dx(1−dy)·I(y0,x1)
         + (1−dx)dy·I(y1,x0)   + dx·dy·I(y1,x1)
```

| Original | Bilinear ×3 |
|----------|-------------|
| ![original](output/q2_original.jpg) | ![bilinear](output/q2_bilinear_x3.jpg) |

**Code**: [q2/q2.py](q2/q2.py)

---

## Q3 — Sobel Edge Detection

1. Convert to grayscale → Gaussian blur (noise removal)
2. Manually define Sobel kernels Kx and Ky (no `cv2.Sobel`)
3. Compute Gx and Gy via `cv2.filter2D`
4. Gradient magnitude: `G = sqrt(Gx² + Gy²)`, normalized and displayed

| Input | Gx | Gy | Gradient Magnitude |
|-------|----|----|-------------------|
| ![original](output/q3_original.jpg) | ![gx](output/q3_gx.jpg) | ![gy](output/q3_gy.jpg) | ![mag](output/q3_gradient_magnitude.jpg) |

**Code**: [q3/q3.py](q3/q3.py)

---

## Usage

```bash
cd lab01
python q1/q1_1.py
python q1/q1_2.py
python q2/q2.py
python q3/q3.py
```

---

## Results Summary & Comparison

| Task | Method | Key Observation |
|------|--------|-----------------|
| Q1-1 Color Filter | Per-pixel BGR condition (`B > 100 AND 0.6B > G AND 0.6B > R`) | Blue regions are preserved vividly; non-blue regions appear as neutral gray, making the color contrast obvious |
| Q1-2 Contrast Boost | Pixel-level formula on non-red region | Enhances dynamic range in sky/foliage areas without affecting red-dominant regions; over-exposed pixels can clip to 255 if `contrast` is set too high |
| Q2 Bilinear Interpolation | Manual 4-neighbor weighted average (×3 scale) | Produces smooth gradients with no blocking artifacts compared to nearest-neighbor; implemented entirely in NumPy without `cv2.resize` |
| Q3 Sobel Edge Detection | Manual Kx/Ky kernels + `cv2.filter2D` | Gx highlights vertical edges; Gy highlights horizontal edges; combined magnitude map captures all edge orientations cleanly after Gaussian pre-blur |

**Q1 Comparison (Q1-1 vs Q1-2)**  
Q1-1 is a binary selection (keep color or convert to gray), producing hard transitions at the blue/non-blue boundary. Q1-2 applies a continuous contrast transformation, resulting in a smoother visual effect across the entire non-red region.

**Q2 vs `cv2.resize`**  
The manual bilinear implementation matches OpenCV's output in visual quality. The trade-off is execution speed — NumPy loops are slower than OpenCV's C++ backend, but the result demonstrates the correctness of the algorithm.

**Q3 Directional Analysis**  
Gx and Gy individually reveal edges only in one orientation. The gradient magnitude `G = sqrt(Gx² + Gy²)` provides a complete edge map and is the preferred output for downstream feature extraction tasks.
