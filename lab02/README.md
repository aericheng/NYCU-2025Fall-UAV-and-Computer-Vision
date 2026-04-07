# Lab 02 — Histogram Equalization & Otsu's Thresholding

## Overview

Manual implementations of Histogram Equalization and Otsu's Thresholding without using `cv2.equalizeHist` or `cv2.THRESH_OTSU`.

---

## Q1-a — Per-Channel RGB Histogram Equalization

Independently equalizes each of the B, G, R channels by computing and applying the CDF mapping.

```
p(i)   = hist(i) / N           # probability distribution
CDF(k) = Σ p(0..k)             # cumulative distribution function
new(k) = floor(255 × CDF(k))   # mapping to new intensity
```

| Input | RGB Equalized |
|-------|---------------|
| ![original](output/q1a_original.jpg) | ![rgb eq](output/q1a_rgb_equalized.jpg) |

**Code**: [q1_a.py](q1_a.py)

---

## Q1-b — HSV Color Space, V-Channel Only Equalization

Converts to HSV, equalizes only the V (Value/brightness) channel, and converts back to BGR. Hue and saturation are unchanged, preserving natural color tones while improving brightness uniformity.

| Input | HSV-V Equalized |
|-------|-----------------|
| ![original](output/q1a_original.jpg) | ![hsv eq](output/q1b_hsv_equalized.jpg) |

**Code**: [q1_b.py](q1_b.py)

---

## Q2 — Otsu's Optimal Thresholding

Automatically finds the threshold that maximizes inter-class variance:

```
σ_b²(k) = [μ_T × ω(k) − μ(k)]²  /  [ω(k) × (1 − ω(k))]

ω(k) = Σ p(0..k)        # background weight (cumulative probability)
μ(k) = Σ i×p(i) (0..k) # background mean intensity
μ_T  = overall image mean intensity
```

`argmax σ_b²` yields the optimal threshold. Computed threshold: **137**.

| Input | Otsu Binary (t=137) |
|-------|---------------------|
| ![original](output/q2_original.jpg) | ![otsu](output/q2_otsu_binary.jpg) |

**Code**: [q2.py](q2.py)

---

## Usage

```bash
cd lab02
python q1_a.py
python q1_b.py
python q2.py
```

---

## Results Summary & Comparison

| Task | Method | Key Observation |
|------|--------|-----------------|
| Q1-a RGB Equalization | Independent CDF mapping on B, G, R channels | Brightness improves, but channel imbalance causes visible color shifts (unnatural hue) |
| Q1-b HSV-V Equalization | CDF mapping on V channel only in HSV space | Brightness improves similarly, but hue and saturation are preserved — colors look natural |
| Q2 Otsu's Thresholding | Maximize inter-class variance over all thresholds | Automatically selects t = 137; cleanly separates foreground from background without manual tuning |

**Q1-a vs Q1-b (Histogram Equalization Comparison)**

| Criterion | RGB Equalization | HSV-V Equalization |
|-----------|------------------|--------------------|
| Brightness improvement | Yes | Yes |
| Color tone preservation | No — channels shift independently | Yes — hue & saturation unchanged |
| Risk of color distortion | High (channel imbalance) | Low |
| Recommended for | Purely luminance tasks | Color-sensitive applications |

HSV-V equalization is generally preferred for natural images because it decouples brightness from chrominance. RGB equalization treats each channel independently, which can cause unintended hue shifts when channel CDFs diverge.

**Q2 — Otsu vs Fixed Threshold**  
Otsu's method eliminates the need for manual threshold selection by exhaustively searching for the value that maximizes σ_b². For this image the optimal threshold was found at **t = 137**, producing a well-separated binary mask. A manually chosen threshold near the same value would yield a similar result, but Otsu adapts automatically to image content, making it more robust across varying lighting conditions.
