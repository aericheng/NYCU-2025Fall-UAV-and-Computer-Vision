# Lab 03 — Connected Component Labeling (CCL)

## Overview

Manual implementation of the Two-Pass CCL algorithm with Union-Find path compression, applied to both static images and real-time vehicle detection in video.

---

## Algorithm: Two-Pass CCL

### Pass 1 — Label Assignment
Scan each foreground pixel and inspect its already-labeled neighbors (8-connectivity, upper-left region):
- No labeled neighbors → assign a new unique label
- Has labeled neighbors → use the minimum label; merge all equivalent labels with Union-Find

### Union-Find with Path Compression
```python
def find_root(x):
    if parent[x] != x:
        parent[x] = find_root(parent[x])  # recursive path compression
    return parent[x]
```

### Pass 2 — Label Finalization
Replace every temporary label with a final consecutive label (1, 2, 3, ...) using its Union-Find root.

---

## Q1 — Static Image: Connected Component Coloring

Input: `connected_component.jpg`

Pipeline:
1. Grayscale → Gaussian blur → Otsu binarization
2. Two-Pass CCL to label all components
3. Assign a random color per label (seed 42, **306 components** detected)

| Input | Binary (Otsu) | CCL Colored |
|-------|---------------|-------------|
| ![input](output/q1_input.jpg) | ![binary](output/q1_binary.jpg) | ![ccl](output/q1_ccl_colored.jpg) |

**Code**: [q1.py](q1.py)

---

## Q2 — Video: Vehicle Detection

Input: `car.mp4`

Pipeline:
1. MOG2 background subtraction with shadow removal
2. Morphological opening + dilation to clean noise
3. Two-Pass CCL to extract bounding boxes and areas per component
4. Filter components with area < 600; draw green bounding boxes with `id` and `area`

### Frame 30
| Raw Frame | Foreground Mask | Detection Result |
|-----------|-----------------|-----------------|
| ![raw](output/q2_frame30_raw.jpg) | ![mask](output/q2_frame30_mask.jpg) | ![det](output/q2_frame30_detection.jpg) |

### Frame 90
| Raw Frame | Foreground Mask | Detection Result |
|-----------|-----------------|-----------------|
| ![raw](output/q2_frame90_raw.jpg) | ![mask](output/q2_frame90_mask.jpg) | ![det](output/q2_frame90_detection.jpg) |

### Frame 180
| Raw Frame | Foreground Mask | Detection Result |
|-----------|-----------------|-----------------|
| ![raw](output/q2_frame180_raw.jpg) | ![mask](output/q2_frame180_mask.jpg) | ![det](output/q2_frame180_detection.jpg) |

**Code**: [q2.py](q2.py)

---

## Usage

```bash
cd lab03
python q1.py
python q2.py
```

---

## Results Summary & Comparison

| Task | Input | Method | Key Result |
|------|-------|--------|------------|
| Q1 Static CCL | `connected_component.jpg` | Two-Pass + Union-Find | 306 components detected; each colored distinctly |
| Q2 Video Detection | `car.mp4` | MOG2 + CCL + area filter (≥ 600) | Vehicles tracked with green bounding boxes and area labels across frames |

**Q1 vs Q2 — CCL Application Context**

| Criterion | Q1 Static Image | Q2 Video Detection |
|-----------|-----------------|-------------------|
| Foreground extraction | Otsu binarization | MOG2 background subtraction |
| Noise handling | Gaussian blur before threshold | Morphological open + dilate on foreground mask |
| Component filtering | None (all 306 shown) | Area ≥ 600 px (removes road noise and small artifacts) |
| Output | Random-colored component map | Bounding boxes with ID and area per vehicle |

**Temporal behavior (Q2)**  
MOG2 adapts its background model over time, so vehicles that stop for too long gradually merge into the background and are no longer detected. Short-duration stationary vehicles are correctly detected in early frames (e.g., frame 30) but may disappear in later frames if stationary.

**Algorithm efficiency**  
Union-Find with path compression keeps the effective label-merge cost near O(1) per pixel, making the two-pass algorithm scale well even for images with hundreds of components. In practice, for video applications the bottleneck is the background subtraction and morphological operations, not the CCL itself.
