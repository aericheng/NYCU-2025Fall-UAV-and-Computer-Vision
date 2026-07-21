# Lab 09 — YOLOv7 Custom Object Detection

## Overview

Train a custom YOLOv7 model on a self-collected dataset, then run inference on a demo video to detect and localize objects frame-by-frame. The output video is saved with bounding boxes, class labels, and confidence scores overlaid.

---

## Pipeline

```
Custom Dataset
      ↓
YOLOv7 Training (train.py)
      ↓
best.pt  (saved weights)
      ↓
lab9.py  — load model → run inference on demo_src.mp4
      ↓
output_result.mp4  (annotated video)
```

---

## Inference Details

Each frame goes through:
1. **Letterbox resize** to 640×640 (preserving aspect ratio with padding)
2. **Forward pass** through YOLOv7 with `torch.no_grad()`
3. **Non-Max Suppression**: confidence threshold = 0.7, IoU threshold = 0.65
4. **Coordinate rescaling** back to original frame resolution
5. **Annotation**: `plot_one_box` draws bbox + `classname conf` label

```python
output = non_max_suppression(output, 0.7, 0.65)[0]
output[:, :4] = scale_coords(image.shape[2:], output[:, :4], image_orig.shape).round()
```

GPU acceleration is used automatically when CUDA is available; falls back to CPU float otherwise.

---

## Detection Results

Sample frames extracted from `output_result.mp4`:

### Frame 38
![frame38](output/yolo_detection_frame38.jpg)

### Frame 152
![frame152](output/yolo_detection_frame152.jpg)

### Frame 266
![frame266](output/yolo_detection_frame266.jpg)

---

## Key Files

| File | Description |
|------|-------------|
| [yolov7-main/lab9.py](yolov7-main/lab9.py) | Inference main script |
| [yolov7-main/demo_src.mp4](yolov7-main/demo_src.mp4) | Input demo video |
| [yolov7-main/output_result.mp4](yolov7-main/output_result.mp4) | Output annotated video |
| [yolov7-main/train.py](yolov7-main/train.py) | Training script |
| [yolov7-main/detect.py](yolov7-main/detect.py) | Standard YOLOv7 detection script |
| `yolov7-main/yolov7-tiny.pt`, `yolov7-main/traced_model.pt` | Pretrained backbone / TorchScript export — **not included in this repo** (regenerate via `train.py` or download from the [upstream YOLOv7 release](https://github.com/WongKinYiu/yolov7/releases)) |

---

## Training (reference)

```bash
cd lab09/yolov7-main
python train.py --weights yolov7-tiny.pt --data data/data.yaml \
                --epochs 100 --batch-size 16 --name yolov7-lab09
```

## Inference

```bash
cd lab09/yolov7-main
python lab9.py
```

> The script reads `demo_src.mp4` and writes annotated frames to `output_result.mp4`.

---

## Results Summary & Comparison

| Stage | Configuration | Key Metric |
|-------|--------------|------------|
| Backbone | YOLOv7-tiny pretrained | Lightweight, fast inference |
| Fine-tuning | Custom dataset, 100 epochs, batch 16 | Converges on task-specific classes |
| NMS — confidence | 0.7 | High precision; fewer but more reliable detections |
| NMS — IoU | 0.65 | Suppresses overlapping boxes while tolerating slight misalignment |
| Input resolution | 640×640 (letterbox) | Preserves aspect ratio; avoids distortion |

**Confidence Threshold Trade-off**

| Threshold | Effect |
|-----------|--------|
| High (0.7, used) | Fewer detections; low false positive rate |
| Low (< 0.4) | More detections; higher recall but more false positives |

For a controlled demo video, a high confidence threshold (0.7) is appropriate because the environment is predictable and false positives are undesirable.

**YOLOv7-tiny vs Full YOLOv7**

| Model | Speed | Accuracy | Use case |
|-------|-------|----------|---------|
| YOLOv7-tiny | Faster (CPU-viable) | Lower mAP | Real-time embedded systems |
| YOLOv7 full | Slower | Higher mAP | Server inference, accuracy-critical tasks |

**Lab 08 vs Lab 09 — Detection Approach Comparison**

| Criterion | Lab 08 (HOG + Haar) | Lab 09 (YOLOv7) |
|-----------|---------------------|-----------------|
| Classes | Pedestrian, face | Custom (arbitrary) |
| Training required | No (pre-trained) | Yes (fine-tuning) |
| Speed | Moderate (CPU) | Fast (GPU) |
| Accuracy | Limited to specific poses | High, pose-agnostic |
| Extendability | Fixed classes | Any object with labeled data |

YOLOv7 significantly outperforms traditional detectors in generality and accuracy, at the cost of requiring a labeled dataset and GPU resources for training.
