"""Run all Lab 03 tasks and save output images to lab03/output/"""
import os
import cv2
import numpy as np
from collections import defaultdict

os.makedirs("output", exist_ok=True)
os.chdir(os.path.dirname(os.path.abspath(__file__)))

def two_pass_ccl(binary, connectivity=8):
    h, w = binary.shape
    labels = np.zeros((h, w), dtype=np.int32)
    parent = {}
    next_label = 1
    if connectivity == 4:
        neighbors = [(-1, 0), (0, -1)]
    else:
        neighbors = [(-1, -1), (-1, 0), (-1, 1), (0, -1)]

    def find_root(x):
        if x not in parent:
            parent[x] = x
            return x
        if parent[x] != x:
            parent[x] = find_root(parent[x])
        return parent[x]

    def union_sets(x, y):
        rx, ry = find_root(x), find_root(y)
        if rx != ry:
            if rx > ry:
                rx, ry = ry, rx
            parent[ry] = rx

    for y in range(h):
        for x in range(w):
            if binary[y, x] == 0:
                continue
            nbrs = []
            for dy, dx in neighbors:
                ny, nx = y + dy, x + dx
                if 0 <= ny < h and 0 <= nx < w and labels[ny, nx] > 0:
                    nbrs.append(labels[ny, nx])
            if not nbrs:
                labels[y, x] = next_label
                parent[next_label] = next_label
                next_label += 1
            else:
                ml = min(nbrs)
                labels[y, x] = ml
                for lb in nbrs:
                    if lb != ml:
                        union_sets(ml, lb)

    final_labels = {}
    cfl = 1
    for lb in range(1, next_label):
        root = find_root(lb)
        if root not in final_labels:
            final_labels[root] = cfl
            cfl += 1

    for y in range(h):
        for x in range(w):
            if labels[y, x] > 0:
                labels[y, x] = final_labels[find_root(labels[y, x])]

    return labels, cfl - 1

# ── Q1: Static image CCL ───────────────────────────────────────────────────────
img = cv2.imread("connected_component.jpg")
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
blur = cv2.GaussianBlur(gray, (5, 5), 1.0)
_, binary = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

labels, n_labels = two_pass_ccl(binary)
rng = np.random.default_rng(42)
palette = np.zeros((n_labels + 1, 3), dtype=np.uint8)
palette[1:] = rng.integers(0, 256, size=(n_labels, 3), dtype=np.uint8)
color_img = palette[labels]

cv2.imwrite("output/q1_input.jpg", img)
cv2.imwrite("output/q1_binary.jpg", binary)
cv2.imwrite("output/q1_ccl_colored.jpg", color_img)
print(f"Q1 saved  ({n_labels} components)")

# ── Q2: Video vehicle detection — save representative frames ──────────────────
def two_pass_ccl_boxes(binary, connectivity=8):
    h, w = binary.shape
    labels = np.zeros((h, w), dtype=np.int32)
    parent = {}
    next_label = 1
    if connectivity == 4:
        neighbors = [(-1, 0), (0, -1)]
    else:
        neighbors = [(-1, -1), (-1, 0), (-1, 1), (0, -1)]

    def find_root(x):
        if x not in parent:
            parent[x] = x
            return x
        if parent[x] != x:
            parent[x] = find_root(parent[x])
        return parent[x]

    def union_sets(x, y):
        rx, ry = find_root(x), find_root(y)
        if rx != ry:
            if rx > ry:
                rx, ry = ry, rx
            parent[ry] = rx

    for y in range(h):
        for x in range(w):
            if binary[y, x] == 0:
                continue
            nbrs = []
            for dy, dx in neighbors:
                ny, nx = y + dy, x + dx
                if 0 <= ny < h and 0 <= nx < w and labels[ny, nx] > 0:
                    nbrs.append(labels[ny, nx])
            if not nbrs:
                labels[y, x] = next_label
                parent[next_label] = next_label
                next_label += 1
            else:
                ml = min(nbrs)
                labels[y, x] = ml
                for lb in nbrs:
                    if lb != ml:
                        union_sets(ml, lb)

    final_labels = {}
    cfl = 1
    for lb in range(1, next_label):
        root = find_root(lb)
        if root not in final_labels:
            final_labels[root] = cfl
            cfl += 1

    for y in range(h):
        for x in range(w):
            if labels[y, x] > 0:
                labels[y, x] = final_labels[find_root(labels[y, x])]

    areas = defaultdict(int)
    boxes = {}
    ys_arr, xs_arr = np.nonzero(labels)
    for y, x in zip(ys_arr, xs_arr):
        lb = labels[y, x]
        areas[lb] += 1
        if lb not in boxes:
            boxes[lb] = [x, y, x, y]
        else:
            b = boxes[lb]
            b[0] = min(b[0], x)
            b[1] = min(b[1], y)
            b[2] = max(b[2], x)
            b[3] = max(b[3], y)

    return labels, cfl - 1, dict(areas), {k: tuple(v) for k, v in boxes.items()}

cap = cv2.VideoCapture("car.mp4")
backSub = cv2.createBackgroundSubtractorMOG2(history=500, varThreshold=16, detectShadows=True)
shadow_val = backSub.getShadowValue()
kernel_open = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
kernel_dil  = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))

AREA_THRESH = 600
saved_frames = 0
target_frames = [30, 90, 180]  # save these frame indices
frame_idx = 0

while saved_frames < len(target_frames):
    ret, frame = cap.read()
    if not ret:
        break

    fgmask = backSub.apply(frame)
    _, fg_bin = cv2.threshold(fgmask, shadow_val, 255, cv2.THRESH_BINARY)
    fg_bin = cv2.morphologyEx(fg_bin, cv2.MORPH_OPEN,   kernel_open, iterations=1)
    fg_bin = cv2.morphologyEx(fg_bin, cv2.MORPH_DILATE, kernel_dil,  iterations=1)

    if frame_idx in target_frames:
        labels_v, nL, areas, boxes = two_pass_ccl_boxes(fg_bin)
        vis = frame.copy()
        for lb, area in areas.items():
            if lb == 0 or area < AREA_THRESH:
                continue
            x1, y1, x2, y2 = boxes[lb]
            cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(vis, f"id:{lb} area:{area}", (x1, max(0, y1 - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1, cv2.LINE_AA)
        idx_in_list = target_frames.index(frame_idx)
        cv2.imwrite(f"output/q2_frame{frame_idx}_raw.jpg", frame)
        cv2.imwrite(f"output/q2_frame{frame_idx}_mask.jpg", fg_bin)
        cv2.imwrite(f"output/q2_frame{frame_idx}_detection.jpg", vis)
        print(f"Q2 frame {frame_idx} saved")
        saved_frames += 1

    frame_idx += 1

cap.release()
print("All outputs saved to lab03/output/")
