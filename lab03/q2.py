
import os
from pathlib import Path
from collections import defaultdict
import cv2
import numpy as np

os.chdir(Path(__file__).resolve().parent)

VIDEO_FILE   = "car.mp4"
AREA_THRESH  = 600
WAIT_MS      = 33
K_OPEN       = (3, 3)
K_DILATE     = (3, 3)
CONNECTIVITY = 8

def two_pass_ccl(binary: np.ndarray, connectivity: int = 8):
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
        root_x = find_root(x)
        root_y = find_root(y)
        if root_x != root_y:
            if root_x > root_y:
                root_x, root_y = root_y, root_x
            parent[root_y] = root_x

    for y in range(h):
        for x in range(w):
            if binary[y, x] == 0:
                continue
                
            neighbor_labels = []
            for dy, dx in neighbors:
                ny, nx = y + dy, x + dx
                if 0 <= ny < h and 0 <= nx < w and labels[ny, nx] > 0:
                    neighbor_labels.append(labels[ny, nx])
            
            if not neighbor_labels:
                labels[y, x] = next_label
                parent[next_label] = next_label
                next_label += 1
            else:
                min_label = min(neighbor_labels)
                labels[y, x] = min_label
                
                for label in neighbor_labels:
                    if label != min_label:
                        union_sets(min_label, label)

    final_labels = {}
    current_final_label = 1
    
    for label in range(1, next_label):
        root = find_root(label)
        if root not in final_labels:
            final_labels[root] = current_final_label
            current_final_label += 1

    for y in range(h):
        for x in range(w):
            if labels[y, x] > 0:
                root = find_root(labels[y, x])
                labels[y, x] = final_labels[root]

    areas = defaultdict(int)
    boxes = {}
    
    ys, xs = np.nonzero(labels)
    for y, x in zip(ys, xs):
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

    boxes = {k: tuple(v) for k, v in boxes.items()}
    
    return labels, (current_final_label - 1), dict(areas), boxes

def main():
    cap = cv2.VideoCapture(VIDEO_FILE)
    if not cap.isOpened():
        raise FileNotFoundError(f"開啟影片失敗：{VIDEO_FILE}")

    backSub = cv2.createBackgroundSubtractorMOG2(
        history=500, varThreshold=16, detectShadows=True
    )
    shadow_val = backSub.getShadowValue()

    kernel_open = cv2.getStructuringElement(cv2.MORPH_RECT, K_OPEN)
    kernel_dil  = cv2.getStructuringElement(cv2.MORPH_RECT, K_DILATE)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        fgmask = backSub.apply(frame)
        _, fg_bin = cv2.threshold(fgmask, shadow_val, 255, cv2.THRESH_BINARY)
        fg_bin = cv2.morphologyEx(fg_bin, cv2.MORPH_OPEN,   kernel_open, iterations=1)
        fg_bin = cv2.morphologyEx(fg_bin, cv2.MORPH_DILATE, kernel_dil,  iterations=1)

        labels, nL, areas, boxes = two_pass_ccl(fg_bin, CONNECTIVITY)

        vis = frame.copy()
        for lb, area in areas.items():
            if lb == 0 or area < AREA_THRESH:
                continue
            x1, y1, x2, y2 = boxes[lb]
            cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(vis, f"id:{lb} area:{area}", (x1, max(0, y1 - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 1, cv2.LINE_AA)

        cv2.imshow("frame", frame)
        cv2.imshow("fgmask (binary)", fg_bin)
        cv2.imshow("detections", vis)

        key = cv2.waitKey(WAIT_MS) & 0xFF
        if key in (27, ord('q')):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
