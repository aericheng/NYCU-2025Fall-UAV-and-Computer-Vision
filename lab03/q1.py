
import os
from pathlib import Path
from collections import defaultdict
import cv2
import numpy as np

os.chdir(Path(__file__).resolve().parent)

IMG_FILE = "connected_component.jpg"
CONNECTIVITY = 8
GAUSS_KSIZE = (5, 5)
GAUSS_SIGMA = 1.0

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

    return labels, (current_final_label - 1)

def main():
    img = cv2.imread(IMG_FILE)
    if img is None:
        raise FileNotFoundError(f"找不到圖片：{IMG_FILE}")

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, GAUSS_KSIZE, GAUSS_SIGMA)
    _, binary = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    labels, n_labels = two_pass_ccl(binary, CONNECTIVITY)

    rng = np.random.default_rng(42)
    palette = np.zeros((n_labels + 1, 3), dtype=np.uint8)
    palette[1:] = rng.integers(0, 256, size=(n_labels, 3), dtype=np.uint8)

    color_img = palette[labels]

    print(f"#labels (without background): {n_labels}")
    cv2.imshow("Input", img)
    cv2.imshow("Binary (Otsu)", binary)
    cv2.imshow("Connected Components (colored)", color_img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
