import os
from pathlib import Path
import cv2
import numpy as np

os.chdir(Path(__file__).resolve().parent)

BILLBOARD_FILE = "billboard.jpg"
WEBCAM_ID = 0
WAIT_MS = 1
SRC_SCALE = 1.0

class Click4:
    def __init__(self, canvas, win_name):
        self.base = canvas.copy()
        self.show = canvas.copy()
        self.win = win_name
        self.pts = []
        self.done = False
        cv2.namedWindow(self.win)
        cv2.setMouseCallback(self.win, self.on_mouse)

    def on_mouse(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and not self.done:
            self.pts.append((x, y))
            cv2.circle(self.show, (x, y), 6, (0, 165, 255), -1)
            cv2.putText(self.show, f"{len(self.pts)}", (x + 6, y - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2, cv2.LINE_AA)
            if len(self.pts) == 4:
                self.done = True

    def reset(self):
        self.pts = []
        self.done = False
        self.show = self.base.copy()

    def get(self):
        return self.pts[:]

def build_inverse_map(dst_shape, dst_quad, src_w, src_h):
    H, W = dst_shape[:2]
    quad = np.asarray(dst_quad, dtype=np.float32)

    x_min = max(int(np.floor(np.min(quad[:, 0]))), 0)
    x_max = min(int(np.ceil(np.max(quad[:, 0]))), W - 1)
    y_min = max(int(np.floor(np.min(quad[:, 1]))), 0)
    y_max = min(int(np.ceil(np.max(quad[:, 1]))), H - 1)

    mask_full = np.zeros((H, W), np.uint8)
    cv2.fillConvexPoly(mask_full, quad.astype(np.int32), 255)
    mask = mask_full[y_min:y_max+1, x_min:x_max+1].copy()

    src_quad = np.array([[0, 0],
                         [src_w - 1, 0],
                         [src_w - 1, src_h - 1],
                         [0, src_h - 1]], dtype=np.float32)
    Hmat = cv2.getPerspectiveTransform(src_quad, quad)
    Hinv = np.linalg.inv(Hmat)

    ys, xs = np.indices((y_max - y_min + 1, x_max - x_min + 1), dtype=np.float32)
    xs += x_min
    ys += y_min
    ones = np.ones_like(xs)
    dst_homo = np.stack([xs, ys, ones], axis=-1).reshape(-1, 3).T

    src_homo = Hinv @ dst_homo
    w = src_homo[2, :]
    w[w == 0] = 1e-8
    src_x = (src_homo[0, :] / w).reshape(ys.shape).astype(np.float32)
    src_y = (src_homo[1, :] / w).reshape(ys.shape).astype(np.float32)

    return (x_min, x_max, y_min, y_max), mask, src_x, src_y

def main():
    board = cv2.imread(BILLBOARD_FILE)
    if board is None:
        raise FileNotFoundError(f"找不到 {BILLBOARD_FILE}")

    clicker = Click4(board, "Billboard (click 4 corners A->B->C->D)")
    cap = cv2.VideoCapture(WEBCAM_ID)
    if not cap.isOpened():
        raise RuntimeError("無法開啟攝影機。")

    print("操作：在『Billboard』視窗依序點四角 A->B->C->D；r 重設；q/ESC 離開。")
    print(f"[INFO] 可調 SRC_SCALE={SRC_SCALE}（<1 代表先降解析度更順暢）")

    need_rebuild = True
    bbox = mask = map_x = map_y = None
    last_src_size = None

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        src = frame
        if SRC_SCALE < 1.0:
            h, w = frame.shape[:2]
            src = cv2.resize(frame, (int(w * SRC_SCALE), int(h * SRC_SCALE)),
                             interpolation=cv2.INTER_AREA)

        cv2.imshow(clicker.win, clicker.show)

        if clicker.done:
            if need_rebuild or last_src_size != (src.shape[1], src.shape[0]):
                last_src_size = (src.shape[1], src.shape[0])
                bbox, mask, map_x, map_y = build_inverse_map(
                    board.shape, clicker.get(), last_src_size[0], last_src_size[1]
                )
                need_rebuild = False

            x_min, x_max, y_min, y_max = bbox
            out = clicker.base.copy()

            warped_roi = cv2.remap(src, map_x, map_y, interpolation=cv2.INTER_LINEAR,
                                   borderMode=cv2.BORDER_CONSTANT, borderValue=0)

            roi = out[y_min:y_max+1, x_min:x_max+1]
            np.copyto(roi, warped_roi, where=(mask[..., None] > 0))
            out[y_min:y_max+1, x_min:x_max+1] = roi

            cv2.imshow("Result (fast remap)", out)

        key = cv2.waitKey(WAIT_MS) & 0xFF
        if key in (27, ord('q')):
            break
        elif key == ord('r'):
            clicker.reset()
            need_rebuild = True
            win = "Result (fast remap)"
            if cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) >= 1:
                cv2.destroyWindow(win)

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
