import cv2
import numpy as np

def bilinear_resize(img: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
    orig_dtype = img.dtype
    img = img.astype(np.float32, copy=False)

    H, W = img.shape[:2]
    C = img.shape[2]

    ys = np.linspace(0, H - 1, out_h)
    xs = np.linspace(0, W - 1, out_w)

    y0 = np.floor(ys).astype(int)
    x0 = np.floor(xs).astype(int)
    y1 = np.minimum(y0 + 1, H - 1)
    x1 = np.minimum(x0 + 1, W - 1)

    dy = (ys - y0)[:, None]
    dx = (xs - x0)[None, :]

    Ia = img[y0[:, None], x0[None, :], :]
    Ib = img[y0[:, None], x1[None, :], :]
    Ic = img[y1[:, None], x0[None, :], :]
    Id = img[y1[:, None], x1[None, :], :]

    wa = (1 - dx) * (1 - dy)
    wb = dx * (1 - dy)
    wc = (1 - dx) * dy
    wd = dx * dy

    out = (wa[..., None] * Ia +
            wb[..., None] * Ib +
            wc[..., None] * Ic +
            wd[..., None] * Id)

    if np.issubdtype(orig_dtype, np.integer):
        out = np.clip(out, 0, 255).round().astype(orig_dtype)
    else:
        out = out.astype(orig_dtype)
    return out


img = cv2.imread('q2/q2.jpg')

H, W = img.shape[:2]
out_h, out_w = int(H * 3), int(W * 3)

up3 = bilinear_resize(img, out_h, out_w)

cv2.imshow("Original", img)
cv2.imshow("Bilinear x3", up3)
cv2.waitKey(0)
cv2.destroyAllWindows()
