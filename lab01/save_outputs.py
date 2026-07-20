"""Run all Lab 01 tasks and save output images to lab01/output/"""
import os
import cv2
import numpy as np

os.makedirs("output", exist_ok=True)
os.chdir(os.path.dirname(os.path.abspath(__file__)))

# ── Q1-1: Blue filter ──────────────────────────────────────────────────────────
img = cv2.imread("q1/q1.jpg")
B = img[:, :, 0].astype(np.float32)
G = img[:, :, 1].astype(np.float32)
R = img[:, :, 2].astype(np.float32)
blue_mask = (B > 100) & (0.6 * B > G) & (0.6 * B > R)
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
gray_bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
result_q1_1 = np.where(blue_mask[..., None], img, gray_bgr)
cv2.imwrite("output/q1_1_blue_filter.jpg", result_q1_1)
cv2.imwrite("output/q1_original.jpg", img)
print("Q1-1 saved")

# ── Q1-2: Contrast & brightness ────────────────────────────────────────────────
mask2 = ((B + G) * 0.3) > R
contrast, brightness = 100, 40
img_int = img.astype(np.int32)
adjusted = (img_int - 127) * (contrast / 127 + 1) + 127 + brightness
adjusted = np.clip(adjusted, 0, 255).astype(np.uint8)
result_q1_2 = np.where(mask2[..., None], adjusted, img)
cv2.imwrite("output/q1_2_contrast.jpg", result_q1_2)
print("Q1-2 saved")

# ── Q2: Bilinear interpolation ─────────────────────────────────────────────────
def bilinear_resize(img, out_h, out_w):
    orig_dtype = img.dtype
    img = img.astype(np.float32, copy=False)
    H, W = img.shape[:2]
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
    out = (wa[..., None] * Ia + wb[..., None] * Ib +
           wc[..., None] * Ic + wd[..., None] * Id)
    return np.clip(out, 0, 255).round().astype(orig_dtype)

img2 = cv2.imread("q2/q2.jpg")
H, W = img2.shape[:2]
up3 = bilinear_resize(img2, H * 3, W * 3)
cv2.imwrite("output/q2_original.jpg", img2)
cv2.imwrite("output/q2_bilinear_x3.jpg", up3)
print("Q2 saved")

# ── Q3: Sobel edge detection ───────────────────────────────────────────────────
img3 = cv2.imread("q3/q3.jpg")
gray3 = cv2.cvtColor(img3, cv2.COLOR_BGR2GRAY)
blur3 = cv2.GaussianBlur(gray3, (5, 5), 1.2)
Kx = np.array([[1, 0, -1], [2, 0, -2], [1, 0, -1]], dtype=np.float32)
Ky = np.array([[1, 2, 1], [0, 0, 0], [-1, -2, -1]], dtype=np.float32)
Gx = cv2.filter2D(blur3, ddepth=cv2.CV_32F, kernel=Kx)
Gy = cv2.filter2D(blur3, ddepth=cv2.CV_32F, kernel=Ky)
mag = cv2.magnitude(Gx, Gy)
mag_8u = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
cv2.imwrite("output/q3_original.jpg", img3)
cv2.imwrite("output/q3_gx.jpg", cv2.convertScaleAbs(Gx))
cv2.imwrite("output/q3_gy.jpg", cv2.convertScaleAbs(Gy))
cv2.imwrite("output/q3_gradient_magnitude.jpg", mag_8u)
print("Q3 saved")

print("All outputs saved to lab01/output/")
