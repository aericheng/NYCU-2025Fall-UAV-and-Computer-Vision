"""Run all Lab 02 tasks and save output images to lab02/output/"""
import os
import cv2
import numpy as np

os.makedirs("output", exist_ok=True)
os.chdir(os.path.dirname(os.path.abspath(__file__)))

def hist_equalize_channel(channel):
    hist = cv2.calcHist([channel], [0], None, [256], [0, 256]).flatten()
    N = channel.size
    p = hist / N
    cdf = np.cumsum(p)
    mapping = np.floor(255 * cdf).astype(np.uint8)
    return mapping[channel]

# ── Q1-a: RGB per-channel equalization ────────────────────────────────────────
img = cv2.imread("histogram.jpg")
b, g, r = cv2.split(img)
img_eq = cv2.merge([hist_equalize_channel(b),
                    hist_equalize_channel(g),
                    hist_equalize_channel(r)])
cv2.imwrite("output/q1a_original.jpg", img)
cv2.imwrite("output/q1a_rgb_equalized.jpg", img_eq)
print("Q1-a saved")

# ── Q1-b: HSV V-channel equalization ──────────────────────────────────────────
hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
h, s, v = cv2.split(hsv)
hsv_eq = cv2.merge([h, s, hist_equalize_channel(v)])
bgr_eq = cv2.cvtColor(hsv_eq, cv2.COLOR_HSV2BGR)
cv2.imwrite("output/q1b_hsv_equalized.jpg", bgr_eq)
print("Q1-b saved")

# ── Q2: Otsu thresholding ──────────────────────────────────────────────────────
img_otsu = cv2.imread("otsu.jpg")
gray = cv2.cvtColor(img_otsu, cv2.COLOR_BGR2GRAY)
hist = cv2.calcHist([gray], [0], None, [256], [0, 256]).flatten()
N = gray.size
p = hist / N
omega = np.cumsum(p)
mu = np.cumsum(p * np.arange(256))
mu_T = mu[-1]
den = omega * (1.0 - omega)
sigma_b2 = np.zeros(256, dtype=np.float64)
valid = den > 0
sigma_b2[valid] = ((mu_T * omega[valid] - mu[valid]) ** 2) / den[valid]
otsu_thresh = int(np.argmax(sigma_b2))
binary = (gray >= otsu_thresh).astype(np.uint8) * 255
cv2.imwrite("output/q2_original.jpg", img_otsu)
cv2.imwrite("output/q2_otsu_binary.jpg", binary)
print(f"Q2 saved  (threshold = {otsu_thresh})")

print("All outputs saved to lab02/output/")
