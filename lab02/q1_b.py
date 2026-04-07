import cv2
import numpy as np

img = cv2.imread('histogram.jpg')
if img is None:
    raise FileNotFoundError('找不到 histogram.jpg')

def hist_equalize_channel(channel: np.ndarray) -> np.ndarray:
    hist = cv2.calcHist([channel], [0], None, [256], [0, 256]).flatten()
    N = channel.size
    p = hist / N

    cdf = np.cumsum(p)

    mapping = np.floor(255 * cdf).astype(np.uint8)

    return mapping[channel]

hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
h, s, v = cv2.split(hsv)

v_eq = hist_equalize_channel(v)

hsv_eq = cv2.merge([h, s, v_eq])
bgr_eq = cv2.cvtColor(hsv_eq, cv2.COLOR_HSV2BGR)

cv2.imshow('Input', img)
cv2.imshow('HSV-V Equalized (only V channel)', bgr_eq)
cv2.waitKey(0)
cv2.destroyAllWindows()