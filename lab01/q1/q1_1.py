import cv2
import numpy as np

img = cv2.imread('q1/q1.jpg')
B = img[:, :, 0].astype(np.float32)
G = img[:, :, 1].astype(np.float32)
R = img[:, :, 2].astype(np.float32)
blue_mask = (B > 100) & (0.6 * B > G) & (0.6 * B > R)
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
gray_bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
result1 = np.where(blue_mask[..., None], img, gray_bgr)
cv2.imshow('Result1 - Blue Filter', result1)


cv2.waitKey(0)
cv2.destroyAllWindows()
