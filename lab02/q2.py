import cv2
import numpy as np

img = cv2.imread('otsu.jpg')
if img is None:
    img = cv2.imread('/mnt/data/otsu.jpg')
if img is None:
    raise FileNotFoundError('找不到 otsu.jpg')

gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

hist = cv2.calcHist([gray], [0], None, [256], [0, 256]).flatten()
N = gray.size

p   = hist / N
omega = np.cumsum(p)
mu    = np.cumsum(p * np.arange(256))
mu_T  = mu[-1]

den = omega * (1.0 - omega)
sigma_b2 = np.zeros(256, dtype=np.float64)
valid = den > 0
sigma_b2[valid] = ((mu_T * omega[valid] - mu[valid]) ** 2) / den[valid]

otsu_thresh = int(np.argmax(sigma_b2))
print('Otsu threshold =', otsu_thresh)

binary = (gray >= otsu_thresh).astype(np.uint8) * 255


cv2.imshow(f'Otsu Binary (t={otsu_thresh})', binary)
cv2.waitKey(0)
cv2.destroyAllWindows()
