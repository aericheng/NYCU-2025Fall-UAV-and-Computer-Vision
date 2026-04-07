import cv2
import numpy as np

img = cv2.imread('q3/q3.jpg')

gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
blur = cv2.GaussianBlur(gray, (5, 5), 1.2)

Kx = np.array([[1, 0, -1],
               [2, 0, -2],
               [1, 0, -1]], dtype=np.float32)
Ky = np.array([[ 1,  2,  1],
               [ 0,  0,  0],
               [-1, -2, -1]], dtype=np.float32)

Gx = cv2.filter2D(blur, ddepth=cv2.CV_32F, kernel=Kx)
Gy = cv2.filter2D(blur, ddepth=cv2.CV_32F, kernel=Ky)

mag = cv2.magnitude(Gx, Gy) 
mag_8u = cv2.normalize(mag, None, 0, 255,
                       cv2.NORM_MINMAX).astype(np.uint8)

Gx_8u = cv2.convertScaleAbs(Gx)
Gy_8u = cv2.convertScaleAbs(Gy)


cv2.imshow('Gray', gray)
cv2.imshow('Gaussian Blur', blur)
cv2.imshow('Sobel Gx', Gx_8u)
cv2.imshow('Sobel Gy', Gy_8u)
cv2.imshow('Gradient Magnitude', mag_8u)

cv2.waitKey(0)
cv2.destroyAllWindows()
