import cv2
import numpy as np

img = cv2.imread('q1.jpg')

B = img[:, :, 0].astype(np.float32)
G = img[:, :, 1].astype(np.float32)
R = img[:, :, 2].astype(np.float32)

mask2 = ((B + G) * 0.3) > R

contrast = 100 
brightness = 40  

img_int = img.astype(np.int32)

adjusted = (img_int - 127) * (contrast / 127 + 1) + 127 + brightness

adjusted = np.clip(adjusted, 0, 255).astype(np.uint8)

result2 = np.where(mask2[..., None], adjusted, img)
cv2.imshow('Result2 - Contrast & Brightness', result2)

cv2.waitKey(0)
cv2.destroyAllWindows()
