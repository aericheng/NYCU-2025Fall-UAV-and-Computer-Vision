import cv2
import numpy as np

def dis(tvec):
    return round(float(tvec[2]), 2)

hog = cv2.HOGDescriptor()
hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())

face_cascade = cv2.CascadeClassifier('haarcascade_frontalface_default.xml')

cap = cv2.VideoCapture(0)
f = cv2.FileStorage("calibrate.xml", cv2.FILE_STORAGE_READ)
intrinsic = f.getNode("intrinsic").mat()
distortion = f.getNode("distortion").mat()
f.release()

if intrinsic is None or distortion is None:
    print("錯誤: 無法載入相機校正參數！")
    print("請先執行 cali.py 進行相機校正")
    cap.release()
    exit(1)

print("相機校正參數載入成功")
print(f"Intrinsic matrix shape: {intrinsic.shape}")
print(f"Distortion coeffs shape: {distortion.shape}")

face_size = 14.5
body_height = 170.0
body_width = 45.0

while True:
    _, src = cap.read()
    gray = cv2.cvtColor(src, cv2.COLOR_BGR2GRAY)
    
    rects, weights = hog.detectMultiScale(src, winStride=(8, 8), scale=1.05, useMeanshiftGrouping=False)
    
    face_rects = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(40, 40))
    
    for (x, y, w, h) in face_rects:
        cv2.rectangle(src, (x, y), (x + w, y + h), (0, 0, 255), 2)
        
        imgPoints = np.array([[x, y], [x + w, y], [x + w, y + h], [x, y + h]], dtype=np.float64)
        objPoints = np.array([[0, 0, 0], [face_size, 0, 0], [face_size, face_size, 0], [0, face_size, 0]], dtype=np.float64)
        
        ret, rvec, tvec = cv2.solvePnP(objPoints, imgPoints, intrinsic, distortion, flags=cv2.SOLVEPNP_ITERATIVE)
        
        if ret:
            distance = dis(tvec)
            cv2.putText(src, f"Face: {distance}cm", (x, y - 10), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2, cv2.LINE_AA)
    
    for (x, y, w, h) in rects:
        cv2.rectangle(src, (x, y), (x + w, y + h), (0, 255, 0), 2)
        
        imgPoints = np.array([[x, y], [x + w, y], [x + w, y + h], [x, y + h]], dtype=np.float64)
        objPoints = np.array([[0, 0, 0], [body_width, 0, 0], [body_width, body_height, 0], [0, body_height, 0]], dtype=np.float64)
        
        ret, rvec, tvec = cv2.solvePnP(objPoints, imgPoints, intrinsic, distortion, flags=cv2.SOLVEPNP_ITERATIVE)
        
        if ret:
            distance = dis(tvec)
            cv2.putText(src, f"Person: {distance}cm", (x, y - 10), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2, cv2.LINE_AA)
    
    cv2.imshow("HOG Person & Haar Face Detection", src)
    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()