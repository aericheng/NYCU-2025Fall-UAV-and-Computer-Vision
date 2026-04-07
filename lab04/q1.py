
import cv2
import numpy as np

COLUMNS, ROWS = 9, 6

objp = np.zeros((ROWS * COLUMNS, 3), np.float32)
objp[:, :2] = np.mgrid[0:COLUMNS, 0:ROWS].T.reshape(-1, 2)

WIN_SIZE  = (11, 11)
ZERO_ZONE = (-1, -1)
CRITERIA  = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.1)

objectPoints = []
imagePoints  = []

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise RuntimeError("無法開啟攝影機。")

print("[INFO] 操作說明：s=儲存角點，k=標定並存XML，q/ESC=離開")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    found, corners = cv2.findChessboardCorners(gray, (COLUMNS, ROWS), None)

    show = frame.copy()
    msg = f"Saved sets: {len(imagePoints)}  |  s:save  k:calibrate  q:quit"

    if found:
        corners = cv2.cornerSubPix(gray, corners, WIN_SIZE, ZERO_ZONE, CRITERIA)
        cv2.drawChessboardCorners(show, (COLUMNS, ROWS), corners, found)
        cv2.putText(show, "Chessboard detected", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2, cv2.LINE_AA)
    else:
        cv2.putText(show, "Chessboard NOT found", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2, cv2.LINE_AA)

    cv2.putText(show, msg, (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 0), 2, cv2.LINE_AA)

    cv2.imshow("Calibration", show)
    key = cv2.waitKey(1) & 0xFF

    if key in (27, ord('q')):
        break

    if key == ord('s') and found:
        imagePoints.append(corners)
        objectPoints.append(objp.copy())
        print(f"[OK] 已儲存 {len(imagePoints)} 組角點")

    if key == ord('k'):
        if len(imagePoints) > 4:
            imageSize = (gray.shape[1], gray.shape[0])

            ret_cal, mtx, dist, rvecs, tvecs = cv2.calibrateCamera(
                objectPoints, imagePoints, imageSize, None, None
            )

            print("[RESULT] reprojection error =", ret_cal)
            print("[RESULT] cameraMatrix (intrinsic):\n", mtx)
            print("[RESULT] distCoeffs (k1..):\n", dist.ravel())

            fs = cv2.FileStorage("camera_params.xml", cv2.FILE_STORAGE_WRITE)
            fs.write("intrinsic", mtx)
            fs.write("distortion", dist)
            fs.release()
            print("[OK] 已輸出 camera_params.xml")
        else:
            print("[WARN] 角點組數需 > 4 才能標定。")

cap.release()
cv2.destroyAllWindows()
