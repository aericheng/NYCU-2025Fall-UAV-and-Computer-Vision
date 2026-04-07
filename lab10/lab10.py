import cv2
import numpy as np
import time
import math
import os
from djitellopy import Tello
from pyimagesearch.pid import PID

def clamp(x, max_val=30):
    if x > max_val: return max_val
    if x < -max_val: return -max_val
    return int(x)

def keyboard(self, key):
    print("key:", key)
    fb_speed = 100
    lf_speed = 100
    ud_speed = 100
    degree = 60
    if key == ord('1'):
        self.takeoff()
    if key == ord('2'):
        self.land()
    if key == ord('3'):
        self.send_rc_control(0, 0, 0, 0)
        print("stop!!!!")
    if key == ord('w'):
        self.send_rc_control(0, fb_speed, 0, 0)
        print("forward!!!!")
    if key == ord('s'):
        self.send_rc_control(0, (-1) * fb_speed, 0, 0)
        print("backward!!!!")
    if key == ord('a'):
        self.send_rc_control((-1) * lf_speed, 0, 0, 0)
        print("left!!!!")
    if key == ord('d'):
        self.send_rc_control(lf_speed, 0, 0, 0)
        print("right!!!!")
    if key == ord('z'):
        self.send_rc_control(0, 0, ud_speed, 0)
        print("down!!!!")
    if key == ord('x'):
        self.send_rc_control(0, 0, (-1) *ud_speed, 0)
        print("up!!!!")
    if key == ord('c'):
        self.send_rc_control(0, 0, 0, degree)
        print("rotate!!!!")
    if key == ord('v'):
        self.send_rc_control(0, 0, 0, (-1) *degree)
        print("counter rotate!!!!")
    if key == ord('f'):
        self.flip('l')
        print("flip left!!!!")
    if key == ord('g'):
        self.flip('r')
        print("flip right!!!!")
    if key == ord('5'):
        height = self.get_height()
        print(height)
    if key == ord('6'):
        battery = self.get_battery()
        print (battery)

def get_wall_line_vector(frame):
    h_img, w_img, _ = frame.shape
    
    f2_h, f2_w = h_img // 3, w_img // 3
    frame_small = cv2.resize(frame, (f2_w, f2_h))
    frame_hsv = cv2.cvtColor(frame_small, cv2.COLOR_BGR2HSV)
    frame_gray = cv2.cvtColor(frame_small, cv2.COLOR_BGR2GRAY)
    
    HSV_lower = np.array([101, 190, 69])
    HSV_upper = np.array([110, 247, 107])
    
    mask_hsv = cv2.inRange(frame_hsv, HSV_lower, HSV_upper)
    
    _, mask_gray = cv2.threshold(frame_gray, 190, 255, cv2.THRESH_BINARY_INV)
    
    thresh = cv2.bitwise_or(mask_hsv, mask_gray)
    
    kernel = np.ones((3, 3), np.uint8)
    thresh = cv2.erode(thresh, kernel, iterations=1)
    thresh = cv2.dilate(thresh, kernel, iterations=3)
    
    thresh = cv2.resize(thresh, (w_img, h_img))
    
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    if contours:
        valid_contours = []
        for c in contours:
            area = cv2.contourArea(c)
            if area > 800:
                rect = cv2.minAreaRect(c)
                width, height = rect[1]
                if width > 0 and height > 0:
                    aspect_ratio = max(width, height) / min(width, height)
                    if aspect_ratio > 2.5:
                        valid_contours.append(c)
        
        if valid_contours:
            c = max(valid_contours, key=cv2.contourArea)
            area = cv2.contourArea(c)
            
            M = cv2.moments(c)
            if M["m00"] != 0:
                cx = int(M["m10"] / M["m00"])
                cy = int(M["m01"] / M["m00"])
                
                [vx, vy, x, y] = cv2.fitLine(c, cv2.DIST_L2, 0, 0.01, 0.01)
                vx, vy = float(vx[0]), float(vy[0])
                
                ratio = abs(vy) / (abs(vx) + 1e-5)
                
                angle = math.degrees(math.atan2(abs(vy), abs(vx)))
                
                line_type = "UNKNOWN"
                if 30 < angle < 60:
                    line_type = "DIAGONAL"
                elif angle >= 70:
                    line_type = "VERTICAL"
                elif angle <= 20:
                    line_type = "HORIZONTAL"
                
                cv2.drawContours(frame, [c], -1, (0, 255, 0), 3)
                cv2.circle(frame, (cx, cy), 7, (0, 0, 255), -1)
                
                other_contours = [ct for ct in valid_contours if ct is not c]
                cv2.drawContours(frame, other_contours, -1, (0, 0, 255), 1)
                
                cv2.line(frame, (cx, cy), (int(cx+vx*30), int(cy+vy*30)), (255, 0, 0), 2)
                
                cv2.putText(frame, f"Main Line Area: {int(area)}, Angle: {int(angle)}deg, Type: {line_type}", 
                           (10, h-20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                
                return (cx, cy), area, line_type, thresh
    return None, 0, None, thresh

drone = Tello()
drone.connect()
drone.streamon()
print(f"Battery: {drone.get_battery()}%")

if not os.path.exists("calibrate.xml"):
    print("Error: calibrate.xml not found!")
    exit()

f = cv2.FileStorage("calibrate.xml", cv2.FILE_STORAGE_READ)
intrinsic = f.getNode("intrinsic").mat()
distortion = f.getNode("distortion").mat()
f.release()

x_pid = PID(kP=0.75, kI=0.0001, kD=0.8)
y_pid = PID(kP=0.72, kI=0.0036, kD=0.2)
z_pid = PID(kP=0.8, kI=0.0005, kD=0.2)
yaw_pid = PID(kP=0.8, kI=0.0001, kD=0.15)

aruco_dict = cv2.aruco.Dictionary_get(cv2.aruco.DICT_4X4_250)
parameters = cv2.aruco.DetectorParameters_create()

STATE_IDLE, STATE_SEARCH_ARUCO, STATE_TRACK_LINE, STATE_LAND = 0, 1, 2, 3
TARGET_ID = 6
current_state = STATE_IDLE
target_dist = 20
flight_speed = 12
flight_phase = 0
line_stable_counter = 0
phase_start_time = 0
phase_completed = [False] * 5
land_marker_counter = 0
stuck_counter = 0 

while True:
    frame_read = drone.get_frame_read()
    frame = frame_read.frame
    h, w, _ = frame.shape
    frame_center_x, frame_center_y = w // 2, h // 2
    img_display = frame.copy()
    
    key = cv2.waitKey(1)
    
    if key != -1:
        keyboard(drone, key)
        
        if key == ord('1'):
            current_state = STATE_SEARCH_ARUCO
            for pid in [x_pid, y_pid, z_pid, yaw_pid]:
                pid.initialize()
            flight_phase = line_stable_counter = land_marker_counter = 0
            phase_completed = [False] * 5
        elif key == ord('2'):
            current_state = STATE_IDLE 
            
    else:
        if current_state == STATE_IDLE:
            cv2.putText(img_display, "Press '1' to Start Trapezoid Loop", (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

        elif current_state == STATE_SEARCH_ARUCO:
            corners, ids, _ = cv2.aruco.detectMarkers(frame, aruco_dict, parameters=parameters)
            rc_x = rc_y = rc_z = rc_yaw = 0
            
            if ids is not None:
                cv2.aruco.drawDetectedMarkers(img_display, corners, ids)
                if TARGET_ID in ids:
                    idx = np.where(ids == TARGET_ID)[0][0]
                    rvec, tvec, _ = cv2.aruco.estimatePoseSingleMarkers(corners, 15, intrinsic, distortion)
                    
                    curr_x = tvec[idx, 0, 0]
                    curr_y = tvec[idx, 0, 1]
                    curr_z = tvec[idx, 0, 2]
                    
                    rotM = np.zeros(shape=(3, 3))
                    cv2.Rodrigues(rvec[idx], rotM, jacobian=0)
                    ypr = cv2.RQDecomp3x3(rotM)[0]
                    yaw_error = ypr[1]
                    
                    x_aligned = abs(curr_x) < 15
                    y_aligned = abs(curr_y) < 15
                    
                    if curr_z > 60:
                        cv2.putText(img_display, "Stage 1: Align XY at 60cm", 
                                   (10, 130), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
                        error_x = curr_x
                        error_y = -curr_y
                        error_z = curr_z - 60
                        
                        rc_x = clamp(x_pid.update(error_x, sleep=0), 50)
                        rc_y = clamp(y_pid.update(error_y, sleep=0), 50)
                        rc_z = clamp(z_pid.update(error_z, sleep=0), 50)
                        rc_yaw = clamp(yaw_pid.update(yaw_error, sleep=0), 40)
                    
                    else:
                        cv2.putText(img_display, "Stage 2: Approach to 20cm", 
                                   (10, 130), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                        error_x = curr_x
                        error_y = -curr_y
                        error_z = curr_z - target_dist
                        
                        rc_x = clamp(x_pid.update(error_x, sleep=0), 40)
                        rc_y = clamp(y_pid.update(error_y, sleep=0), 40)
                        rc_z = clamp(z_pid.update(error_z, sleep=0), 40)
                        rc_yaw = clamp(yaw_pid.update(yaw_error, sleep=0), 35)
                        
                        z_aligned = abs(curr_z - target_dist) < 45
                        if x_aligned and y_aligned and z_aligned:
                            print(f"Aligned! X={curr_x:.1f}, Y={curr_y:.1f}, Z={curr_z:.1f}")
                            print(f"Starting Phase 0 (Right)")
                            current_state = STATE_TRACK_LINE
                            flight_phase = 0
                            line_stable_counter = 0
                            phase_start_time = time.time()
                            stuck_counter = 0
                            x_pid.initialize()
                            y_pid.initialize()
                            z_pid.initialize()
                            yaw_pid.initialize()
                    
                    cv2.putText(img_display, f"Align ID {TARGET_ID}: x={curr_x:.1f}, y={curr_y:.1f}, z={curr_z:.1f}", 
                               (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
                    cv2.putText(img_display, f"RC: LR={rc_x}, UD={rc_y}, FB={rc_z}, Yaw={rc_yaw}", 
                               (10, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
                    
                    cv2.aruco.drawAxis(img_display, intrinsic, distortion, rvec[idx], tvec[idx], 10)
            
            drone.send_rc_control(rc_x, rc_z, rc_y, rc_yaw)

        elif current_state == STATE_TRACK_LINE:
            line_result = get_wall_line_vector(frame)
            
            if line_result[0] is None:
                drone.send_rc_control(0, 0, 0, 0)
                cv2.putText(img_display, "WARNING: No valid line detected!", 
                           (10, h-20), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
                cv2.imshow("Mask", line_result[3])
            else:
                (cx, cy), area, line_type, thresh_img = line_result
                cv2.imshow("Mask", thresh_img)
            
            rc_x, rc_y = 0, 0
            
            if flight_phase == 4 and all(phase_completed[:4]):
                corners, ids, _ = cv2.aruco.detectMarkers(frame, aruco_dict, parameters=parameters)
                if ids is not None and TARGET_ID in ids:
                    land_marker_counter += 1
                    cv2.putText(img_display, f"Home Marker Found! ({land_marker_counter}/10)", 
                               (10, h-50), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
                    if land_marker_counter >= 10:
                        print(f"Home Marker Confirmed! Landing...")
                        current_state = STATE_LAND
                        drone.land()
                else:
                    land_marker_counter = 0

            if line_type is not None:
                
                if flight_phase == 0:
                    cv2.putText(img_display, "Phase 0: RIGHT -> Wait Diag", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                    
                    target_y = int(h * 0.67)
                    err_y = target_y - cy
                    rc_y = clamp(y_pid.update(err_y, sleep=0), 17)
                    
                    rc_x = flight_speed
                    
                    rc_z = 0
                    
                    cv2.putText(img_display, f"Line Y: {cy}, Target: {target_y}, Err: {err_y:.0f}", 
                               (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 2)
                    cv2.circle(img_display, (w//2, target_y), 10, (255, 0, 255), 2)
                    
                    if line_type == "DIAGONAL":
                        line_stable_counter += 1
                        stuck_counter = 0
                        if line_stable_counter > 5:
                            phase_completed[0] = True
                            flight_phase = 1
                            line_stable_counter = 0
                            phase_start_time = time.time()
                            for pid in [x_pid, y_pid, z_pid]:
                                pid.initialize()
                            print("[Phase 0→1] 偵測到轉角：切換至左上斜線")
                    else:
                        line_stable_counter = 0
                        stuck_counter += 1
                        if time.time() - phase_start_time > 15 and stuck_counter > 30:
                            print("[WARNING] Phase 0 超時 15 秒，強制切換")
                            phase_completed[0] = True
                            flight_phase = 1
                            line_stable_counter = stuck_counter = 0
                            phase_start_time = time.time()
                            for pid in [x_pid, y_pid, z_pid]:
                                pid.initialize()

                elif flight_phase == 1:
                    cv2.putText(img_display, "Phase 1: DIAG UP-LEFT", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                    
                    target_x = int(w * 0.5)
                    target_y = int(h * 0.5)
                    err_x = target_x - cx
                    err_y = target_y - cy
                    
                    rc_x = -flight_speed + clamp(x_pid.update(err_x, sleep=0) * 0.3, 10)
                    rc_y = flight_speed + clamp(y_pid.update(err_y, sleep=0) * 0.3, 10)
                    rc_x = clamp(rc_x, 25)
                    rc_y = clamp(rc_y, 25)
                    rc_z = 0

                    if line_type == "HORIZONTAL":
                        line_stable_counter += 1
                        if line_stable_counter > 5:
                            phase_completed[1] = True
                            flight_phase = 2
                            line_stable_counter = 0
                            for pid in [x_pid, y_pid, z_pid]:
                                pid.initialize()
                            print("[Phase 1→2] 偵測到轉角：切換至左移")
                    else:
                        line_stable_counter = 0

                elif flight_phase == 2:
                    cv2.putText(img_display, "Phase 2: LEFT -> Wait Vert", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                    
                    target_y = int(h * 0.65)
                    err_y = target_y - cy
                    rc_y = clamp(y_pid.update(err_y, sleep=0), 20)
                    rc_x = -flight_speed
                    rc_z = 0
                    
                    if line_type == "VERTICAL":
                        line_stable_counter += 1
                        if line_stable_counter > 5:
                            phase_completed[2] = True
                            flight_phase = 3
                            line_stable_counter = 0
                            for pid in [x_pid, y_pid, z_pid]:
                                pid.initialize()
                            print("[Phase 2→3] 偵測到轉角：切換至下降")
                    else:
                        line_stable_counter = 0

                elif flight_phase == 3:
                    cv2.putText(img_display, "Phase 3: DOWN -> Wait Horiz", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                    
                    target_x = int(w * 0.5)
                    err_x = target_x - cx
                    rc_x = clamp(x_pid.update(err_x, sleep=0), 25)
                    rc_y = -flight_speed
                    rc_z = 0
                    
                    if line_type == "HORIZONTAL":
                        line_stable_counter += 1
                        if line_stable_counter > 5:
                            phase_completed[3] = True
                            flight_phase = 4
                            line_stable_counter = 0
                            for pid in [x_pid, y_pid, z_pid]:
                                pid.initialize()
                            print("[Phase 3→4] 偵測到轉角：切換至右移回家")
                    else:
                        line_stable_counter = 0

                elif flight_phase == 4:
                    cv2.putText(img_display, "Phase 4: RIGHT -> Find ArUco", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                    
                    target_y = int(h * 0.65)
                    err_y = target_y - cy
                    rc_y = clamp(y_pid.update(err_y, sleep=0), 20)
                    rc_x = flight_speed
                    rc_z = 0
                
                drone.send_rc_control(rc_x, rc_z, rc_y, 0)
            else:
                drone.send_rc_control(0, 0, 0, 0)

    cv2.imshow("Tello Wall Track", img_display)

cv2.destroyAllWindows()