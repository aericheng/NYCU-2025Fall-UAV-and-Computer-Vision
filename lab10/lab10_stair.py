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

def detect_grid_lines(frame, thresh):
    h, w = thresh.shape
    
    grid_size_w = w // 5
    grid_size_h = h // 5
    center_x = w // 2
    center_y = h // 2
    
    grid_results = []
    positions = [
        (center_x - grid_size_w, center_y - grid_size_h),
        (center_x, center_y - grid_size_h),
        (center_x + grid_size_w, center_y - grid_size_h),
        (center_x - grid_size_w, center_y),
        (center_x, center_y),
        (center_x + grid_size_w, center_y),
        (center_x - grid_size_w, center_y + grid_size_h),
        (center_x, center_y + grid_size_h),
        (center_x + grid_size_w, center_y + grid_size_h),
    ]
    
    line_threshold = 0.15
    
    for i, (start_x, start_y) in enumerate(positions):
        x1 = max(0, start_x)
        y1 = max(0, start_y)
        x2 = min(w, start_x + grid_size_w)
        y2 = min(h, start_y + grid_size_h)
        
        grid_region = thresh[y1:y2, x1:x2]
        
        if grid_region.size > 0:
            white_ratio = np.sum(grid_region == 255) / grid_region.size
            has_line = white_ratio > line_threshold
            grid_results.append(has_line)
        else:
            grid_results.append(False)
    
    return grid_results, positions, grid_size_w, grid_size_h

def draw_grid_overlay(img, grid_results, positions, grid_size_w, grid_size_h):
    for i, (start_x, start_y) in enumerate(positions):
        x1, y1 = max(0, start_x), max(0, start_y)
        x2 = min(img.shape[1], start_x + grid_size_w)
        y2 = min(img.shape[0], start_y + grid_size_h)
        
        color = (0, 255, 0) if grid_results[i] else (0, 0, 255)
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        
        cv2.putText(img, str(i), (x1 + 10, y1 + 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

def analyze_corner(grid_results):
    
    center = grid_results[4]
    
    if not center:
        return 'NONE', 'NO_CORNER'
    
    vertical = grid_results[1] and grid_results[4] and grid_results[7]
    
    horizontal = grid_results[3] and grid_results[4] and grid_results[5]
    
    corner_left_up = grid_results[1] and grid_results[3] and not grid_results[7] and not grid_results[5]
    
    corner_left_down = grid_results[7] and grid_results[3] and not grid_results[1] and not grid_results[5]
    
    corner_up_left = grid_results[1] and grid_results[5] and not grid_results[7] and not grid_results[3]
    
    corner_down_left = grid_results[7] and grid_results[5] and not grid_results[1] and not grid_results[3]
    
    if corner_left_up:
        return 'CORNER', 'LEFT_UP'
    elif corner_left_down:
        return 'CORNER', 'LEFT_DOWN'
    elif corner_up_left:
        return 'CORNER', 'UP_LEFT'
    elif corner_down_left:
        return 'CORNER', 'DOWN_LEFT'
    elif vertical:
        return 'VERTICAL', 'NO_CORNER'
    elif horizontal:
        return 'HORIZONTAL', 'NO_CORNER'
    else:
        return 'UNKNOWN', 'NO_CORNER'

def keyboard_control(drone, key):
    fb_speed = 100
    lf_speed = 100
    ud_speed = 100
    degree = 60

    controls = {
        ord('1'): lambda: drone.takeoff(),
        ord('2'): lambda: drone.land(),
        ord('3'): lambda: (drone.send_rc_control(0, 0, 0, 0), print("stop!!!!")),
        ord('w'): lambda: (drone.send_rc_control(0, fb_speed, 0, 0), print("forward!!!!")),
        ord('s'): lambda: (drone.send_rc_control(0, -fb_speed, 0, 0), print("backward!!!!")),
        ord('a'): lambda: (drone.send_rc_control(-lf_speed, 0, 0, 0), print("left!!!!")),
        ord('d'): lambda: (drone.send_rc_control(lf_speed, 0, 0, 0), print("right!!!!")),
        ord('z'): lambda: (drone.send_rc_control(0, 0, ud_speed, 0), print("down!!!!")),
        ord('x'): lambda: (drone.send_rc_control(0, 0, -ud_speed, 0), print("up!!!!")),
        ord('c'): lambda: (drone.send_rc_control(0, 0, 0, degree), print("rotate!!!!")),
        ord('v'): lambda: (drone.send_rc_control(0, 0, 0, -degree), print("counter rotate!!!!")),
        ord('f'): lambda: (drone.flip('l'), print("flip left!!!!")),
        ord('g'): lambda: (drone.flip('r'), print("flip right!!!!")),
        ord('5'): lambda: print(f"Height: {drone.get_height()} cm"),
        ord('6'): lambda: print(f"Battery: {drone.get_battery()}%")
    }
    
    if key in controls:
        controls[key]()

def get_wall_line_vector(frame):
    h_img, w_img, _ = frame.shape
    
    f2_h, f2_w = h_img // 3, w_img // 3
    frame_small = cv2.resize(frame, (f2_w, f2_h))
    frame_hsv = cv2.cvtColor(frame_small, cv2.COLOR_BGR2HSV)
    frame_gray = cv2.cvtColor(frame_small, cv2.COLOR_BGR2GRAY)
    
    HSV_lower = np.array([101, 190, 69])
    HSV_upper = np.array([110, 247, 107])
    
    mask_hsv = cv2.inRange(frame_hsv, HSV_lower, HSV_upper)
    
    _, mask_gray = cv2.threshold(frame_gray, 100, 255, cv2.THRESH_BINARY_INV)
    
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
                    if aspect_ratio > 3.0:
                        valid_contours.append(c)
        
        if valid_contours:
            c = max(valid_contours, key=lambda x: min(cv2.minAreaRect(x)[1]))
            area = cv2.contourArea(c)
            
            M = cv2.moments(c)
            if M["m00"] != 0:
                cx = int(M["m10"] / M["m00"])
                cy = int(M["m01"] / M["m00"])
                
                [vx, vy, x0, y0] = cv2.fitLine(c, cv2.DIST_L2, 0, 0.01, 0.01)
                vx = float(vx)
                vy = float(vy)
                
                angle = math.degrees(math.atan2(abs(vy), abs(vx)))
                
                if angle < 30:
                    line_type = "HORIZONTAL"
                elif angle > 60:
                    line_type = "VERTICAL"
                else:
                    line_type = "UNKNOWN"
                
                return (cx, cy), area, line_type, thresh
    
    return None, None, None, thresh

print("===== 無人機階梯路徑循線系統 (7階段) =====")
print("路徑：左→上→左→上→左→下→左")
print("按 1: 起飛")
print("按 2: 降落")
print("按 3: 緊急停止")
print("按 ESC: 退出")
print("==========================================")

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

x_pid = PID(kP=2, kI=0.0001, kD=0.1)
y_pid = PID(kP=2, kI=0.0001, kD=0.1)
z_pid = PID(kP=1, kI=0.0001, kD=0.1)
yaw_pid = PID(kP=1, kI=0.0001, kD=0.1)

aruco_dict = cv2.aruco.Dictionary_get(cv2.aruco.DICT_4X4_250)
parameters = cv2.aruco.DetectorParameters_create()

STATE_IDLE, STATE_SEARCH_ARUCO, STATE_TRACK_LINE, STATE_LAND = 0, 1, 2, 3
TARGET_ID = 1
current_state = STATE_IDLE
target_dist = 75
flight_speed = 10


flight_phase = 0
line_stable_counter = 0
phase_start_time = time.time()
phase_completed = [False] * 7
land_marker_counter = 0
stuck_counter = 0

while True:
    frame_read = drone.get_frame_read()
    frame = frame_read.frame
    h, w, _ = frame.shape
    frame_center_x, frame_center_y = w // 2, h // 2
    img_display = frame.copy()
    
    key = cv2.waitKey(1) & 0xFF
    
    if key != 255:
        print(f"Key pressed: {key} ({chr(key) if key < 128 else '?'})")
        keyboard_control(drone, key)
        
        if key == ord('1'):
            current_state = STATE_SEARCH_ARUCO
            for pid in [x_pid, y_pid, z_pid, yaw_pid]:
                pid.initialize()
            flight_phase = line_stable_counter = land_marker_counter = stuck_counter = 0
            phase_completed = [False] * 7
            phase_start_time = time.time()
        elif key == ord('2'):
            current_state = STATE_IDLE
        elif key == 27:
            print("ESC pressed, landing...")
            drone.land()
            break
            
    else:
        if current_state == STATE_IDLE:
            cv2.putText(img_display, "Press '1' to Start Stair Path (7 Phases)", (30, 50), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

        elif current_state == STATE_SEARCH_ARUCO:
            corners, ids, _ = cv2.aruco.detectMarkers(frame, aruco_dict, parameters=parameters)
            
            if ids is not None:
                rvec, tvec, _ = cv2.aruco.estimatePoseSingleMarkers(corners, 15, intrinsic, distortion)
                cv2.aruco.drawDetectedMarkers(img_display, corners, ids)
                
                if TARGET_ID in ids:
                    idx = np.where(ids == TARGET_ID)[0][0]
                    
                    curr_x = tvec[idx, 0, 0]
                    curr_y = tvec[idx, 0, 1]
                    curr_z = tvec[idx, 0, 2]
                    
                    rotM = np.zeros(shape=(3, 3))
                    cv2.Rodrigues(rvec[idx], rotM, jacobian=0)
                    ypr = cv2.RQDecomp3x3(rotM)[0]
                    
                    x_update = curr_x
                    y_update = -curr_y
                    z_update = curr_z - 40
                    
                    x_update = clamp(x_pid.update(x_update, sleep=0))
                    y_update = clamp(y_pid.update(y_update, sleep=0))
                    z_update = clamp(z_pid.update(z_update, sleep=0))
                    yaw_update = clamp(yaw_pid.update(ypr[1], sleep=0))
                    
                    drone.send_rc_control(int(x_update), int(z_update), int(y_update), int(yaw_update))
                    
                    cv2.putText(img_display, f"Aligning ID {TARGET_ID}: x={curr_x:.1f}, y={curr_y:.1f}, z={curr_z:.1f}", 
                               (10, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
                    cv2.putText(img_display, f"Error: x={x_update:.1f}, y={y_update:.1f}, z={z_update:.1f}", 
                               (10, 130), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
                    
                    if abs(curr_x) < 10 and abs(curr_y) < 10 and abs(curr_z - 40) < 5:
                        print(f"Aligned to ArUco {TARGET_ID}! Moving left to find line...")
                        current_state = STATE_TRACK_LINE
                        flight_phase = -1
                        phase_start_time = time.time()
                        line_stable_counter = 0
                        for pid in [x_pid, y_pid]:
                            pid.initialize()
                else:
                    cv2.putText(img_display, f"Searching ArUco ID {TARGET_ID}...", 
                               (10, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                    drone.send_rc_control(0, 0, 0, 0)
            else:
                cv2.putText(img_display, "No ArUco detected", 
                           (10, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                drone.send_rc_control(0, 0, 0, 0)

        elif current_state == STATE_TRACK_LINE:
            if flight_phase == -1:
                cv2.putText(img_display, "Searching for line... Moving LEFT", (10, 30), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
                
                line_result = get_wall_line_vector(frame)
                
                if line_result[0] is not None:
                    (cx, cy), area, line_type, thresh_img = line_result
                    cv2.imshow("Mask", thresh_img)
                    
                    line_stable_counter += 1
                    cv2.putText(img_display, f"Line found! Confirming... ({line_stable_counter}/5)", 
                               (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                    
                    drone.send_rc_control(-8, 0, 0, 0)
                    
                    if line_stable_counter >= 5:
                        print("Line confirmed! Starting Phase 0...")
                        flight_phase = 0
                        phase_start_time = time.time()
                        line_stable_counter = 0
                else:
                    line_stable_counter = 0
                    drone.send_rc_control(-8, 0, 0, 0)
                    
                    elapsed = time.time() - phase_start_time
                    cv2.putText(img_display, f"Searching... {elapsed:.1f}s", 
                               (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                    
                    if elapsed > 15:
                        print("[WARNING] Line search timeout! Landing...")
                        current_state = STATE_LAND
                        drone.land()
            
            else:
                line_result = get_wall_line_vector(frame)
                
                line_direction = 'NONE'
                corner_type = 'NO_CORNER'
                
                if line_result[0] is None:
                    if flight_phase == 6 and phase_completed[5]:
                        line_stable_counter += 1
                        cv2.putText(img_display, f"Phase 6: No line detected, landing... ({line_stable_counter}/15)", 
                                   (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
                        if line_stable_counter < 15:
                            drone.send_rc_control(-flight_speed, 0, 0, 0)
                        else:
                            print("Phase 6 完成！沒有黑線了，準備降落...")
                            current_state = STATE_LAND
                            drone.land()
                    else:
                        cv2.putText(img_display, "Line Lost!", (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                        drone.send_rc_control(0, 0, 0, 0)
                    line_type = None
                else:
                    (cx, cy), area, line_type, thresh_img = line_result
                    
                    grid_results, positions, grid_w, grid_h = detect_grid_lines(frame, thresh_img)
                    line_direction, corner_type = analyze_corner(grid_results)
                    
                    draw_grid_overlay(img_display, grid_results, positions, grid_w, grid_h)
                    
                    cv2.putText(img_display, f"Grid: {line_direction}, Corner: {corner_type}", 
                               (10, h-50), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
                    
                    cv2.imshow("Mask", thresh_img)
                
                rc_x, rc_y = 0, 0

                if line_type is not None:
                    target_y = int(h * 0.65)
                
                if flight_phase == 0:
                    cv2.putText(img_display, "Phase 0: LEFT (1/7)", (10, 30),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                    
                    if line_type == "VERTICAL":
                        target_x = int(w * 0.5)
                        err_x = cx - target_x
                        rc_x = clamp(x_pid.update(err_x, sleep=0), 20)
                        rc_y = 0
                        
                        if abs(err_x) < 30:
                            line_stable_counter += 1
                            stuck_counter = 0
                            if line_stable_counter > 5:
                                phase_completed[0] = True
                                flight_phase = 1
                                line_stable_counter = 0
                                phase_start_time = time.time()
                                for pid in [x_pid, y_pid]:
                                    pid.initialize()
                                print("[Phase 0→1] 垂直線置中：切換至上升")
                        else:
                            line_stable_counter = 0
                            cv2.putText(img_display, f"Aligning Corner X: {err_x}", (10, 60), 
                                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
                    else:
                        err_y = target_y - cy
                        rc_y = clamp(y_pid.update(err_y, sleep=0), 17)
                        rc_x = -flight_speed
                        
                        line_stable_counter = 0
                        stuck_counter += 1
                        if time.time() - phase_start_time > 15 and stuck_counter > 30:
                            print("[WARNING] Phase 0 超時，強制切換")
                            phase_completed[0] = True
                            flight_phase = 1
                            line_stable_counter = stuck_counter = 0
                            phase_start_time = time.time()

                elif flight_phase == 1:
                    cv2.putText(img_display, "Phase 1: UP (2/7) -> Find HORIZONTAL", (10, 30), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                    
                    if line_direction == "HORIZONTAL" or corner_type == "UP_LEFT":
                        target_center_y = int(h * 0.5)
                        err_y = target_center_y - cy
                        rc_y = clamp(y_pid.update(err_y, sleep=0), 20)
                        rc_x = 0
                        
                        if abs(err_y) < 30:
                            line_stable_counter += 1
                            stuck_counter = 0
                            if line_stable_counter > 5:
                                phase_completed[1] = True
                                flight_phase = 2
                                line_stable_counter = 0
                                phase_start_time = time.time()
                                for pid in [x_pid, y_pid]:
                                    pid.initialize()
                                print("[Phase 1→2] 水平線置中：切換至左移")
                        else:
                            line_stable_counter = 0
                            cv2.putText(img_display, f"Aligning Corner Y: {err_y}", (10, 60), 
                                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
                    else:
                        target_x = int(w * 0.5)
                        err_x = cx - target_x
                        rc_x = clamp(x_pid.update(err_x, sleep=0), 20)
                        rc_y = flight_speed
                        
                        line_stable_counter = 0
                        stuck_counter += 1
                        if time.time() - phase_start_time > 15 and stuck_counter > 30:
                            print("[WARNING] Phase 1 超時，強制切換")
                            phase_completed[1] = True
                            flight_phase = 2
                            line_stable_counter = stuck_counter = 0
                            phase_start_time = time.time()

                elif flight_phase == 2:
                    cv2.putText(img_display, "Phase 2: LEFT (3/7) -> Find VERTICAL", (10, 30), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                    
                    err_y = target_y - cy
                    rc_y = clamp(y_pid.update(err_y, sleep=0), 17)
                    rc_x = -flight_speed
                    
                    if line_direction == "VERTICAL" or corner_type == "LEFT_UP":
                        line_stable_counter += 1
                        stuck_counter = 0
                        if line_stable_counter > 5:
                            phase_completed[2] = True
                            flight_phase = 3
                            line_stable_counter = 0
                            phase_start_time = time.time()
                            for pid in [x_pid, y_pid]:
                                pid.initialize()
                            print("[Phase 2→3] 偵測到垂直線：切換至上升")
                    else:
                        line_stable_counter = 0
                        stuck_counter += 1
                        if time.time() - phase_start_time > 15 and stuck_counter > 30:
                            print("[WARNING] Phase 2 超時，強制切換")
                            phase_completed[2] = True
                            flight_phase = 3
                            line_stable_counter = stuck_counter = 0
                            phase_start_time = time.time()

                elif flight_phase == 3:
                    cv2.putText(img_display, "Phase 3: UP (4/7) -> Find HORIZONTAL", (10, 30), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                    
                    target_x = int(w * 0.5)
                    err_x = target_x - cx
                    rc_x = clamp(x_pid.update(err_x, sleep=0), 20)
                    rc_y = flight_speed
                    
                    if line_direction == "HORIZONTAL" or corner_type == "UP_LEFT":
                        line_stable_counter += 1
                        stuck_counter = 0
                        if line_stable_counter > 5:
                            phase_completed[3] = True
                            flight_phase = 4
                            line_stable_counter = 0
                            phase_start_time = time.time()
                            for pid in [x_pid, y_pid]:
                                pid.initialize()
                            print("[Phase 3→4] 偵測到水平線：切換至左移")
                    else:
                        line_stable_counter = 0
                        stuck_counter += 1
                        if time.time() - phase_start_time > 15 and stuck_counter > 30:
                            print("[WARNING] Phase 3 超時，強制切換")
                            phase_completed[3] = True
                            flight_phase = 4
                            line_stable_counter = stuck_counter = 0
                            phase_start_time = time.time()

                elif flight_phase == 4:
                    cv2.putText(img_display, "Phase 4: LEFT (5/7) -> Find VERTICAL", (10, 30), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                    
                    err_y = target_y - cy
                    rc_y = clamp(y_pid.update(err_y, sleep=0), 17)
                    rc_x = -flight_speed
                    
                    if line_direction == "VERTICAL" or corner_type == "LEFT_DOWN":
                        line_stable_counter += 1
                        stuck_counter = 0
                        if line_stable_counter > 5:
                            phase_completed[4] = True
                            flight_phase = 5
                            line_stable_counter = 0
                            phase_start_time = time.time()
                            for pid in [x_pid, y_pid]:
                                pid.initialize()
                            print("[Phase 4→5] 偵測到垂直線：切換至下降")
                    else:
                        line_stable_counter = 0
                        stuck_counter += 1
                        if time.time() - phase_start_time > 15 and stuck_counter > 30:
                            print("[WARNING] Phase 4 超時，強制切換")
                            phase_completed[4] = True
                            flight_phase = 5
                            line_stable_counter = stuck_counter = 0
                            phase_start_time = time.time()

                elif flight_phase == 5:
                    cv2.putText(img_display, "Phase 5: DOWN (6/7) -> Find HORIZONTAL", (10, 30), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                    
                    target_x = int(w * 0.5)
                    err_x = target_x - cx
                    rc_x = clamp(x_pid.update(err_x, sleep=0), 20)
                    rc_y = -flight_speed
                    
                    if line_direction == "HORIZONTAL" or corner_type == "DOWN_LEFT":
                        line_stable_counter += 1
                        stuck_counter = 0
                        if line_stable_counter > 5:
                            phase_completed[5] = True
                            flight_phase = 6
                            line_stable_counter = 0
                            phase_start_time = time.time()
                            for pid in [x_pid, y_pid]:
                                pid.initialize()
                            print("[Phase 5→6] 偵測到水平線：切換至左移回家")
                    else:
                        line_stable_counter = 0
                        stuck_counter += 1
                        if time.time() - phase_start_time > 15 and stuck_counter > 30:
                            print("[WARNING] Phase 5 超時，強制切換")
                            phase_completed[5] = True
                            flight_phase = 6
                            line_stable_counter = stuck_counter = 0
                            phase_start_time = time.time()

                elif flight_phase == 6:
                    cv2.putText(img_display, "Phase 6: LEFT HOME (7/7)", (10, 30),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                    
                    err_y = target_y - cy
                    rc_y = clamp(y_pid.update(err_y, sleep=0), 17)
                    rc_x = -flight_speed
                    
                    line_stable_counter += 1
                    if line_stable_counter > 5:
                        print("[Phase 6] 完成最後階段")
                        phase_completed[6] = True
                
                cv2.putText(img_display, f"Line: {line_type} | Pos: ({cx}, {cy}) | Area: {area:.0f}", 
                           (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 2)
                cv2.circle(img_display, (cx, cy), 10, (0, 255, 0), 2)
                
                drone.send_rc_control(rc_x, 0, rc_y, 0)

        elif current_state == STATE_LAND:
            cv2.putText(img_display, "Landing...", (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            drone.send_rc_control(0, 0, 0, 0)
            time.sleep(1)
            break

    cv2.putText(img_display, f"State: {current_state} | Phase: {flight_phase}/7", 
               (10, h-20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    
    cv2.imshow("Tello - Stair Path (7 Phases)", img_display)

cv2.destroyAllWindows()
drone.streamoff()
print("===== 任務結束 =====")
