
import cv2
import numpy as np
import time
from djitellopy import Tello
import os
import math
from collections import deque

class PID:
    def __init__(self, kP=1, kI=0, kD=0):
        self.kP = kP
        self.kI = kI
        self.kD = kD
        self.initialize()

    def initialize(self):
        self.currTime = time.time()
        self.prevTime = self.currTime
        self.prevError = 0
        self.cP = 0
        self.cI = 0
        self.cD = 0

    def update(self, error, sleep=0.01):
        self.currTime = time.time()
        deltaTime = self.currTime - self.prevTime
        if deltaTime <= 0: deltaTime = 1e-4

        deltaError = error - self.prevError
        self.cP = error
        self.cI += error * deltaTime
        self.cD = deltaError / deltaTime

        self.prevTime = self.currTime
        self.prevError = error

        return (self.kP * self.cP) + (self.kI * self.cI) + (self.kD * self.cD)

class PathPlanner:
    def __init__(self):
        self.path_points = []
        self.current_waypoint = 0
        
    def detect_full_path(self, frame):
        h, w = frame.shape[:2]
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (5, 5), 0)
        _, thresh = cv2.threshold(blur, 60, 255, cv2.THRESH_BINARY_INV)
        
        kernel = np.ones((5, 5), np.uint8)
        thresh = cv2.erode(thresh, kernel, iterations=1)
        thresh = cv2.dilate(thresh, kernel, iterations=2)
        
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if not contours:
            return []
        
        valid_contours = []
        for c in contours:
            area = cv2.contourArea(c)
            if area > 500:
                rect = cv2.minAreaRect(c)
                width, height = rect[1]
                if width > 0 and height > 0:
                    aspect_ratio = max(width, height) / min(width, height)
                    if aspect_ratio > 3.0:
                        valid_contours.append(c)
        
        if not valid_contours:
            return []
        
        main_contour = max(valid_contours, key=cv2.contourArea)
        
        epsilon = 0.01 * cv2.arcLength(main_contour, True)
        approx = cv2.approxPolyDP(main_contour, epsilon, False)
        
        path_points = []
        for point in approx:
            x, y = point[0]
            path_points.append((int(x), int(y)))
        
        path_points = self.sort_path_points(path_points, w, h)
        
        self.path_points = path_points
        return path_points
    
    def sort_path_points(self, points, w, h):
        if len(points) < 2:
            return points
        
        sorted_points = sorted(points, key=lambda p: (p[0], p[1]))
        
        return sorted_points
    
    def get_next_waypoint(self):
        if self.current_waypoint < len(self.path_points):
            waypoint = self.path_points[self.current_waypoint]
            return waypoint
        return None
    
    def advance_waypoint(self):
        self.current_waypoint += 1
    
    def visualize_path(self, frame):
        vis = frame.copy()
        
        for i, point in enumerate(self.path_points):
            color = (0, 255, 0) if i == self.current_waypoint else (255, 0, 0)
            cv2.circle(vis, point, 8, color, -1)
            cv2.putText(vis, str(i), point, cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        if len(self.path_points) > 1:
            for i in range(len(self.path_points) - 1):
                cv2.line(vis, self.path_points[i], self.path_points[i+1], (0, 255, 255), 2)
        
        return vis

def clamp(x, max_val=30):
    if x > max_val: return max_val
    if x < -max_val: return -max_val
    return int(x)

def keyboard_control(drone, key):
    print("key:", key)
    fb_speed = 40
    lf_speed = 40
    ud_speed = 50
    degree = 30
    
    if key == ord('1'):
        drone.takeoff()
    if key == ord('2'):
        drone.land()
    if key == ord('3'):
        drone.send_rc_control(0, 0, 0, 0)
    if key == ord('w'):
        drone.send_rc_control(0, fb_speed, 0, 0)
    if key == ord('s'):
        drone.send_rc_control(0, -fb_speed, 0, 0)
    if key == ord('a'):
        drone.send_rc_control(-lf_speed, 0, 0, 0)
    if key == ord('d'):
        drone.send_rc_control(lf_speed, 0, 0, 0)
    if key == ord('z'):
        drone.send_rc_control(0, 0, ud_speed, 0) 
    if key == ord('x'):
        drone.send_rc_control(0, 0, -ud_speed, 0)
    if key == ord('c'):
        drone.send_rc_control(0, 0, 0, degree)
    if key == ord('v'):
        drone.send_rc_control(0, 0, 0, -degree)
    if key == ord('5'):
        print("Height:", drone.get_height())
    if key == ord('6'):
        print("Battery:", drone.get_battery())

def main():
    drone = Tello()
    drone.connect()
    drone.streamon()
    print(f"Battery: {drone.get_battery()}%")

    if not os.path.exists("calibrate.xml"):
        print("Error: calibrate.xml not found!")
        return

    f = cv2.FileStorage("calibrate.xml", cv2.FILE_STORAGE_READ)
    intrinsic = f.getNode("intrinsic").mat()
    distortion = f.getNode("distortion").mat()
    f.release()

    x_pid = PID(kP=0.6, kI=0.0001, kD=0.1)
    y_pid = PID(kP=0.6, kI=0.0001, kD=0.1)
    z_pid = PID(kP=1.0, kI=0.0001, kD=0.12)
    yaw_pid = PID(kP=2.0, kI=0.0001, kD=0.1)

    aruco_dict = cv2.aruco.Dictionary_get(cv2.aruco.DICT_4X4_250)
    parameters = cv2.aruco.DetectorParameters_create()
    TARGET_ID = 6

    path_planner = PathPlanner()

    STATE_IDLE = 0
    STATE_ALIGN_FAR = 1
    STATE_SCAN_PATH = 2
    STATE_APPROACH = 3
    STATE_FOLLOW_PATH = 4
    STATE_RETURN = 5
    STATE_LAND = 6

    current_state = STATE_IDLE
    flight_speed = 10
    waypoint_threshold = 30

    print("===== 路徑規劃版循線系統 =====")
    print("按 1: 起飛並開始")
    print("按 2: 降落")
    print("按 3: 緊急停止")
    print("============================")

    while True:
        frame_read = drone.get_frame_read()
        frame = frame_read.frame
        h, w, _ = frame.shape
        img_display = frame.copy()

        key = cv2.waitKey(1)

        if key != -1:
            keyboard_control(drone, key)
            if key == ord('1'):
                current_state = STATE_ALIGN_FAR
                x_pid.initialize()
                y_pid.initialize()
                z_pid.initialize()
                yaw_pid.initialize()
            elif key == ord('2'):
                current_state = STATE_IDLE
                drone.land()
            elif key == 27:
                print("ESC pressed, landing...")
                drone.land()
                break
        
        if current_state == STATE_IDLE:
            cv2.putText(img_display, "IDLE - Press 1 to Start", (30, 50), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
            drone.send_rc_control(0, 0, 0, 0)

        elif current_state == STATE_ALIGN_FAR:
            cv2.putText(img_display, "Stage 1: Aligning at 60cm", (30, 50), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
            
            corners, ids, _ = cv2.aruco.detectMarkers(frame, aruco_dict, parameters=parameters)
            
            if ids is not None and TARGET_ID in ids:
                idx = np.where(ids == TARGET_ID)[0][0]
                rvec, tvec, _ = cv2.aruco.estimatePoseSingleMarkers(corners, 15, intrinsic, distortion)
                
                curr_x = tvec[idx, 0, 0]
                curr_y = tvec[idx, 0, 1]
                curr_z = tvec[idx, 0, 2]
                
                rotM = np.zeros(shape=(3, 3))
                cv2.Rodrigues(rvec[idx], rotM, jacobian=0)
                ypr = cv2.RQDecomp3x3(rotM)[0]
                yaw_error = ypr[1]
                
                error_x = curr_x
                error_y = -curr_y
                error_z = curr_z - 60
                
                rc_x = clamp(x_pid.update(error_x, sleep=0), 50)
                rc_y = clamp(y_pid.update(error_y, sleep=0), 50)
                rc_z = clamp(z_pid.update(error_z, sleep=0), 50)
                rc_yaw = clamp(yaw_pid.update(yaw_error, sleep=0), 40)
                
                drone.send_rc_control(rc_x, rc_z, rc_y, rc_yaw)
                
                if abs(curr_x) < 15 and abs(curr_y) < 15 and abs(curr_z - 60) < 20:
                    print("Aligned at 60cm! Starting path scan...")
                    current_state = STATE_SCAN_PATH
                    time.sleep(0.5)
            else:
                drone.send_rc_control(0, 0, 0, 0)

        elif current_state == STATE_SCAN_PATH:
            cv2.putText(img_display, "Stage 2: Scanning Path...", (30, 50), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)
            
            drone.send_rc_control(0, 0, 0, 0)
            
            path_points = path_planner.detect_full_path(frame)
            
            if len(path_points) > 0:
                print(f"Path detected! {len(path_points)} waypoints found")
                
                path_vis = path_planner.visualize_path(frame)
                cv2.imshow("Planned Path", path_vis)
                cv2.imwrite("planned_path.jpg", path_vis)
                
                time.sleep(2)
                
                print("Approaching start point...")
                current_state = STATE_APPROACH
            else:
                print("No path detected, retrying...")
                time.sleep(0.5)

        elif current_state == STATE_APPROACH:
            cv2.putText(img_display, "Stage 3: Approaching Start (20cm)", (30, 50), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            
            corners, ids, _ = cv2.aruco.detectMarkers(frame, aruco_dict, parameters=parameters)
            
            if ids is not None and TARGET_ID in ids:
                idx = np.where(ids == TARGET_ID)[0][0]
                rvec, tvec, _ = cv2.aruco.estimatePoseSingleMarkers(corners, 15, intrinsic, distortion)
                
                curr_x = tvec[idx, 0, 0]
                curr_y = tvec[idx, 0, 1]
                curr_z = tvec[idx, 0, 2]
                
                error_x = curr_x
                error_y = -curr_y
                error_z = curr_z - 20
                
                rc_x = clamp(x_pid.update(error_x, sleep=0), 40)
                rc_y = clamp(y_pid.update(error_y, sleep=0), 40)
                rc_z = clamp(z_pid.update(error_z, sleep=0), 40)
                
                drone.send_rc_control(rc_x, rc_z, rc_y, 0)
                
                if abs(curr_x) < 15 and abs(curr_y) < 15 and abs(curr_z - 20) < 15:
                    print("Reached start point! Begin path following...")
                    current_state = STATE_FOLLOW_PATH
                    path_planner.current_waypoint = 0
            else:
                drone.send_rc_control(0, 0, 0, 0)

        elif current_state == STATE_FOLLOW_PATH:
            cv2.putText(img_display, f"Stage 4: Following Path ({path_planner.current_waypoint}/{len(path_planner.path_points)})", 
                       (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 255), 2)
            
            waypoint = path_planner.get_next_waypoint()
            
            if waypoint is None:
                print("Path completed! Returning home...")
                current_state = STATE_RETURN
            else:
                path_vis = path_planner.visualize_path(img_display)
                cv2.circle(path_vis, waypoint, 15, (0, 0, 255), 3)
                img_display = path_vis
                
                target_x, target_y = waypoint
                frame_center_x = w // 2
                frame_center_y = h // 2
                
                error_x = target_x - frame_center_x
                error_y = target_y - frame_center_y
                
                rc_x = clamp(x_pid.update(error_x * 0.1, sleep=0), 20)
                rc_y = clamp(y_pid.update(-error_y * 0.1, sleep=0), 20)
                
                rc_z = flight_speed
                
                drone.send_rc_control(rc_x, rc_z, rc_y, 0)
                
                distance = math.sqrt(error_x**2 + error_y**2)
                if distance < waypoint_threshold:
                    print(f"Waypoint {path_planner.current_waypoint} reached!")
                    path_planner.advance_waypoint()
                    time.sleep(0.2)

        elif current_state == STATE_RETURN:
            cv2.putText(img_display, "Stage 5: Returning Home", (30, 50), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            
            corners, ids, _ = cv2.aruco.detectMarkers(frame, aruco_dict, parameters=parameters)
            
            if ids is not None and TARGET_ID in ids:
                idx = np.where(ids == TARGET_ID)[0][0]
                rvec, tvec, _ = cv2.aruco.estimatePoseSingleMarkers(corners, 15, intrinsic, distortion)
                
                curr_x = tvec[idx, 0, 0]
                curr_y = tvec[idx, 0, 1]
                curr_z = tvec[idx, 0, 2]
                
                error_x = curr_x
                error_y = -curr_y
                error_z = curr_z - 30
                
                rc_x = clamp(x_pid.update(error_x, sleep=0), 30)
                rc_y = clamp(y_pid.update(error_y, sleep=0), 30)
                rc_z = clamp(z_pid.update(error_z, sleep=0), 30)
                
                drone.send_rc_control(rc_x, rc_z, rc_y, 0)
                
                if abs(curr_x) < 10 and abs(curr_y) < 10 and abs(curr_z - 30) < 10:
                    print("Home position reached! Landing...")
                    current_state = STATE_LAND
                    drone.land()
                    time.sleep(2)
                    break
            else:
                drone.send_rc_control(0, 0, 0, 0)

        cv2.imshow("Tello Path Planning", img_display)

    cv2.destroyAllWindows()
    drone.streamoff()
    print("===== 任務結束 =====")

if __name__ == "__main__":
    main()
