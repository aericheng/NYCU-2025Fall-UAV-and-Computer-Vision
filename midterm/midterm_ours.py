from dis import dis
from turtle import up
from zlib import Z_PARTIAL_FLUSH
import cv2
from cv2 import drawChessboardCorners
import numpy as np
import time
from djitellopy import Tello
from pyimagesearch.pid import PID
import math

def clamp(x, max_speed_threshold = 50):
    
    if x > max_speed_threshold:
        x = max_speed_threshold
    elif x < -max_speed_threshold:
        x = -max_speed_threshold
    
    return x
def keyboard(self, key):
    print("key:", key)
    fb_speed = 130
    lf_speed = 130
    ud_speed = 130
    degree = 120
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
        self.send_rc_control(0, 0, (-1) * ud_speed, 0)
        print("down!!!!")
    if key == ord('x'):
        self.send_rc_control(0, 0, ud_speed, 0)
        print("up!!!!")
    if key == ord('c'):
        self.send_rc_control(0, 0, 0, degree)
        print("rotate!!!!")
    if key == ord('v'):
        self.send_rc_control(0, 0, 0, (-1) * degree)
        print("counter rotate!!!!")
    if key == ord('5'):
        height = self.get_height()
        print(height)
    if key == ord('6'):
        battery = self.get_battery()
        print (battery)


drone = Tello()
drone.connect()
drone.streamon()
f = cv2.FileStorage("calibrate.xml", cv2.FILE_STORAGE_READ)
intrinsic = f.getNode("intrinsic").mat()
distortion = f.getNode("distortion").mat()
f.release()


x_pid = PID(kP=0.7, kI=0.0001, kD=0.1)
y_pid = PID(kP=0.7, kI=0.0001, kD=0.1)
z_pid = PID(kP=3, kI=0.0001, kD=0.1)
yaw_pid = PID(kP=5, kI=0.0001, kD=0.1)

x_pid.initialize()
y_pid.initialize()
z_pid.initialize()
yaw_pid.initialize()

dictionary = cv2.aruco.Dictionary_get(cv2.aruco.DICT_4X4_250)
parameters = cv2.aruco.DetectorParameters_create()

avoid_mode = None
avoid_start_time = 0
avoid_phase = 0
end = 0
marker_id = None

CTRL_PERIOD = 0.08
last_ctrl = 0.0

print("===== 系統啟動 =====")
print("按 1: 起飛 | 按 2: 降落 | 按 3: 緊急停止")
print("==================")

frame_read = drone.get_frame_read()
while True:
    now = time.time()
    frame = frame_read.frame
    h, w = frame.shape[:2]
    
    markerCorners, markerids, rejectedCandidates = cv2.aruco.detectMarkers(frame, dictionary, parameters=parameters)
    
    x_update = 0
    y_update = 0
    z_update = 0
    yaw_update = 0
    
    if markerids is not None:
        rvec, tvec, _objPoints = cv2.aruco.estimatePoseSingleMarkers(markerCorners, 15, intrinsic, distortion)
        
        frame = cv2.aruco.drawDetectedMarkers(frame, markerCorners, markerids)
        
        closest_idx = int(np.argmin(tvec[:, 0, 2]))
        marker_id = int(markerids[closest_idx][0])
        
        for i in range(len(markerids)):
            mid = int(markerids[i][0])
            x_pos, y_pos, z_pos = tvec[i, 0, 0], tvec[i, 0, 1], tvec[i, 0, 2]
            color = (0, 255, 255) if i == closest_idx else (0, 255, 0)
            cv2.putText(frame, f"ID:{mid} z={round(z_pos,1)}", 
                       (10, 30 + i*30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2, cv2.LINE_AA)
        
        i = closest_idx
        frame = cv2.aruco.drawAxis(frame, intrinsic, distortion, rvec[i,:,:], tvec[i,:,:], 10)
        
        if marker_id == 1:
            x_update = tvec[i, 0, 0]
            y_update = -(tvec[i, 0, 1] - (-20))
            z_update = tvec[i, 0, 2] - 40
            
            if z_update <= 40 and avoid_mode is None:
                avoid_mode = 'right'
                avoid_start_time = time.time()
                avoid_phase = 0
                print("開始右移避障")
            
            if avoid_mode != 'right':
                x_update = clamp(x_pid.update(x_update, sleep=0))
                y_update = clamp(y_pid.update(y_update, sleep=0))
                z_update = clamp(z_pid.update(z_update, sleep=0))
                drone.send_rc_control(int(x_update), int(z_update), int(y_update), 0)
            
            cv2.putText(frame, "Marker #1 - RIGHT", (10, h-20), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2, cv2.LINE_AA)
        
        elif marker_id == 2:
            x_update = tvec[i, 0, 0]
            y_update = -(tvec[i, 0, 1] - (-20))
            z_update = tvec[i, 0, 2] - 40
            
            if z_update <= 40 and avoid_mode is None:
                avoid_mode = 'left'
                avoid_start_time = time.time()
                avoid_phase = 0
                print("開始左移避障")
            
            if avoid_mode != 'left':
                x_update = clamp(x_pid.update(x_update, sleep=0))
                y_update = clamp(y_pid.update(y_update, sleep=0))
                z_update = clamp(z_pid.update(z_update, sleep=0))

                drone.send_rc_control(int(x_update), int(z_update), int(y_update), 0)
            
            cv2.putText(frame, "Marker #2 - LEFT", (10, h-20), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 0), 2, cv2.LINE_AA)
        
        elif marker_id == 0:
            rotM = np.zeros(shape=(3, 3))
            cv2.Rodrigues(rvec[i], rotM, jacobian=0)
            ypr = cv2.RQDecomp3x3(rotM)[0]
            yaw_update = ypr[1] * 2
            x_update = tvec[i,0,0] - 10
            y_update = -(tvec[i,0,1] + 10) * 2
            z_update = tvec[i,0,2] - 20
            x_update = clamp(x_pid.update(x_update, sleep=0))
            y_update = clamp(y_pid.update(y_update, sleep=0))
            z_update = clamp(z_pid.update(z_update, sleep=0)) * 1.5
            yaw_update = clamp(yaw_pid.update(yaw_update, sleep=0)) * 2
            drone.send_rc_control(int(x_update), int(z_update), int(y_update), int(yaw_update))
            cv2.putText(frame, "Marker #0 - Follow", (10, h-20), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 255), 2, cv2.LINE_AA)
        
        elif marker_id == 3:
            rotM = np.zeros(shape=(3, 3))
            cv2.Rodrigues(rvec[i], rotM, jacobian=0)
            ypr = cv2.RQDecomp3x3(rotM)[0]
            yaw_update = ypr[1] * 1.2
            
            x_update = tvec[i, 0, 0]
            y_update = -(tvec[i, 0, 1] - (-10))
            z_update = tvec[i, 0, 2] - 60
            
            if z_update <= 40 and abs(yaw_update) <= 5 and avoid_mode is None:
                avoid_mode = 'down'
                avoid_start_time = time.time()
                avoid_phase = 0
                print("開始向下避障")
            
            if avoid_mode != 'down':
                x_update = clamp(x_pid.update(x_update, sleep=0))
                y_update = clamp(y_pid.update(y_update, sleep=0))
                z_update = clamp(z_pid.update(z_update, sleep=0))
                yaw_update = clamp(yaw_pid.update(yaw_update, sleep=0))
                drone.send_rc_control(int(x_update), int(z_update), int(y_update), int(yaw_update))
            
            align_status = f"yaw:{round(ypr[1],1)} z:{round(tvec[i,0,2],1)}"
            cv2.putText(frame, f"Marker #3 - Aligning: {align_status}", (10, h-20), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 165, 255), 2, cv2.LINE_AA)
        
        elif marker_id == 4:
            rotM = np.zeros(shape=(3, 3))
            cv2.Rodrigues(rvec[i], rotM, jacobian=0)
            ypr = cv2.RQDecomp3x3(rotM)[0]
            yaw_update = ypr[1] * 1.2
            
            x_update = tvec[i, 0, 0] - 0
            y_update = -(tvec[i, 0, 1] - 0)
            z_update = tvec[i, 0, 2] - 80
            
            if abs(z_update) <= 15 and abs(yaw_update) <= 5 and avoid_mode is None:
                avoid_mode = "up"
                avoid_start_time = time.time()
                avoid_phase = 0
                print("Marker 4 已對齊，開始避障動作")
            
            if avoid_mode != "up":
                x_update = clamp(x_pid.update(x_update, sleep=0))
                y_update = clamp(y_pid.update(y_update, sleep=0))
                z_update = clamp(z_pid.update(z_update, sleep=0))
                yaw_update = clamp(yaw_pid.update(yaw_update, sleep=0))
                drone.send_rc_control(int(x_update), int(z_update), int(y_update), int(yaw_update))
            
            align_status = f"x:{round(tvec[i,0,0],1)} y:{round(tvec[i,0,1],1)} z:{round(tvec[i,0,2],1)} yaw:{round(ypr[1],1)}"
            cv2.putText(frame, f"Marker #4 - Aligning: {align_status}", (10, h-20), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 165, 0), 2, cv2.LINE_AA)
        
        elif marker_id == 5:
            
            rotM = np.zeros(shape=(3, 3))
            cv2.Rodrigues(rvec[i], rotM, jacobian=0)
            ypr = cv2.RQDecomp3x3(rotM)[0]
            yaw_update = ypr[1] * 1.2
            x_update = tvec[i, 0, 0]
            y_update = -(tvec[i, 0, 1] - (-20))
            z_update = tvec[i, 0, 2] - 150
        
            x_update = clamp(x_pid.update(x_update, sleep=0))
            y_update = clamp(y_pid.update(y_update, sleep=0))
            z_update = clamp(z_pid.update(z_update, sleep=0))
            yaw_update = clamp(yaw_pid.update(yaw_update, sleep=0))
            drone.send_rc_control(int(x_update), int(z_update), int(y_update), int(yaw_update))
            
            if z_update <= 10:
                drone.land()
            
            cv2.putText(frame, "Marker #5 - Landing", (10, h-20), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2, cv2.LINE_AA)
    else:
        cv2.putText(frame, "No Marker Detected", (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 165, 255), 2, cv2.LINE_AA)
        if avoid_mode is None:
            drone.send_rc_control(0, 0, 0, 0)
    
    if avoid_mode is not None:
        elapsed_time = time.time() - avoid_start_time
        
        if avoid_mode == 'right':
            if avoid_phase == 0:
                drone.send_rc_control(40, 0, 0, 0)
                cv2.putText(frame, "AVOIDING: Moving Right", (10, h-20), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2, cv2.LINE_AA)
                if elapsed_time >= 1:
                    avoid_phase = 0
                    avoid_mode = None
                    print("右移避障完成")
        
        elif avoid_mode == 'left':
            if avoid_phase == 0:
                drone.send_rc_control(-40, 0, 0, 0)
                cv2.putText(frame, "AVOIDING: Moving Left", (10, h-20), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2, cv2.LINE_AA)
                if elapsed_time >= 1.0:
                    avoid_phase = 0
                    avoid_mode = None
                    print("左移避障完成")
                    
        elif avoid_mode == 'down':
            if avoid_phase == 0:
                drone.send_rc_control(0, 0, -40, 0)
                cv2.putText(frame, "AVOIDING: Moving Down", (10, h-20), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2, cv2.LINE_AA)
                if elapsed_time >= 1.7:
                    avoid_phase = 1
                    avoid_start_time = time.time()
            elif avoid_phase == 1:
                drone.send_rc_control(0, 50, 0, 0)
                cv2.putText(frame, "AVOIDING: Moving Forward", (10, h-20), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2, cv2.LINE_AA)
                if elapsed_time >= 4.3:
                    avoid_phase = 2
                    avoid_start_time = time.time()
            elif avoid_phase == 2:
                drone.send_rc_control(0, 0, 0, 60)
                cv2.putText(frame, "AVOIDING: Turning Right", (10, h-20), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2, cv2.LINE_AA)
                if elapsed_time >= 2.1:
                    avoid_start_time = time.time()
                    avoid_phase = 3
            elif avoid_phase == 3:
                drone.send_rc_control(0, -30, 0, 0)
                cv2.putText(frame, "AVOIDING: Moving Back", (10, h-20), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2, cv2.LINE_AA)
                if elapsed_time >= 2.0:
                    avoid_start_time = time.time()
                    avoid_phase = 4
            elif avoid_phase == 4:
                drone.send_rc_control(0, 0, 50, 0)
                cv2.putText(frame, "AVOIDING: Moving Up", (10, h-20), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2, cv2.LINE_AA)
                if elapsed_time >= 2.5 or marker_id == 4:
                    drone.send_rc_control(0, 0, 0, 0)
                    avoid_mode = None
                    avoid_phase = 0
                    print("Down & Up避障完成")
                    
        elif avoid_mode == 'up':
            if avoid_phase == 0:
                drone.send_rc_control(0, 0, 40, 0)
                cv2.putText(frame, "AVOIDING: Moving Up", (10, h-20), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2, cv2.LINE_AA)
                if elapsed_time >= 2.0:
                    avoid_phase = 1
                    avoid_start_time = time.time()
            elif avoid_phase == 1:
                drone.send_rc_control(-40, 0, 0, 0)
                cv2.putText(frame, "AVOIDING: Moving Left", (10, h-20), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2, cv2.LINE_AA)
                if elapsed_time >= 2 or marker_id == 5:
                    avoid_mode = None
                    avoid_phase = 0
                    print("Marker 4避障完成")
    
    cv2.imshow("Tello Camera", frame)
    
    key = cv2.waitKey(1) & 0xFF
    if key != 255 and key != -1:
        keyboard(drone, key)
        if key == 27:
            print("按下 ESC，準備降落...")
            drone.land()
            break