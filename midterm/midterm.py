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


drone = Tello()
drone.connect()
drone.streamon()
f = cv2.FileStorage("calibrate.xml", cv2.FILE_STORAGE_READ)
intrinsic = f.getNode("intrinsic").mat()
distortion = f.getNode("distortion").mat()
f.release()


x_pid = PID(kP=5, kI=0.0001, kD=0.1)
y_pid = PID(kP=5, kI=0.0001, kD=0.1)
z_pid = PID(kP=10, kI=0.0001, kD=0.1)
yaw_pid = PID(kP=2, kI=0.0001, kD=0.1)

x_pid.initialize()
y_pid.initialize()
z_pid.initialize()
yaw_pid.initialize()

dictionary = cv2.aruco.Dictionary_get(cv2.aruco.DICT_6X6_250)
parameters = cv2.aruco.DetectorParameters_create()

mission_stage = 1
stage1_complete = False
stage2_complete = False
stage3_complete = False
stage4_complete = False
stage5_complete = False

action_mode = None
action_start_time = 0
action_phase = 0

print("===== 期中賽道系統啟動 =====")
print("按 1: 起飛 | 按 2: 降落 | 按 3: 緊急停止")
print("============================")

while True:
    frame_read = drone.get_frame_read()
    frame = frame_read.frame
    h, w = frame.shape[:2]
    
    markerCorners, markerids, rejectedCandidates = cv2.aruco.detectMarkers(frame, dictionary, parameters=parameters)
    
    x_update = 0
    y_update = 0
    z_update = 0
    yaw_update = 0
    
    cv2.putText(frame, f"Mission Stage: {mission_stage}/5", (10, 30), 
               cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2, cv2.LINE_AA)
    
    if markerids is not None:
        rvec, tvec, _objPoints = cv2.aruco.estimatePoseSingleMarkers(markerCorners, 15, intrinsic, distortion)
        
        frame = cv2.aruco.drawDetectedMarkers(frame, markerCorners, markerids)
        
        closest_idx = int(np.argmin(tvec[:, 0, 2]))
        
        for i in range(rvec.shape[0]):
            frame = cv2.aruco.drawAxis(frame, intrinsic, distortion, rvec[i,:,:], tvec[i,:,:], 10)
            
            x_pos, y_pos, z_pos = tvec[i, 0, 0], tvec[i, 0, 1], tvec[i, 0, 2]
            marker_id_display = int(markerids[i][0])
            color = (0, 255, 255) if i == closest_idx else (0, 255, 0)
            cv2.putText(frame, f"ID:{marker_id_display} x={round(x_pos,1)}, y={round(y_pos,1)}, z={round(z_pos,1)}", 
                       (10, 70 + i*35), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)
        
        i = closest_idx
        marker_id = int(markerids[closest_idx][0])
        
        rotM = np.zeros(shape=(3, 3))
        cv2.Rodrigues(rvec[i], rotM, jacobian=0)
        ypr = cv2.RQDecomp3x3(rotM)[0]
        
        if mission_stage == 1 and (marker_id == 1 or marker_id == 2):
            x_update = tvec[i, 0, 0] - 10
            y_update = -(tvec[i, 0, 1] - (-50))
            z_update = tvec[i, 0, 2] - 75
            
            if abs(z_update) <= 15 and action_mode is None:
                action_mode = f'avoid_marker{marker_id}'
                action_start_time = time.time()
                action_phase = 0
                print(f"第一段：開始避障 Marker {marker_id}")
            
            if action_mode is None:
                yaw_update = ypr[1] * 1.2
                x_update = clamp(x_pid.update(x_update, sleep=0))
                y_update = clamp(y_pid.update(y_update, sleep=0))
                z_update = clamp(z_pid.update(z_update, sleep=0)) * 1.8
                yaw_update = 0
                drone.send_rc_control(int(x_update), int(z_update), int(y_update), int(yaw_update))
            
            cv2.putText(frame, f"Stage 1: Avoiding Marker {marker_id}", (10, h-20), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2, cv2.LINE_AA)
        
        elif mission_stage == 2 and marker_id == 0:
            yaw_update = ypr[1] * 1.75
            x_update = tvec[i, 0, 0] - 10
            y_update = -(tvec[i, 0, 1] + 10) * 2
            z_update = tvec[i, 0, 2] - 85
            
            x_update = clamp(x_pid.update(x_update, sleep=0))
            y_update = clamp(y_pid.update(y_update, sleep=0))
            z_update = clamp(z_pid.update(z_update, sleep=0))
            yaw_update = clamp(yaw_pid.update(yaw_update, sleep=0))
            
            drone.send_rc_control(int(x_update), int(z_update), int(y_update), int(yaw_update))
            
            cv2.putText(frame, "Stage 2: Following Hand Marker", (10, h-20), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 255), 2, cv2.LINE_AA)
        
        elif mission_stage == 3 and marker_id == 3:
            yaw_update = ypr[1] * 1.5
            x_update = tvec[i, 0, 0] + 10
            y_update = -(tvec[i, 0, 1] - (-20))
            z_update = (tvec[i, 0, 2] - 50) * 0.75
            
            if z_update <= 27 and action_mode is None:
                action_mode = 'pass_table_find_marker4'
                action_start_time = time.time()
                action_phase = 0
                print("第三段：穿過桌子並旋轉尋找 Marker 4")
            
            if action_mode is None:
                x_update = clamp(x_pid.update(x_update, sleep=0))
                y_update = clamp(y_pid.update(y_update, sleep=0))
                z_update = clamp(z_pid.update(z_update, sleep=0))
                yaw_update = clamp(yaw_pid.update(yaw_update, sleep=0))
                drone.send_rc_control(int(x_update), int(z_update), int(y_update), int(yaw_update))
            
            cv2.putText(frame, "Stage 3: Passing Under Table", (10, h-20), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 165, 255), 2, cv2.LINE_AA)
        
        elif mission_stage == 4 and marker_id == 4:
            yaw_update = ypr[1] * 1.2
            x_update = tvec[i, 0, 0] + 8
            y_update = -(tvec[i, 0, 1] - 10)
            z_update = (tvec[i, 0, 2] - 75) * 0.5
            
            if abs(z_update) <= 20 and action_mode is None:
                action_mode = 'move_up_pass_board'
                action_start_time = time.time()
                action_phase = 0
                print("第四段：向上移動並穿越板子")
            
            if action_mode is None:
                x_update = clamp(x_pid.update(x_update, sleep=0))
                y_update = clamp(y_pid.update(y_update, sleep=0))
                z_update = clamp(z_pid.update(z_update, sleep=0))
                yaw_update = clamp(yaw_pid.update(yaw_update, sleep=0))
                drone.send_rc_control(int(x_update), int(z_update), int(y_update), int(yaw_update))
            
            cv2.putText(frame, "Stage 4: Passing Over Board", (10, h-20), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 165, 0), 2, cv2.LINE_AA)
        
        elif mission_stage == 5 and marker_id == 5:
            yaw_update = ypr[1] * 1.5
            x_update = tvec[i, 0, 0] - 10
            y_update = -(tvec[i, 0, 1] - (-10))
            z_update = (tvec[i, 0, 2] - 50) * 0.75
            
            if z_update <= 27 and action_mode is None:
                action_mode = 'flip_and_land'
                action_start_time = time.time()
                action_phase = 0
                print("第五段：調整位置並降落")
            
            if action_mode is None:
                x_update = clamp(x_pid.update(x_update, sleep=0))
                y_update = clamp(y_pid.update(y_update, sleep=0))
                z_update = clamp(z_pid.update(z_update, sleep=0))
                yaw_update = clamp(yaw_pid.update(yaw_update, sleep=0))
                drone.send_rc_control(int(x_update), int(z_update), int(y_update), int(yaw_update))
            
            cv2.putText(frame, "Stage 5: Landing on Table", (10, h-20), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2, cv2.LINE_AA)
    else:
        cv2.putText(frame, "No Marker Detected", (10, 70), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 165, 255), 2, cv2.LINE_AA)
        if action_mode is None and drone.is_flying:
            drone.send_rc_control(0, 0, 0, 0)
    
    if action_mode is not None:
        elapsed_time = time.time() - action_start_time
        
        if action_mode == 'avoid_marker1':
            if action_phase == 0:
                drone.send_rc_control(0, 0, -80, 0)
                cv2.putText(frame, "ACTION: Moving Down", (10, h-50), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2, cv2.LINE_AA)
                if elapsed_time >= 1:
                    action_phase = 1
                    action_start_time = time.time()
            elif action_phase == 1:
                drone.send_rc_control(15, 100, 0, 0)
                cv2.putText(frame, "ACTION: Moving Right + Forward", (10, h-50), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2, cv2.LINE_AA)
                if elapsed_time >= 3.5:
                    action_phase = 2
                    action_start_time = time.time()
            elif action_phase == 2:
                drone.send_rc_control(0, 0, 80, 0)
                cv2.putText(frame, "ACTION: Moving Up", (10, h-50), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2, cv2.LINE_AA)
                if elapsed_time >= 1:
                    action_mode = None
                    stage1_complete = True
                    mission_stage = 2
                    print("第一段完成，進入第二段")
        
        elif action_mode == 'avoid_marker2':
            if action_phase == 0:
                drone.send_rc_control(0, 0, -80, 0)
                cv2.putText(frame, "ACTION: Moving Down", (10, h-50), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2, cv2.LINE_AA)
                if elapsed_time >= 1:
                    action_phase = 1
                    action_start_time = time.time()
            elif action_phase == 1:
                drone.send_rc_control(-15, 100, 0, 0)
                cv2.putText(frame, "ACTION: Moving Left + Forward", (10, h-50), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2, cv2.LINE_AA)
                if elapsed_time >= 3.5:
                    action_phase = 2
                    action_start_time = time.time()
            elif action_phase == 2:
                drone.send_rc_control(0, 0, 80, 0)
                cv2.putText(frame, "ACTION: Moving Up", (10, h-50), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2, cv2.LINE_AA)
                if elapsed_time >= 1:
                    action_mode = None
                    stage1_complete = True
                    mission_stage = 2
                    print("第一段完成，進入第二段")
        
        elif action_mode == 'pass_table_find_marker4':
            if action_phase == 0:
                drone.send_rc_control(40, 0, 0, 0)
                cv2.putText(frame, "ACTION: Moving Right", (10, h-50), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2, cv2.LINE_AA)
                if elapsed_time >= 1:
                    action_phase = 1
                    action_start_time = time.time()
            elif action_phase == 1:
                drone.send_rc_control(0, 40, 0, -40)
                cv2.putText(frame, "ACTION: Moving Forward + Rotating", (10, h-50), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2, cv2.LINE_AA)
                if elapsed_time >= 1.5:
                    action_mode = None
                    stage3_complete = True
                    mission_stage = 4
                    print("第三段完成，進入第四段")
        
        elif action_mode == 'move_up_pass_board':
            if action_phase == 0:
                drone.send_rc_control(0, 0, 0, 0)
                cv2.putText(frame, "ACTION: Stopping", (10, h-50), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2, cv2.LINE_AA)
                if elapsed_time >= 0.5:
                    action_phase = 1
                    action_start_time = time.time()
            elif action_phase == 1:
                drone.send_rc_control(0, 0, 60, 0)
                cv2.putText(frame, "ACTION: Moving Up", (10, h-50), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2, cv2.LINE_AA)
                if elapsed_time >= 1.5:
                    action_phase = 2
                    action_start_time = time.time()
            elif action_phase == 2:
                drone.send_rc_control(-40, 40, 0, 0)
                cv2.putText(frame, "ACTION: Passing Over Board", (10, h-50), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2, cv2.LINE_AA)
                if elapsed_time >= 3:
                    action_mode = None
                    stage4_complete = True
                    mission_stage = 5
                    print("第四段完成，進入第五段")
        
        elif action_mode == 'flip_and_land':
            if action_phase == 0:
                drone.send_rc_control(-35, 0, 0, 0)
                cv2.putText(frame, "ACTION: Positioning for Landing", (10, h-50), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2, cv2.LINE_AA)
                if elapsed_time >= 0.5:
                    action_phase = 1
                    action_start_time = time.time()
            elif action_phase == 1:
                drone.send_rc_control(0, 0, 0, 0)
                cv2.putText(frame, "ACTION: Landing...", (10, h-50), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2, cv2.LINE_AA)
                if elapsed_time >= 0.5:
                    drone.land()
                    action_mode = None
                    stage5_complete = True
                    print("第五段完成，任務結束！")
    
    cv2.imshow("Tello Midterm Mission", frame)
    
    key = cv2.waitKey(1) & 0xFF
    if key != 255 and key != -1:
        keyboard(drone, key)
        if key == 27:
            print("按下 ESC，準備降落...")
            drone.land()
            break
    
    if stage5_complete:
        time.sleep(2)
        break

cv2.destroyAllWindows()
drone.streamoff()
print("===== 任務結束 =====")