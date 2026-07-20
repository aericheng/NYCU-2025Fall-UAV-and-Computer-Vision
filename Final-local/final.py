import cv2
import numpy as np
import time
import math
import torch
from torchvision import transforms
from djitellopy import Tello
from pyimagesearch.pid import PID
from pyimagesearch.objcenter import ObjCenter

from models.experimental import attempt_load
from utils.datasets import letterbox
from utils.general import non_max_suppression_kpt, scale_coords

# =========================================
# 1. 輔助函式與視覺處理 
# =========================================

def clamp(x, max_val=50):
    return max(min(x, max_val), -max_val)

def get_wall_line_vector(frame):
    """
    偵測牆面黑線，分辨 水平/垂直 (來自 lab11_stair.py)
    """
    h_img, w_img = frame.shape[:2]
    # 縮小影像加速
    small_h, small_w = h_img // 3, w_img // 3
    frame_small = cv2.resize(frame, (small_w, small_h))
    
    # 針對黑線的處理 (HSV + Gray 混合)
    frame_hsv = cv2.cvtColor(frame_small, cv2.COLOR_BGR2HSV)
    frame_gray = cv2.cvtColor(frame_small, cv2.COLOR_BGR2GRAY)
    
    # 藍色膠帶遮罩 (依據 lab11 設定)
    mask_hsv = cv2.inRange(frame_hsv, np.array([101, 190, 69]), np.array([110, 247, 107]))
    _, mask_gray = cv2.threshold(frame_gray, 100, 255, cv2.THRESH_BINARY_INV)
    
    thresh = cv2.bitwise_or(mask_hsv, mask_gray)
    kernel = np.ones((3, 3), np.uint8)
    thresh = cv2.erode(thresh, kernel, iterations=1)
    thresh = cv2.dilate(thresh, kernel, iterations=3)
    
    thresh = cv2.resize(thresh, (w_img, h_img)) # 還原大小
    
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    if contours:
        # 過濾雜訊與 ArUco
        valid_contours = [c for c in contours if cv2.contourArea(c) > 800]
        if valid_contours:
            # 找最粗的線
            c = max(valid_contours, key=lambda x: min(cv2.minAreaRect(x)[1]))
            M = cv2.moments(c)
            if M["m00"] != 0:
                cx = int(M["m10"] / M["m00"])
                cy = int(M["m01"] / M["m00"])
                
                # 擬合直線判斷角度
                [vx, vy, x0, y0] = cv2.fitLine(c, cv2.DIST_L2, 0, 0.01, 0.01)
                angle = math.degrees(math.atan2(abs(vy), abs(vx)))
                
                line_type = "UNKNOWN"
                if angle < 30: line_type = "HORIZONTAL"
                elif angle > 60: line_type = "VERTICAL"
                
                return (cx, cy), cv2.contourArea(c), line_type, thresh

    return None, None, None, thresh

def analyze_grid(thresh):
    """
    九宮格與轉角分析 (來自 lab11_stair.py)
    """
    h, w = thresh.shape
    grid_w, grid_h = w // 5, h // 5
    cx, cy = w // 2, h // 2
    
    # 九宮格位置定義
    grids = [
        thresh[cy-grid_h:cy, cx-grid_w:cx],       # 0: 左上
        thresh[cy-grid_h:cy, cx:cx+grid_w],       # 1: 中上
        thresh[cy-grid_h:cy, cx+grid_w:cx+2*grid_w], # 2: 右上
        thresh[cy:cy+grid_h, cx-grid_w:cx],       # 3: 左中
        thresh[cy:cy+grid_h, cx:cx+grid_w],       # 4: 中中 (中心)
        thresh[cy:cy+grid_h, cx+grid_w:cx+2*grid_w], # 5: 右中
        thresh[cy+grid_h:cy+2*grid_h, cx-grid_w:cx], # 6: 左下
        thresh[cy+grid_h:cy+2*grid_h, cx:cx+grid_w], # 7: 中下
        thresh[cy+grid_h:cy+2*grid_h, cx+grid_w:cx+2*grid_w] # 8: 右下
    ]
    
    # 判斷每格是否有線
    g = []
    for grid in grids:
        if grid.size > 0:
            white_ratio = np.sum(grid == 255) / grid.size
            g.append(white_ratio > 0.15)
        else:
            g.append(False)
            
    # 對應 lab11 的索引轉換 (lab11原始碼索引與上述略有不同，此處簡化邏輯)
    # 假設 g 索引如上: 0 1 2 / 3 4 5 / 6 7 8
    
    line_dir = 'NONE'
    corner = 'NO_CORNER'
    
    if g[4]: # 中心有線
        if g[1] and g[7]: line_dir = 'VERTICAL'
        if g[3] and g[5]: line_dir = 'HORIZONTAL'
        
        # 轉角判斷
        if g[1] and g[3]: corner = 'LEFT_UP'     # 上+左
        if g[7] and g[3]: corner = 'LEFT_DOWN'   # 下+左
        if g[1] and g[5]: corner = 'UP_LEFT'     # 上+右 (實際是向左轉的上左角)
        if g[7] and g[5]: corner = 'DOWN_LEFT'   # 下+右
        
    return line_dir, corner

# =========================================
# 2. 控制器與鍵盤 (整合自 Midterm_ours)
# =========================================

class DroneController:
    def __init__(self):
        self.drone = Tello()
        self.drone.connect()
        self.drone.streamon()
        
        # PID 初始化 (依據 midterm 調整參數)
        # Phase 1 & 3 一般飛行用
        self.pid_gen = [
            PID(kP=0.7, kI=0.0001, kD=0.1), # X
            PID(kP=0.7, kI=0.0001, kD=0.1), # Y (Depth)
            PID(kP=3.0, kI=0.0001, kD=0.1), # Z (Height)
            PID(kP=1.5, kI=0.0001, kD=0.1)  # Yaw
        ]
        
        # Phase 2 循線專用 (依據 lab11 調整參數，反應需較快)
        self.pid_line = [
            PID(kP=2.0, kI=0.0001, kD=0.1), # X (左右修正)
            PID(kP=2.0, kI=0.0001, kD=0.1), # Y (前後修正)
            PID(kP=2.0, kI=0.0001, kD=0.1), # Z
            PID(kP=1.0, kI=0.0001, kD=0.1)  # Yaw
        ]
        
        for p in self.pid_gen + self.pid_line:
            p.initialize()
            
        # 視覺模組
        self.obj_center = ObjCenter("haarcascade_frontalface_default.xml")
        self.aruco_dict = cv2.aruco.Dictionary_get(cv2.aruco.DICT_4X4_250)
        self.aruco_params = cv2.aruco.DetectorParameters_create()
        
        # 讀取校正參數
        try:
            f = cv2.FileStorage("calibrate.xml", cv2.FILE_STORAGE_READ)
            self.intrinsic = f.getNode("intrinsic").mat()
            self.distortion = f.getNode("distortion").mat()
            f.release()
        except:
            print("Warning: calibrate.xml not found")
            self.intrinsic = None
            self.distortion = None

        # --- YOLOv7 初始化設定 ---
        print("Loading YOLOv7 model...")
        # 設定你的權重檔路徑，建議使用相對路徑
        self.weights = 'best.pt' 
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        # 載入模型
        self.model = attempt_load(self.weights, map_location=self.device)
        if self.device == "cuda":
            self.model = self.model.half().to(self.device)
        else:
            self.model = self.model.float().to(self.device)
            
        self.names = self.model.module.names if hasattr(self.model, 'module') else self.model.names
        print(f"YOLOv7 Model Loaded. Classes: {self.names}")

    def detect_yolov7(self, frame):
        """
        執行 YOLOv7 推論並回傳結果
        回傳: (best_center, best_rect, best_conf, best_class_id)
        """
        # 1. 影像前處理 (Resize + Padding)
        img = letterbox(frame, (640, 640), stride=64, auto=True)[0]
        
        # 2. 轉換為 Tensor
        if self.device == "cuda":
            img = transforms.ToTensor()(img).to(self.device).half().unsqueeze(0)
        else:
            img = transforms.ToTensor()(img).to(self.device).float().unsqueeze(0)
            
        # 3. 推論
        with torch.no_grad():
            output = self.model(img)[0]
            
        # 4. NMS
        output = non_max_suppression_kpt(output, 0.7, 0.65)[0]
        
        best_conf = 0
        best_center = None
        best_rect = None
        best_class_id = -1

        # 5. 處理結果
        if len(output) > 0:
            # 將座標還原回原本 frame 的大小
            output[:, :4] = scale_coords(img.shape[2:], output[:, :4], frame.shape).round()
            
            for *xyxy, conf, cls in output:
                x1, y1, x2, y2 = int(xyxy[0]), int(xyxy[1]), int(xyxy[2]), int(xyxy[3])
                current_conf = float(conf)
                
                # 找信心度最高的物件
                if current_conf > best_conf:
                    best_conf = current_conf
                    w = x2 - x1
                    h = y2 - y1
                    cx = int(x1 + w / 2)
                    cy = int(y1 + h / 2)
                    
                    best_center = (cx, cy)
                    best_rect = (x1, y1, w, h)
                    best_class_id = int(cls)
                    
        return best_center, best_rect, best_conf, best_class_id
    
    def keyboard(self, key):
        """完全保留 midterm_ours.py 的鍵盤控制"""
        fb_speed, lf_speed, ud_speed, degree = 130, 130, 130, 120
        d = self.drone
        
        print(f"Key: {key}")
        if key == ord('1'): d.takeoff()
        if key == ord('2'): d.land()
        if key == ord('3'): d.send_rc_control(0, 0, 0, 0); print("STOP")
        if key == ord('w'): d.send_rc_control(0, fb_speed, 0, 0)
        if key == ord('s'): d.send_rc_control(0, -fb_speed, 0, 0)
        if key == ord('a'): d.send_rc_control(-lf_speed, 0, 0, 0)
        if key == ord('d'): d.send_rc_control(lf_speed, 0, 0, 0)
        if key == ord('z'): d.send_rc_control(0, 0, -ud_speed, 0) # Down
        if key == ord('x'): d.send_rc_control(0, 0, ud_speed, 0)  # Up
        if key == ord('c'): d.send_rc_control(0, 0, 0, degree)
        if key == ord('v'): d.send_rc_control(0, 0, 0, -degree)
        if key == ord('5'): print(f"Height: {d.get_height()}")
        if key == ord('6'): print(f"Bat: {d.get_battery()}")

# =========================================
# 3. 主程式邏輯 (Final Mission)
# =========================================

# =========================================
# 路徑定義 (根據賽道圖片 - 修正版)
# =========================================
# 動作定義: 'U'=Up, 'L'=Left, 'D'=Down
# Melody(美樂蒂): 上→左→上→左→上→左→下→左 (不需略過轉角)
PATH_MELODY = ['U', 'L', 'U', 'L', 'U', 'L', 'D', 'L']

# Carna(卡娜赫拉): 上→左→上→左→下→左→下→左 (第一個「左」時需略過1個轉角)
PATH_Carna = ['U', 'L', 'U', 'L', 'D', 'L', 'D', 'L']

# 特殊規則：卡娜赫拉在第1步(索引1, 'L')時需要略過第一個轉角
Carna_SKIP_CORNERS = {1: 1}  # {步驟索引: 需略過的轉角數}

def main():
    ctrl = DroneController()
    drone = ctrl.drone
    
    # 任務狀態定義
    STATE_IDLE = 0
    STATE_PHASE1_FACE_BOARD = 1
    STATE_PHASE2_LINE_TRACK = 2
    STATE_PHASE1_5_IDENTIFY_DOLL = 15 # 新增: 辨識娃娃決定路徑
    STATE_PHASE3_TABLE_PASS = 3
    STATE_PHASE4_LANDING = 4

    CLS_MELODY = 1
    CLS_Carna = 0
    
    mission_state = STATE_IDLE
    sub_phase = 0 # 用於各階段內的細分步驟
    state_start_time = time.time()
    
    # 路徑選擇變數
    current_doll = "MELODY" # 預設美樂蒂
    current_path = PATH_MELODY
    corner_counter = 0 # 轉角計數器（重要！）
    
    print("===== Final Exam System Ready (Path-Based) =====")
    print("Press '1' to Takeoff (Manual)")
    print("Press 'm' to start Mission from Phase 1")
    
    while True:
        frame_read = drone.get_frame_read()
        frame = frame_read.frame
        h, w = frame.shape[:2]
        img_display = frame.copy()

        # 執行 YOLO 偵測 (每幀都做，或用計數器降頻)
        center, rect, conf, cls_id = ctrl.detect_yolov7(frame)

        if rect is not None:
            (rx, ry, rw, rh) = rect
            label = f"{ctrl.names[cls_id]} {conf:.2f}"
            cv2.rectangle(img_display, (rx, ry), (rx+rw, ry+rh), (255, 0, 0), 2)
            cv2.putText(img_display, label, (rx, ry-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)
        
        # 鍵盤輸入
        key = cv2.waitKey(1) & 0xFF
        if key != 255:
            ctrl.keyboard(key)
            if key == ord('m'): # 開始任務
                mission_state = STATE_PHASE1_FACE_BOARD
                sub_phase = 0
                corner_counter = 0 # 重置計數器
                state_start_time = time.time()
                print(f">>> Mission Start: Phase 1 | Path: {current_doll}")
            if key == 27: # ESC
                drone.land()
                break

        # ============================================
        # Phase 1: 看到人臉 -> 向上飛越板子 [cite: 25, 26, 27]
        # ============================================
        if mission_state == STATE_PHASE1_FACE_BOARD:
            # 使用 ObjCenter 找人臉
            face_center, face_rect, _ = ctrl.obj_center.update(frame, frameCenter=None)
            
            cv2.putText(img_display, "Phase 1: Find Face & Pass Board", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            
            if sub_phase == 0: # 尋找與對齊人臉
                if face_rect is not None:
                    # PID 對齊人臉中心
                    err_x = face_center[0] - w//2
                    err_z = (face_center[1] - h//2) * -1 # y軸相反
                    
                    # 估算距離 (臉越大距離越近)
                    face_w = face_rect[2]
                    
                    # PID Update
                    rc_x = clamp(ctrl.pid_gen[0].update(err_x, sleep=0))
                    rc_z = clamp(ctrl.pid_gen[2].update(err_z, sleep=0))
                    rc_y = 20 # 緩慢前進
                    
                    # 如果臉夠大 (接近板子)，準備上升
                    if face_w > 100: 
                        print("Face Close! Starting Jump Over Board...")
                        sub_phase = 1 # 切換到飛越動作
                        state_start_time = time.time()
                    
                    drone.send_rc_control(int(rc_x), int(rc_y), int(rc_z), 0)
                    cv2.rectangle(img_display, face_rect, (0, 255, 0), 2)
                else:
                    drone.send_rc_control(0, 0, 0, 0) # 沒看到臉就懸停或緩慢自旋找臉
            
            elif sub_phase == 1: # 動作序列：向上 -> 前進 (盲飛穿越)
                elapsed = time.time() - state_start_time
                if elapsed < 2.0: # 上升 2秒
                    drone.send_rc_control(0, 0, 60, 0)
                    cv2.putText(img_display, "Action: Moving UP", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                elif elapsed < 5.0: # 前進穿越 3秒
                    drone.send_rc_control(0, 50, 0, 0)
                    cv2.putText(img_display, "Action: Moving FWD", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                else:
                    # 飛越完成，準備辨識娃娃
                    mission_state = STATE_PHASE1_5_IDENTIFY_DOLL
                    sub_phase = 0
                    state_start_time = time.time()
                    drone.send_rc_control(0, 0, 0, 0)
                    print(">>> Phase 1 Done. Finding Doll...")

        # Phase 1.5: 辨識娃娃決定路徑
        # ============================================
        elif mission_state == STATE_PHASE1_5_IDENTIFY_DOLL:
            # 這裡需要無人機看著娃娃，判斷是哪一隻
            cv2.putText(img_display, f"P1.5: Identify Doll ({current_doll_name})", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
            
            if rect is not None:
                if cls_id == CLS_MELODY:
                    current_path = PATH_MELODY
                    current_doll_name = "MELODY"
                    print("Detected MELODY -> Path set.")
                    sub_phase = 1
                elif cls_id == CLS_Carna:
                    current_path = PATH_Carna
                    current_doll_name = "Carna"
                    print("Detected Carna -> Path set.")
                    sub_phase = 1
            
            # 如果辨識成功或超時，進入 Phase 2
            if sub_phase == 1 or (time.time() - state_start_time > 5.0):
                if sub_phase == 0: print("Timeout! Default to Melody.")
                mission_state = STATE_PHASE2_LINE_TRACK
                sub_phase = 0
                corner_counter = 0
                # 重置 PID
                for p in ctrl.pid_line: p.initialize()
                print(f">>> Phase 2 Start. Path: {current_doll_name}")
        
        # ============================================
        # Phase 2: 依據路徑循線 (支援轉角略過)
        # ============================================
        elif mission_state == STATE_PHASE2_LINE_TRACK:
            # 1. 取得線的資訊
            line_res = get_wall_line_vector(frame)
            (cx, cy), area, line_type, thresh = line_res
            
            # 2. 獲取當前動作指令
            if sub_phase < len(current_path):
                action = current_path[sub_phase]
            else:
                action = 'FINISH'
            
            # 3. 判斷是否需要略過轉角 (僅卡娜赫拉)
            need_skip = 0
            if current_doll == "Carna" and sub_phase in Carna_SKIP_CORNERS:
                need_skip = Carna_SKIP_CORNERS[sub_phase]
            
            cv2.putText(img_display, f"Phase 2: {current_doll} | Step {sub_phase}/{len(current_path)}: {action} | Corners: {corner_counter}", 
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 255), 2)
            if need_skip > 0:
                cv2.putText(img_display, f"[Skip Mode: Need {need_skip} more corners]", 
                           (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            if thresh is not None: cv2.imshow("Line Mask", thresh)
            
            # 4. 九宮格分析
            line_dir, corner = "NONE", "NO_CORNER"
            if thresh is not None:
                line_dir, corner = analyze_grid(thresh)
            
            rc_x, rc_y, rc_z = 0, 0, 0
            target_y = int(h * 0.6) # 線在畫面下方位置
            
            # 5. 判斷任務是否完成
            if action == 'FINISH':
                print(">>> Phase 2 Complete. Switching to Phase 3")
                mission_state = STATE_PHASE3_TABLE_PASS
                sub_phase = 0
                state_start_time = time.time()
            
            elif cx is not None: # 有看到線
                
                # --- 根據動作指令執行對應的循線控制 ---
                
                if action == 'L': # 向左飛 (水平循線)
                    # 控制高度 (Z) 保持線在 target_y
                    rc_z = clamp(ctrl.pid_line[2].update(target_y - cy, sleep=0))
                    rc_x = -18 # 持續向左
                    
                    # 轉彎判斷：看到「垂直線」或「轉角」
                    condition_turn = (line_type == 'VERTICAL') or (corner in ['LEFT_UP', 'LEFT_DOWN'])
                    
                    if condition_turn:
                        # 減速並等待線置中
                        rc_x = clamp(ctrl.pid_line[0].update(cx - w//2, sleep=0)) 
                        if abs(cx - w//2) < 30: # 線在 X 軸中心
                            corner_counter += 1
                            
                            # 檢查是否需要略過此轉角
                            if need_skip > 0:
                                print(f"Corner #{corner_counter} SKIPPED (need {need_skip-1} more)")
                                Carna_SKIP_CORNERS[sub_phase] = need_skip - 1  # 減少需略過數
                                # 繼續向左飛，不切換步驟
                            else:
                                # 正常轉彎
                                sub_phase += 1
                                print(f"Corner #{corner_counter} | LEFT complete -> Next: {current_path[sub_phase] if sub_phase < len(current_path) else 'FINISH'}")
                                ctrl.drone.send_rc_control(0,0,0,0)
                                time.sleep(0.5)
                                for p in ctrl.pid_line: p.initialize()

                elif action == 'U': # 向上飛 (垂直循線)
                    # 控制左右 (X) 保持線在 cx=center
                    rc_x = clamp(ctrl.pid_line[0].update(cx - w//2, sleep=0))
                    rc_z = 25 # 持續向上
                    
                    # 轉彎判斷：看到「水平線」或「轉角」
                    condition_turn = (line_type == 'HORIZONTAL') or (corner in ['UP_LEFT', 'UP_RIGHT', 'LEFT_UP', 'RIGHT_UP'])
                    
                    if condition_turn:
                        # 向上時，看到水平線要飛到接近中心
                        if abs(cy - h//2) < 40: 
                            corner_counter += 1
                            sub_phase += 1
                            print(f"Corner #{corner_counter} | UP complete -> Next: {current_path[sub_phase] if sub_phase < len(current_path) else 'FINISH'}")
                            ctrl.drone.send_rc_control(0,0,0,0)
                            time.sleep(0.5)
                            for p in ctrl.pid_line: p.initialize()

                elif action == 'D': # 向下飛 (垂直循線)
                    # 控制左右 (X) 保持線在 cx=center
                    rc_x = clamp(ctrl.pid_line[0].update(cx - w//2, sleep=0))
                    rc_z = -25 # 持續向下
                    
                    # 轉彎判斷：看到「水平線」或「轉角」
                    condition_turn = (line_type == 'HORIZONTAL') or (corner in ['DOWN_LEFT', 'DOWN_RIGHT', 'LEFT_DOWN', 'RIGHT_DOWN'])
                    
                    if condition_turn:
                        if abs(cy - h//2) < 40:
                            corner_counter += 1
                            sub_phase += 1
                            print(f"Corner #{corner_counter} | DOWN complete -> Next: {current_path[sub_phase] if sub_phase < len(current_path) else 'FINISH'}")
                            ctrl.drone.send_rc_control(0,0,0,0)
                            time.sleep(0.5)
                            for p in ctrl.pid_line: p.initialize()
            
            else:
                # 沒看到線 (Lost)
                # 如果已經完成所有步驟且沒看到線，可能已經到達終點
                if sub_phase >= len(current_path) and (time.time() - state_start_time > 3.0):
                    print("End of path detected (No line). Phase 2 Complete.")
                    mission_state = STATE_PHASE3_TABLE_PASS
                    sub_phase = 0
                    state_start_time = time.time()
                else:
                    cv2.putText(img_display, "LOST LINE!", (w//2, h//2), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,255), 3)
                    # 緊急懸停
                    rc_x, rc_z = 0, 0
            
            drone.send_rc_control(int(rc_x), 0, int(rc_z), 0)

        # ============================================
        # Phase 3: 180轉 -> 鑽桌子 [cite: 9, 10]
        # ============================================
        elif mission_state == STATE_PHASE3_TABLE_PASS:
            elapsed = time.time() - state_start_time
            
            cv2.putText(img_display, "Phase 3: Turn & Pass Table", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 165, 255), 2)

            if sub_phase == 0: # 180度旋轉
                if elapsed < 3.5: # 估計旋轉時間
                    drone.send_rc_control(0, 0, 0, 60) # 右轉
                else:
                    sub_phase = 1
                    print("Turn Complete. Searching for Marker/Face...")
            
            elif sub_phase == 1: # 找 Marker (ID 3) 或是 Face 並且對齊
                # 這裡使用 ArUco 因為比較準確，雖然 PDF 說人臉，但 midterm 顯示 marker 3 在桌子
                corners, ids, _ = cv2.aruco.detectMarkers(frame, ctrl.aruco_dict, parameters=ctrl.aruco_params)
                if ids is not None and 3 in ids: # 假設桌子是 ID 3
                    # 取得 Marker 位置
                    rvec, tvec, _ = cv2.aruco.estimatePoseSingleMarkers(corners, 15, ctrl.intrinsic, ctrl.distortion)
                    idx = np.where(ids == 3)[0][0]
                    
                    x_update = tvec[idx, 0, 0]
                    y_update = -(tvec[idx, 0, 1]) 
                    z_dist = tvec[idx, 0, 2] # 距離
                    
                    # 對齊
                    rc_x = clamp(ctrl.pid_gen[0].update(x_update, sleep=0))
                    rc_z = clamp(ctrl.pid_gen[2].update(y_update, sleep=0)) # 用 Z 軸對齊 Y 誤差
                    
                    if z_dist < 100: # 夠近了
                        print("Aligned with Table. Going Down & Under.")
                        sub_phase = 2
                        state_start_time = time.time()
                    
                    drone.send_rc_control(int(rc_x), 0, int(rc_z), 0)
                else:
                    drone.send_rc_control(0, 0, 0, 0) # 搜尋中
            
            elif sub_phase == 2: # 往下鑽並前進 [cite: 10]
                t = time.time() - state_start_time
                if t < 2.0:
                    drone.send_rc_control(0, 0, -40, 0) # 下降
                elif t < 5.0:
                    drone.send_rc_control(0, 50, 0, 0) # 前進穿過桌底
                else:
                    print(">>> Phase 3 Complete. Switching to Phase 4")
                    mission_state = STATE_PHASE4_LANDING
                    sub_phase = 0
                    state_start_time = time.time()

        # ============================================
        # Phase 4: 90轉 -> 辨識 -> 降落 [cite: 11]
        # ============================================
        elif mission_state == STATE_PHASE4_LANDING:
            elapsed = time.time() - state_start_time
            cv2.putText(img_display, "Phase 4: Turn & Land", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            if sub_phase == 0: # 旋轉 90 度
                if elapsed < 1.8:
                    drone.send_rc_control(0, 0, 0, 60)
                else:
                    sub_phase = 1
                    print("Turn Complete. Landing Decision...")
            
            elif sub_phase == 1:
                # 若沒看到，懸停
                drone.send_rc_control(0, 0, 0, 0)
                
                if rect is not None:
                    if cls_id == CLS_Carna: # 假設美樂蒂在左邊 (請依實際賽道規則調整)
                        print("Found MELODY -> Landing LEFT")
                        drone.send_rc_control(-30, 0, 0, 0) # 左飛
                        time.sleep(2)
                        drone.land()
                        break
                    elif cls_id == CLS_MELODY: # 假設卡娜赫拉在右邊
                        print("Found Carna -> Landing RIGHT")
                        drone.send_rc_control(30, 0, 0, 0) # 右飛
                        time.sleep(2)
                        drone.land()
                        break

                if elapsed > 10.0: # 超時直接降落
                    print("Timeout. Landing.")
                    drone.land()
                    break

        # 顯示畫面
        cv2.imshow("Final Mission", img_display)

if __name__ == "__main__":
    main()