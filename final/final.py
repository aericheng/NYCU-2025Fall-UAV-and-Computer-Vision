import sys
import time
import math
from pathlib import Path

import cv2
import numpy as np
import torch
from djitellopy import Tello
from pyimagesearch.pid import PID
from torchvision import transforms

from models.experimental import attempt_load
from utils.datasets import letterbox
from utils.general import non_max_suppression_kpt, scale_coords

KNOWN_FACE_WIDTH_CM = 18.0
FACE_FOCAL_LENGTH = (103 * 122) / KNOWN_FACE_WIDTH_CM
FACE_TARGET_DISTANCE_CM = 70.0
FACE_PASS_DISTANCE_CM = 60.0
FACE_TUNNEL_DISTANCE_CM = 65.0
FACE_CENTER_TOL = 50
FACE_HEIGHT_TOL = 45

MIN_MATCH_COUNT = 8
MATCH_CONFIDENCE_THRESHOLD = 0.75

RC_MAX_SPEED = 50
SEARCH_YAW_SPEED = 25

LINE_FORWARD_CM = 180
LINE_STRAFE_CM = 90
LAND_SIDE_OFFSET_CM = 80

YOLO_DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def keyboard(drone, key):
    fb_speed = 40
    lr_speed = 40
    ud_speed = 30
    yaw_speed = 50

    if key == ord("1"):
        drone.takeoff()
        return True
    elif key == ord("2"):
        drone.land()
        return True
    elif key == ord("3"):
        drone.send_rc_control(0, 0, 0, 0)
        print("stop!!!!")
    elif key == ord("w"):
        drone.send_rc_control(0, fb_speed, 0, 0)
        print("forward!!!!")
    elif key == ord("s"):
        drone.send_rc_control(0, -fb_speed, 0, 0)
        print("backward!!!!")
    elif key == ord("a"):
        drone.send_rc_control(-lr_speed, 0, 0, 0)
    elif key == ord("d"):
        drone.send_rc_control(lr_speed, 0, 0, 0)
    elif key == ord("r"):
        drone.send_rc_control(0, 0, ud_speed, 0)
    elif key == ord("f"):
        drone.send_rc_control(0, 0, -ud_speed, 0)
    elif key == ord("c"):
        drone.send_rc_control(0, 0, 0, -yaw_speed)
    elif key == ord("v"):
        drone.send_rc_control(0, 0, 0, yaw_speed)

    return False


def estimate_face_distance(pixel_width: float) -> float:
    if pixel_width <= 0:
        return 0.0
    return (KNOWN_FACE_WIDTH_CM * FACE_FOCAL_LENGTH) / pixel_width


def load_doll_detector():
    weight_path = "best.pt"
    model = attempt_load(weight_path, map_location=YOLO_DEVICE)
    model = model.half() if YOLO_DEVICE == "cuda" else model.float()
    names = model.module.names if hasattr(model, "module") else model.names
    colors = [[int(x) for x in np.random.randint(0, 255, 3)] for _ in names]
    return model, names, colors


def load_camera_calibration():
    calibration_file = "calibrate.xml"
    
    fs = cv2.FileStorage(calibration_file, cv2.FILE_STORAGE_READ)
    if fs.isOpened():
        intrinsic = fs.getNode("intrinsic").mat()
        distortion = fs.getNode("distortion").mat()
        fs.release()
        print("[INFO] 成功載入相機校正參數")
        return intrinsic, distortion
    else:
        print("[WARN] 找不到相機校正檔案，將使用簡單對齊模式")
        return None, None


def detect_doll(frame, model, names, conf_thres=0.6, iou_thres=0.45):
    image = letterbox(frame, (640, 640), stride=64, auto=True)[0]
    tensor = transforms.ToTensor()(image).unsqueeze(0)
    if YOLO_DEVICE == "cuda":
        tensor = tensor.to(YOLO_DEVICE).half()
    else:
        tensor = tensor.to(YOLO_DEVICE).float()

    with torch.no_grad():
        pred = model(tensor)[0]
    pred = non_max_suppression_kpt(pred, conf_thres, iou_thres)[0]
    if pred is None or len(pred) == 0:
        return None

    pred[:, :4] = scale_coords(tensor.shape[2:], pred[:, :4], frame.shape).round()
    best = max(pred, key=lambda d: float(d[4]))
    x1, y1, x2, y2, conf, cls = best.tolist()[:6]
    cx = (x1 + x2) / 2.0
    cy = (y1 + y2) / 2.0
    w = x2 - x1
    h = y2 - y1
    label = names[int(cls)]
    return {
        "bbox": (int(x1), int(y1), int(w), int(h)),
        "center": (cx, cy),
        "label": label,
        "confidence": float(conf),
    }


def perform_move(drone, direction: str, distance_cm: int):
    if distance_cm <= 0:
        return
    try:
        if direction == "forward":
            drone.move_forward(distance_cm)
        elif direction == "back":
            drone.move_back(distance_cm)
        elif direction == "left":
            drone.move_left(distance_cm)
        elif direction == "right":
            drone.move_right(distance_cm)
        elif direction == "up":
            drone.move_up(distance_cm)
        elif direction == "down":
            drone.move_down(distance_cm)
    except Exception as e:
        print(f"[WARN] Move command '{direction} {distance_cm}' failed: {e}")


def clip_speed(val):
    return int(np.clip(val, -RC_MAX_SPEED, RC_MAX_SPEED))


def draw_box(frame, bbox, color, text):
    x, y, w, h = bbox
    cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
    cv2.putText(
        frame,
        text,
        (x, max(20, y - 10)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        color,
        2,
    )


def main():        
    intrinsic, distortion = load_camera_calibration()
    
    aruco_dict = cv2.aruco.Dictionary_get(cv2.aruco.DICT_4X4_250)
    parameters = cv2.aruco.DetectorParameters_create()
    marker_length = 15
    
    DEFAULT_TARGET_Z = 60.0
    DEFAULT_TARGET_Y = 10.0
    DEFAULT_TARGET_X = 0.0
    
    marker_z_pid = PID(kP=0.6, kI=0.0001, kD=0.1)
    marker_y_pid = PID(kP=0.8, kI=0.0001, kD=0.1)
    marker_x_pid = PID(kP=0.7, kI=0.0001, kD=0.1)
    marker_yaw_pid = PID(kP=0.7, kI=0.0001, kD=0.1)

    marker_z_pid.initialize()
    marker_y_pid.initialize()
    marker_x_pid.initialize()
    marker_yaw_pid.initialize()
    
    MAX_SPEED = 20
    TRAVERSE_SPEED = 15
    ESTIMATED_SPEED_CM_S = 15.0
    
    current_seq_idx = 0
    
    doll_model, doll_names, doll_colors = load_doll_detector()

    drone = Tello()
    drone.connect()
    print(f"[INFO] Battery: {drone.get_battery()}%")

    drone.streamon()
    frame_read = drone.get_frame_read()
    
    doll_x_pid = PID(kP=0.7, kI=0.0001, kD=0.1)
    doll_y_pid = PID(kP=0.8, kI=0.0001, kD=0.1)
    doll_z_pid = PID(kP=0.6, kI=0.0001, kD=0.1)
    doll_yaw_pid = PID(kP=0.7, kI=0.0001, kD=0.1)
    
    
    for pid in (doll_x_pid, doll_y_pid, doll_z_pid, doll_yaw_pid,
                marker_x_pid, marker_y_pid, marker_z_pid, marker_yaw_pid):
        pid.initialize()

    current_stage = 0
    current_sub_stage = 0.0
    path_plan = []
    path_index = 0
    remembered_doll_info = None
    
    FLIGHT_SEQUENCE = []

    print("[INFO] Final 賽道流程啟動，按 B 進入自動任務，Q 離開")
    print("[INFO] 手動控制: 1(起飛), 2(降落), 3(停止), W/A/S/D(移動), R/F(升降), C/V(旋轉)")

    while True:
        key = cv2.waitKey(33) & 0xFF
        face_info = None
        doll_info = None
        if key == ord("q"):
            break
        if key == ord("b"):
            current_stage = 1
            current_sub_stage = 1.0
            path_plan = []
            path_index = 0
            remembered_doll_info = None
            for pid in (doll_x_pid, doll_y_pid, doll_z_pid, doll_yaw_pid,
                        marker_x_pid, marker_y_pid, marker_z_pid, marker_yaw_pid):
                pid.initialize()
            print("[STATE] 進入自動模式 Stage 1")

        frame = frame_read.frame
        if frame is None:
            continue

        if key != 255:
            state_changed = keyboard(drone, key)
            if state_changed and key == ord("1"):
                current_stage = 0
                current_sub_stage = 0.0
                print("[STATE] Manual Takeoff. Stage reset to 0")
            elif state_changed and key == ord("2"):
                current_stage = 0
                current_sub_stage = 0.0
                print("[STATE] Manual Land. Stage reset to 0")
            for pid in (doll_x_pid, doll_y_pid, doll_z_pid, doll_yaw_pid,
                        marker_x_pid, marker_y_pid, marker_z_pid, marker_yaw_pid):
                pid.initialize()
            cv2.putText(
                frame,
                "MANUAL OVERRIDE",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 0, 255),
                2,
            )
        elif drone.is_flying:
            corners, ids, rejected = cv2.aruco.detectMarkers(frame, aruco_dict, parameters=parameters)
            markers_seen = {}
            if ids is not None and len(ids) > 0:
                cv2.aruco.drawDetectedMarkers(frame, corners, ids)
                rvecs, tvecs, _ = cv2.aruco.estimatePoseSingleMarkers(corners, marker_length, intrinsic, distortion)
                for i, marker_id in enumerate(ids):
                    markers_seen[int(marker_id[0])] = (rvecs[i], tvecs[i], corners[i])
                    cv2.aruco.drawAxis(frame, intrinsic, distortion, rvecs[i], tvecs[i], 0.1)

            if current_stage in (2, 4):
                doll_info = detect_doll(frame, doll_model, doll_names)

            if current_stage == 1:
                if current_sub_stage == 1.0:
                    perform_move(drone, "forward", 180)
                    time.sleep(1)
                    current_sub_stage = 1.1
                elif current_sub_stage == 1.1:
                    perform_move(drone, "up", 90)
                    
                    current_sub_stage = 1.2
                elif current_sub_stage == 1.2:
                    perform_move(drone, "forward", 220)
                    time.sleep(1)
                    print("[STATE] Stage 1 complete. Entering Stage 2")
                    current_stage = 2
                    current_sub_stage = 2.0
                    perform_move(drone, "down", 90)
                    marker_x_pid.initialize()
                    marker_y_pid.initialize()
                    marker_z_pid.initialize()
                    marker_yaw_pid.initialize()
            elif current_stage == 2:
                if current_sub_stage == 2.0:
                    target_id = None
                    if len(markers_seen) > 0:
                        target_id = list(markers_seen.keys())[0]
                    
                    if target_id is not None:
                        rvec, tvec, _ = markers_seen[target_id]
                        x, y, z = tvec[0]
                        
                        z_error = z - DEFAULT_TARGET_Z
                        y_error = y - DEFAULT_TARGET_Y
                        x_error = x - DEFAULT_TARGET_X
                        
                        R, _ = cv2.Rodrigues(rvec)
                        z_prime = R @ np.array([0, 0, 1])
                        yaw_error_rad = math.atan2(z_prime[0], z_prime[2])
                        yaw_error_deg = math.degrees(yaw_error_rad)
                        
                        fb_val = marker_z_pid.update(z_error, sleep=0.01)
                        ud_val = -marker_y_pid.update(y_error, sleep=0.01)
                        lr_val = marker_x_pid.update(x_error, sleep=0.01)
                        yaw_val = -marker_yaw_pid.update(yaw_error_deg, sleep=0.01)
                        
                        fb_val = np.clip(fb_val, -MAX_SPEED, MAX_SPEED)
                        ud_val = np.clip(ud_val, -MAX_SPEED, MAX_SPEED)
                        lr_val = np.clip(lr_val, -MAX_SPEED, MAX_SPEED)
                        yaw_val = np.clip(yaw_val, -MAX_SPEED, MAX_SPEED)
                        
                        drone.send_rc_control(int(lr_val), int(fb_val), int(ud_val), 0)
                        
                        if abs(x_error) < 30 and abs(z_error) < 60:
                            print("[STATE] Aligned with Start Marker -> Stage 2: Follow Line")
                            current_sub_stage = 2.1
                            line_follow_start_time = time.time()
                            current_seq_idx = 0
                            direction_confidence = 0.0
                            step_start_time = time.time()
                            drone.send_rc_control(0, 0, 0, 0)

                    else:
                        drone.send_rc_control(0, 0, 0, 0)
                        cv2.putText(frame, "Stage 2.0: Searching Start Marker...", (20, 80),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

                elif current_sub_stage == 2.1:
                    if doll_info:
                        print(f"[STATE] Saw doll: {doll_info['label']}, building path")
                        if doll_info["label"] == "carna":
                            FLIGHT_SEQUENCE = [
                                ("left", 170),
                                ("up", 100),
                                ("left", 50),
                                ("down", 50),
                                ("left", 50),
                                ("down", 50),
                                ("left", 150),
                            ]
                        else:
                            FLIGHT_SEQUENCE = [
                                ("left", 70),
                                ("up", 50),
                                ("left", 50),
                                ("up", 50),
                                ("left", 50),
                                ("down", 100),
                                ("left", 240),
                            ]
                        
                        current_sub_stage = 2.2
                        current_seq_idx = 0
                        print(f"[STATE] Flight sequence initialized: {FLIGHT_SEQUENCE}")
                        drone.send_rc_control(0, 0, 0, 0)
                        time.sleep(0.5)
                    else:
                        drone.send_rc_control(0, -2, 0, 0)

                elif current_sub_stage == 2.2:
                    if current_seq_idx < len(FLIGHT_SEQUENCE):
                        direction, distance = FLIGHT_SEQUENCE[current_seq_idx]

                        print(f"[SEQ] Step {current_seq_idx + 1}/{len(FLIGHT_SEQUENCE)}: {direction} {distance} cm")
                        cv2.putText(frame, f"Executing: {direction} {distance}cm", (20, 80),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                        cv2.imshow("Tello Final", frame)
                        cv2.waitKey(100)

                        try:
                            if direction == "left":
                                drone.move_left(distance)
                            elif direction == "right":
                                drone.move_right(distance)
                            elif direction == "up":
                                drone.move_up(distance)
                            elif direction == "down":
                                drone.move_down(distance)
                            elif direction == "forward":
                                drone.move_forward(distance)
                            elif direction == "back":
                                drone.move_back(distance)

                            print(f"[SEQ] Step {current_seq_idx + 1} completed")
                            current_seq_idx += 1
                            time.sleep(1)
                        except Exception as e:
                            print(f"[ERROR] Move failed: {e}")
                            drone.send_rc_control(0, 0, 0, 0)

                    else:
                        print("[STATE] Sequence Complete -> Stage 2.3: Align End Marker")
                        current_sub_stage = 2.3
                        marker_x_pid.initialize()
                        marker_y_pid.initialize()
                        marker_z_pid.initialize()
                        marker_yaw_pid.initialize()
                 
                 
                elif current_sub_stage == 2.3:
                    target_id = None
                    if len(markers_seen) > 0:
                        target_id = list(markers_seen.keys())[0]
                    
                    if target_id is not None:
                        rvec, tvec, _ = markers_seen[target_id]
                        x, y, z = tvec[0]
                        
                        z_error = z - 70
                        y_error = y - DEFAULT_TARGET_Y
                        x_error = x - DEFAULT_TARGET_X
                        
                        R, _ = cv2.Rodrigues(rvec)
                        z_prime = R @ np.array([0, 0, 1])
                        yaw_error_rad = math.atan2(z_prime[0], z_prime[2])
                        yaw_error_deg = math.degrees(yaw_error_rad)
                        
                        fb_val = marker_z_pid.update(z_error, sleep=0.01)
                        ud_val = -marker_y_pid.update(y_error, sleep=0.01)
                        lr_val = marker_x_pid.update(x_error, sleep=0.01)
                        yaw_val = -marker_yaw_pid.update(yaw_error_deg, sleep=0.01)
                        
                        fb_val = np.clip(fb_val, -MAX_SPEED, MAX_SPEED)
                        ud_val = np.clip(ud_val, -MAX_SPEED, MAX_SPEED)
                        lr_val = np.clip(lr_val, -MAX_SPEED, MAX_SPEED)
                        yaw_val = np.clip(yaw_val, -MAX_SPEED, MAX_SPEED)
                        
                        drone.send_rc_control(int(lr_val), int(fb_val), int(ud_val), int(yaw_val))
                        
                        if abs(x_error) < 15 and 20 < abs(z_error) < 30:
                            print("[STATE] Aligned with Start Marker -> Stage 2: Follow Line")
                            current_stage = 3
                            current_sub_stage = 3.0
                            drone.rotate_clockwise(180)
                            line_follow_start_time = time.time()
                            current_seq_idx = 0
                            direction_confidence = 0.0
                            step_start_time = time.time()
                            drone.send_rc_control(0, 0, 0, 0)

                    else:
                        drone.send_rc_control(-10, 0, 0, 0)
                        cv2.putText(frame, "Stage 2.3: Searching Start Marker...", (20, 80),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

            elif current_stage == 3:
                if current_sub_stage == 3.0:
                    perform_move(drone, "forward", 50)
                    time.sleep(1)
                    current_sub_stage = 3.1
                elif current_sub_stage == 3.1:
                    perform_move(drone, "down", 70)
                    time.sleep(1)
                    current_sub_stage = 3.2
                elif current_sub_stage == 3.2:
                    perform_move(drone, "forward", 250)
                    time.sleep(1)
                    drone.rotate_clockwise(-90)
                    perform_move(drone, "up", 70)
                    current_stage = 4
                    current_sub_stage = 4.0
            elif current_stage == 4:
                if current_sub_stage == 4.0:
                    if doll_info:
                        remembered_doll_info = doll_info
                        
                        cx, cy = doll_info["center"]
                        bbox_w = doll_info["bbox"][2]
                        frame_cx = frame.shape[1] / 2.0
                        frame_cy = frame.shape[0] / 2.0

                        x_err = cx - frame_cx
                        y_err = cy - frame_cy
                        
                        distance_cm = estimate_face_distance(bbox_w)
                        z_err = distance_cm - FACE_TARGET_DISTANCE_CM
                        
                        yaw_err = x_err * 0.1

                        lr_vel = clip_speed(doll_x_pid.update(x_err, sleep=0))
                        ud_vel = clip_speed(doll_y_pid.update(-y_err, sleep=0))
                        fb_vel = clip_speed(doll_z_pid.update(z_err, sleep=0))
                        yaw_vel = clip_speed(doll_yaw_pid.update(yaw_err, sleep=0))

                        drone.send_rc_control(lr_vel, fb_vel, ud_vel, yaw_vel)
                        
                        print(f"[DEBUG] Doll alignment - Center: ({cx:.1f}, {cy:.1f}), "
                              f"Error: x={x_err:.1f}, y={y_err:.1f}, z={z_err:.1f}, "
                              f"Dist: {distance_cm:.1f}cm, Label: {doll_info['label']}")

                        if distance_cm <= 80:
                            drone.send_rc_control(0, 0, 0, 0)
                            time.sleep(0.5)
                            print(f"[STATE] Doll '{doll_info['label']}' aligned, moving up 50cm")
                            perform_move(drone, "up", 50)
                            current_sub_stage = 4.1
                    else:
                        drone.send_rc_control(0, 0, 0, 0)
                        print("[DEBUG] Searching for doll...")

                elif current_sub_stage == 4.1:
                    print("[STATE] Moving forward 300cm")
                    perform_move(drone, "forward",60)
                    current_sub_stage = 4.2

                elif current_sub_stage == 4.2:
                    if remembered_doll_info:
                        target_side = "left" if remembered_doll_info["label"] == "carna" else "right"
                        print(f"[STATE] Moving {target_side} 80cm based on doll: {remembered_doll_info['label']}")
                        perform_move(drone, target_side, 80)
                        current_sub_stage = 4.3
                        marker_x_pid.initialize()
                        marker_y_pid.initialize()
                        marker_z_pid.initialize()
                        marker_yaw_pid.initialize()
                    else:
                        print("[STATE] No doll info remembered, defaulting to right")
                        marker_x_pid.initialize()
                        marker_y_pid.initialize()
                        marker_z_pid.initialize()
                        marker_yaw_pid.initialize()

                elif current_sub_stage == 4.3:
                    target_id = None
                    if len(markers_seen) > 0:
                        target_id = list(markers_seen.keys())[0]
                    
                    if target_id is not None:
                        rvec, tvec, _ = markers_seen[target_id]
                        x, y, z = tvec[0]
                        
                        z_error = z - DEFAULT_TARGET_Z
                        y_error = y - DEFAULT_TARGET_Y
                        x_error = x - DEFAULT_TARGET_X
                        
                        R, _ = cv2.Rodrigues(rvec)
                        z_prime = R @ np.array([0, 0, 1])
                        yaw_error_rad = math.atan2(z_prime[0], z_prime[2])
                        yaw_error_deg = math.degrees(yaw_error_rad)
                        
                        fb_val = marker_z_pid.update(z_error, sleep=0.01)
                        ud_val = -marker_y_pid.update(y_error, sleep=0.01)
                        lr_val = marker_x_pid.update(x_error, sleep=0.01)
                        yaw_val = -marker_yaw_pid.update(yaw_error_deg, sleep=0.01)
                        
                        fb_val = np.clip(fb_val, -MAX_SPEED, MAX_SPEED)
                        ud_val = np.clip(ud_val, -MAX_SPEED, MAX_SPEED)
                        lr_val = np.clip(lr_val, -MAX_SPEED, MAX_SPEED)
                        yaw_val = np.clip(yaw_val, -MAX_SPEED, MAX_SPEED)
                        
                        drone.send_rc_control(int(lr_val), int(fb_val), int(ud_val), int(yaw_val))
                        
                        if abs(x_error) < 15 and abs(z_error) < 35:
                            print("[STATE] Final marker aligned! Mission complete, preparing to land.")
                            current_stage = 99
                            current_sub_stage = 99.0
                            drone.send_rc_control(0, 0, 0, 0)

                    else:
                        drone.send_rc_control(0, 0, 0, 0)
                        cv2.putText(frame, "Stage 1: Searching Start Marker...", (20, 80),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

            elif current_stage == 99:
                drone.land()

        stage_text = f"STAGE: {current_stage}.{current_sub_stage}"
        cv2.putText(
            frame,
            stage_text,
            (frame.shape[1] - 260, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 0, 255),
            2,
        )
        cv2.putText(
            frame,
            f"Battery: {drone.get_battery()}%",
            (frame.shape[1] - 260, 70),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2,
        )

        if doll_info is None and current_stage in (2, 4):
            doll_info = detect_doll(frame, doll_model, doll_names)
        if current_stage in (2, 4) and doll_info:
            color = doll_colors[doll_names.index(doll_info["label"])]
            draw_box(
                frame,
                doll_info["bbox"],
                color,
                f"{doll_info['label']} {doll_info['confidence']:.2f}",
            )
            
        cv2.imshow("Tello Final", frame)

    print("[INFO] 降落並關閉串流...")
    if drone.is_flying:
        drone.land()
    drone.streamoff()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
