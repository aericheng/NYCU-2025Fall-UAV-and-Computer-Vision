"""Extract representative frames from lab09 output_result.mp4"""
import os
import cv2

os.chdir(os.path.dirname(os.path.abspath(__file__)))
os.makedirs("output", exist_ok=True)

video_path = "yolov7-main/output_result.mp4"
cap = cv2.VideoCapture(video_path)
total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
print(f"Total frames: {total}")

targets = [int(total * r) for r in [0.1, 0.4, 0.7]]
saved = 0
idx = 0
while saved < len(targets):
    ret, frame = cap.read()
    if not ret:
        break
    if idx in targets:
        cv2.imwrite(f"output/yolo_detection_frame{idx}.jpg", frame)
        print(f"Saved frame {idx}")
        saved += 1
    idx += 1

cap.release()
print("Done.")
