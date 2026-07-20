# Introduction to UAV Autonomous Flight and Computer Vision — NYCU, Fall 2025

國立陽明交通大學「無人機自動飛航與電腦視覺概論」課程作業集

## Course Info ｜ 課程資訊

- **Institution:** National Yang Ming Chiao Tung University (NYCU 國立陽明交通大學)
- **Semester:** Fall 2025（114學年度第1學期）
- **Course:** Introduction to UAV Autonomous Flight and Computer Vision 無人機自動飛航與電腦視覺概論（undergraduate, 資工系）
- **Instructor:** 陳冠文 Kuan-Wen Chen
- **Field:** UAV / Computer Vision

## Overview

This repository collects ten labs, a midterm project, and a final project from
the NYCU UAV Visual Control course, which uses the DJI Tello drone as an
experimental platform. It starts from fundamental image processing algorithms
(color filtering, histogram equalization, connected-component analysis),
progresses through camera calibration, ArUco marker pose estimation, and PID
control, and culminates in autonomous flight systems that combine YOLOv7
object detection, face tracking, and multi-stage decision logic. Four local
lab folders (`Lab1`, `Lab2`, `Lab9`, `Final-local`) that had never previously
been pushed to GitHub are also included, alongside the already-published lab
series.
本作業集涵蓋十次無人機視覺控制課程實驗、期中與期末專題，主題涵蓋基礎影像處理、相機校正、
ArUco 姿態估測、PID 控制，直至結合 YOLOv7 物件偵測與人臉追蹤的自主飛行任務。另外收錄四份
先前從未上傳過的本機實驗資料夾。

## Contents ｜ 內容

### Published lab series（已上傳課程實驗，歷史完整保留）

| Folder | Topic | Summary |
|--------|-------|---------|
| [lab01](lab01/) | Basic Image Processing（基礎影像處理） | Color filtering, bilinear interpolation, Sobel edge detection. |
| [lab02](lab02/) | Histogram Processing（直方圖處理） | Histogram equalization, Otsu's thresholding. |
| [lab03](lab03/) | Connected Component Analysis（連通元件分析） | Two-pass CCL, background subtraction for vehicle detection. |
| [lab04](lab04/) | Camera Calibration & AR（相機校正與擴增實境） | Chessboard calibration, perspective transform live projection. |
| [lab05](lab05/) | Tello Connection & Calibration（Tello 連線與校正） | djitellopy, H.264 stream, camera calibration on drone. |
| [lab06](lab06/) | ArUco Pose Estimation（ArUco 姿態估測） | ArUco marker detection, solvePnP, 3D coordinate display. |
| [lab07](lab07/) | ArUco-based Obstacle Avoidance（基於 ArUco 之避障） | PID control, non-blocking obstacle avoidance state machine. |
| [lab08](lab08/) | Person & Face Detection（行人與人臉偵測） | HOG pedestrian detector, Haar face detector, PnP distance estimation. |
| [lab09](lab09/) | YOLOv7 Object Detection（YOLOv7 物件偵測） | Custom model training, real-time inference on video. |
| [lab10](lab10/) | Wall-Line Following Flight（沿牆飛行） | HSV color filtering, contour analysis, trapezoid-path state machine. |
| [midterm](midterm/) | Midterm Racing Course（期中飛行競賽） | 5-stage autonomous mission: avoidance + traversal + tracking + landing. |
| [final](final/) | Final Integrated Mission（期末整合任務） | YOLOv7 object detection, face tracking, multi-task autonomous flight. |

### Local additions（本機新增，先前未上傳，以新 commit 加入）

| Folder | Topic | Summary |
|--------|-------|---------|
| [Lab1](Lab1/) | Basic Image Processing — local copy（本機作業版本） | A separate local attempt at the Lab 1 image-processing questions (color filtering, contrast enhancement, edge detection), structured as `q1_1/`, `q1_2/`, `q2/`, `q3/`. Distinct from the already-published `lab01/`. |
| [Lab2](Lab2/) | Histogram Processing — local copy（本機作業版本） | A separate local attempt at the Lab 2 histogram questions (histogram equalization variants, Otsu's thresholding), structured as `q1_a/`, `q1_b/`, `q2/`. Distinct from the already-published `lab02/`. |
| [Lab9](Lab9/) | YOLOv7 Object Detection — driver script（驅動腳本與示範影片） | The course-specific driver script (`lab9.py`) and Roboflow dataset config (`data.yaml`) written for Lab 9, plus the demo input/output videos, extracted out of a local YOLOv7 clone. The upstream YOLOv7 source code, pretrained/exported weights, training dataset, and training-run checkpoints (several GB) were excluded as third-party/regenerable content — see Notes. |
| [Final-local](Final-local/) | Final Integrated Mission — earlier local draft（本機較早草稿版本） | An earlier, independently-developed local draft of the final project's `final.py` and `camera_cali.py` (verified to differ line-by-line from the version already published under `final/`), plus the YOLOv7 utility modules (`models/`, `utils/`, `pyimagesearch/`) needed to run it. The trained weight file (`best.pt`, ~46MB) was excluded — an identical copy is already preserved in the published `final/best.pt`. |

## Notes

`lab01`–`lab10`, `midterm`, and `final` were merged in directly at the repo
root (the source repository's own commit history — a single initial commit —
has been preserved) since the source repository already used this course-notes
layout. `Lab9`'s local YOLOv7 clone (`yolov7-main/`) excluded the official
YOLOv7 source code, `cfg/`, `tools/`, `deploy/`, `paper/`, `requirements.txt`,
the pretrained/exported weight files (`yolov7-tiny.pt`, `traced_model.pt`), the
Roboflow training/validation image set, and the `runs/` training-checkpoint
directory (~2.5GB) — please install YOLOv7 separately
(https://github.com/WongKinYiu/yolov7) if you need to re-run `lab9.py`.
`Final-local` similarly excludes `best.pt` (already archived under `final/`).
Two small submission zip files (`Lab1.zip`, `Lab2.zip`) that exactly duplicated
the loose files were also excluded. The `Final-local` folder is named with a
hyphen rather than matching-case `Final/` because this filesystem is
case-insensitive and the source repository already has a `final/` folder at
root — an exact-case variant would silently collide with it.
