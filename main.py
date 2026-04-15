"""
main.py  —  Dual Safety System for Autonomous Vehicles
=======================================================
NOVELTY: Combines YOLOv8 road object detection +
         MediaPipe driver drowsiness detection
         into one unified real-time system.

How to run:
    python main.py

Controls:
    Q  →  Quit
    S  →  Save screenshot
    P  →  Pause / Resume
"""

import sys
if sys.stdout.encoding != 'utf-8':
    sys.stdout.reconfigure(encoding='utf-8')
import cv2
import time
import datetime
import numpy as np
from pathlib import Path

from drowsiness_detector import DrowsinessDetector
from object_detector     import ObjectDetector

# ══════════════════════════════════════════════════
#  ⚙  SETTINGS  —  Change these to match your setup
# ══════════════════════════════════════════════════

TRAFFIC_VIDEO = r"C:\Users\jambu\Videos\Screen Recordings\traffic.mp4"
WEBCAM_INDEX   = 0            # 0 = laptop webcam
YOLO_MODEL = "yolov8n.pt"    # yolov8n=fastest | yolov8s | yolov8m=best accuracy
CONFIDENCE     = 0.45
SAVE_OUTPUT    = True         # Save annotated video to outputs/
WINDOW_TITLE   = "Dual Safety System — YOLOv8 + Drowsiness Detection"

# Output folder
Path("outputs").mkdir(exist_ok=True)

# ══════════════════════════════════════════════════

def make_combined_frame(road_frame, driver_frame, road_info, driver_info):
    """
    Combine road + driver frames side by side with
    a unified alert banner at the bottom.

         ┌─────────────────┬──────────────┐
         │   ROAD FEED     │  DRIVER FEED │
         │  (traffic.mp4)  │  (webcam)    │
         │                 │              │
         ├─────────────────┴──────────────┤
         │        ALERT BANNER            │
         └────────────────────────────────┘
    """
    TARGET_H = 400   # Height for both panels

    # Resize road frame
    rh, rw = road_frame.shape[:2]
    road_w  = int(rw * TARGET_H / rh)
    road_r  = cv2.resize(road_frame,  (road_w, TARGET_H))

    # Resize driver frame
    dh, dw  = driver_frame.shape[:2]
    drv_w   = int(dw * TARGET_H / dh)
    drv_r   = cv2.resize(driver_frame, (drv_w, TARGET_H))

    # Side-by-side
    combined = np.hstack([road_r, drv_r])
    cw       = combined.shape[1]

    # ── Section labels ────────────────────────────────────────────────────
    cv2.putText(combined, "ROAD DETECTION (YOLOv8)",
                (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 220, 255), 2)
    cv2.putText(combined, "DRIVER MONITORING (MediaPipe)",
                (road_w + 10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (100, 255, 150), 2)

    # Divider
    cv2.line(combined, (road_w, 0), (road_w, TARGET_H), (60, 80, 100), 2)

    # ── Alert banner ──────────────────────────────────────────────────────
    banner_h  = 60
    banner    = np.zeros((banner_h, cw, 3), dtype=np.uint8)
    banner[:] = (15, 20, 30)

    # Determine combined alert
    drv_alert   = driver_info.get("alert_level", "NO FACE")
    collisions  = road_info.get("collision_warnings", [])

    if drv_alert == "DANGER" or collisions:
        banner_color = (0, 0, 200)
        alert_text   = "🚨  DANGER — "
        if drv_alert == "DANGER":
            alert_text += "DRIVER DROWSY! "
        if collisions:
            alert_text += " | ".join(collisions)
    elif drv_alert == "WARNING":
        banner_color = (0, 100, 220)
        alert_text   = "⚠  WARNING — Driver showing fatigue signs"
    elif drv_alert == "CAUTION":
        banner_color = (0, 160, 180)
        alert_text   = "⚡  CAUTION — Monitor driver closely"
    else:
        banner_color = (0, 160, 80)
        alert_text   = "✅  SYSTEM NORMAL — Road clear, Driver alert"

    # Color strip on left
    cv2.rectangle(banner, (0, 0), (6, banner_h), banner_color, -1)

    cv2.putText(banner, alert_text,
                (16, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (220, 230, 240), 1)

    # Stats row
    total_obj    = road_info.get("total", 0)
    fatigue      = driver_info.get("fatigue_score", 0)
    blinks       = driver_info.get("blinks", 0)
    yawns        = driver_info.get("yawns", 0)
    ts           = datetime.datetime.now().strftime("%H:%M:%S")

    stats = (f"Objects: {total_obj}   |   "
             f"Fatigue: {fatigue}%   |   "
             f"Blinks: {blinks}   |   "
             f"Yawns: {yawns}   |   "
             f"{ts}")
    cv2.putText(banner, stats,
                (16, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (120, 140, 160), 1)

    # Combine everything
    final = np.vstack([combined, banner])
    return final


def main():
    print("=" * 55)
    print("  Dual Safety System — YOLOv8 + Drowsiness Detection")
    print("=" * 55)

    # ── Load models ───────────────────────────────────────────────────────
    print("\n[1/3] Loading YOLOv8 object detector...")
    road_det = ObjectDetector(model_path=YOLO_MODEL, confidence=CONFIDENCE)
    road_det.load()

    print("[2/3] Loading MediaPipe drowsiness detector...")
    drv_det  = DrowsinessDetector()
    print("✅ Drowsiness detector ready")

    # ── Open video sources ────────────────────────────────────────────────
    print(f"[3/3] Opening sources...")
    road_cap = cv2.VideoCapture(TRAFFIC_VIDEO)
    drv_cap  = cv2.VideoCapture(WEBCAM_INDEX)

    if not road_cap.isOpened():
        print(f"❌ Cannot open traffic video: {TRAFFIC_VIDEO}")
        print("   Check the path and try again.")
        return

    if not drv_cap.isOpened():
        print(f"❌ Cannot open webcam (index {WEBCAM_INDEX})")
        print("   Try changing WEBCAM_INDEX to 1")
        return

    print("✅ Both sources opened successfully\n")
    print("Controls: Q = Quit | S = Screenshot | P = Pause")
    print("-" * 55)

    # ── Video writer setup ────────────────────────────────────────────────
    writer = None
    if SAVE_OUTPUT:
        ts      = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        out_path = f"outputs/dual_safety_{ts}.mp4"
        fourcc  = cv2.VideoWriter_fourcc(*"mp4v")
        writer  = cv2.VideoWriter(out_path, fourcc, 20.0, (1, 1))
        # Will be recreated with correct size on first frame
        print(f"📹 Output will be saved to: {out_path}")

    # ── Main loop ─────────────────────────────────────────────────────────
    paused      = False
    frame_n     = 0
    fps_timer   = time.time()
    fps_display = 0.0
    road_info   = {"detections": [], "counts": {}, "total": 0,
                   "collision_warnings": [], "frame_id": 0}
    driver_info = {"face_found": False, "ear": 0, "mar": 0,
                   "is_drowsy": False, "is_yawning": False,
                   "alert_level": "NO FACE", "fatigue_score": 0,
                   "blinks": 0, "yawns": 0}
    last_beep_time = 0

    while True:
        key = cv2.waitKey(1) & 0xFF

        # ── Key controls ─────────────────────────────────────────────────
        if key == ord('q'):
            print("Quit.")
            break
        elif key == ord('p'):
            paused = not paused
            print("PAUSED" if paused else "RESUMED")
        elif key == ord('s'):
            ts  = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            fn  = f"outputs/screenshot_{ts}.jpg"
            cv2.imwrite(fn, final_frame if 'final_frame' in dir() else np.zeros((100,100,3)))
            print(f"📸 Screenshot saved: {fn}")

        if paused:
            cv2.waitKey(50)
            continue

        # ── Read frames ───────────────────────────────────────────────────
        ret_road, road_frame = road_cap.read()
        ret_drv,  drv_frame  = drv_cap.read()

        # Loop traffic video when it ends
        if not ret_road:
            road_cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ret_road, road_frame = road_cap.read()

        if not ret_road:
            print("❌ Cannot read traffic video.")
            break

        # If webcam fails, use black frame
        if not ret_drv or drv_frame is None:
            drv_frame = np.zeros((480, 640, 3), dtype=np.uint8)
            cv2.putText(drv_frame, "No Webcam", (200, 240),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (100,100,100), 2)

        frame_n += 1

        # ── Run detections ────────────────────────────────────────────────
        road_info   = road_det.detect(road_frame)
        driver_info = drv_det.process(drv_frame)

        # ── Draw overlays ─────────────────────────────────────────────────
        road_vis = road_det.draw(road_frame.copy(), road_info)
        drv_vis  = drv_det.draw(drv_frame.copy(),  driver_info)

        # ── Add FPS to road frame ─────────────────────────────────────────
        if frame_n % 15 == 0:
            elapsed     = time.time() - fps_timer
            fps_display = 15.0 / elapsed if elapsed > 0 else 0
            fps_timer   = time.time()
        cv2.putText(road_vis, f"FPS: {fps_display:.1f}",
                    (8, road_vis.shape[0]-8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 220, 100), 1)

        # ── Combine frames ────────────────────────────────────────────────
        final_frame = make_combined_frame(
            road_vis, drv_vis, road_info, driver_info
        )

        # ── Audio Alert ───────────────────────────────────────────────────
        collisions = road_info.get("collision_warnings", [])
        if driver_info.get("is_drowsy") or collisions:
            current_time = time.time()
            if current_time - last_beep_time > 1.0:
                import winsound
                import threading
                freq = 1500 if collisions and not driver_info.get("is_drowsy") else 2000
                threading.Thread(target=lambda: winsound.Beep(freq, 500), daemon=True).start()
                last_beep_time = current_time

        # ── Save output ───────────────────────────────────────────────────
        if SAVE_OUTPUT and writer is not None:
            fh, fw = final_frame.shape[:2]
            if writer.isOpened():
                # Recreate writer with correct size on first frame
                pass
            else:
                writer = cv2.VideoWriter(
                    out_path, fourcc, 20.0, (fw, fh)
                )
            writer.write(final_frame)

        # ── Show window ───────────────────────────────────────────────────
        cv2.imshow(WINDOW_TITLE, final_frame)

        # Print status every 30 frames
        if frame_n % 30 == 0:
            alert = driver_info.get("alert_level", "N/A")
            total = road_info.get("total", 0)
            fat   = driver_info.get("fatigue_score", 0)
            print(f"Frame {frame_n:5d} | FPS={fps_display:5.1f} | "
                  f"Objects={total:2d} | Driver={alert:8s} | Fatigue={fat}%")

    # ── Cleanup ───────────────────────────────────────────────────────────
    road_cap.release()
    drv_cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()
    print("\n✅ Done! Check outputs/ folder for saved video.")


if __name__ == "__main__":
    main()





