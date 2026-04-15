"""
object_detector.py
==================
YOLOv8 road object detector with SMART distance-based risk.
 
Risk calculation uses BOTH:
  1. Object area in frame
  2. Vertical position (bottom of box in frame)
 
Far objects appear in UPPER half of frame even if large.
Close objects appear in LOWER half of frame.
"""
 
import cv2
import numpy as np
from ultralytics import YOLO
 
 
# ── COCO classes for road detection ──────────────────────────────────────────
CLASS_NAMES = {
    0:  "Person",
    1:  "Bicycle",
    2:  "Car",
    3:  "Motorcycle",
    5:  "Bus",
    6:  "Train",
    7:  "Truck",
    9:  "Traffic Light",
    11: "Stop Sign",
    15: "Cat",
    16: "Dog",
    17: "Horse",
    19: "Cow",
}
 
TARGET_CLASSES = list(CLASS_NAMES.keys())
 
# ── Risk colors BGR ───────────────────────────────────────────────────────────
RISK_COLORS = {
    "HIGH":   (0,   0,   255),
    "MEDIUM": (0,   200, 255),
    "LOW":    (0,   220, 80),
}
 
 
def get_risk(bbox: tuple, frame_h: int, frame_w: int) -> tuple:
    """
    Smart distance-based risk using BOTH position AND size.
 
    Key insight:
      - Far objects → bottom edge is in UPPER half of frame
      - Close objects → bottom edge is in LOWER half of frame
      - We combine bottom_y position + area for accuracy
    """
    x1, y1, x2, y2 = bbox
 
    # Bottom edge position (0.0 = top, 1.0 = bottom of frame)
    bottom_pos  = y2 / frame_h
 
    # Center Y position
    center_y    = ((y1 + y2) / 2) / frame_h
 
    # Area ratio
    box_area    = (x2 - x1) * (y2 - y1)
    frame_area  = frame_h * frame_w
    area_ratio  = box_area / frame_area
 
    # ── Smart scoring ─────────────────────────────────────────────────────
    # Object must BOTH be large AND positioned low in frame to be HIGH RISK
    # This prevents large-but-far objects from being HIGH RISK
 
    if bottom_pos >= 0.80 and area_ratio >= 0.06:
        # Bottom of frame + large = very close
        return "HIGH", "VERY CLOSE"
 
    elif bottom_pos >= 0.80 and area_ratio >= 0.02:
        # Bottom of frame + medium size = nearby
        return "MEDIUM", "NEARBY"
 
    elif bottom_pos >= 0.65 and area_ratio >= 0.08:
        # Mid-lower frame + large = nearby
        return "MEDIUM", "NEARBY"
 
    elif bottom_pos >= 0.65 and area_ratio >= 0.15:
        # Mid-lower frame + very large = close
        return "HIGH", "VERY CLOSE"
 
    elif area_ratio >= 0.20 and bottom_pos >= 0.70:
        # Extremely large + low = very close
        return "HIGH", "VERY CLOSE"
 
    else:
        # Everything else = far
        return "LOW", "FAR"
 
 
class ObjectDetector:
    def __init__(self, model_path="yolov8n.pt", confidence=0.25):
        self.model_path  = model_path
        self.confidence  = confidence
        self.model       = None
        self.frame_count = 0
 
    def load(self):
        print(f"Loading {self.model_path} ...")
        self.model = YOLO(self.model_path)
        dummy = np.zeros((640, 640, 3), dtype=np.uint8)
        self.model(dummy, verbose=False)
        print(f"✅ Model loaded! conf={self.confidence}")
        print(f"   Classes: {', '.join(CLASS_NAMES.values())}")
        print(f"   Risk: Smart distance-based (position + size)")
        return self
 
    def detect(self, frame: np.ndarray) -> dict:
        self.frame_count += 1
        h, w = frame.shape[:2]
 
        results = self.model(
            frame,
            conf    = self.confidence,
            iou     = 0.45,
            imgsz   = 640,
            classes = TARGET_CLASSES,
            verbose = False,
        )
 
        detections        = []
        counts            = {}
        high_risk_objects = []
        risk_counts       = {"HIGH": 0, "MEDIUM": 0, "LOW": 0}
 
        for box in results[0].boxes:
            cls_id = int(box.cls[0])
            conf   = float(box.conf[0])
            x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]
 
            name       = CLASS_NAMES.get(cls_id, f"Object_{cls_id}")
            risk, dist = get_risk((x1, y1, x2, y2), h, w)
 
            risk_counts[risk] += 1
            if risk == "HIGH":
                high_risk_objects.append(name)
 
            detections.append({
                "cls_id": cls_id,
                "name":   name,
                "conf":   conf,
                "bbox":   (x1, y1, x2, y2),
                "color":  RISK_COLORS[risk],
                "risk":   risk,
                "dist":   dist,
            })
            counts[name] = counts.get(name, 0) + 1
 
        # Sort HIGH first
        detections.sort(
            key=lambda d: {"HIGH": 0, "MEDIUM": 1, "LOW": 2}[d["risk"]]
        )
 
        return {
            "detections":        detections,
            "counts":            counts,
            "total":             len(detections),
            "risk_counts":       risk_counts,
            "high_risk_objects": list(set(high_risk_objects)),
            "frame_id":          self.frame_count,
        }
 
    def draw(self, frame: np.ndarray, result: dict) -> np.ndarray:
        vis  = frame.copy()
        h, w = vis.shape[:2]
 
        for det in result["detections"]:
            x1, y1, x2, y2 = det["bbox"]
            color     = det["color"]
            name      = det["name"]
            conf      = det["conf"]
            risk      = det["risk"]
            dist      = det["dist"]
            thickness = 3 if risk == "HIGH" else 2
 
            # Bounding box
            cv2.rectangle(vis, (x1, y1), (x2, y2), color, thickness)
 
            # Corner accents
            cl = max(10, int(min(x2-x1, y2-y1) * 0.15))
            for (cx, cy, dx, dy) in [
                (x1,y1,1,1),(x2,y1,-1,1),
                (x1,y2,1,-1),(x2,y2,-1,-1)
            ]:
                cv2.line(vis,(cx,cy),(cx+dx*cl,cy),color,thickness+1)
                cv2.line(vis,(cx,cy),(cx,cy+dy*cl),color,thickness+1)
 
            # Class + confidence label (above box)
            top_label = f"{name} {conf:.0%}"
            (lw, lh), _ = cv2.getTextSize(
                top_label, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 1)
            ty = max(lh + 6, y1 - 2)
            cv2.rectangle(vis, (x1, ty-lh-5),
                          (x1+lw+8, ty+2), (20,20,20), -1)
            cv2.rectangle(vis, (x1, ty-lh-5),
                          (x1+lw+8, ty+2), color, 1)
            cv2.putText(vis, top_label, (x1+4, ty),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.52, color, 1)
 
            # Risk badge inside top of box
            if risk == "HIGH":
                badge      = "!! HIGH RISK"
                badge_col  = (0, 0, 220)
                text_col   = (255, 255, 255)
            elif risk == "MEDIUM":
                badge      = "~ MED RISK"
                badge_col  = (0, 160, 220)
                text_col   = (0, 0, 0)
            else:
                badge      = "LOW RISK"
                badge_col  = (0, 180, 60)
                text_col   = (0, 0, 0)
 
            (bw, bh), _ = cv2.getTextSize(
                badge, cv2.FONT_HERSHEY_SIMPLEX, 0.44, 1)
            cv2.rectangle(vis, (x1, y1+1),
                          (x1+bw+8, y1+bh+8), badge_col, -1)
            cv2.putText(vis, badge, (x1+4, y1+bh+3),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.44, text_col, 1)
 
            # Distance label at bottom of box
            cv2.putText(vis, dist, (x1+5, y2-6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.44, color, 1)
 
            # Red tint for HIGH RISK
            if risk == "HIGH":
                ov = vis.copy()
                cv2.rectangle(ov, (x1,y1), (x2,y2), (0,0,255), -1)
                cv2.addWeighted(ov, 0.15, vis, 0.85, 0, vis)
 
        # ── Risk summary panel top right ──────────────────────────────────
        rc  = result["risk_counts"]
        px  = w - 225
        ov  = vis.copy()
        cv2.rectangle(ov, (px, 0), (w, 140), (10,15,25), -1)
        cv2.addWeighted(ov, 0.75, vis, 0.25, 0, vis)
 
        cv2.putText(vis, "DISTANCE RISK",
                    (px+6, 20), cv2.FONT_HERSHEY_SIMPLEX,
                    0.52, (200,220,255), 1)
        cv2.putText(vis, f"HIGH  (close)  : {rc['HIGH']}",
                    (px+6, 46), cv2.FONT_HERSHEY_SIMPLEX,
                    0.46, (0,0,255), 1)
        cv2.putText(vis, f"MED   (nearby) : {rc['MEDIUM']}",
                    (px+6, 70), cv2.FONT_HERSHEY_SIMPLEX,
                    0.46, (0,200,255), 1)
        cv2.putText(vis, f"LOW   (far)    : {rc['LOW']}",
                    (px+6, 94), cv2.FONT_HERSHEY_SIMPLEX,
                    0.46, (0,220,80), 1)
        cv2.putText(vis, f"TOTAL          : {result['total']}",
                    (px+6, 118), cv2.FONT_HERSHEY_SIMPLEX,
                    0.46, (180,200,220), 1)
 
        # ── Detected classes bottom left ──────────────────────────────────
        if result["counts"]:
            ov2 = vis.copy()
            ph  = len(result["counts"]) * 20 + 12
            cv2.rectangle(ov2, (0, h-ph), (190, h), (10,15,25), -1)
            cv2.addWeighted(ov2, 0.65, vis, 0.35, 0, vis)
            for i, (cname, cnt) in enumerate(result["counts"].items()):
                cv2.putText(vis, f"{cname}: {cnt}",
                            (6, h - 8 - i*20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.40,
                            (180,210,240), 1)
 
        # ── HIGH RISK alerts bottom center ────────────────────────────────
        for i, obj in enumerate(result["high_risk_objects"]):
            txt = f"!! {obj} VERY CLOSE !!"
            (aw, ah), _ = cv2.getTextSize(
                txt, cv2.FONT_HERSHEY_SIMPLEX, 0.60, 2)
            ax = (w - aw) // 2
            ay = h - 15 - i * 32
            cv2.rectangle(vis,
                          (ax-6, ay-ah-4), (ax+aw+6, ay+6),
                          (0,0,100), -1)
            cv2.putText(vis, txt, (ax, ay),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.60, (0,0,255), 2)
 
        return vis