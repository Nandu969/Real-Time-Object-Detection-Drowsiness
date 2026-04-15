"""
drowsiness_detector.py
======================
Detects driver drowsiness using:
  - MediaPipe Face Mesh (468 facial landmarks)
  - Eye Aspect Ratio (EAR) algorithm
  - Mouth Aspect Ratio (MAR) for yawn detection

NOVELTY: Combined with YOLOv8 road detection in one unified system.

EAR Algorithm (Soukupova & Cech, 2016):
  EAR = (||p2-p6|| + ||p3-p5||) / (2 * ||p1-p4||)
  When eyes open  → EAR ≈ 0.30
  When eyes closed → EAR < 0.20  → DROWSY
"""

import cv2
import numpy as np
import mediapipe as mp
from scipy.spatial import distance
from collections import deque


# ── MediaPipe landmark indices for eyes & mouth ──────────────────────────────
# Left eye
LEFT_EYE  = [362, 385, 387, 263, 373, 380]
# Right eye
RIGHT_EYE = [33,  160, 158, 133, 153, 144]
# Mouth (for yawn detection)
MOUTH     = [61,  291, 39,  181, 0,   17,  269, 405]

# Thresholds
EAR_THRESHOLD   = 0.22   # Below this = eyes closed (stricter to avoid false positives)
MAR_THRESHOLD   = 0.70   # Above this = yawning
EAR_CONSEC_FRAMES = 20   # Frames eyes must be closed to trigger alert
YAWN_CONSEC_FRAMES = 15  # Frames mouth must be open to trigger yawn


class DrowsinessDetector:
    """
    Real-time driver drowsiness detector.

    Detects:
      1. Eye closure  (EAR < threshold for N frames) → DROWSY
      2. Yawning      (MAR > threshold for N frames) → YAWNING
      3. Score        (0-100 fatigue score)
    """

    def __init__(self):
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.6,
            min_tracking_confidence=0.6,
        )

        # Counters
        self.eye_closed_frames  = 0
        self.yawn_frames        = 0
        self.total_blinks       = 0
        self.total_yawns        = 0

        # Rolling EAR history for fatigue score
        self.ear_history = deque(maxlen=90)   # last 3 seconds at 30fps

        # State flags
        self.is_drowsy   = False
        self.is_yawning  = False
        self.face_found  = False

        # Alert level: NORMAL / WARNING / DANGER
        self.alert_level = "NORMAL"

    # ── Core EAR / MAR calculations ──────────────────────────────────────────

    @staticmethod
    def _ear(landmarks, eye_indices, w, h):
        """Calculate Eye Aspect Ratio for given eye landmarks."""
        pts = np.array(
            [(landmarks[i].x * w, landmarks[i].y * h) for i in eye_indices]
        )
        # Vertical distances
        A = distance.euclidean(pts[1], pts[5])
        B = distance.euclidean(pts[2], pts[4])
        # Horizontal distance
        C = distance.euclidean(pts[0], pts[3])
        return (A + B) / (2.0 * C + 1e-6)

    @staticmethod
    def _mar(landmarks, mouth_indices, w, h):
        """Calculate Mouth Aspect Ratio for yawn detection."""
        pts = np.array(
            [(landmarks[i].x * w, landmarks[i].y * h) for i in mouth_indices]
        )
        A = distance.euclidean(pts[2], pts[6])
        B = distance.euclidean(pts[3], pts[5])
        C = distance.euclidean(pts[0], pts[4])
        return (A + B) / (2.0 * C + 1e-6)

    # ── Main process function ─────────────────────────────────────────────────

    def process(self, frame: np.ndarray) -> dict:
        """
        Process one frame and return drowsiness info.

        Args:
            frame: BGR webcam frame

        Returns:
            dict with keys:
              face_found, ear, mar, is_drowsy, is_yawning,
              alert_level, fatigue_score, blinks, yawns
        """
        h, w = frame.shape[:2]
        rgb   = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = self.face_mesh.process(rgb)

        # Default output
        output = {
            "face_found":    False,
            "ear":           0.0,
            "mar":           0.0,
            "is_drowsy":     False,
            "is_yawning":    False,
            "alert_level":   "NO FACE",
            "fatigue_score": 0,
            "blinks":        self.total_blinks,
            "yawns":         self.total_yawns,
            "landmarks":     None,
        }

        if not result.multi_face_landmarks:
            self.face_found = False
            return output

        self.face_found = True
        lm = result.multi_face_landmarks[0].landmark

        # Calculate EAR and MAR
        left_ear  = self._ear(lm, LEFT_EYE,  w, h)
        right_ear = self._ear(lm, RIGHT_EYE, w, h)
        ear       = (left_ear + right_ear) / 2.0
        mar       = self._mar(lm, MOUTH, w, h)

        self.ear_history.append(ear)

        # ── Eye closure detection ─────────────────────────────────────────
        if ear < EAR_THRESHOLD:
            self.eye_closed_frames += 1
            if self.eye_closed_frames >= EAR_CONSEC_FRAMES:
                self.is_drowsy = True
        else:
            # A blink is typically 100-400ms. Depending on FPS, it can be 1-10 frames.
            if 1 <= self.eye_closed_frames < EAR_CONSEC_FRAMES:
                self.total_blinks += 1
                
            self.is_drowsy = False
            self.eye_closed_frames = 0

        # ── Yawn detection ────────────────────────────────────────────────
        if mar > MAR_THRESHOLD:
            self.yawn_frames += 1
            if self.yawn_frames >= YAWN_CONSEC_FRAMES:
                self.is_yawning = True
        else:
            if self.yawn_frames >= YAWN_CONSEC_FRAMES:
                self.total_yawns += 1
            self.yawn_frames  = 0
            self.is_yawning   = False

        # ── Fatigue score (0-100) ─────────────────────────────────────────
        # Based on average EAR over last 3 seconds
        avg_ear = np.mean(self.ear_history) if self.ear_history else 0.30
        # Lower EAR → higher fatigue
        fatigue = int(np.clip((0.35 - avg_ear) / 0.35 * 100, 0, 100))
        # Boost score if yawning
        if self.is_yawning:
            fatigue = min(100, fatigue + 25)

        # ── Alert level ───────────────────────────────────────────────────
        if self.is_drowsy:
            alert_level = "DANGER"
        elif self.is_yawning or fatigue > 50:
            alert_level = "WARNING"
        elif fatigue > 25:
            alert_level = "CAUTION"
        else:
            alert_level = "NORMAL"

        self.alert_level = alert_level

        output.update({
            "face_found":    True,
            "ear":           round(ear, 3),
            "mar":           round(mar, 3),
            "is_drowsy":     self.is_drowsy,
            "is_yawning":    self.is_yawning,
            "alert_level":   alert_level,
            "fatigue_score": fatigue,
            "blinks":        self.total_blinks,
            "yawns":         self.total_yawns,
            "landmarks":     result.multi_face_landmarks[0],
        })
        return output

    # ── Draw drowsiness overlay on frame ─────────────────────────────────────

    def draw(self, frame: np.ndarray, info: dict) -> np.ndarray:
        """Draw drowsiness detection overlay on the driver frame."""
        vis  = frame.copy()
        h, w = vis.shape[:2]

        # Alert color
        colors = {
            "NORMAL":  (0, 220, 100),
            "CAUTION": (0, 200, 255),
            "WARNING": (0, 140, 255),
            "DANGER":  (0, 0, 255),
            "NO FACE": (100, 100, 100),
        }
        alert_color = colors.get(info["alert_level"], (200, 200, 200))

        # ── Draw face mesh (eye landmarks only) ──────────────────────────
        if info["landmarks"]:
            lm = info["landmarks"].landmark
            for idx in LEFT_EYE + RIGHT_EYE:
                x = int(lm[idx].x * w)
                y = int(lm[idx].y * h)
                cv2.circle(vis, (x, y), 2, (0, 255, 200), -1)

        # ── Status panel (top of frame) ───────────────────────────────────
        overlay = vis.copy()
        cv2.rectangle(overlay, (0, 0), (w, 90), (10, 15, 25), -1)
        cv2.addWeighted(overlay, 0.75, vis, 0.25, 0, vis)

        # Alert level badge
        badge_text = f"  {info['alert_level']}  "
        (bw, bh), _ = cv2.getTextSize(badge_text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        cv2.rectangle(vis, (8, 8), (8 + bw + 8, 8 + bh + 8), alert_color, -1)
        cv2.putText(vis, badge_text, (12, 8 + bh + 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 2)

        # EAR / MAR values
        cv2.putText(vis, f"EAR: {info['ear']:.2f}  MAR: {info['mar']:.2f}",
                    (8, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 200, 220), 1)
        cv2.putText(vis, f"Blinks: {info['blinks']}   Yawns: {info['yawns']}",
                    (8, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (140, 160, 180), 1)

        # ── Fatigue bar ───────────────────────────────────────────────────
        bar_x, bar_y, bar_w, bar_h = w - 110, 10, 100, 14
        cv2.rectangle(vis, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h),
                      (30, 40, 50), -1)
        fill = int(bar_w * info["fatigue_score"] / 100)
        if fill > 0:
            cv2.rectangle(vis, (bar_x, bar_y),
                          (bar_x + fill, bar_y + bar_h), alert_color, -1)
        cv2.putText(vis, f"Fatigue {info['fatigue_score']}%",
                    (bar_x, bar_y + bar_h + 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, (160, 180, 200), 1)

        # ── DROWSY warning flash ──────────────────────────────────────────
        if info["is_drowsy"]:
            overlay2 = vis.copy()
            cv2.rectangle(overlay2, (0, 0), (w, h), (0, 0, 200), -1)
            cv2.addWeighted(overlay2, 0.25, vis, 0.75, 0, vis)
            cv2.putText(vis, "WAKE UP!", (w//2 - 70, h//2),
                        cv2.FONT_HERSHEY_DUPLEX, 1.2, (0, 0, 255), 3)

        # ── YAWNING label ─────────────────────────────────────────────────
        if info["is_yawning"]:
            cv2.putText(vis, "YAWNING DETECTED",
                        (w//2 - 90, h - 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 140, 255), 2)

        # Frame border color = alert level
        cv2.rectangle(vis, (0, 0), (w - 1, h - 1), alert_color, 3)

        return vis
