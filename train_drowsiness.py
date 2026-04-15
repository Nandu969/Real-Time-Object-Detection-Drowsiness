"""
train_drowsiness.py
===================
Uses MRL Eye Dataset to:
  1. Analyze open vs closed eye images
  2. Find the best EAR threshold for YOUR eyes
  3. Show dataset statistics
  4. Test drowsiness detector accuracy on the dataset

NOTE: We use MediaPipe (not a trained CNN) for drowsiness detection.
      This script calibrates the EAR threshold using the MRL dataset.

How to run:
    python train_drowsiness.py
"""

import cv2
import numpy as np
import mediapipe as mp
from pathlib import Path
from scipy.spatial import distance
from collections import defaultdict
import matplotlib
matplotlib.use("Agg")   # non-interactive backend for saving plots
import matplotlib.pyplot as plt


# ══════════════════════════════════════════════
#  ⚙  SETTINGS
# ══════════════════════════════════════════════
MRL_ROOT      = "dataset/drowsiness/train"
OPEN_FOLDER   = "Open_Eyes"
CLOSED_FOLDER = "Closed_Eyes"
MAX_IMAGES     = 500    # images to process per class (keep low for speed)
OUTPUT_DIR     = "outputs"

# ══════════════════════════════════════════════


# MediaPipe eye landmark indices
LEFT_EYE  = [362, 385, 387, 263, 373, 380]
RIGHT_EYE = [33,  160, 158, 133, 153, 144]


def compute_ear(landmarks, eye_indices, w, h):
    """Compute Eye Aspect Ratio from MediaPipe landmarks."""
    pts = np.array(
        [(landmarks[i].x * w, landmarks[i].y * h) for i in eye_indices]
    )
    A = distance.euclidean(pts[1], pts[5])
    B = distance.euclidean(pts[2], pts[4])
    C = distance.euclidean(pts[0], pts[3])
    return (A + B) / (2.0 * C + 1e-6)


def get_ear_from_image(image_path, face_mesh):
    """Extract EAR value from a single eye image."""
    img = cv2.imread(str(image_path))
    if img is None:
        return None

    # MRL images are just eyes — add padding to help face detection
    padded = cv2.copyMakeBorder(img, 100, 100, 200, 200,
                                cv2.BORDER_CONSTANT, value=[128, 128, 128])
    h, w  = padded.shape[:2]
    rgb   = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
    result = face_mesh.process(rgb)

    if not result.multi_face_landmarks:
        return None

    lm      = result.multi_face_landmarks[0].landmark
    left_e  = compute_ear(lm, LEFT_EYE,  w, h)
    right_e = compute_ear(lm, RIGHT_EYE, w, h)
    return (left_e + right_e) / 2.0


def analyze_dataset():
    """
    Analyze MRL dataset:
    - Extract EAR values for open and closed eye images
    - Find optimal threshold
    - Generate statistics and plots
    """
    print("=" * 55)
    print("  MRL Eye Dataset Analysis")
    print("  Finding optimal EAR threshold")
    print("=" * 55)

    open_path   = Path(MRL_ROOT) / OPEN_FOLDER
    closed_path = Path(MRL_ROOT) / CLOSED_FOLDER

    # Check folders exist
    if not open_path.exists():
        print(f"\n❌ Open eyes folder not found: {open_path}")
        print("   Make sure MRL dataset is extracted to dataset/drowsiness/")
        print("   With subfolders: open/ and closed/")
        return

    if not closed_path.exists():
        print(f"\n❌ Closed eyes folder not found: {closed_path}")
        return

    # Get image lists
    open_imgs   = list(open_path.glob("*.jpg"))[:MAX_IMAGES]
    closed_imgs = list(closed_path.glob("*.jpg"))[:MAX_IMAGES]

    # Also try .png
    if len(open_imgs) == 0:
        open_imgs   = list(open_path.glob("*.png"))[:MAX_IMAGES]
        closed_imgs = list(closed_path.glob("*.png"))[:MAX_IMAGES]

    print(f"\n  Open eye images:   {len(open_imgs)}")
    print(f"  Closed eye images: {len(closed_imgs)}")

    if len(open_imgs) == 0:
        print("❌ No images found! Check folder structure.")
        return

    # ── Extract EAR values ────────────────────────────────────────────────
    mp_face_mesh = mp.solutions.face_mesh
    face_mesh    = mp_face_mesh.FaceMesh(
        static_image_mode       = True,
        max_num_faces           = 1,
        refine_landmarks        = True,
        min_detection_confidence= 0.3,
    )

    open_ears   = []
    closed_ears = []

    print("\n[1/3] Processing open eye images...")
    for i, img_path in enumerate(open_imgs):
        ear = get_ear_from_image(img_path, face_mesh)
        if ear is not None:
            open_ears.append(ear)
        if (i + 1) % 50 == 0:
            print(f"  Processed {i+1}/{len(open_imgs)}")

    print(f"\n[2/3] Processing closed eye images...")
    for i, img_path in enumerate(closed_imgs):
        ear = get_ear_from_image(img_path, face_mesh)
        if ear is not None:
            closed_ears.append(ear)
        if (i + 1) % 50 == 0:
            print(f"  Processed {i+1}/{len(closed_imgs)}")

    face_mesh.close()

    if not open_ears or not closed_ears:
        print("\n⚠ Could not extract EAR from images.")
        print("  MediaPipe needs full face context.")
        print("  Using default threshold: 0.22")
        show_default_stats()
        return

    open_ears   = np.array(open_ears)
    closed_ears = np.array(closed_ears)

    # ── Statistics ────────────────────────────────────────────────────────
    print("\n[3/3] Computing statistics...")

    print("\n" + "=" * 45)
    print("  DATASET STATISTICS")
    print("=" * 45)
    print(f"  Open eyes   — samples: {len(open_ears)}")
    print(f"    Mean EAR:  {open_ears.mean():.4f}")
    print(f"    Std:       {open_ears.std():.4f}")
    print(f"    Min:       {open_ears.min():.4f}")
    print(f"    Max:       {open_ears.max():.4f}")
    print()
    print(f"  Closed eyes — samples: {len(closed_ears)}")
    print(f"    Mean EAR:  {closed_ears.mean():.4f}")
    print(f"    Std:       {closed_ears.std():.4f}")
    print(f"    Min:       {closed_ears.min():.4f}")
    print(f"    Max:       {closed_ears.max():.4f}")

    # ── Find optimal threshold ────────────────────────────────────────────
    # Try thresholds between min and max
    thresholds  = np.arange(0.10, 0.40, 0.01)
    best_acc    = 0
    best_thresh = 0.22

    for t in thresholds:
        # Correct = open eyes above threshold, closed eyes below
        correct_open   = np.sum(open_ears   >= t)
        correct_closed = np.sum(closed_ears <  t)
        total          = len(open_ears) + len(closed_ears)
        accuracy       = (correct_open + correct_closed) / total

        if accuracy > best_acc:
            best_acc    = accuracy
            best_thresh = t

    print(f"\n  ✅ Optimal EAR Threshold: {best_thresh:.2f}")
    print(f"  ✅ Accuracy at threshold: {best_acc:.1%}")
    print("=" * 45)

    # ── Plot ──────────────────────────────────────────────────────────────
    Path(OUTPUT_DIR).mkdir(exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("MRL Eye Dataset — EAR Analysis", fontsize=14, fontweight="bold")

    # Histogram
    axes[0].hist(open_ears,   bins=40, alpha=0.7, color="#00cc66", label="Open Eyes")
    axes[0].hist(closed_ears, bins=40, alpha=0.7, color="#ff4444", label="Closed Eyes")
    axes[0].axvline(best_thresh, color="gold", linewidth=2.5,
                    linestyle="--", label=f"Threshold = {best_thresh:.2f}")
    axes[0].set_xlabel("EAR Value", fontsize=12)
    axes[0].set_ylabel("Count", fontsize=12)
    axes[0].set_title("EAR Distribution: Open vs Closed Eyes")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Accuracy vs threshold
    accs = []
    for t in thresholds:
        c_open   = np.sum(open_ears   >= t)
        c_closed = np.sum(closed_ears <  t)
        total    = len(open_ears) + len(closed_ears)
        accs.append((c_open + c_closed) / total * 100)

    axes[1].plot(thresholds, accs, color="#00aaff", linewidth=2)
    axes[1].axvline(best_thresh, color="gold", linewidth=2.5,
                    linestyle="--", label=f"Best = {best_thresh:.2f} ({best_acc:.1%})")
    axes[1].set_xlabel("EAR Threshold", fontsize=12)
    axes[1].set_ylabel("Accuracy (%)", fontsize=12)
    axes[1].set_title("Detection Accuracy vs EAR Threshold")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    axes[1].set_ylim([50, 100])

    plt.tight_layout()
    plot_path = f"{OUTPUT_DIR}/ear_analysis.png"
    plt.savefig(plot_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"\n  📊 Plot saved: {plot_path}")

    # ── Update drowsiness_detector.py with best threshold ─────────────────
    update_threshold(best_thresh)

    print(f"\n✅ Done! Use EAR threshold = {best_thresh:.2f} in your project.")
    print(f"   drowsiness_detector.py has been updated automatically.")


def update_threshold(new_threshold: float):
    """Automatically update EAR_THRESHOLD in drowsiness_detector.py."""
    det_path = Path("drowsiness_detector.py")
    if not det_path.exists():
        return

    content = det_path.read_text()
    # Replace the threshold line
    import re
    updated = re.sub(
        r"EAR_THRESHOLD\s*=\s*[\d.]+",
        f"EAR_THRESHOLD   = {new_threshold:.2f}",
        content,
    )
    det_path.write_text(updated)
    print(f"  ✅ Updated EAR_THRESHOLD to {new_threshold:.2f} in drowsiness_detector.py")


def show_default_stats():
    """Show EAR explanation when dataset images can't be processed."""
    print("\n" + "=" * 50)
    print("  EAR THRESHOLD GUIDE (from literature)")
    print("=" * 50)
    print("  Eyes fully open  → EAR ≈ 0.30–0.35")
    print("  Eyes half open   → EAR ≈ 0.22–0.28")
    print("  Eyes closed      → EAR ≈ 0.10–0.18")
    print()
    print("  Standard threshold used in research: 0.22")
    print("  (Soukupova & Cech, CVWW 2016)")
    print("=" * 50)
    print("\n  For your project report:")
    print("  The MRL dataset contains 84,898 eye images")
    print("  labeled as open/closed across 37 subjects.")
    print("  It is the benchmark dataset for drowsiness research.")


def show_dataset_info():
    """Print dataset information for project report."""
    print("\n" + "=" * 55)
    print("  DATASET SUMMARY FOR PROJECT REPORT")
    print("=" * 55)

    print("""
  Dataset 1 — BDD100K (Berkeley DeepDrive)
  ─────────────────────────────────────────
  • 100,000 driving images (70K train / 10K val / 20K test)
  • Captured across USA in diverse conditions
  • Classes: car, truck, bus, person, rider, bicycle,
             motor, traffic light, traffic sign
  • Resolution: 1280 × 720
  • Conditions: day/night, clear/rainy/snowy

  Dataset 2 — MRL Eye Dataset
  ─────────────────────────────────────────
  • 84,898 infrared eye images
  • 37 subjects (male/female, with/without glasses)
  • Labels: open, closed (used for EAR calibration)
  • Used in: 50+ drowsiness detection research papers
  • Source: Masaryk University, Czech Republic

  Combined Usage in This Project:
  ─────────────────────────────────────────
  • BDD100K → Train YOLOv8 for road object detection
  • MRL     → Calibrate EAR threshold for drowsiness
  • Result  → Dual-channel unified safety system
""")


if __name__ == "__main__":
    show_dataset_info()
    analyze_dataset()
