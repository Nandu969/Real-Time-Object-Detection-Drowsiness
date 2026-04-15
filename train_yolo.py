"""
train_yolo.py
=============
Trains YOLOv8 on your Traffic Road dataset.

Your dataset structure:
    dataset/road/
        train/
            images/   ← training images
            labels/   ← YOLO format .txt files
        val/
            images/   ← validation images
            labels/   ← YOLO format .txt files

How to run:
    python train_yolo.py
"""

import yaml
import torch
from pathlib import Path
from ultralytics import YOLO


# ══════════════════════════════════════════════
#  ⚙  SETTINGS
# ══════════════════════════════════════════════

DATASET_ROOT = "dataset/road"   # folder where train/ and val/ are
EPOCHS       = 30               # 30 is enough for mini project
BATCH_SIZE   = 16               # reduce to 8 if GPU memory error
IMAGE_SIZE   = 640
MODEL        = "yolov8n.pt"     # yolov8n = fastest on your GPU

# ══════════════════════════════════════════════


def check_structure():
    """Check if dataset folders exist correctly."""
    print("\n[Checking dataset structure...]")

    root = Path(DATASET_ROOT)
    all_good = True

    for split in ["train", "val"]:
        split_path = root / split
        if not split_path.exists():
            print(f"  ❌ Missing: {split_path}")
            all_good = False
            continue

        imgs_subfolder = list((split_path / "images").glob("*.jpg")) if (split_path / "images").exists() else []
        imgs_direct    = list(split_path.glob("*.jpg")) + list(split_path.glob("*.png"))

        if imgs_subfolder:
            print(f"  ✅ {split}/images/ : {len(imgs_subfolder)} images")
        elif imgs_direct:
            print(f"  ✅ {split}/ : {len(imgs_direct)} images")
        else:
            print(f"  ⚠  {split}/ : No images found")
            all_good = False

    return all_good


def detect_structure():
    """Auto-detect dataset structure type."""
    root = Path(DATASET_ROOT)
    if (root / "train" / "images").exists():
        return "subfolder"
    return "flat"


def auto_detect_classes() -> list:
    """Read class names from dataset yaml/txt or use defaults."""
    root = Path(DATASET_ROOT)

    for yaml_file in root.rglob("*.yaml"):
        try:
            with open(yaml_file) as f:
                data = yaml.safe_load(f)
            if "names" in data:
                names = data["names"]
                if isinstance(names, dict):
                    names = list(names.values())
                print(f"  ✅ Found classes in: {yaml_file.name}")
                return names
        except Exception:
            continue

    for txt_file in root.rglob("classes.txt"):
        try:
            names = txt_file.read_text().strip().splitlines()
            if names:
                print(f"  ✅ Found classes in: classes.txt")
                return names
        except Exception:
            continue

    print("  ⚠  Using default traffic classes")
    return ["car", "truck", "bus", "person", "bicycle",
            "motorcycle", "traffic_light", "stop_sign"]


def create_yaml(structure: str) -> str:
    """Create dataset.yaml for YOLOv8."""
    root        = Path(DATASET_ROOT).resolve()
    train_path  = "train/images" if structure == "subfolder" else "train"
    val_path    = "val/images"   if structure == "subfolder" else "val"
    class_names = auto_detect_classes()

    config = {
        "path":  str(root),
        "train": train_path,
        "val":   val_path,
        "nc":    len(class_names),
        "names": class_names,
    }

    Path("dataset").mkdir(exist_ok=True)
    yaml_path = "dataset/road_dataset.yaml"
    with open(yaml_path, "w") as f:
        yaml.dump(config, f, default_flow_style=False, sort_keys=False)

    print(f"  ✅ YAML created: {yaml_path}")
    print(f"  Classes ({len(class_names)}): {class_names}")
    return yaml_path


def train():
    print("=" * 55)
    print("  YOLOv8 Training — Traffic Road Object Detection")
    print("=" * 55)

    if torch.cuda.is_available():
        gpu  = torch.cuda.get_device_name(0)
        vram = torch.cuda.get_device_properties(0).total_memory / 1e9
        print(f"\n  GPU: {gpu} ({vram:.1f} GB)")
        device = 0
    else:
        print("\n  ⚠  No GPU — training on CPU (slow)")
        device = "cpu"

    if not check_structure():
        print("\n❌ Fix folder structure first. See README.md")
        return

    structure = detect_structure()
    print(f"\n  Detected structure: {structure}")

    print("\n[Step 1] Creating dataset config...")
    yaml_path = create_yaml(structure)

    print(f"\n[Step 2] Training YOLOv8...")
    print(f"  Epochs: {EPOCHS} | Batch: {BATCH_SIZE} | ~25-35 mins on GPU\n")

    model = YOLO(MODEL)
    model.train(
        data      = yaml_path,
        epochs    = EPOCHS,
        batch     = BATCH_SIZE,
        imgsz     = IMAGE_SIZE,
        device    = device,
        optimizer = "AdamW",
        lr0       = 0.01,
        patience  = 10,
        project   = "outputs/training",
        name      = "road_detection",
        plots     = True,
        save      = True,
        flipud    = 0.0,
        fliplr    = 0.5,
        degrees   = 0.0,
        mosaic    = 1.0,
        verbose   = True,
    )

    best = Path("outputs/training/road_detection/weights/best.pt")
    if best.exists():
        print("\n[Step 3] Evaluating...")
        metrics = YOLO(str(best)).val(data=yaml_path, imgsz=IMAGE_SIZE, device=device)

        print("\n" + "=" * 45)
        print("  ✅ TRAINING COMPLETE!")
        print("=" * 45)
        print(f"  mAP@50:    {metrics.box.map50:.4f}")
        print(f"  mAP@50-95: {metrics.box.map:.4f}")
        print(f"  Precision: {metrics.box.mp:.4f}")
        print(f"  Recall:    {metrics.box.mr:.4f}")
        print("=" * 45)
        print(f"\n  Weights: {best}")
        print(f"\n  ➡  Open object_detector.py, change:")
        print(f'     MODEL_SIZE = "yolov8n"')
        print(f'  →  MODEL_PATH = r"{best}"')
    else:
        print("\n❌ Training failed. Try BATCH_SIZE = 8 and retry.")


if __name__ == "__main__":
    train()
