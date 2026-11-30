from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "Data" / "data.yaml"

sys.path.insert(0, str(ROOT))
from ultralytics import YOLO

# Ablation models (same names as in training.py)
MODELS = [
    "yolov12n",             # baseline
    "yolov12n-P2",          # + P2 head
    "yolov12n-SSFF",        # + SSFF
    "yolov12n-LD",          # + LDConv
    "yolov12n-P2-SSFF",     # + P2 head + SSFF
    "yolov12n-P2-LD",       # + P2 head + LDConv
    "yolov12n-LD-SSFF",     # + LDConv + SSFF
    "yolov12n-P2-LD-SSFF",  # full model
]


def main():
    for name in MODELS:
        print(f"\n===== Testing {name} =====")
        model = YOLO(ROOT / "runs" / "train" / name / "weights" / "best.pt")
        model.val(
            data=str(DATA),
            split="test",
            imgsz=640,
            batch=16,
            device=0,
            project=str(ROOT / "runs" / "test"),
            name=name,
            exist_ok=True,
        )


if __name__ == "__main__":
    main()
