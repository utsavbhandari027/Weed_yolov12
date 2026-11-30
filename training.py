from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "Data" / "data.yaml"

sys.path.insert(0, str(ROOT))
from ultralytics import YOLO

# Ablation models (configs are in ultralytics/cfg/models/v12/)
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
        print(f"\n===== Training {name} =====")
        model = YOLO(f"{name}.yaml")
        model.train(
            data=str(DATA),
            epochs=100,
            patience=0,
            imgsz=640,
            batch=16,
            workers=8,
            device=0,
            optimizer="SGD",
            box_loss="wiou_nwd", nwd_ratio=0.5, nwd_c=48.0,
            amp=False,
            cache=False,
            close_mosaic=10,
            seed=42,
            deterministic=True,
            pretrained=False,
            project=str(ROOT / "runs" / "train"),
            name=name,
            exist_ok=True,
        )


if __name__ == "__main__":
    main()
