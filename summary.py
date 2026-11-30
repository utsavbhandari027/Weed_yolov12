"""
Collect validation and test metrics of all Weed-YOLOv12 ablation models into one table, and plot the validation
mAP curves of all models.

Standalone: it does not import training.py or testing.py, and they do not depend on it. Run it after training has
finished, from the folder that contains runs/train/ (e.g. after downloading runs/ from the cloud machine).

Usage:  python summary.py
Reads:  runs/train/<model>/results.csv      per-epoch validation metrics (curves + the epoch saved as best.pt)
        runs/train/<model>/weights/best.pt  parameter count, GFLOPs, and test-split metrics (evaluated here)
Writes: runs/summary/summary.csv
        runs/summary/val_mAP50_vs_epoch.pdf/.png
        runs/summary/val_mAP50-95_vs_epoch.pdf/.png
"""

import csv
import logging
import sys
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # save to file, no display needed
import matplotlib.pyplot as plt
import torch

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "Data" / "data.yaml"
TRAIN_DIR = ROOT / "runs" / "train"
OUT_DIR = ROOT / "runs" / "summary"

sys.path.insert(0, str(ROOT))
from ultralytics import YOLO  # noqa: E402
from ultralytics.utils import LOGGER  # noqa: E402
from ultralytics.utils.torch_utils import get_flops  # noqa: E402

LOGGER.setLevel(logging.WARNING)  # hide Ultralytics' per-model evaluation logs; this script prints its own table

# Model -> (legend label, color, marker). Order = table/legend order. Colors are a fixed colorblind-safe
# 8-color order; markers keep every line identifiable in grayscale print.
STYLE = {
    "yolov12n":            ("YOLOv12n (baseline)",          "#257de0", "o"),
    "yolov12n-P2":         ("+ P2",                         "#f47230", "s"),
    "yolov12n-SSFF":       ("+ SSFF",                       "#00b894", "^"),
    "yolov12n-LD":         ("+ LDConv",                     "#f2a600", "v"),
    "yolov12n-P2-SSFF":    ("+ P2 + SSFF",                  "#ee7fac", "D"),
    "yolov12n-P2-LD":      ("+ P2 + LDConv",                "#008a17", "P"),
    "yolov12n-LD-SSFF":    ("+ LDConv + SSFF",              "#6a4ce2", "X"),
    "yolov12n-P2-LD-SSFF": ("+ P2 + SSFF + LDConv (ours)",  "#ec4647", "*"),
}  # fmt: skip
FULL_MODEL = "yolov12n-P2-LD-SSFF"  # drawn slightly thicker and on top

IMGSZ = 640
DEVICE = 0 if torch.cuda.is_available() else "cpu"


# ----------------------------------------------------------------------------------------------------------------------
# Reading results
# ----------------------------------------------------------------------------------------------------------------------
def read_results(results_csv):
    """All rows of an Ultralytics results.csv (one per epoch), with whitespace stripped from keys and values."""
    with results_csv.open() as f:
        return [{k.strip(): v.strip() for k, v in r.items()} for r in csv.DictReader(f)]


def best_val_epoch(rows):
    """Row for the epoch saved as best.pt (Ultralytics fitness = 0.1 * mAP50 + 0.9 * mAP50-95)."""
    fitness = lambda r: 0.1 * float(r["metrics/mAP50(B)"]) + 0.9 * float(r["metrics/mAP50-95(B)"])
    return max(rows, key=fitness)


def model_size(best_pt):
    """(parameters, GFLOPs at IMGSZ) of a saved model."""
    model = torch.load(best_pt, map_location="cpu", weights_only=False)["model"].float()
    return sum(p.numel() for p in model.parameters()), get_flops(model, IMGSZ)


def test_metrics(best_pt):
    """Evaluate best.pt on the test split (same settings as testing.py). Returns a dict of rounded metrics."""
    with tempfile.TemporaryDirectory() as tmp:  # Ultralytics always creates an output folder; keep it out of runs/
        m = YOLO(best_pt).val(
            data=str(DATA), split="test", imgsz=IMGSZ, batch=16, device=DEVICE,
            workers=0,  # 70 images: load in the main process (avoids worker-shutdown warnings between models)
            plots=False, verbose=False, project=tmp, name="eval",
        )  # fmt: skip
    out = {
        "test_P": round(m.box.mp, 4),
        "test_R": round(m.box.mr, 4),
        "test_mAP50": round(m.box.map50, 4),
        "test_mAP50-95": round(m.box.map, 4),
    }
    for i, c in enumerate(m.box.ap_class_index):  # per-class (CL, RPW, GFT)
        out[f"test_mAP50_{m.names[c]}"] = round(m.box.ap50[i], 4)
    for i, c in enumerate(m.box.ap_class_index):
        out[f"test_mAP50-95_{m.names[c]}"] = round(m.box.ap[i], 4)
    out["test_inference_ms"] = round(m.speed["inference"], 2)
    return out


# ----------------------------------------------------------------------------------------------------------------------
# Plotting
# ----------------------------------------------------------------------------------------------------------------------
def plot_metric(curves, key, ylabel, filename):
    """One line per model: validation `key` vs epoch. Saved as vector PDF (for LaTeX) and 300-dpi PNG."""
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "STIXGeneral"],  # NeurIPS body font is Times
        "mathtext.fontset": "stix",
        "font.size": 9,
        "axes.labelsize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "pdf.fonttype": 42,  # embed TrueType fonts (conference PDF checkers reject Type 3)
        "ps.fonttype": 42,
    })  # fmt: skip

    fig, ax = plt.subplots(figsize=(5.5, 3.4))  # 5.5 in = NeurIPS text width
    for i, (name, rows) in enumerate(curves.items()):
        label, color, marker = STYLE.get(name, (name, None, None))
        epochs = [int(float(r["epoch"])) for r in rows]
        values = [float(r[key]) for r in rows]
        full = name == FULL_MODEL
        ax.plot(
            epochs, values,
            label=label, color=color, linewidth=1.6 if full else 1.0, zorder=3 if full else 2,
            marker=marker, markersize=5 if marker == "*" else 3.5, markevery=(i % 10, 10),  # staggered markers
            markeredgecolor="white", markeredgewidth=0.5,
        )  # fmt: skip

    ax.set_xlabel("Epoch")
    ax.set_ylabel(ylabel)
    ax.set_xlim(0, max(int(float(r["epoch"])) for rows in curves.values() for r in rows))
    ax.set_ylim(bottom=0)
    ax.grid(True, color="#e7e7e7", linewidth=0.5)  # solid hairline grid, behind the data
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#c2c2c2")
        ax.spines[side].set_linewidth(0.6)
    ax.tick_params(colors="#666666", width=0.6, length=3)
    ax.xaxis.label.set_color("#191919")
    ax.yaxis.label.set_color("#191919")

    # Legend below the plot, read row by row in STYLE order
    # (row 1: baseline + single components, row 2: combinations + full model)
    handles, labels = ax.get_legend_handles_labels()
    ncol = 4
    nrows = -(-len(handles) // ncol)  # ceil
    order = [r * ncol + c for c in range(ncol) for r in range(nrows) if r * ncol + c < len(handles)]
    ax.legend(
        [handles[i] for i in order], [labels[i] for i in order],
        loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=ncol, frameon=False,
        handlelength=2.2, columnspacing=1.2, labelcolor="#191919",
    )  # fmt: skip

    for ext in ("pdf", "png"):
        fig.savefig(OUT_DIR / f"{filename}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {OUT_DIR / filename}.pdf / .png")


# ----------------------------------------------------------------------------------------------------------------------
def main():
    rows = []
    curves = {}  # model name -> per-epoch rows of results.csv, for the plots
    for name in STYLE:
        results_csv = TRAIN_DIR / name / "results.csv"
        best_pt = TRAIN_DIR / name / "weights" / "best.pt"
        if not results_csv.is_file() or not best_pt.is_file():
            print(f"{name}: not trained yet, skipping")
            continue

        print(f"{name}: reading validation results and evaluating best.pt on the test split ...")
        curves[name] = read_results(results_csv)
        val = best_val_epoch(curves[name])
        params, gflops = model_size(best_pt)
        rows.append({
            "model": name,
            "params": params,
            "GFLOPs": round(gflops, 2),
            "epochs": len(curves[name]),
            "best_epoch": int(float(val["epoch"])),
            "val_P": round(float(val["metrics/precision(B)"]), 4),
            "val_R": round(float(val["metrics/recall(B)"]), 4),
            "val_mAP50": round(float(val["metrics/mAP50(B)"]), 4),
            "val_mAP50-95": round(float(val["metrics/mAP50-95(B)"]), 4),
            **test_metrics(best_pt),
        })  # fmt: skip

    if not rows:
        print(f"No trained models found in {TRAIN_DIR}. Run training.py first.")
        return

    # Table: all columns to CSV, main columns to the console
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    summary = OUT_DIR / "summary.csv"
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with summary.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    cols = ["model", "params", "GFLOPs", "best_epoch", "val_mAP50", "val_mAP50-95", "test_P", "test_R", "test_mAP50",
            "test_mAP50-95"]
    widths = {c: max(len(c), *(len(f"{r.get(c, '-')}") for r in rows)) for c in cols}
    print("\n" + "  ".join(c.ljust(widths[c]) for c in cols))
    for r in rows:
        print("  ".join(f"{r.get(c, '-')}".ljust(widths[c]) for c in cols))
    print(f"\nFull table (incl. val P/R, per-class test mAP, inference time) saved to {summary}\n")

    # Validation curves of all models
    plot_metric(curves, "metrics/mAP50(B)", "Validation mAP@0.5", "val_mAP50_vs_epoch")
    plot_metric(curves, "metrics/mAP50-95(B)", "Validation mAP@0.5:0.95", "val_mAP50-95_vs_epoch")


if __name__ == "__main__":
    main()
