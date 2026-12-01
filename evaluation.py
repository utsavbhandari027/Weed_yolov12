from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "Data" / "data.yaml"
OUT = ROOT / "results"  # the CSV tables and the bar chart are saved here

sys.path.insert(0, str(ROOT))
from ultralytics import YOLO
from ultralytics.utils.torch_utils import get_num_params, get_flops
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Rectangle

SPLIT = "test"  # change to "val" to evaluate on the validation set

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

# Box losses (same names as in training.py)
LOSSES = [
    "ciou",      # original YOLOv12 loss
    "wiou_nwd",  # 0.5 * Wise-IoU v3 + 0.5 * (1 - NWD)
]

# Names of the models on the x-axis of the bar chart (same order as MODELS)
XLABELS = ["YOLOv12n", "+P2", "+SSFF", "+LDConv", "+P2\n+SSFF", "+P2\n+LDConv", "+LDConv\n+SSFF",
           "+P2+LDConv\n+SSFF (full)"]


def tick(condition):
    return "✓" if condition else ""


def evaluate():
    table = []      # one row per model
    per_class = []  # one row per model and class

    for loss in LOSSES:
        for name in MODELS:
            print(f"\n===== Evaluating {name} [{loss}] on {SPLIT} =====")
            model = YOLO(ROOT / "runs" / "train" / loss / name / "weights" / "best.pt")
            metrics = model.val(
                data=str(DATA),
                split=SPLIT,
                imgsz=640,
                batch=16,
                device=0,
                plots=False,
                project=str(ROOT / "runs" / "eval" / SPLIT / loss),
                name=name,
                exist_ok=True,
            )

            # Overall results (all classes)
            p, r, map50, map50_95 = metrics.box.mean_results()
            f1 = 2 * p * r / (p + r)
            table.append({
                "Model": name,
                "P2": tick("P2" in name),
                "LDConv": tick("LD" in name),
                "SSFF": tick("SSFF" in name),
                "CIoU": tick(loss == "ciou"),
                "WIoU-NWD": tick(loss == "wiou_nwd"),
                "Params (M)": round(get_num_params(model.model) / 1e6, 2),
                "GFLOPs": round(get_flops(model.model, 640), 1),
                "P (%)": round(p * 100, 1),
                "R (%)": round(r * 100, 1),
                "F1 (%)": round(f1 * 100, 1),
                "mAP50 (%)": round(map50 * 100, 1),
                "mAP50:95 (%)": round(map50_95 * 100, 1),
            })

            # Results for each class
            for i, c in enumerate(metrics.box.ap_class_index):
                per_class.append({
                    "Model": name,
                    "Loss": loss,
                    "Class": metrics.names[int(c)],
                    "P (%)": round(metrics.box.p[i] * 100, 1),
                    "R (%)": round(metrics.box.r[i] * 100, 1),
                    "AP50 (%)": round(metrics.box.ap50[i] * 100, 1),
                    "AP50:95 (%)": round(metrics.box.ap[i] * 100, 1),
                })

    # Difference from the baseline (first row = yolov12n + CIoU), in percentage points
    table = pd.DataFrame(table)
    base = table.iloc[0]
    table["dmAP50 (pp)"] = (table["mAP50 (%)"] - base["mAP50 (%)"]).round(1)
    table["dmAP50:95 (pp)"] = (table["mAP50:95 (%)"] - base["mAP50:95 (%)"]).round(1)
    table.insert(0, "#", range(1, len(table) + 1))

    # Save the tables
    OUT.mkdir(exist_ok=True)
    table.to_csv(OUT / f"ablation_{SPLIT}_metrics.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(per_class).to_csv(OUT / f"per_class_{SPLIT}_metrics.csv", index=False, encoding="utf-8-sig")
    print(f"\nSaved tables to {OUT}")
    print(table.to_string(index=False))
    return table


def plot_bars(table):
    """Bar chart of mAP50 and mAP50:95 for every model: (a) CIoU on top, (b) WIoU-NWD below."""

    # Times New Roman (NeurIPS body font). On WSL the Windows font files are used if they exist.
    for f in ["times.ttf", "timesbd.ttf", "timesi.ttf", "timesbi.ttf"]:
        if Path(f"/mnt/c/Windows/Fonts/{f}").is_file():
            font_manager.fontManager.addfont(f"/mnt/c/Windows/Fonts/{f}")

    plt.rcParams.update({
        "font.family": "Times New Roman",
        "mathtext.fontset": "custom", "mathtext.rm": "Times New Roman", "mathtext.it": "Times New Roman:italic",
        "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
        "legend.fontsize": 7.5, "axes.linewidth": 0.6, "ytick.major.width": 0.6, "ytick.major.size": 2.5,
        "xtick.major.size": 0, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#666666",
        "pdf.fonttype": 42, "ps.fonttype": 42,  # embed fonts (required for NeurIPS)
        "savefig.dpi": 600,
    })

    # (column in the table, legend label, colour)
    bars = [
        ("mAP50 (%)", "mAP$_{50}$", "#4C72B0"),
        ("mAP50:95 (%)", "mAP$_{50:95}$", "#55A868"),
    ]
    # (check-mark column in the table, panel title)
    panels = [
        ("CIoU", "(a) CIoU loss"),
        ("WIoU-NWD", "(b) WIoU-NWD loss"),
    ]

    fig, axes = plt.subplots(2, 1, figsize=(5.5, 4.4), sharex=True, sharey=True)  # 5.5 in = NeurIPS text width
    x = np.arange(len(MODELS))
    w = 0.38  # bar width

    for ax, (loss, title) in zip(axes, panels):
        d = table[table[loss] == "✓"].set_index("Model").loc[MODELS]

        # Bars + value labels (the best value of each metric over all 16 models is bold)
        for k, (col, label, color) in enumerate(bars):
            values = d[col].values
            best = table[col].max()
            ax.bar(x + (k - 0.5) * w, values, width=w * 0.92, color=color, label=label, zorder=3)
            for xi, v in zip(x + (k - 0.5) * w, values):
                ax.text(xi, v + 1.2, f"{v:.1f}", ha="center", va="bottom", rotation=90,
                        fontsize=6.2 if v == best else 5.8, fontweight="bold" if v == best else "normal")

        # Red dotted box around the model with the best value of each metric
        for col, _, _ in bars:
            top = table.loc[table[col].idxmax()]
            if top[loss] == "✓":
                i = MODELS.index(top["Model"])
                ax.add_patch(Rectangle((i - 0.47, 0.6), 0.94, d["mAP50 (%)"].max() + 11, fill=False,
                                       ec="#C44E52", lw=1.2, ls=(0, (1.6, 1.4)), zorder=5, clip_on=False))

        ax.grid(axis="y", color="#e6e6e6", lw=0.5, zorder=0)
        ax.set_ylim(0, 100)
        ax.set_yticks(range(0, 101, 20))
        ax.set_ylabel("mAP (%)")
        ax.set_title(title, loc="left", pad=3)
        ax.set_xlim(-0.55, len(MODELS) - 0.45)

    axes[-1].set_xticks(x)
    axes[-1].set_xticklabels(XLABELS, linespacing=1.0)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(bars), frameon=False, bbox_to_anchor=(0.5, 1.0),
               handlelength=1.2, handleheight=0.9, columnspacing=1.6)
    fig.tight_layout(rect=(0, 0, 1, 0.955), h_pad=0.6)

    for ext in ["pdf", "png"]:
        fig.savefig(OUT / f"map_bars_{SPLIT}.{ext}", bbox_inches="tight", pad_inches=0.02)
    print(f"Saved bar chart to {OUT / f'map_bars_{SPLIT}.pdf'} (and .png)")


def main():
    table = evaluate()
    plot_bars(table)


if __name__ == "__main__":
    main()
