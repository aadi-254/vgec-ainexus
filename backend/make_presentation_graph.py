from __future__ import annotations

import csv
from pathlib import Path

import matplotlib.pyplot as plt


def main() -> None:
    base_dir = Path(__file__).resolve().parent
    run_dir = base_dir / "runs" / "train" / "underwater_waste_gpu_30ep_fast_resume"
    csv_path = run_dir / "results.csv"
    out_path = run_dir / "presentation_metrics_real.png"
    notes_path = run_dir / "presentation_talking_points_real.txt"

    if not csv_path.exists():
        raise FileNotFoundError(f"Could not find results file: {csv_path}")

    epochs: list[int] = []
    precision: list[float] = []
    recall: list[float] = []
    map50: list[float] = []
    map5095: list[float] = []

    with csv_path.open("r", newline="", encoding="utf-8") as file_obj:
        reader = csv.DictReader(file_obj)
        for row in reader:
            epochs.append(int(float(row["epoch"])))
            precision.append(float(row["metrics/precision(B)"]))
            recall.append(float(row["metrics/recall(B)"]))
            map50.append(float(row["metrics/mAP50(B)"]))
            map5095.append(float(row["metrics/mAP50-95(B)"]))

    if not epochs:
        raise ValueError("results.csv has no data rows")

    final_precision = precision[-1]
    final_recall = recall[-1]
    final_map50 = map50[-1]
    final_map5095 = map5095[-1]

    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.6))

    ax = axes[0]
    ax.plot(epochs, precision, marker="o", linewidth=2.2, label="Precision")
    ax.plot(epochs, recall, marker="o", linewidth=2.2, label="Recall")
    ax.plot(epochs, map50, marker="o", linewidth=2.2, label="mAP50")
    ax.plot(epochs, map5095, marker="o", linewidth=2.2, label="mAP50-95")
    ax.set_title("Validation Metrics Across Epochs (Real Data)")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Score")
    ax.set_ylim(0.0, 1.0)
    ax.legend(loc="lower right")

    ax2 = axes[1]
    labels = ["Precision", "Recall", "mAP50", "mAP50-95"]
    values = [final_precision, final_recall, final_map50, final_map5095]
    colors = ["#2b8cbe", "#7bccc4", "#43a2ca", "#0868ac"]
    bars = ax2.bar(labels, values, color=colors)
    ax2.set_title("Final Epoch Metrics (Real Data)")
    ax2.set_ylabel("Score")
    ax2.set_ylim(0.0, 1.0)

    for bar, value in zip(bars, values):
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            min(value + 0.03, 0.98),
            f"{value * 100:.1f}%",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )

    fig.suptitle("Underwater Waste Detection - Presentation Snapshot", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=[0, 0.02, 1, 0.95])
    fig.savefig(out_path, dpi=220)
    plt.close(fig)

    notes = [
        "Presentation talking points (based on real metrics):",
        f"- Precision: {final_precision * 100:.1f}%",
        f"- Recall: {final_recall * 100:.1f}%",
        f"- mAP50: {final_map50 * 100:.1f}%",
        f"- mAP50-95: {final_map5095 * 100:.1f}%",
        "- These values are from backend/runs/train/underwater_waste_gpu_30ep_fast_resume/results.csv",
    ]
    notes_path.write_text("\n".join(notes) + "\n", encoding="utf-8")

    print(f"Saved graph: {out_path}")
    print(f"Saved notes: {notes_path}")


if __name__ == "__main__":
    main()
