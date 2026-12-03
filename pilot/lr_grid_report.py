import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from pilot.report import read_json, rows

PEAKS = ("1e-5", "3e-5", "1e-4")
MODES = ("bridge", "lora")


def report(root: Path):
    grid = root / "lr-grid"
    reference = root / "lr-schedule" / "warmup-linear"
    expected_steps = [0, *range(25, 452, 25), 452]
    figure, axes = plt.subplots(4, 2, figsize=(12, 12), sharex=True)
    diagnostics, diag = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    metrics = []
    lines = [
        "# GSM8K. Сетка пиковых LR",
        "",
        "Warmup 45 шагов и линейное снижение LR до нуля. Одна эпоха и один seed.",
        "",
        "| Метод | Пиковый LR | Шаг 0 | Лучший шаг | Лучший результат | Шаг 452 | Slurm |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    expected_split = read_json(reference / "split.json")
    for column, mode in enumerate(MODES):
        for index, peak in enumerate(PEAKS):
            reused = mode == "bridge" and peak == "1e-4"
            run = reference if reused else grid / f"{mode}-{peak}"
            config = read_json(run / "config.json")
            summary = read_json(run / "summary.json")
            train = rows(run / "curve.jsonl")
            val = [read_json(run / f"validation-{step}.json") for step in expected_steps]
            if config["mode"] != mode or config["schedule"] != "warmup-linear" or config["learning_rate"] != float(peak):
                raise ValueError(f"Mismatched config for {run}")
            if len(train) != 452 or read_json(run / "split.json") != expected_split or any(item["n"] != 256 for item in val):
                raise ValueError(f"Incomplete run or mismatched data for {run}")

            best = summary["best"]
            lines.append(
                f"| {mode} | {peak} | {val[0]['accuracy']:.2%} | {best['step']} "
                f"| {best['accuracy']:.2%} ({best['correct']}/256) | {val[-1]['accuracy']:.2%} | {config['slurm_job_id']} |"
            )
            metrics.extend({"mode": mode, "peak_lr": peak, **row} for row in val)
            color = f"C{index}"
            steps = [item["step"] for item in train]
            losses = [item["loss"] for item in train]
            axes[0, column].plot(steps, losses, color=color, alpha=0.15)
            axes[0, column].plot(steps[9:], np.convolve(losses, np.ones(10) / 10, mode="valid"), color=color, label=peak)
            axes[1, column].plot(steps, [item["learning_rate"] for item in train], color=color)
            axes[2, column].plot(expected_steps, [item["loss"] for item in val], ".-", color=color)
            axes[3, column].plot(expected_steps, [100 * item["accuracy"] for item in val], ".-", color=color)
            if mode == "bridge":
                diag[0].plot(expected_steps, [item["injection_ratio_p50"] for item in val], ".-", color=color, label=peak)
                diag[0].plot(expected_steps, [item["injection_ratio_p95"] for item in val], "--", color=color, alpha=0.65)
                clipped = [item["gradient_clipped"] for item in train]
                diag[1].plot(steps[24:], np.convolve(clipped, np.ones(25) / 25, mode="valid") * 100, color=color)
        axes[0, column].set(title=mode, ylabel="Train cross-entropy")
        axes[0, column].legend()
        axes[1, column].set(ylabel="Learning rate")
        axes[2, column].set(ylabel="Validation cross-entropy")
        axes[3, column].set(xlabel="Step", ylabel="Validation accuracy (%)")
        axes[3, column].axhline(val[0]["accuracy"] * 100, color="black", linestyle=":")

    diag[0].set(ylabel="Injection / receiver norm", title="Median (solid) and 95th percentile (dashed)")
    diag[0].legend()
    diag[1].set(xlabel="Step", ylabel="Clipped updates (%)")
    for fig, filename in ((figure, "training-curves.png"), (diagnostics, "bridge-diagnostics.png")):
        fig.tight_layout()
        fig.savefig(grid / filename, dpi=160)
        plt.close(fig)

    with (grid / "validation-metrics.csv").open("w", newline="") as file:
        fields = list(dict.fromkeys(key for item in metrics for key in item))
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(metrics)
    lines.extend(["", "Bridge при 1e-4 взят из предыдущего сравнения расписаний.", "",
                  "![Кривые обучения](training-curves.png)", "",
                  "![Диагностика мостика](bridge-diagnostics.png)", ""])
    (grid / "report.md").write_text("\n".join(lines))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    report(parser.parse_args().root)
