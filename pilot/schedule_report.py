import argparse
import csv
from itertools import combinations
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from pilot.report import paired_delta, read_json, rows

SCHEDULES = ("constant", "warmup", "linear", "warmup-linear")
LABELS = {
    "constant": "Constant",
    "warmup": "Warmup",
    "linear": "Linear decay",
    "warmup-linear": "Warmup + linear decay",
}


def report(study: Path):
    results = {}
    expected_steps = [0, *range(25, 452, 25), 452]
    for name in SCHEDULES:
        run = study / name
        summary = read_json(run / "summary.json")
        config = read_json(run / "config.json")
        train = rows(run / "curve.jsonl")
        validation = [read_json(run / f"validation-{step}.json") for step in expected_steps]
        if summary["steps"] != 452 or len(train) != 452 or config["schedule"] != name:
            raise ValueError(f"Incomplete or mismatched run: {name}")
        if any(item["n"] != 256 for item in validation):
            raise ValueError(f"Unexpected validation sample size: {name}")
        results[name] = (run, summary, config, train, validation)

    with (study / "validation-metrics.csv").open("w", newline="") as file:
        fields = ["schedule", *next(iter(results.values()))[-1][0]]
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for name, (_, _, _, _, validation) in results.items():
            writer.writerows({"schedule": name, **item} for item in validation)

    figure, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True)
    diagnostics, diag = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    lines = [
        "# GSM8K. Расписания LR для мостика",
        "",
        "Одна эпоха, один seed, одинаковые данные и пиковый LR 0,0001.",
        "",
        "| Расписание | Лучший шаг | Лучший результат | Шаг 452 | Невалидные ответы на лучшем шаге | Slurm |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for index, (name, (_, summary, config, train, validation)) in enumerate(results.items()):
        color = f"C{index}"
        label = LABELS[name]
        steps = [item["step"] for item in train]
        losses = np.array([item["loss"] for item in train])
        axes[0, 0].plot(steps, losses, color=color, alpha=0.15)
        axes[0, 0].plot(steps[9:], np.convolve(losses, np.ones(10) / 10, mode="valid"), color=color, label=label)
        axes[0, 1].plot(steps, [item["learning_rate"] for item in train], color=color)
        val_steps = [item["step"] for item in validation]
        axes[1, 0].plot(val_steps, [item["loss"] for item in validation], ".-", color=color)
        axes[1, 1].plot(val_steps, [item["accuracy"] * 100 for item in validation], ".-", color=color)
        diag[0].plot(val_steps, [item["injection_ratio_p50"] for item in validation], ".-", color=color, label=label)
        diag[0].plot(val_steps, [item["injection_ratio_p95"] for item in validation], "--", color=color, alpha=0.65)
        clipped = [item["gradient_clipped"] for item in train]
        diag[1].plot(steps[24:], np.convolve(clipped, np.ones(25) / 25, mode="valid") * 100, color=color)
        best = summary["best"]
        lines.append(
            f"| {label} | {best['step']} | {best['accuracy']:.2%} ({best['correct']}/256) "
            f"| {validation[-1]['accuracy']:.2%} | {best['invalid']} | {config['slurm_job_id']} |"
        )

    axes[0, 0].set(ylabel="Train cross-entropy")
    axes[0, 0].legend()
    axes[0, 1].set(ylabel="Learning rate")
    axes[1, 0].set(xlabel="Step", ylabel="Validation cross-entropy")
    axes[1, 1].set(xlabel="Step", ylabel="Validation accuracy (%)")
    axes[1, 1].axhline(validation[0]["accuracy"] * 100, linestyle=":", color="black", linewidth=1)
    diag[0].set(ylabel="Injection / receiver norm", title="Median (solid) and 95th percentile (dashed)")
    diag[0].legend()
    diag[1].set(xlabel="Step", ylabel="Clipped updates (%)", title="Rolling window of 25 steps")
    for fig, filename in ((figure, "training-curves.png"), (diagnostics, "bridge-diagnostics.png")):
        fig.tight_layout()
        fig.savefig(study / filename, dpi=160)
        plt.close(fig)

    lines.extend([
        "",
        f"Точность исходной 0.6B на шаге 0 — {validation[0]['accuracy']:.2%}.",
        "",
        "## Парные сравнения на валидации",
        "",
        "| Первое расписание | Второе расписание | Разница | 95% парный bootstrap ДИ |",
        "|---|---|---:|---:|",
    ])
    for first, second in combinations(SCHEDULES, 2):
        left, right = results[first], results[second]
        predictions = [rows(entry[0] / f"validation-{entry[1]['best']['step']}.jsonl") for entry in (left, right)]
        diff, low, high, count = paired_delta(*predictions, seed=42)
        if count != 256:
            raise ValueError("Paired comparison must use all validation examples")
        lines.append(f"| {LABELS[first]} | {LABELS[second]} | {diff:+.2f} п.п. | {low:+.2f} … {high:+.2f} |")

    lines.extend([
        "",
        "Интервалы отражают разброс по задачам при выбранных чекпойнтах. "
        "Чекпойнты выбраны на этой же валидации.",
        "",
        "![Кривые обучения](training-curves.png)",
        "",
        "![Диагностика мостика](bridge-diagnostics.png)",
        "",
    ])
    (study / "report.md").write_text("\n".join(lines))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("study", type=Path)
    report(parser.parse_args().study)
