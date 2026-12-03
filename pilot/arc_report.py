"""Report paired ARC accuracy at dataset qualification or final evaluation."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

from pilot.bridge_followup_report import indexed
from pilot.report import paired_delta
import matplotlib.pyplot as plt


def training_curves(series):
    runs = ("train-bridge14", "train-lora", "train-bridge22")
    figure, (loss_axis, accuracy_axis) = plt.subplots(1, 2, figsize=(10, 4))
    for name in runs:
        directory = series / name
        if not (directory / "best.json").is_file():
            continue
        curve = json.loads((directory / "curve.json").read_text())
        loss_axis.plot([point["step"] for point in curve], [point["loss"] for point in curve], label=name)
        paths = sorted(directory.glob("validation-*.jsonl"), key=lambda path: int(path.stem.split("-")[-1]))
        steps = [int(path.stem.split("-")[-1]) for path in paths]
        data = [indexed(path) for path in paths]
        accuracy = [100 * sum(row["correct"] for row in rows.values()) / len(rows) for rows in data]
        accuracy_axis.plot(steps, accuracy, ".-", label=name)
    loss_axis.set(xlabel="Шаг оптимизатора", ylabel="Кросс-энтропия на обучении")
    accuracy_axis.set(xlabel="Шаг оптимизатора", ylabel="Точность на валидации, %")
    accuracy_axis.legend()
    figure.tight_layout()
    figure.savefig(series / "training-curves.png", dpi=150)
    plt.close(figure)


def report(series, split, bridge_run=None, swap_run=None):
    if split == "validation" and bridge_run:
        prefix = f"val-{bridge_run}"
        paths = {mode: series / f"val-{mode}/predictions.jsonl" for mode in ("small", "large")}
        for mode, name in [("bridge", bridge_run), ("lora", "train-lora")]:
            directory = series / name
            best = json.loads((directory / "best.json").read_text())
            paths[mode] = directory / f"validation-{best['step']}.jsonl"
        paths["swapped"] = series / swap_run / "predictions.jsonl"
        comparisons = [("bridge", "lora"), ("bridge", "small"), ("bridge", "swapped")]
    elif split == "validation":
        modes = ("small", "large")
        comparisons = [("large", "small")]
        prefix = "val"
        paths = {mode: series / f"{prefix}-{mode}/predictions.jsonl" for mode in modes}
    else:
        modes = ("small", "large", "lora", "bridge", "swapped")
        comparisons = [("bridge", "lora"), ("bridge", "small"), ("bridge", "swapped")]
        prefix = "test"
        paths = {mode: series / f"{prefix}-{mode}/predictions.jsonl" for mode in modes}
    data = {mode: indexed(path) for mode, path in paths.items()}
    baseline = data["small"]
    if split == "test":
        validation = indexed(series / "val-small/predictions.jsonl")
        if baseline.keys() & validation.keys():
            raise ValueError("Test and validation question IDs overlap")
    for mode, predictions in data.items():
        if predictions.keys() != baseline.keys() or any(
            row["answer"] != baseline[key]["answer"] for key, row in predictions.items()
        ):
            raise ValueError(f"{mode} examples or reference labels differ from baseline")
    if "swapped" in data:
        data["swapped"] = {
            key: row for key, row in data["swapped"].items() if row["sender_id"] != key
        }
        if not data["swapped"]:
            raise ValueError("No matched swaps")
    lines = [
        f"# ARC-Challenge · {split}", "",
        "| Вариант | Верно | Точность |", "|---|---:|---:|",
    ]
    for mode, predictions in data.items():
        hits = sum(row["correct"] for row in predictions.values())
        n = len(predictions)
        lines.append(f"| {mode} | {hits}/{n} | {hits / n:.2%} |")
    if "swapped" in data:
        keys = data["swapped"]
        hits = sum(data["bridge"][key]["correct"] for key in keys)
        lines.append(f"| bridge на задачах с подменой | {hits}/{len(keys)} | {hits / len(keys):.2%} |")
    lines.append("")
    for first, second in comparisons:
        keys = [key for key in baseline if key in data[first] and key in data[second]]
        left = [data[first][key] for key in keys]
        right = [data[second][key] for key in keys]
        delta, low, high, n = paired_delta(left, right, 42)
        lines.append(f"- {first} против {second} — {delta:+.2f} п.п. (95% ДИ {low:+.2f} … {high:+.2f}, N={n}).")
        if first == "large":
            lines.append(f"- Условие отрыва от 5 п.п. — {'выполнено' if delta >= 5 else 'не выполнено'}.")
    path = series / f"{prefix}-report.md"
    path.write_text("\n".join(lines) + "\n")
    if split == "test":
        target_hashes = {
            sha256((series / run / "teacher-logits.json").read_bytes()).hexdigest()
            for run in ("train-bridge14", "train-lora")
        }
        if len(target_hashes) != 1:
            raise ValueError("Teacher logits differ across training runs")
        training_curves(series)
    print(path.read_text(), end="")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--series", required=True, type=Path)
    parser.add_argument("--split", required=True, choices=["validation", "test"])
    parser.add_argument("--bridge-run")
    parser.add_argument("--swap-run")
    args = parser.parse_args()
    if bool(args.bridge_run) != bool(args.swap_run) or (args.bridge_run and args.split != "validation"):
        parser.error("Adapter paths require validation and both run names")
    report(args.series, args.split, args.bridge_run, args.swap_run)
