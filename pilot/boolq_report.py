"""Compare ARC adapters on a fixed, unseen BoolQ evaluation split."""
import argparse
from pathlib import Path

import pyarrow.parquet as pq

from pilot.bridge_followup_report import indexed
from pilot.report import paired_delta


MODES = {
    "small": "Исходная 0.6B",
    "large": "Исходная 1.7B",
    "lora": "LoRA из ARC",
    "bridge": "Мостик с правильным сигналом",
    "swapped": "Подмена с нормой текущего примера",
    "swapped-raw": "Подмена с собственной нормой",
}


def report(series):
    data = {mode: indexed(series / mode / "predictions.jsonl") for mode in MODES}
    base = data["small"]
    for mode, predictions in data.items():
        if len(base) != 3270 or predictions.keys() != base.keys() or any(
            row["answer"] != base[key]["answer"] for key, row in predictions.items()
        ):
            raise ValueError(f"Missing examples or mismatched labels in {mode}")
    pairs = {key: row["sender_id"] for key, row in data["swapped"].items()}
    if pairs != {key: row["sender_id"] for key, row in data["swapped-raw"].items()}:
        raise ValueError("Swap controls use different pairs")
    eligible = [key for key, sender in pairs.items() if key != sender]
    if not eligible or any(pairs[key] not in base for key in eligible):
        raise ValueError("Missing paired source examples")
    passages = pq.read_table(series / "data/validation.parquet", columns=["passage"])["passage"].to_pylist()
    by_id = {f"validation:{index}": passage for index, passage in enumerate(passages)}
    cross_passage = [key for key in eligible if by_id[key] != by_id[pairs[key]]]
    lines = [
        "# BoolQ · перенос без обучения", "",
        "| Вариант | Весь набор | На общих задачах |",
        "|---|---:|---:|",
    ]
    for mode, label in MODES.items():
        all_hits = sum(row["correct"] for row in data[mode].values())
        paired_hits = sum(data[mode][key]["correct"] for key in eligible)
        full = "—" if mode.startswith("swapped") else f"{all_hits}/{len(base)} ({all_hits / len(base):.2%})"
        lines.append(f"| {label} | {full} | {paired_hits}/{len(eligible)} ({paired_hits / len(eligible):.2%}) |")
    lines.extend(["", "## Парные сравнения", ""])
    for first, second in [
        ("large", "small"), ("lora", "small"), ("bridge", "small"), ("bridge", "lora"),
        ("bridge", "swapped"), ("bridge", "swapped-raw"), ("swapped", "small"),
        ("swapped-raw", "small"), ("swapped", "swapped-raw"),
    ]:
        keys = eligible if any(mode.startswith("swapped") for mode in (first, second)) else list(base)
        left = [data[first][key] for key in keys]
        right = [data[second][key] for key in keys]
        delta, low, high, n = paired_delta(left, right, 42)
        lines.append(f"- {MODES[first]} / {MODES[second]} — {delta:+.2f} п.п. (95% ДИ {low:+.2f} … {high:+.2f}, N={n}).")
    lines.extend(["", "## Точность по эталонному ответу на общих задачах", ""])
    for mode, label in MODES.items():
        class_scores = []
        for answer in ("Yes", "No"):
            rows = [data[mode][key] for key in eligible if base[key]["answer"] == answer]
            correct = sum(row["correct"] for row in rows)
            class_scores.append(f"{answer} {correct}/{len(rows)} ({correct / len(rows):.2%})")
        lines.append(f"- {label} — {', '.join(class_scores)}.")
    lines.extend([
        "", f"Среди {len(eligible)} подмен {len(cross_passage)} использовали другой отрывок.",
    ])
    if cross_passage and len(cross_passage) != len(eligible):
        for mode in ("swapped", "swapped-raw"):
            left = [data["bridge"][key] for key in cross_passage]
            right = [data[mode][key] for key in cross_passage]
            delta, low, high, n = paired_delta(left, right, 42)
            lines.append(
                f"- Правильный сигнал / {MODES[mode]} при разных отрывках — "
                f"{delta:+.2f} п.п. (95% ДИ {low:+.2f} … {high:+.2f}, N={n})."
            )
    path = series / "report.md"
    path.write_text("\n".join(lines) + "\n")
    print(path.read_text(), end="")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--series", type=Path, required=True)
    report(parser.parse_args().series)
