"""Compare fixed ARC checkpoints across two BoolQ letter assignments."""
import argparse
from pathlib import Path

import numpy as np

from pilot.boolq_report import MODES
from pilot.bridge_followup_report import indexed


ORDERS = ("yes-first", "no-first")


def load_runs(series):
    return {
        mode: indexed(series / mode / "predictions.jsonl")
        for mode in MODES
    }


def paired_line(first, second, deltas):
    draws = np.random.default_rng(42).choice(deltas, size=(5000, len(deltas)))
    low, high = np.percentile(draws.mean(axis=1) * 100, [2.5, 97.5])
    return f"- {first} / {second} — {deltas.mean() * 100:+.2f} п.п. (95% ДИ {low:+.2f} … {high:+.2f}, N={len(deltas)})."


def report(series, direct_series):
    data = {order: load_runs(series / order) for order in ORDERS}
    direct = load_runs(direct_series)
    baseline = direct["small"]
    keys = list(baseline)
    for group in (*data.values(), direct):
        for mode, rows in group.items():
            if rows.keys() != baseline.keys() or any(
                row["answer"] != baseline[key]["answer"] for key, row in rows.items()
            ):
                raise ValueError(f"Mismatched questions or answers in {mode}")
    if len(keys) != 3270:
        raise ValueError("Expected the complete BoolQ validation split")
    for group in data.values():
        if any(
            group["swapped"][key]["sender_id"] != group["swapped-raw"][key]["sender_id"]
            for key in keys
        ):
            raise ValueError("Swap controls used different pairs")
    common = [key for key in keys if all(data[order]["swapped"][key]["sender_id"] != key for order in ORDERS)]
    if not common:
        raise ValueError("No questions with swaps in both letter orders")

    def scores(group, mode, selected):
        return np.array([group[mode][key]["correct"] for key in selected], dtype=float)

    def average(mode, selected):
        return np.mean([scores(data[order], mode, selected) for order in ORDERS], axis=0)

    lines = [
        "# BoolQ · две раскладки A/B", "",
        "Парный bootstrap по вопросам сохраняет результаты обеих раскладок вместе.", "",
        "| Вариант | Yes/No напрямую | A = Yes | A = No | Среднее A/B | Вопросов |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for mode, label in MODES.items():
        selected = common if mode.startswith("swapped") else keys
        counts = [scores(data[order], mode, selected).mean() for order in ORDERS]
        direct_accuracy = f"{scores(direct, mode, keys).mean():.2%}" if selected is keys else "—"
        lines.append(
            f"| {label} | {direct_accuracy} | {counts[0]:.2%} | {counts[1]:.2%} | "
            f"{average(mode, selected).mean():.2%} | {len(selected)} |"
        )
    hits = [scores(data[order], "bridge", common).mean() for order in ORDERS]
    lines.append(
        f"| Мостик на общих вопросах | — | {hits[0]:.2%} | {hits[1]:.2%} | "
        f"{average('bridge', common).mean():.2%} | {len(common)} |"
    )
    lines.extend(["", "## Парные сравнения для среднего A/B", ""])
    for first, second in [
        ("large", "small"), ("lora", "small"), ("bridge", "small"), ("bridge", "lora"),
        ("bridge", "swapped"), ("bridge", "swapped-raw"),
        ("swapped", "small"), ("swapped-raw", "small"), ("swapped", "swapped-raw"),
    ]:
        selected = common if any(mode.startswith("swapped") for mode in (first, second)) else keys
        lines.append(paired_line(MODES[first], MODES[second], average(first, selected) - average(second, selected)))
    lines.extend(["", "## Что изменилось при переходе с Yes/No на A/B", ""])
    for mode in ("small", "large", "lora", "bridge"):
        lines.append(paired_line(f"{MODES[mode]} с A/B", "Yes/No", average(mode, keys) - scores(direct, mode, keys)))
    gain_ab = average("bridge", keys) - average("small", keys)
    gain_direct = scores(direct, "bridge", keys) - scores(direct, "small", keys)
    lines.append(paired_line("Вклад мостика относительно базы с A/B", "вклад с Yes/No", gain_ab - gain_direct))

    lines.extend(["", "## Доля ответов Yes при двух раскладках", ""])
    for mode, label in MODES.items():
        selected = common if mode.startswith("swapped") else keys
        rates = [
            sum(data[order][mode][key]["prediction"] == "Yes" for key in selected) / len(selected)
            for order in ORDERS
        ]
        agreement = sum(
            data[ORDERS[0]][mode][key]["prediction"] == data[ORDERS[1]][mode][key]["prediction"]
            for key in selected
        ) / len(selected)
        lines.append(
            f"- {label} — {rates[0]:.2%} при A = Yes, {rates[1]:.2%} при A = No. "
            f"Ответы совпали на {agreement:.2%} вопросов."
        )
    path = series / "report.md"
    path.write_text("\n".join(lines) + "\n")
    print(path.read_text(), end="")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--series", type=Path, required=True)
    parser.add_argument("--direct-series", type=Path, required=True)
    args = parser.parse_args()
    report(args.series, args.direct_series)
