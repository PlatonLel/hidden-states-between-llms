import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def read_json(path: Path):
    return json.loads(path.read_text())


def rows(path: Path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def paired_delta(first: list[dict], second: list[dict], seed: int):
    second_by_id = {row["id"]: row["correct"] for row in second}
    differences = np.array(
        [int(row["correct"]) - int(second_by_id[row["id"]]) for row in first if row["id"] in second_by_id]
    )
    bootstrap = np.random.default_rng(seed).choice(differences, size=(5000, len(differences)))
    interval = np.percentile(bootstrap.mean(axis=1) * 100, [2.5, 97.5])
    return differences.mean() * 100, *interval, len(differences)


def report(root: Path, out: Path):
    out.mkdir(parents=True, exist_ok=True)
    runs = root / "runs"
    evaluations = {
        "Исходная Qwen3-0.6B": "small",
        "Исходная Qwen3-1.7B": "large",
        "Qwen3-0.6B + LoRA": "lora",
        "Мостик": "bridge",
        "Мостик с подменой состояний": "swapped",
    }
    predictions = {}
    lines = [
        "# Первый эксперимент на GSM8K",
        "",
        "Обе конфигурации обучены через SFT на одних и тех же эталонных решениях. "
        "Итоговая оценка выполнена на официальном тесте GSM8K. "
        "Во всех прогонах использованы один шаблон, non-thinking режим, greedy-декодирование "
        "и единое извлечение итогового числа.",
        "",
        "У каждой конфигурации одна эпоха SFT и один seed. Лучший чекпойнт выбран "
        "по точности на 256 задачах, выделенных из официального train.",
        "",
        "| Вариант | Верно | Задач | Точность | Ответ не извлечён | Достигнут лимит | Slurm |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for label, name in evaluations.items():
        evaluation = runs / f"test-{name}"
        result = read_json(evaluation / "summary.json")
        config = read_json(evaluation / "config.json")
        predictions[name] = rows(evaluation / "predictions.jsonl")
        lines.append(
            f"| {label} | {result['correct']} | {result['n']} | {100 * result['accuracy']:.2f}% "
            f"| {result['invalid']} | {result['truncated']} | {config['slurm_job_id']} |"
        )

    matched = {row["id"] for row in predictions["swapped"]}
    bridge_matched = [row for row in predictions["bridge"] if row["id"] in matched]
    matched_correct = sum(row["correct"] for row in bridge_matched)
    lines.append(
        f"| Мостик на тех же задачах, что подмена | {matched_correct} | {len(matched)} "
        f"| {100 * matched_correct / len(matched):.2f}% | "
        f"{sum(row['prediction'] is None for row in bridge_matched)} | "
        f"{sum(row['truncated'] for row in bridge_matched)} | — |"
    )

    lines.extend(["", "## Парные сравнения", ""])
    for first, second, label in (
        ("large", "small", "Исходная 1.7B против исходной 0.6B"),
        ("lora", "small", "LoRA против исходной 0.6B"),
        ("bridge", "small", "Мостик против исходной 0.6B"),
        ("bridge", "lora", "Мостик против LoRA"),
        ("bridge", "swapped", "Правильные состояния против подмены"),
    ):
        delta, low, high, n = paired_delta(predictions[first], predictions[second], seed=42)
        lines.append(f"- {label}: {delta:+.2f} п.п. (95% парный bootstrap ДИ {low:+.2f} … {high:+.2f}, N = {n}).")

    lines.extend(
        [
            "",
            "При подмене большая модель читала другой вопрос с тем же числом токенов. "
            "Для сравнения использованы только задачи, для которых нашлась такая пара. "
            "Интервалы отражают неопределённость по задачам при фиксированных чекпойнтах.",
            "",
            "## Обучение",
            "",
            "| Вариант | Параметры | Обновления | Лучший шаг | Validation accuracy | Slurm |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    figure, axis = plt.subplots(figsize=(8, 4.5))
    for label, name in (("LoRA", "lora"), ("Мостик", "bridge")):
        run = runs / f"train-{name}"
        result = read_json(run / "summary.json")
        config = read_json(run / "config.json")
        best = result["best"]
        lines.append(
            f"| {label} | {result['trainable_parameters']:,} | {result['optimizer_updates']} "
            f"| {best['step']} | {100 * best['accuracy']:.2f}% | {config['slurm_job_id']} |"
        )
        curve = rows(run / "curve.jsonl")
        for series, alpha, width in (
            (curve, 0.24, 0.8),
            (
                [
                    {"step": curve[i]["step"], "loss": np.mean([r["loss"] for r in curve[i - 9 : i + 1]])}
                    for i in range(9, len(curve))
                ],
                1,
                1.6,
            ),
        ):
            color = "C0" if name == "lora" else "C1"
            axis.plot(
                [r["step"] for r in series], [r["loss"] for r in series],
                color=color, alpha=alpha, linewidth=width, label=name if alpha == 1 else None,
            )
    axis.set(xlabel="Optimizer step", ylabel="Response-token cross-entropy")
    axis.legend()
    figure.tight_layout()
    figure.savefig(out / "learning-curves.png", dpi=160)
    plt.close(figure)
    lines.extend(["", "![Кривые обучения](learning-curves.png)", "", "## Примеры ответов", ""])

    indexed = {name: {row["id"]: row for row in records} for name, records in predictions.items()}
    selected = []
    for first, second, label in (
        ("bridge", "lora", "Мостик решил, LoRA ошиблась"),
        ("lora", "bridge", "LoRA решила, мостик ошибся"),
        ("bridge", "swapped", "С правильными состояниями ответ верный, при подмене неверный"),
        ("swapped", "bridge", "При подмене ответ правильный, с исходными состояниями неверный"),
    ):
        example = next(
            (
                row for row in predictions[first]
                if row["correct"]
                and row["id"] in indexed[second]
                and not indexed[second][row["id"]]["correct"]
                and row["id"] not in selected
            ),
            None,
        )
        if example is None:
            continue
        sample_id = example["id"]
        selected.append(sample_id)
        lines.extend(
            [
                f"### {label}",
                "",
                f"**{sample_id}**, эталон **{example['answer']}**.",
                "",
                example["question"],
                "",
            ]
        )
        for name in ("small", "large", "lora", "bridge", "swapped"):
            row = indexed[name].get(sample_id)
            if row is not None:
                lines.extend([f"**{name}**", "", f"> {row['response'].replace(chr(10), chr(10) + '> ')}", ""])
    lines.extend(["## Артефакты", "", "[Задания Slurm](../jobs.tsv) · [Конфиги и предсказания](../runs/)", ""])
    (out / "report.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report(args.root, args.out)
