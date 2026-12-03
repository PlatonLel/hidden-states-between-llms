"""Summarize GSM8K prediction changes and fixed-checkpoint interventions."""
import argparse
import json
import re
from pathlib import Path

from pilot.report import paired_delta, rows


def indexed(path):
    predictions = rows(path)
    result = {row["id"]: row for row in predictions}
    if len(result) != len(predictions):
        raise ValueError(f"Duplicate prediction IDs in {path}")
    return result


def repeated_tail(response):
    words = re.findall(r"\S+", response.casefold())
    for width in range(2, min(60, len(words) // 3) + 1):
        if words[-width:] == words[-2 * width:-width] == words[-3 * width:-2 * width]:
            return True
    return False


def comparison(lines, label, predictions, baseline):
    delta, low, high, n = paired_delta(list(predictions.values()), list(baseline.values()), 42)
    lines.append(f"- {label} — {delta:+.2f} п.п. (95% ДИ {low:+.2f} … {high:+.2f}, N={n}).")


def gate_test(root, out, shards):
    if shards > 1:
        fixed_dir = out / "fixed-mean"
        vectors = [(fixed_dir / f"shard-{index}/fixed-features.pt").read_bytes() for index in range(shards)]
        if any(vector != vectors[0] for vector in vectors[1:]):
            raise ValueError("Fixed sender vector differs across shards")
        (fixed_dir / "fixed-features.pt").write_bytes(vectors[0])
        for source in ("correct", "swapped", "fixed-mean"):
            directory = out / source
            files = [directory / f"shard-{index}/predictions.jsonl" for index in range(shards)]
            with (directory / "predictions.jsonl").open("w") as stream:
                for path in files:
                    stream.write(path.read_text())
    paths = {
        "0.6B": root / "runs/test-small/predictions.jsonl",
        "1.7B": root / "runs/test-large/predictions.jsonl",
        "Правильные состояния": out / "correct/predictions.jsonl",
        "Подмена": out / "swapped/predictions.jsonl",
        "Фиксированный средний вектор": out / "fixed-mean/predictions.jsonl",
    }
    data = {label: indexed(path) for label, path in paths.items()}
    small, large, correct, swapped, fixed = data.values()
    full_scale = indexed(out.parent / "bridge-followup/bridge-test/predictions.jsonl")
    if full_scale.keys() != small.keys():
        raise ValueError("Scale 1 and scale 0.5 test predictions have mismatched IDs")
    if len(small) != 1319 or any(pred.keys() != small.keys() for pred in data.values()):
        raise ValueError("Test predictions have mismatched IDs")
    if any(row["answer"] != small[key]["answer"] for pred in data.values() for key, row in pred.items()):
        raise ValueError("Test predictions have mismatched reference answers")
    paired_ids = {key for key, row in swapped.items() if row["sender_id"] != key}
    if not paired_ids or any(swapped[key]["sender_id"] not in paired_ids for key in paired_ids):
        raise ValueError("Invalid paired swap sources")
    teacher_only = {key for key in small if large[key]["correct"] and not small[key]["correct"]}
    lines = [
        "# GSM8K. Тест мостика с множителем 0,5", "",
        "Чекпойнт шага 25, LR 1e-5. Фиксированный средний вектор и его норма "
        "откалиброваны на 256 обучающих промптах. На тесте он не вызывает 1.7B. "
        "При подмене используются состояния от другого вопроса той же длины "
        "с нормой проекции от правильного сигнала для каждого токена.", "",
        "| Условие | Верно | Точность | Лимит | Нет числа |",
        "|---|---:|---:|---:|---:|",
    ]
    for label, predictions in data.items():
        sample = [row for key, row in predictions.items() if label != "Подмена" or key in paired_ids]
        n = len(sample)
        hits = sum(row["correct"] for row in sample)
        lines.append(
            f"| {label} | {hits}/{n} | {hits / n:.2%} | "
            f"{sum(row['truncated'] for row in sample)} | "
            f"{sum(row['prediction'] is None for row in sample)} |"
        )
    lines.extend(["", "## Парные сравнения", ""])
    for label, first, second in [
        ("Правильные состояния против 0.6B", correct, small),
        ("Правильные состояния против фиксированного вектора", correct, fixed),
        ("Фиксированный вектор против 0.6B", fixed, small),
        (
            "Правильные состояния против подмены",
            {key: row for key, row in correct.items() if key in paired_ids},
            {key: row for key, row in swapped.items() if key in paired_ids},
        ),
    ]:
        comparison(lines, label, first, second)
    hits = sum(correct[key]["correct"] for key in paired_ids)
    lines.extend(["", f"Правильные состояния на подмножестве подмены — {hits}/{len(paired_ids)}.", ""])
    comparison(lines, "Множитель 0,5 против ранее оценённого множителя 1", correct, full_scale)
    lines.append("")
    for label, predictions in [("Правильные состояния", correct), ("Фиксированный вектор", fixed)]:
        wins = {key for key in small if predictions[key]["correct"] and not small[key]["correct"]}
        losses = {key for key in small if small[key]["correct"] and not predictions[key]["correct"]}
        lines.append(
            f"- {label} — исправлено {len(wins)}, потеряно {len(losses)}. "
            f"Из {len(teacher_only)} задач, где 1.7B права и 0.6B ошибается, "
            f"исправлено {len(wins & teacher_only)}."
        )
    teacher_paired = teacher_only & paired_ids
    if teacher_paired:
        lines.extend([
            "", "## Дополнительный разбор задач, где 1.7B права и 0.6B ошибается", "",
            "Сравнение на подмножестве с доступной подменой. Интервалы описательные.", "",
        ])
        group = {
            source: {key: row for key, row in predictions.items() if key in teacher_paired}
            for source, predictions in [("correct", correct), ("swapped", swapped), ("fixed", fixed)]
        }
        for source, label in [
            ("correct", "Правильные состояния"), ("swapped", "Подмена"), ("fixed", "Фиксированный вектор")
        ]:
            hits = sum(row["correct"] for row in group[source].values())
            lines.append(f"- {label} — {hits}/{len(teacher_paired)}.")
        comparison(lines, "Правильные состояния против подмены", group["correct"], group["swapped"])
    (out / "report.md").write_text("\n".join(lines) + "\n")


def audit(root, grid, out):
    baseline = indexed(grid / "bridge-1e-5/validation-0.jsonl")
    large = indexed(root / "runs/val-large/predictions.jsonl")
    lines = [
        "# Разбор раннего SFT на GSM8K", "",
        "Хвостовой повтор — три одинаковых блока подряд в конце ответа, "
        "от 2 до 60 слов в блоке. Эвристика пропускает некоторые повторы.", "",
        "| Вариант | Верно | Новые верные | Потерянные верные | Нет числа | Лимит | Хвостовой повтор | "
        "Потери с лимитом | Исправлено из 1.7B✓ / 0.6B✗ | Потеряно из 1.7B✗ / 0.6B✓ |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    teacher_only = {key for key in baseline if large[key]["correct"] and not baseline[key]["correct"]}
    student_only = {key for key in baseline if baseline[key]["correct"] and not large[key]["correct"]}
    excerpts = []
    with (out / "validation-cases.jsonl").open("w") as stream:
        for method, step in [("bridge", 0), ("bridge", 25), ("bridge", 50), ("lora", 25), ("lora", 50)]:
            current = indexed(grid / f"{method}-1e-5/validation-{step}.jsonl")
            if current.keys() != baseline.keys() or current.keys() != large.keys():
                raise ValueError("Validation predictions have mismatched IDs")
            wins, losses = set(), set()
            invalid = truncated = repeats = 0
            for key, row in current.items():
                base = baseline[key]
                if row["answer"] != base["answer"] or row["answer"] != large[key]["answer"]:
                    raise ValueError(f"Mismatched reference answer for {key}")
                if row["correct"] and not base["correct"]:
                    wins.add(key)
                if base["correct"] and not row["correct"]:
                    losses.add(key)
                repeat = repeated_tail(row["response"])
                repeats += repeat
                truncated += row["truncated"]
                invalid += row["prediction"] is None
                if row["prediction"] is None and not row["truncated"]:
                    excerpts.extend([
                        f"## {method}, шаг {step}, {key}, эталон {row['answer']}",
                        "", row["response"][-800:], "",
                    ])
                if key in wins or key in losses or repeat or row["truncated"] or row["prediction"] is None:
                    stream.write(json.dumps({
                        "method": method, "step": step, "id": key, "question": row["question"],
                        "answer": row["answer"], "small_correct": base["correct"],
                        "large_correct": large[key]["correct"], "correct": row["correct"],
                        "prediction": row["prediction"], "truncated": row["truncated"],
                        "repeated_tail": repeat, "response": row["response"],
                        "small_response": base["response"], "large_response": large[key]["response"],
                    }, ensure_ascii=False) + "\n")
            lines.append(
                f"| {method} {step} | {sum(row['correct'] for row in current.values())}/{len(current)} | "
                f"{len(wins)} | {len(losses)} | {invalid} | {truncated} | {repeats} | "
                f"{sum(current[key]['truncated'] for key in losses)}/{len(losses)} | "
                f"{len(wins & teacher_only)}/{len(teacher_only)} | "
                f"{len(losses & student_only)}/{len(student_only)} |"
            )
    (out / "validation-audit.md").write_text("\n".join(lines) + "\n")
    (out / "unparsed-excerpts.md").write_text("\n".join(excerpts) + "\n")


def followup(root, grid, out, *, validation_only=False):
    baseline = indexed(grid / "bridge-1e-5/validation-0.jsonl")
    zero = indexed(out / "val-25-0-correct/predictions.jsonl")
    if zero.keys() != baseline.keys():
        raise ValueError("Zero-scale and step 0 predictions have mismatched IDs")
    differences = sum(zero[key]["response"] != baseline[key]["response"] for key in zero)
    reproducibility = [f"- Нулевая добавка и шаг 0 — различаются {differences}/{len(zero)} ответов."]
    lines = [
        "# Влияние масштаба добавки и источника состояний", "",
        "| Шаг | Множитель | Верно | Лимит | Нет числа | Хвостовой повтор |",
        "|---:|---:|---:|---:|---:|---:|",
        f"| 25 и 50 | 0 | {sum(row['correct'] for row in zero.values())}/{len(zero)} | "
        f"{sum(row['truncated'] for row in zero.values())} | "
        f"{sum(row['prediction'] is None for row in zero.values())} | "
        f"{sum(repeated_tail(row['response']) for row in zero.values())} |",
    ]
    comparisons = []
    scale_comparisons = []
    for step in (25, 50):
        full = indexed(out / f"val-{step}-1-correct/predictions.jsonl")
        for scale in (0.25, 0.5, 1.0):
            sources = {
                source: indexed(out / f"val-{step}-{scale:g}-{source}/predictions.jsonl")
                for source in ("correct", "swapped", "mean", "fixed-mean")
            }
            if any(predictions.keys() != zero.keys() for predictions in sources.values()):
                raise ValueError("Intervention predictions have mismatched IDs")
            correct = sources["correct"]
            if scale < 1:
                comparison(
                    scale_comparisons, f"Шаг {step}, множитель {scale:g} против 1", correct, full
                )
            if scale == 1:
                original = indexed(grid / f"bridge-1e-5/validation-{step}.jsonl")
                if correct.keys() != original.keys():
                    raise ValueError(f"Scale 1 and saved step {step} have mismatched IDs")
                differences = sum(correct[key]["response"] != original[key]["response"] for key in correct)
                reproducibility.append(
                    f"- Множитель 1 и сохранённый шаг {step} — различаются {differences}/{len(correct)} ответов."
                )
            lines.append(
                f"| {step} | {scale:g} | {sum(row['correct'] for row in correct.values())}/{len(correct)} | "
                f"{sum(row['truncated'] for row in correct.values())} | "
                f"{sum(row['prediction'] is None for row in correct.values())} | "
                f"{sum(repeated_tail(row['response']) for row in correct.values())} |"
            )
            eligible = [key for key, row in sources["swapped"].items() if row["sender_id"] != key]
            paired = {
                source: {key: predictions[key] for key in eligible}
                for source, predictions in {**sources, "zero": zero}.items()
            }
            counts = ", ".join(f"{source} {sum(row['correct'] for row in pred.values())}/{len(pred)}"
                               for source, pred in paired.items())
            comparisons.extend(["", f"**Шаг {step}, множитель {scale:g}** — {counts}.", ""])
            comparison(comparisons, "Правильный против нуля (полная валидация)", correct, zero)
            for control in ("swapped", "mean", "fixed-mean"):
                comparison(comparisons, f"Правильный против {control}", paired["correct"], paired[control])
    lines.extend([
        "", "## Изменение точности при ослаблении добавки", "", *scale_comparisons,
        "", "## Сравнение с сохранёнными ответами", "", *reproducibility,
        "", "## Контроли на задачах с подменой той же длины", "",
        "У swapped и mean норма проекции каждого токена берётся от правильного сигнала. "
        "У mean направление постоянно, а нормы сохраняют информацию о вопросе. "
        "У fixed-mean и направление, и норма фиксированы по первым 256 обучающим промптам. "
        "Для fixed-mean остаётся общая для всех условий маска позиций.",
        *comparisons,
    ])
    if validation_only:
        (out / "validation-interventions.md").write_text("\n".join(lines) + "\n")
        return
    lines.extend([
        "", "## Официальный тест GSM8K", "",
        "| Вариант | Верно | Точность | Лимит | Нет числа |",
        "|---|---:|---:|---:|---:|",
    ])
    test = {
        name: indexed(path)
        for name, path in {
            "0.6B": root / "runs/test-small/predictions.jsonl",
            "1.7B": root / "runs/test-large/predictions.jsonl",
            "Мостик, шаг 25": out / "bridge-test/predictions.jsonl",
            "LoRA, шаг 25": out / "lora-test/predictions.jsonl",
        }.items()
    }
    for name, predictions in test.items():
        if len(predictions) != 1319 or predictions.keys() != test["0.6B"].keys():
            raise ValueError("Test predictions have mismatched IDs")
        correct = sum(row["correct"] for row in predictions.values())
        lines.append(
            f"| {name} | {correct}/{len(predictions)} | {correct / len(predictions):.2%} | "
            f"{sum(row['truncated'] for row in predictions.values())} | "
            f"{sum(row['prediction'] is None for row in predictions.values())} |"
        )
    lines.append("")
    comparison(lines, "Мостик против 0.6B", test["Мостик, шаг 25"], test["0.6B"])
    comparison(lines, "LoRA против 0.6B", test["LoRA, шаг 25"], test["0.6B"])
    comparison(lines, "Мостик против LoRA", test["Мостик, шаг 25"], test["LoRA, шаг 25"])
    (out / "report.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--grid", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--audit", action="store_true")
    parser.add_argument("--validation-only", action="store_true")
    parser.add_argument("--test-gate", action="store_true")
    parser.add_argument("--gate-shards", type=int, default=1)
    args = parser.parse_args()
    if args.test_gate:
        gate_test(args.root, args.out, args.gate_shards)
    elif args.audit:
        audit(args.root, args.grid, args.out)
    else:
        followup(args.root, args.grid, args.out, validation_only=args.validation_only)
