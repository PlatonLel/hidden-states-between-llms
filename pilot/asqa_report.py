"""Aggregate paired ASQA results and enforce the development gate under Slurm."""
import argparse
import json
import random
from pathlib import Path
from statistics import mean


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def bootstrap(values):
    rng = random.Random(46)
    draws = sorted(mean(rng.choices(values, k=len(values))) for _ in range(10000))
    return mean(values), draws[250], draws[9749]


def estimate(left, right, ids):
    values = [int(left[key]["success"]) - int(right[key]["success"]) for key in sorted(ids)]
    return bootstrap(values)


def result(series, split):
    modes = ("small", "large") if split == "dev" else ("small", "large", "lora", "bridge", "swapped")
    tasks = json.loads((series / f"tasks/{split}.json").read_text())
    facets = {case["id"]: len(case["facets"]) for case in tasks}
    ids = set(facets)
    traces = {m: {r["id"]: r for r in rows(series / split / f"{m}.jsonl")} for m in modes}
    scores = rows(series / f"judge-{split}.jsonl")

    def group(mode, field, rubric):
        return {r["id"]: r["result"] for r in scores if (r["mode"], r["field"], r["rubric"]) == (mode, field, rubric)}

    primary = {mode: group(mode, "answer", "primary") for mode in modes}
    metrics = {}
    for mode in modes:
        if set(primary[mode]) != ids or set(traces[mode]) != ids:
            raise ValueError(f"Incomplete scores or traces for {mode}")
        records = list(traces[mode].values())
        outcomes = list(primary[mode].values())
        metrics[mode] = {
            "n": len(ids),
            "valid_read": mean(r["opened"] is not None for r in records),
            "full_lexical_coverage": mean(all(r["covered"]) for r in records),
            "valid_citations": mean(s["valid_citations"] for s in outcomes),
            "success_count": sum(s["success"] for s in outcomes),
            "success": mean(s["success"] for s in outcomes),
            "mean_facet_credit": mean(
                sum(score["scores"] or []) / (2 * facets[key])
                for key, score in primary[mode].items()
            ),
            "mean_seconds": mean(r["read"]["seconds"] + (r["answer"] or {}).get("seconds", 0) for r in records),
        }
    baseline_gap = estimate(primary["large"], primary["small"], ids)
    report = {"split": split, "metrics": metrics, "large_minus_small": baseline_gap}
    if split == "dev":
        calibration = json.loads((series / "judge-calibration.json").read_text())
        passed = min(m["valid_read"] for m in metrics.values()) >= .8 and baseline_gap[0] >= .10 and calibration["passed"]
        report["passed"] = passed
        if passed:
            (series / "dev-green.json").write_text(json.dumps(report, indent=2))
        return report

    deltas = {m: estimate(primary["bridge"], primary[m], ids) for m in ("small", "lora", "swapped")}
    coverage_delta = bootstrap([
        int(all(traces["bridge"][key]["covered"])) - int(all(traces["swapped"][key]["covered"]))
        for key in sorted(ids)
    ])
    repeat = {m: group(m, "answer", "alternate") for m in modes}
    repeat_ids = set(repeat["bridge"])
    if len(repeat_ids) != 24 or any(set(s) != repeat_ids for s in repeat.values()):
        raise ValueError("Incomplete rubric sensitivity sample")
    robustness = {}
    for m in deltas:
        original = estimate(primary["bridge"], primary[m], repeat_ids)[0]
        alternative = estimate(repeat["bridge"], repeat[m], repeat_ids)[0]
        robustness[m] = {"primary_delta": original, "alternate_delta": alternative,
                         "direction_reversed": original * alternative < 0}
    agreement = {m: mean(primary[m][i]["success"] == repeat[m][i]["success"] for i in repeat_ids) for m in repeat}
    replay = group("bridge", "replay", "primary")
    replay_ids = {key for key, trace in traces["bridge"].items() if "replay" in trace}
    if set(replay) != replay_ids:
        raise ValueError("Incomplete replay grades")
    return {
        **report, "bridge_deltas": deltas, "rubric_sensitivity": robustness,
        "read_coverage_bridge_minus_swapped": coverage_delta,
        "rubric_agreement": agreement, "replay_n": len(replay_ids),
        "answer_replay_delta": estimate(primary["bridge"], replay, replay_ids) if replay_ids else None,
        "passed": all(d[1] > 0 for d in deltas.values()) and not any(r["direction_reversed"] for r in robustness.values()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("series", type=Path)
    parser.add_argument("split", choices=("dev", "test"))
    args = parser.parse_args()
    report = result(args.series, args.split)
    output = json.dumps(report, indent=2)
    (args.series / f"report-{args.split}.json").write_text(output + "\n")
    print(output)


if __name__ == "__main__":
    main()
