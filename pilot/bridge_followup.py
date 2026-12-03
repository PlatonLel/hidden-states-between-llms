"""Evaluate fixed GSM8K checkpoints and matched-norm sender controls."""
import argparse
import json
import os
import sys
from pathlib import Path

import torch

from pilot.data import encode, examples, prompts
from pilot.models import Bridge, load_lora, load_model, load_tokenizer
from pilot.run import batches, evaluate, save_json, swap_sources


def mean_sender_features(bridge, tokenizer, rows, batch_size, *, match_global_norm):
    total = None
    count = 0
    norm_sum = 0.0
    for batch in batches(rows, batch_size):
        ids, mask = prompts(batch, tokenizer.pad_token_id, left=True)
        states = bridge.sender_features(ids, mask)[mask.bool()].float()
        batch_sum = states.sum(dim=0)
        total = batch_sum if total is None else total + batch_sum
        count += len(states)
        if match_global_norm:
            norm_sum += bridge.projection(states).norm(dim=-1).sum().item()
    mean = total / count
    if match_global_norm:
        mean = mean * (norm_sum / count / bridge.projection(mean).norm())
    return mean


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--grid", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--task", type=int, required=True)
    parser.add_argument("--test-gate", action="store_true")
    parser.add_argument("--gate-shards", type=int, default=1)
    args = parser.parse_args()

    tasks = [
        (step, scale, source)
        for step in (25, 50)
        for scale in (0.25, 0.5, 1.0)
        for source in ("correct", "swapped", "mean")
    ] + [(25, 0.0, "correct"), (25, 1.0, "bridge-test"), (25, 1.0, "lora-test")] + [
        (step, scale, "fixed-mean")
        for step in (25, 50)
        for scale in (0.25, 0.5, 1.0)
    ]
    if args.test_gate:
        tasks = [(25, 0.5, source) for source in ("correct", "swapped", "fixed-mean")]
    if args.gate_shards < 1 or (args.gate_shards != 1 and not args.test_gate):
        parser.error("--gate-shards requires --test-gate and a positive count")
    task, shard = divmod(args.task, args.gate_shards)
    step, scale, source = tasks[task]
    split = "test" if args.test_gate or source.endswith("-test") else "val"
    method = "lora" if source == "lora-test" else "bridge"
    run = args.grid / f"{method}-1e-5"
    config = json.loads((run / "config.json").read_text())
    if config["dtype"] != "torch.float16":
        raise ValueError("This follow-up expects FP16 checkpoints")
    checkpoint = run / f"checkpoint-{step}"
    name = source if split == "test" else f"val-{step}-{scale:g}-{source}"
    out = args.out / name
    if args.gate_shards > 1:
        out = out / f"shard-{shard}"
    out.mkdir(parents=True)
    torch.manual_seed(config["seed"])
    tokenizer = load_tokenizer(args.root, config["small_model"])
    model = load_model(args.root, config["small_model"], torch.float16)
    rows = encode(tokenizer, examples(args.root, split, config["seed"], config["validation_size"]))
    swap_pool = rows if source == "swapped" else None
    if args.gate_shards > 1:
        size = config["eval_batch"]
        batch_count = (len(rows) + size - 1) // size
        start = batch_count * shard // args.gate_shards * size
        stop = batch_count * (shard + 1) // args.gate_shards * size
        rows = rows[start:stop]
    save_json(out / "config.json", {
        **config, "split": split, "train": False, "mode": method,
        "checkpoint": str(checkpoint), "source": source, "scale": scale,
        "training_slurm_job_id": config["slurm_job_id"], "command": sys.argv,
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "gpu": torch.cuda.get_device_name(),
    })

    bridge = None
    transform = None
    fixed_features = None
    if method == "lora":
        model = load_lora(model, config["lora_rank"], config["lora_alpha"], checkpoint)
    else:
        sender = load_model(args.root, config["large_model"], torch.float16)
        bridge = Bridge(sender, model, config["bridge_layer"])
        state = torch.load(checkpoint / "projection.pt", weights_only=True)
        bridge.projection.load_state_dict({"weight": state["weight"] * scale})
        if source in ("mean", "fixed-mean"):
            train = examples(args.root, "train", config["seed"], config["validation_size"])
            mean = mean_sender_features(
                bridge, tokenizer, encode(tokenizer, train[:256]), config["eval_batch"],
                match_global_norm=source == "fixed-mean",
            )
        if source == "fixed-mean":
            fixed_features = mean
            torch.save(mean.cpu(), out / "fixed-features.pt")
            bridge.sender = None
            del sender
        elif source in ("mean", "swapped"):
            def transform(features, ids, mask):
                reference = bridge.sender_features(ids, mask).float()
                control = features.float() if source == "swapped" else mean.expand_as(reference)
                reference_norm = bridge.projection(reference).norm(dim=-1, keepdim=True)
                control_norm = bridge.projection(control).norm(dim=-1, keepdim=True)
                if ((control_norm.squeeze(-1) == 0) & mask.bool()).any():
                    raise ValueError("Cannot match a zero-norm control")
                return control * (reference_norm / control_norm.clamp_min(1e-12))

    result = evaluate(
        model, bridge, tokenizer, rows, config, out / "predictions.jsonl",
        swapped=source == "swapped", keep_unpaired=True, transform_features=transform,
        fixed_features=fixed_features, swap_pool=swap_pool,
    )
    if source == "swapped":
        sources = swap_sources(swap_pool)
        result["paired_n"] = sum(row.example.id in sources for row in rows)
    save_json(out / "summary.json", result)


if __name__ == "__main__":
    main()
