import argparse
import json
import math
import os
import sys
import time
from collections import defaultdict
from itertools import islice
from pathlib import Path

import torch

from pilot.data import Encoded, encode, examples, extract_answer, normalize_number, padded, prompts
from pilot.models import Bridge, load_lora, load_model, load_tokenizer


def save_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def batches(rows: list[Encoded], size: int):
    for start in range(0, len(rows), size):
        yield rows[start : start + size]


def train_batch(rows: list[Encoded], pad_id: int):
    ids = padded([row.prompt + row.response for row in rows], pad_id)
    mask = padded([[1] * (len(row.prompt) + len(row.response)) for row in rows], 0)
    labels = padded([[-100] * len(row.prompt) + row.response for row in rows], -100)
    return {"input_ids": ids, "attention_mask": mask, "labels": labels, "use_cache": False}


def loss_for(model, bridge: Bridge | None, rows: list[Encoded], pad_id: int, ratios=None):
    inputs = train_batch(rows, pad_id)
    if bridge is None:
        return model(**inputs).loss
    sender_ids, sender_mask = prompts(rows, pad_id)
    features = bridge.sender_features(sender_ids, sender_mask)
    with bridge.inject(features, sender_mask, ratios):
        return model(**inputs).loss


def step_lr(peak: float, schedule: str | None, step: int, total: int) -> float:
    warmup = round(total * 0.1) if schedule in {"warmup", "warmup-linear"} else 0
    if step <= warmup:
        return peak * step / warmup
    if schedule in {"linear", "warmup-linear"}:
        span = max(total - (warmup or 1), 1)
        return peak * (total - step) / span
    return peak


@torch.inference_mode()
def validation_loss(model, bridge, rows, tokenizer, batch_size):
    model.eval()
    total_loss, total_tokens = 0.0, 0
    ratios = []
    for batch in batches(rows, batch_size):
        tokens = sum(len(row.response) for row in batch)
        loss = loss_for(model, bridge, batch, tokenizer.pad_token_id, ratios)
        total_loss += loss.item() * tokens
        total_tokens += tokens
    result = {"loss": total_loss / total_tokens, "response_tokens": total_tokens}
    if ratios:
        quantiles = torch.cat(ratios).quantile(torch.tensor([0.5, 0.95], device="cuda"))
        result.update(injection_ratio_p50=quantiles[0].item(), injection_ratio_p95=quantiles[1].item())
    return result


def swap_sources(rows: list[Encoded]) -> dict[str, Encoded]:
    by_length = defaultdict(list)
    for row in rows:
        by_length[len(row.prompt)].append(row)
    return {
        row.example.id: group[(index + 1) % len(group)]
        for group in by_length.values()
        if len(group) >= 2
        for index, row in enumerate(group)
    }


@torch.inference_mode()
def evaluate(
    model, bridge: Bridge | None, tokenizer, rows, config, path, *,
    swapped=False, keep_unpaired=False, transform_features=None, fixed_features=None,
    swap_pool=None,
):
    model.eval()
    started = time.monotonic()
    sources = swap_sources(rows if swap_pool is None else swap_pool) if swapped else {}
    if swapped and not keep_unpaired:
        rows = [row for row in rows if row.example.id in sources]
    if not rows:
        raise ValueError("Evaluation has no eligible examples")
    correct = invalid = truncated = 0
    pad_id = tokenizer.pad_token_id
    with path.open("w") as out:
        for batch in batches(rows, config["eval_batch"]):
            ids, mask = prompts(batch, pad_id, left=True)
            params = dict(
                input_ids=ids,
                attention_mask=mask,
                max_new_tokens=config["max_new_tokens"],
                do_sample=False,
                temperature=None,
                top_p=None,
                top_k=None,
                pad_token_id=pad_id,
                use_cache=True,
            )
            batch_sources = [sources.get(row.example.id, row) for row in batch]
            if bridge is None:
                output = model.generate(**params)
            else:
                sender_ids, sender_mask = prompts(batch_sources, pad_id, left=True)
                if not torch.equal(sender_mask, mask):
                    raise ValueError("Swapped sender prompts must align with receiver prompts")
                features = (
                    bridge.sender_features(sender_ids, sender_mask)
                    if fixed_features is None else fixed_features.expand(*ids.shape, -1)
                )
                if transform_features is not None:
                    features = transform_features(features, ids, mask)
                with bridge.inject(features, mask):
                    output = model.generate(**params)
            continuation = output[:, ids.size(1) :].tolist()
            responses = tokenizer.batch_decode(continuation, skip_special_tokens=True)
            stop_ids = model.generation_config.eos_token_id
            if isinstance(stop_ids, int):
                stop_ids = [stop_ids]
            for row, source, response, tokens in zip(batch, batch_sources, responses, continuation):
                prediction = extract_answer(response)
                target = normalize_number(row.example.answer)
                is_correct = prediction == target
                is_truncated = len(tokens) == config["max_new_tokens"] and not any(
                    token in stop_ids for token in tokens
                )
                correct += is_correct
                invalid += prediction is None
                truncated += is_truncated
                out.write(
                    json.dumps(
                        {
                            "id": row.example.id,
                            "question": row.example.question,
                            "answer": target,
                            "prediction": prediction,
                            "correct": is_correct,
                            "truncated": is_truncated,
                            "response": response,
                            "sender_id": source.example.id if bridge is not None else None,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
            out.flush()
    result = {
        "n": len(rows),
        "correct": correct,
        "accuracy": correct / len(rows),
        "invalid": invalid,
        "truncated": truncated,
        "seconds": round(time.monotonic() - started, 2),
    }
    print(f"{path.name} {json.dumps(result)}")
    return result


@torch.no_grad()
def check_zero_bridge(model, bridge: Bridge, tokenizer, rows: list[Encoded]) -> None:
    ids, mask = prompts(rows, tokenizer.pad_token_id, left=True)
    positions = (mask.cumsum(dim=1) - 1).clamp_min(0)
    inputs = dict(input_ids=ids, attention_mask=mask, position_ids=positions, use_cache=True)
    before = model(**inputs)
    features = bridge.sender_features(ids, mask)
    with bridge.inject(features, mask):
        after = model(**inputs)
    torch.testing.assert_close(before.logits, after.logits, atol=0, rtol=0)
    print("Zero-initialized bridge reproduced all receiver logits exactly")


def save_checkpoint(model, bridge: Bridge | None, path: Path) -> None:
    if bridge is None:
        model.save_pretrained(path)
    else:
        path.mkdir()
        torch.save(bridge.projection.state_dict(), path / "projection.pt")


def train(model, bridge, tokenizer, rows, validation, config, out, root, dtype, smoke: bool):
    if bridge is not None:
        check_zero_bridge(model, bridge, tokenizer, validation[:2])
    trainable = bridge.projection if bridge is not None else model
    params = [p for p in trainable.parameters() if p.requires_grad]
    count = sum(p.numel() for p in params)
    if not params or any(p.dtype != torch.float32 for p in params):
        raise ValueError("Expected trainable FP32 adapter parameters")
    print(f"Trainable parameters: {count:,}")
    optimizer = torch.optim.AdamW(params, lr=config["learning_rate"], weight_decay=0)
    scaler = torch.amp.GradScaler("cuda", enabled=dtype == torch.float16, init_scale=1024)
    size = config["train_batch"]
    effective_batch = size * config["accumulation"]
    if smoke:
        rows = rows[:size]
        groups = [rows] * 40
    else:
        groups = list(batches(rows, effective_batch))
    milestones = {len(groups) // 2, len(groups)}
    study = config["schedule"] is not None
    if study:
        milestones = {*range(25, len(groups) + 1, 25), len(groups)}
    best = {}
    initial_loss = final_loss = None
    updates = 0
    started = time.monotonic()
    pad_id = tokenizer.pad_token_id
    examples_seen = 0

    def measure(step):
        eval_config = {**config, "max_new_tokens": 16} if smoke else config
        result = evaluate(
            model, bridge, tokenizer, validation, eval_config, out / f"validation-{step}.jsonl"
        )
        if study:
            result.update(validation_loss(model, bridge, validation, tokenizer, size))
            result.update(step=step, examples_seen=examples_seen, optimizer_updates=updates)
        save_json(out / f"validation-{step}.json", result)
        return result

    if study:
        measure(0)

    with (out / "curve.jsonl").open("w", buffering=1) as curve:
        for step, group in enumerate(groups, 1):
            lr = step_lr(config["learning_rate"], config["schedule"], step, len(groups))
            for param_group in optimizer.param_groups:
                param_group["lr"] = lr
            optimizer.zero_grad(set_to_none=True)
            total_tokens = sum(len(row.response) for row in group)
            batch_loss = torch.zeros((), device="cuda")
            model.train(bridge is None)
            for batch in batches(group, size):
                fraction = sum(len(row.response) for row in batch) / total_tokens
                loss = loss_for(model, bridge, batch, pad_id) * fraction
                scaler.scale(loss).backward()
                batch_loss += loss.detach()
            loss_value = batch_loss.item()
            if not torch.isfinite(batch_loss).item():
                raise RuntimeError(f"Non-finite training loss at step {step}")
            scaler.unscale_(optimizer)
            norm = torch.nn.utils.clip_grad_norm_(params, 1.0).item()
            if not scaler.is_enabled() and not math.isfinite(norm):
                raise RuntimeError(f"Non-finite gradient norm at step {step}")
            if step == 1 and bridge is not None:
                if any(p.grad is not None for p in (*bridge.sender.parameters(), *model.parameters())):
                    raise RuntimeError("Gradients reached a frozen model")
                if not norm > 0:
                    raise RuntimeError("The bridge did not receive a gradient")
            old_scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            updates += scaler.get_scale() >= old_scale
            examples_seen += len(group)
            initial_loss = loss_value if initial_loss is None else initial_loss
            final_loss = loss_value
            metrics = {
                "step": step,
                "loss": round(loss_value, 6),
                "grad_norm": round(norm, 6) if math.isfinite(norm) else None,
                "seconds": round(time.monotonic() - started, 2),
                "optimizer_updates": updates,
                "examples_seen": examples_seen,
                "learning_rate": lr,
                "gradient_clipped": math.isfinite(norm) and norm > 1.0,
            }
            curve.write(json.dumps(metrics) + "\n")
            if step == 1 or step % 10 == 0:
                print(f"{step}/{len(groups)} {json.dumps(metrics)}")
            if step in milestones and (not smoke or study):
                validation_result = measure(step)
                checkpoint = out / f"checkpoint-{step}"
                improved = not best or validation_result["accuracy"] > best["accuracy"]
                if study or improved:
                    save_checkpoint(model, bridge, checkpoint)
                if study:
                    resume_path = out / "last-state.pt"
                    pending = resume_path.with_suffix(".tmp")
                    torch.save(
                        {
                            "step": step,
                            "examples_seen": examples_seen,
                            "optimizer_updates": updates,
                            "checkpoint": checkpoint.name,
                            "optimizer": optimizer.state_dict(),
                            "scaler": scaler.state_dict(),
                            "torch_rng": torch.get_rng_state(),
                            "cuda_rng": torch.cuda.get_rng_state(),
                        },
                        pending,
                    )
                    pending.replace(resume_path)
                if improved:
                    best = {"checkpoint": str(checkpoint), "step": step, **validation_result}
                    save_json(out / "best.json", best)

    if updates == 0:
        raise RuntimeError("The optimizer did not update any parameters")
    if smoke:
        if initial_loss is None or final_loss is None or final_loss >= 0.9 * initial_loss:
            raise RuntimeError(f"Overfit check did not reduce loss: {initial_loss} → {final_loss}")
        checkpoint = out / "checkpoint-smoke"
        save_checkpoint(model, bridge, checkpoint)
        if bridge is None:
            base = load_model(root, config["small_model"], dtype)
            model = load_lora(base, config["lora_rank"], config["lora_alpha"], checkpoint)
        else:
            bridge.projection.load_state_dict(torch.load(checkpoint / "projection.pt", weights_only=True))
        smoke_config = {**config, "max_new_tokens": 16}
        evaluate(model, bridge, tokenizer, rows, smoke_config, out / "smoke_predictions.jsonl")
        print(f"Overfit check: {initial_loss:.4f} → {final_loss:.4f}")
    return {
        "trainable_parameters": count,
        "optimizer_updates": updates,
        "steps": len(groups),
        "initial_loss": initial_loss,
        "final_loss": final_loss,
        "best": best,
        "seconds": round(time.monotonic() - started, 2),
    }


def check_tokens(root, config, rows) -> None:
    small = load_tokenizer(root, config["small_model"])
    large = load_tokenizer(root, config["large_model"])
    if [row.prompt for row in encode(small, rows)] != [row.prompt for row in encode(large, rows)]:
        raise ValueError("The two Qwen models do not tokenize prompts identically")
    print("Both Qwen tokenizers agree on the validation prompts")


def arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--mode", choices=["small", "large", "lora", "bridge", "swapped", "smoke"], required=True)
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--overfit", action="store_true")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--schedule", choices=["constant", "warmup", "linear", "warmup-linear"])
    parser.add_argument("--learning-rate", type=float, help="Peak learning rate for training")
    return parser.parse_args()


def main():
    args = arguments()
    if args.train and args.mode not in {"lora", "bridge"}:
        raise ValueError("Training requires lora or bridge")
    if args.overfit and not args.train:
        raise ValueError("--overfit requires --train")
    if args.schedule is not None and (not args.train or args.split != "val"):
        raise ValueError("--schedule requires training with validation")
    if args.learning_rate is not None and (
        not args.train or not math.isfinite(args.learning_rate) or args.learning_rate <= 0
    ):
        raise ValueError("--learning-rate requires training and a finite positive value")
    if args.mode in {"lora", "bridge", "swapped"} and not args.train and args.checkpoint is None:
        raise ValueError("Adapter evaluation requires --checkpoint")

    config = json.loads((Path(__file__).resolve().parent.parent / "pilot.json").read_text())
    config["schedule"] = args.schedule
    if args.learning_rate is not None:
        config["learning_rate"] = args.learning_rate
    if args.mode == "smoke":
        config.update(eval_batch=4, max_new_tokens=64)
    torch.manual_seed(config["seed"])
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16
    args.out.mkdir(parents=True)
    metadata = {
        **config,
        "mode": args.mode,
        "split": args.split,
        "train": args.train,
        "overfit": args.overfit,
        "checkpoint": str(args.checkpoint) if args.checkpoint else None,
        "limit": args.limit,
        "decode": "greedy, non-thinking",
        "dtype": str(dtype),
        "gpu": torch.cuda.get_device_name(),
        "torch_version": torch.__version__,
        "slurm_job_id": os.getenv("SLURM_JOB_ID"),
        "command": sys.argv,
    }
    print(json.dumps(metadata))
    save_json(args.out / "config.json", metadata)
    root = args.root
    rows = examples(root, args.split, config["seed"], config["validation_size"])

    if args.mode == "smoke":
        check_tokens(root, config, rows)
        for name in ("small", "large"):
            model_name = config[f"{name}_model"]
            model = load_model(root, model_name, dtype)
            tokenizer = load_tokenizer(root, model_name)
            evaluate(model, None, tokenizer, encode(tokenizer, rows[:8]), config, args.out / f"{name}.jsonl")
            del model
            torch.cuda.empty_cache()
        small = load_model(root, config["small_model"], dtype)
        large = load_model(root, config["large_model"], dtype)
        tokenizer = load_tokenizer(root, config["small_model"])
        bridge = Bridge(large, small, config["bridge_layer"])
        check_zero_bridge(small, bridge, tokenizer, encode(tokenizer, rows[:2]))
        result = {"status": "ok"}
    else:
        name = config["large_model" if args.mode == "large" else "small_model"]
        model = load_model(root, name, dtype)
        tokenizer = load_tokenizer(root, name)
        bridge = None
        if args.mode == "lora":
            model = load_lora(model, config["lora_rank"], config["lora_alpha"], args.checkpoint)
        if args.mode in {"bridge", "swapped"}:
            sender = load_model(root, config["large_model"], dtype)
            bridge = Bridge(sender, model, config["bridge_layer"])
            if args.checkpoint:
                state = torch.load(args.checkpoint / "projection.pt", weights_only=True)
                bridge.projection.load_state_dict(state)
        encoded = encode(tokenizer, list(islice(rows, args.limit)), include_response=args.schedule is not None)
        if args.train:
            train_rows = examples(root, "train", config["seed"], config["validation_size"])
            if args.overfit:
                train_rows = train_rows[: config["train_batch"]]
            if args.schedule is not None:
                save_json(args.out / "split.json", {
                    "train": [row.id for row in train_rows],
                    "val": [row.example.id for row in encoded],
                })
            result = train(
                model, bridge, tokenizer, encode(tokenizer, train_rows, include_response=True),
                encoded, config, args.out, root, dtype, args.overfit,
            )
        else:
            result = evaluate(
                model, bridge, tokenizer, encoded, config, args.out / "predictions.jsonl",
                swapped=args.mode == "swapped",
            )

    result["peak_allocated_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 3)
    result["peak_reserved_gib"] = round(torch.cuda.max_memory_reserved() / 2**30, 3)
    print(json.dumps(result))
    save_json(args.out / "summary.json", result)


if __name__ == "__main__":
    main()
