"""Train and evaluate short-answer ARC-Challenge adapters."""
import argparse
from contextlib import nullcontext
import json
import math
import os
from pathlib import Path
import random

import pyarrow.parquet as pq
import torch

from pilot.data import Encoded, Example, prompts
from pilot.models import Bridge, load_lora, load_model, load_tokenizer
from pilot.run import batches, save_json, step_lr, swap_sources


LETTERS = "ABCD"
BOOLQ_LABELS = ("Yes", "No")
BOOLQ_REVISION = "35b264d03638db9f4ce671b711558bf7ff0f80d5"


def load_rows(directory, split, tokenizer):
    result = []
    for item in pq.read_table(directory / f"{split}.parquet").to_pylist():
        choices = item["choices"]
        if len(choices["text"]) != len(LETTERS):
            continue
        target = LETTERS[choices["label"].index(item["answerKey"])]
        options = "\n".join(f"{letter}. {text}" for letter, text in zip(LETTERS, choices["text"]))
        question = f'{item["question"]}\n{options}\nRespond with the letter of the correct answer.'
        prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": question}], tokenize=True,
            add_generation_prompt=True, enable_thinking=False,
        )
        result.append(Encoded(Example(item["id"], question, "", target), prompt, []))
    if not result or len({row.example.id for row in result}) != len(result):
        raise ValueError(f"Missing or duplicate rows for {split}")
    return result


def load_boolq(directory, tokenizer, label_order):
    rows = pq.read_table(directory / "validation.parquet").to_pylist()
    result = []
    for index, item in enumerate(rows):
        question = f'Passage: {item["passage"]}\n\nQuestion: {item["question"]}\n'
        if label_order == "direct":
            question += "Answer the question based on the passage. Respond with Yes or No."
        else:
            options = BOOLQ_LABELS if label_order == "yes-first" else BOOLQ_LABELS[::-1]
            question += (
                "Answer the question based on the passage.\n"
                f"A. {options[0]}\nB. {options[1]}\n"
                "Respond with the letter of the correct answer."
            )
        prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": question}], tokenize=True,
            add_generation_prompt=True, enable_thinking=False,
        )
        target = "Yes" if item["answer"] else "No"
        result.append(Encoded(Example(f"validation:{index}", question, "", target), prompt, []))
    return result


def scores(model, tokenizer, answer_ids, rows, *, bridge=None, sources=None, match_norm=True):
    ids, mask = prompts(rows, tokenizer.pad_token_id, left=True)
    context = nullcontext()
    if bridge is not None:
        if sources is None:
            features = bridge.sender_features(ids, mask)
        else:
            other_ids, other_mask = prompts(sources, tokenizer.pad_token_id, left=True)
            if not torch.equal(mask, other_mask):
                raise ValueError("Swap prompt masks differ")
            other = bridge.sender_features(other_ids, mask).float()
            features = other
            if match_norm:
                correct = bridge.sender_features(ids, mask).float()
                norm = bridge.projection(correct).norm(dim=-1, keepdim=True)
                other_norm = bridge.projection(other).norm(dim=-1, keepdim=True)
                if ((other_norm.squeeze(-1) == 0) & (norm.squeeze(-1) != 0) & mask.bool()).any():
                    raise ValueError("Cannot match zero-norm swap")
                features = other * (norm / other_norm.clamp_min(1e-12))
        context = bridge.inject(features, mask)
    positions = (mask.cumsum(dim=1) - 1).clamp_min(0)
    with context:
        output = model(
            input_ids=ids, attention_mask=mask, position_ids=positions,
            use_cache=False, logits_to_keep=1,
        )
    return output.logits[:, -1, answer_ids].float()


@torch.no_grad()
def evaluate(
    model, tokenizer, answer_ids, rows, path, *,
    bridge=None, swapped=False, match_norm=True, labels=LETTERS,
):
    model.eval()
    sources = swap_sources(rows) if swapped else {}
    records = []
    for batch in batches(rows, 16):
        others = [sources.get(row.example.id, row) for row in batch] if swapped else None
        logits = scores(
            model, tokenizer, answer_ids, batch, bridge=bridge, sources=others, match_norm=match_norm,
        ).tolist()
        for row, values in zip(batch, logits):
            prediction = labels[max(range(len(labels)), key=values.__getitem__)]
            key = row.example.id
            records.append({
                "id": key, "answer": row.example.answer, "prediction": prediction,
                "correct": prediction == row.example.answer, "logits": values,
                "sender_id": sources[key].example.id if key in sources else key,
            })
    with path.open("w") as stream:
        for record in records:
            stream.write(json.dumps(record) + "\n")
    result = {"correct": sum(row["correct"] for row in records), "n": len(records)}
    print(path.name, result, flush=True)
    return result


def fit(model, teacher, tokenizer, answer_ids, train, val, out, bridge, seed):
    targets = {}
    with torch.no_grad():
        for batch in batches(train, 16):
            logits = scores(teacher, tokenizer, answer_ids, batch)
            targets.update(zip((row.example.id for row in batch), logits.cpu().tolist()))
    save_json(out / "teacher-logits.json", targets)
    groups = []
    rng = random.Random(seed)
    for _ in range(3):
        shuffled = train.copy()
        rng.shuffle(shuffled)
        groups.extend(batches(shuffled, 16))
    epoch_steps = (len(train) + 15) // 16
    milestones = {10, 25, epoch_steps, 2 * epoch_steps, 3 * epoch_steps}
    parameters = [parameter for parameter in (
        bridge.projection.parameters() if bridge is not None else model.parameters()
    ) if parameter.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=1e-5, weight_decay=0)
    scaler = torch.amp.GradScaler("cuda", init_scale=1024)
    best = evaluate(model, tokenizer, answer_ids, val, out / "validation-0.jsonl", bridge=bridge)
    if bridge is not None:
        base_check = evaluate(model, tokenizer, answer_ids, val[:16], out / "zero-check.jsonl")
        with (out / "validation-0.jsonl").open() as stream:
            first_batch = [json.loads(next(stream)) for _ in val[:16]]
        with (out / "zero-check.jsonl").open() as stream:
            if first_batch != [json.loads(line) for line in stream]:
                raise ValueError(f"Zero bridge changes the baseline logits: {base_check}")
    best.update(step=0, checkpoint=None)
    updates = 0
    curve = []
    for step, group in enumerate(groups, 1):
        model.train(bridge is None)
        lr = step_lr(1e-5, "warmup-linear", step, len(groups))
        optimizer.param_groups[0]["lr"] = lr
        optimizer.zero_grad(set_to_none=True)
        total_loss = 0.0
        for batch in batches(group, 4):
            logits = scores(model, tokenizer, answer_ids, batch, bridge=bridge)
            target = torch.tensor([targets[row.example.id] for row in batch], device=logits.device)
            loss = -(target.softmax(-1) * logits.log_softmax(-1)).sum() / len(group)
            if not torch.isfinite(loss):
                raise ValueError(f"Non-finite loss at step {step}")
            scaler.scale(loss).backward()
            total_loss += loss.item()
        scaler.unscale_(optimizer)
        norm = torch.nn.utils.clip_grad_norm_(parameters, 1.0).item()
        old_scale = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        updates += scaler.get_scale() >= old_scale
        curve.append({
            "step": step, "loss": total_loss, "lr": lr, "updates": updates,
            "grad_norm": norm if math.isfinite(norm) else None,
        })
        if step not in milestones:
            continue
        result = evaluate(
            model, tokenizer, answer_ids, val, out / f"validation-{step}.jsonl", bridge=bridge,
        )
        if result["correct"] > best["correct"]:
            path = out / f"checkpoint-{step}"
            if bridge is None:
                model.save_pretrained(path)
            else:
                path.mkdir()
                torch.save(bridge.projection.state_dict(), path / "projection.pt")
            best = {**result, "step": step, "checkpoint": str(path)}
        save_json(out / "curve.json", curve)
        save_json(out / "best.json", best)
    if updates == 0:
        raise RuntimeError("No optimizer updates were applied")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--mode", choices=["small", "large", "bridge", "lora", "swapped", "swapped-raw"], required=True)
    parser.add_argument("--dataset", choices=["arc", "boolq"], default="arc")
    parser.add_argument("--boolq-label-order", choices=["direct", "yes-first", "no-first"], default="direct")
    parser.add_argument("--split", choices=["validation", "test"], default="validation")
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--sender-layer", type=int, choices=[14, 22], default=14)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.train and (args.mode not in ("bridge", "lora") or args.split != "validation" or args.checkpoint):
        parser.error("Training takes bridge or lora, validation, and no checkpoint")
    if args.dataset == "boolq" and (args.train or args.split != "validation"):
        parser.error("BoolQ supports evaluation on validation only")
    if args.dataset != "boolq" and args.boolq_label_order != "direct":
        parser.error("Answer letter order is only supported on BoolQ")
    bridge_mode = args.mode in ("bridge", "swapped", "swapped-raw")
    if not args.train and (bridge_mode or args.mode == "lora") and not args.checkpoint:
        parser.error("Adapter evaluation requires a training directory as --checkpoint")
    config = json.loads((Path(__file__).resolve().parent.parent / "pilot.json").read_text())
    torch.manual_seed(args.seed)
    dtype = torch.float16
    small_name, large_name = config["small_model"], config["large_model"]
    name = large_name if args.mode == "large" else small_name
    tokenizer = load_tokenizer(args.root, name)
    labels = BOOLQ_LABELS if args.dataset == "boolq" else LETTERS
    if args.boolq_label_order == "no-first":
        labels = BOOLQ_LABELS[::-1]
    verbalizers = labels if args.boolq_label_order == "direct" else ("A", "B")
    label_tokens = [tokenizer.encode(label, add_special_tokens=False) for label in verbalizers]
    if any(len(tokens) != 1 for tokens in label_tokens):
        raise ValueError("Expected all answer labels to be single-token continuations")
    answer_ids = [tokens[0] for tokens in label_tokens]
    rows = (
        load_boolq(args.data, tokenizer, args.boolq_label_order) if args.dataset == "boolq"
        else load_rows(args.data, args.split, tokenizer)
    )
    bridge = None
    teacher = None
    model = load_model(args.root, name, dtype)
    if args.train or bridge_mode:
        teacher_tokenizer = load_tokenizer(args.root, large_name)
        if label_tokens != [teacher_tokenizer.encode(label, add_special_tokens=False) for label in verbalizers]:
            raise ValueError("Answer token IDs differ across models")
        teacher_rows = (
            load_boolq(args.data, teacher_tokenizer, args.boolq_label_order) if args.dataset == "boolq"
            else load_rows(args.data, args.split, teacher_tokenizer)
        )
        if rows != teacher_rows:
            raise ValueError("Validation or test tokenization differs across models")
        teacher = load_model(args.root, large_name, dtype)
    saved = None
    if args.checkpoint:
        saved = json.loads((args.checkpoint / "best.json").read_text())["checkpoint"]
        recorded = json.loads((args.checkpoint / "config.json").read_text())
        if recorded["sender_layer"] != args.sender_layer:
            raise ValueError("Sender layer does not match training")
    if bridge_mode:
        bridge = Bridge(teacher, model, config["bridge_layer"], sender_layer=args.sender_layer)
        if saved:
            bridge.projection.load_state_dict(torch.load(Path(saved) / "projection.pt", weights_only=True))
    if args.mode == "lora" and (args.train or saved):
        model = load_lora(model, config["lora_rank"], config["lora_alpha"], Path(saved) if saved else None)
    args.out.mkdir(parents=True)
    save_json(args.out / "config.json", {
        **config, **{key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        "dataset_revision": BOOLQ_REVISION if args.dataset == "boolq" else "210d026faf9955653af8916fad021475a3f00453",
        "adapter_checkpoint": saved, "labels": list(labels), "verbalizers": list(verbalizers),
        "learning_rate": 1e-5, "schedule": "warmup-linear",
        "epochs": 3, "validation_size": len(rows) if args.split == "validation" else None,
        "slurm_job_id": os.getenv("SLURM_JOB_ID"), "gpu": torch.cuda.get_device_name(),
        "dtype": str(dtype), "torch_version": torch.__version__, "answer_ids": answer_ids,
    })
    if args.train:
        train = load_rows(args.data, "train", tokenizer)
        if train != load_rows(args.data, "train", teacher_tokenizer):
            raise ValueError("Training tokenization differs across models")
        fit(model, teacher, tokenizer, answer_ids, train, rows, args.out, bridge, args.seed)
    else:
        result = evaluate(
            model, tokenizer, answer_ids, rows, args.out / "predictions.jsonl",
            bridge=bridge, swapped=args.mode.startswith("swapped"),
            match_norm=args.mode != "swapped-raw", labels=labels,
        )
        save_json(args.out / "summary.json", result)


if __name__ == "__main__":
    main()
