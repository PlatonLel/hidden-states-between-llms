"""Two-stage inference with frozen ARC checkpoints."""
import argparse
import hashlib
import json
import os
import random
import re
import time
from contextlib import nullcontext
from pathlib import Path

import torch

from pilot.models import Bridge, load_lora, load_model, load_tokenizer

MODES = ("small", "large", "lora", "bridge", "swapped")
READ = (
    "This task has two steps. First, call READ once to open passages. After the tool returns "
    "their full text, you will answer the question with citations.\n"
    "Choose one to three different IDs from the cards above. Use one line: write READ once, "
    "then put all chosen IDs on that same line, separated by spaces.\n"
    "Example: to open two passages, output `READ D2 D5` as plain text. "
    "Use the IDs relevant to this question. End the turn immediately after the last ID."
)
ANSWER = 'Answer the original question in a short paragraph. Address its plausible interpretations. Cite passages as [D1] immediately after the facts they support.'
CITE = re.compile(r"\[(D\d+)\]", re.I)
SEPARATOR = "\n\n"


def prompt(case, opened=None):
    question = f'Question: {case["question"]}'
    if opened is None:
        cards = SEPARATOR.join(f'[{d["id"]}] {d["title"]}: {d["text"][:120]}' for d in case["docs"])
        return SEPARATOR.join((question, cards, READ))
    passages = SEPARATOR.join(f'[{d["id"]}] {d["title"]}\n{d["text"]}' for d in case["docs"] if d["id"] in opened)
    return SEPARATOR.join((question, passages, ANSWER))


def parse_read(raw, doc_ids):
    value = raw.strip().upper()
    if not re.fullmatch(r"READ +D[1-6](?: +D[1-6]){0,2}", value):
        return None
    opened = value.split()[1:]
    if len(set(opened)) != len(opened) or not set(opened).issubset(doc_ids):
        return None
    return opened


def tokenize(tokenizer, text):
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": text}], tokenize=True,
        add_generation_prompt=True, enable_thinking=False,
    )


def donor_input(tokenizer, donor, opened, length):
    text = prompt(donor, opened)
    body, instruction = text.rsplit(SEPARATOR, 1)
    prefix = tokenize(tokenizer, body + SEPARATOR + instruction)
    boundary = len(tokenize(tokenizer, SEPARATOR + instruction))
    # Keep the tail containing the instruction and generation header. Adjust
    # only donor content to align with the target length and mask.
    head, tail = prefix[:-boundary], prefix[-boundary:]
    size = length - len(tail)
    if size < 1 or not head:
        raise ValueError("Prompt is too short to construct a same-length donor")
    adjusted = size - len(head)
    if adjusted > 0:
        extra = tokenizer.encode(SEPARATOR + SEPARATOR.join(d["text"] for d in donor["docs"]), add_special_tokens=False)
        if adjusted > len(extra):
            raise ValueError("Insufficient same-task text to length-match donor")
        head += extra[:adjusted]
    return head[:size] + tail, adjusted


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


@torch.inference_mode()
def generate(model, bridge, tokenizer, ids, max_tokens, donor=None):
    tensor = torch.tensor([ids], device="cuda")
    mask = torch.ones_like(tensor)
    stats = []
    started = time.monotonic()
    ctx = nullcontext()
    if bridge is not None:
        correct = bridge.sender_features(tensor, mask)
        features = correct
        if donor is not None:
            source = torch.tensor([donor], device="cuda")
            other = bridge.sender_features(source, mask).float()
            target_norm = bridge.projection(correct.float()).norm(dim=-1, keepdim=True)
            source_norm = bridge.projection(other).norm(dim=-1, keepdim=True)
            if torch.any((source_norm == 0) & (target_norm != 0)):
                raise ValueError("Cannot match donor norm")
            denom = torch.where(source_norm == 0, 1, source_norm)
            features = other * (target_norm / denom)
        ctx = bridge.inject(features, mask, ratios=stats)
    with ctx:
        output = model.generate(
            input_ids=tensor, attention_mask=mask, max_new_tokens=max_tokens,
            do_sample=False, temperature=None, top_p=None, top_k=None,
            use_cache=True, pad_token_id=tokenizer.pad_token_id,
        )
    continuation = output[0, len(ids):].tolist()
    ratio = stats[0].float() if stats else None
    eos = model.generation_config.eos_token_id
    stop_ids = {eos} if isinstance(eos, int) else set(eos or [])
    return {
        "text": tokenizer.decode(continuation, skip_special_tokens=True).strip(),
        "input_tokens": len(ids), "output_tokens": len(continuation),
        "seconds": time.monotonic() - started,
        "stop": "eos" if stop_ids.intersection(continuation) else "limit",
        "delta_ratio_median": ratio.median().item() if ratio is not None else None,
        "delta_ratio_p95": ratio.quantile(.95).item() if ratio is not None else None,
    }


def step(model, bridge, tokenizer, sender_tokenizer, case, opened, donor, max_tokens):
    text = prompt(case, opened)
    ids = tokenize(tokenizer, text)
    if sender_tokenizer is not None and ids != tokenize(sender_tokenizer, text):
        raise ValueError("Sender and receiver token IDs differ")
    foreign, adjusted = (None, None)
    if donor is not None:
        foreign, adjusted = donor_input(sender_tokenizer, donor, opened, len(ids))
    result = generate(model, bridge, tokenizer, ids, max_tokens, foreign)
    return {
        **result, "prompt": text, "max_new_tokens": max_tokens,
        "donor_id": donor["id"] if donor else None, "donor_tokens_adjusted": adjusted,
    }


def run_case(model, bridge, tokenizer, sender_tokenizer, case, donor, mode, replay):
    read = step(model, bridge, tokenizer, sender_tokenizer, case, None, donor if mode == "swapped" else None, 24)
    opened = parse_read(read["text"], {d["id"] for d in case["docs"]})
    result = {
        "id": case["id"], "mode": mode, "read": read, "opened": opened,
        "covered": [bool(set(opened or []).intersection(f["candidate_ids"])) for f in case["facets"]],
        "answer": None, "citations": [],
    }
    if opened is not None:
        answer = step(model, bridge, tokenizer, sender_tokenizer, case, opened, donor if mode == "swapped" else None, 320)
        result["answer"] = answer
        result["citations"] = [value.upper() for value in CITE.findall(answer["text"])]
        if replay:
            result["replay"] = step(model, bridge, tokenizer, sender_tokenizer, case, opened, donor, 320)
    return result


def run_mode(args, config, cases, donors, mode):
    small, large = config["small_model"], config["large_model"]
    name = large if mode == "large" else small
    tokenizer = load_tokenizer(args.root, name)
    model = load_model(args.root, name, torch.float16)
    bridge = sender_tokenizer = weights = None
    arc = args.root / "artifacts/arc-distillation"
    if mode in ("bridge", "swapped"):
        weights = arc / "train-bridge14/checkpoint-210/projection.pt"
        if sha(weights) != "ee2591add6d758908c85c76bceeacea0befd2924534bfa43065ee025bdbbc5ca":
            raise ValueError("ARC projection checksum mismatch")
        sender_tokenizer = load_tokenizer(args.root, large)
        sender = load_model(args.root, large, torch.float16)
        bridge = Bridge(sender, model, 14, sender_layer=14)
        bridge.projection.load_state_dict(torch.load(weights, weights_only=True))
    if mode == "lora":
        checkpoint = arc / "train-lora/checkpoint-70"
        weights = checkpoint / "adapter_model.safetensors"
        if sha(weights) != "721563442b75bee0e90ebc240ad88c147113a9d91ced4aad6401de741f44b1a5":
            raise ValueError("ARC LoRA checksum mismatch")
        model = load_lora(model, config["lora_rank"], config["lora_alpha"], checkpoint)
    (args.out / f"{mode}-config.json").write_text(json.dumps({
        "model": name, "revision": config["large_revision" if mode == "large" else "small_revision"],
        "sender_revision": config["large_revision"] if bridge else None, "checkpoint": str(weights) if weights else None,
        "job": os.getenv("SLURM_JOB_ID"), "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__, "cases_checksum": sha(args.tasks / f"{args.split}.json"),
        "donors_checksum": sha(args.tasks / "donors.json"),
    }, indent=2))
    replay_ids = {c["id"] for c in random.Random(43).sample(cases, min(24, len(cases)))}
    with (args.out / f"{mode}.jsonl").open("x") as stream:
        for i, case in enumerate(cases):
            donor = donors[i % len(donors)]
            row = run_case(model, bridge, tokenizer, sender_tokenizer, case, donor, mode,
                           mode == "bridge" and args.split == "test" and case["id"] in replay_ids)
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            stream.flush()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--tasks", required=True, type=Path)
    parser.add_argument("--split", required=True, choices=("dev", "test"))
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--modes", nargs="+", choices=MODES, required=True)
    args = parser.parse_args()
    if args.split == "test" and not (args.tasks.parent / "dev-green.json").is_file():
        parser.error("Test requires a recorded successful development gate")
    config = json.loads((Path(__file__).resolve().parent.parent / "pilot.json").read_text())
    cases = json.loads((args.tasks / f"{args.split}.json").read_text())
    donors = json.loads((args.tasks / "donors.json").read_text())
    args.out.mkdir(parents=True, exist_ok=True)
    for mode in args.modes:
        run_mode(args, config, cases, donors, mode)
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
