import random
import re
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path

import pyarrow.parquet as pq
import torch

PROMPT = (
    "{question}\n\nSolve the problem. End your response with 'Final answer: ' "
    "followed by the number."
)
NUMBER = r"[+-]?\$?\d[\d,]*(?:\.\d+)?"
ANSWER_PATTERNS = (
    re.compile(r"(?:Final answer\s*:|####)\s*(" + NUMBER + r")", re.IGNORECASE),
    re.compile(r"\\boxed\{\s*(" + NUMBER + r")\s*\}"),
    re.compile(r"^\s*(" + NUMBER + r")\s*\.?\s*$"),
)
CALCULATOR_MARKUP = re.compile(r"<<[^<>]*>>")


@dataclass(frozen=True)
class Example:
    id: str
    question: str
    solution: str
    answer: str


@dataclass(frozen=True)
class Encoded:
    example: Example
    prompt: list[int]
    response: list[int]


def normalize_number(value: str) -> str:
    number = Decimal(value.replace(",", "").replace("$", ""))
    return format(number.normalize(), "f") if number else "0"


def extract_answer(response: str) -> str | None:
    cleaned = response.replace("**", "").strip()
    lines = cleaned.splitlines()
    if not lines:
        return None
    for pattern, text in zip(ANSWER_PATTERNS, (cleaned, cleaned, lines[-1])):
        matches = pattern.findall(text)
        if matches:
            return normalize_number(matches[-1])
    return None


def examples(root: Path, split: str, seed: int, validation_size: int) -> list[Example]:
    file_split = "test" if split == "test" else "train"
    records = pq.read_table(root / "data" / f"{file_split}.parquet").to_pylist()
    indexes = list(range(len(records)))
    if file_split == "train":
        random.Random(seed).shuffle(indexes)
        indexes = indexes[:validation_size] if split == "val" else indexes[validation_size:]
    result = []
    for idx in indexes:
        row = records[idx]
        solution, answer = row["answer"].rsplit("####", maxsplit=1)
        result.append(
            Example(
                f"{file_split}:{idx}",
                row["question"],
                CALCULATOR_MARKUP.sub("", solution).strip(),
                answer.strip().replace(",", ""),
            )
        )
    return result


def encode(tokenizer, rows: list[Example], include_response: bool = False) -> list[Encoded]:
    end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
    result = []
    for row in rows:
        prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": PROMPT.format(question=row.question)}],
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        response = []
        if include_response:
            response = tokenizer.encode(
                f"{row.solution}\nFinal answer: {row.answer}", add_special_tokens=False
            ) + [end_id]
        result.append(Encoded(row, prompt, response))
    return result


def padded(sequences: list[list[int]], fill: int, *, left: bool = False) -> torch.Tensor:
    width = max(map(len, sequences))
    rows = []
    for sequence in sequences:
        padding = [fill] * (width - len(sequence))
        rows.append(padding + sequence if left else sequence + padding)
    return torch.tensor(rows, dtype=torch.long, device="cuda")


def prompts(rows: list[Encoded], pad_id: int, *, left: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
    ids = padded([row.prompt for row in rows], pad_id, left=left)
    mask = padded([[1] * len(row.prompt) for row in rows], 0, left=left)
    return ids, mask
