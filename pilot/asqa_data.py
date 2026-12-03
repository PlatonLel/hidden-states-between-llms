"""Build reproducible, evidence-answerable ASQA tasks from the ALCE oracle pool."""
import argparse
import itertools
import json
import random
import re
from pathlib import Path


def contains(text, alias):
    words = re.findall(r"\w+", alias.casefold())
    if not words:
        return False
    return bool(re.search(r"(?<!\w)" + r"\W+".join(map(re.escape, words)) + r"(?!\w)", text.casefold()))


def tasks(rows, seed):
    rng = random.Random(seed)
    cases = []
    for index, row in enumerate(rows):
        if not row.get("qa_pairs"):
            continue
        facets = [{"question": qa["question"], "answers": qa["short_answers"]} for qa in row["qa_pairs"]]
        if not 2 <= len(facets) <= 4:
            continue
        docs = [dict(title=d["title"], text=d["text"]) for d in row["docs"][:6]]
        if len(docs) < 5:
            continue
        rng.shuffle(docs)
        for i, doc in enumerate(docs, start=1):
            doc["id"] = f"D{i}"
        for facet in facets:
            aliases = {a for a in facet["answers"] if len(a.strip()) >= 3}
            facet["candidate_ids"] = [
                d["id"] for d in docs
                if any(contains(d["text"], a) for a in aliases)
            ]
        if len({tuple(sorted(f["candidate_ids"])) for f in facets}) < 2:
            continue
        if not any(
            all(set(ids).intersection(f["candidate_ids"]) for f in facets)
            for ids in itertools.combinations([d["id"] for d in docs], 3)
        ):
            continue
        cases.append({"id": str(row.get("sample_id", index)), "question": row["question"], "docs": docs, "facets": facets})
    rng.shuffle(cases)
    return cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    rows = json.loads(args.data.read_text())
    cases = tasks(rows, 42)
    if len(cases) < 161 or len({case["id"] for case in cases}) != len(cases):
        raise ValueError(f"Expected 160 distinct evaluation tasks plus donors, found {len(cases)} candidates")
    args.out.mkdir(parents=True, exist_ok=False)
    for name, batch in (("dev", cases[:32]), ("test", cases[32:160]), ("donors", cases[160:])):
        (args.out / f"{name}.json").write_text(json.dumps(batch, ensure_ascii=False, indent=2))
        print(name, len(batch))


if __name__ == "__main__":
    main()
