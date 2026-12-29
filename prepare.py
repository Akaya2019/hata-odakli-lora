import random
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from transformers import AutoTokenizer

from common import CFG, LETTERS, save


def key(row):
    return re.sub(r"[^\w]", "", row["question"].casefold())


def convert(row):
    labels = row["choices"]["label"]
    texts = row["choices"]["text"]
    if sorted(labels) != list(LETTERS) or len(texts) != 5:
        raise ValueError(row["id"])
    return {
        "id": row["id"],
        "question": row["question"],
        "choices": [texts[labels.index(c)] for c in LETTERS],
        "y": LETTERS.index(row["answerKey"]),
    }


def encode(tok, row, candidates, answer_prefix="", **template_options):
    options = "\n".join(f"{c}. {t}" for c, t in zip(LETTERS, row["choices"]))
    msg = [
        {
            "role": "user",
            "content": "Answer with only the letter A, B, C, D or E.\n"
            + row["question"]
            + "\n"
            + options,
        }
    ]
    prefix = tok.apply_chat_template(
        msg, tokenize=False, add_generation_prompt=True, **template_options
    )
    ids = tok.encode(prefix, add_special_tokens=False)
    for letter, token in zip(LETTERS, candidates):
        if tok.encode(prefix + answer_prefix + letter, add_special_tokens=False) != ids + [token]:
            raise ValueError("Tek token koşulu sağlanmadı")
    return ids


def main():
    Path("data").mkdir(exist_ok=True)
    tok = AutoTokenizer.from_pretrained("weights", local_files_only=True)
    candidates = [tok.encode(c, add_special_tokens=False)[0] for c in LETTERS]
    stats = {
        "config": {k: CFG[k] for k in ("revision", "data_revision", "split_seed", "train", "dev")},
        "candidates": candidates,
        "pad": tok.pad_token_id,
        "removed": [],
    }
    seen, ids = set(), set()
    parts = {}
    for split in ("validation", "train"):
        rows = []
        for r in pq.read_table(f"raw/{split}.parquet").to_pylist():
            if key(r) in seen or r["id"] in ids:
                stats["removed"].append([split, r["id"]])
                continue
            seen.add(key(r))
            ids.add(r["id"])
            rows.append(convert(r))
        if split == "validation":
            parts["final"] = rows
        else:
            random.Random(CFG["split_seed"]).shuffle(rows)
            n = CFG["train"]
            parts["train"], parts["dev"] = rows[:n], rows[n : n + CFG["dev"]]
    assert len(parts["train"]) == n >= 2000 and len(parts["final"]) >= 500
    assert len(parts["dev"]) == CFG["dev"]
    for split, rows in parts.items():
        for r in rows:
            r["tokens"] = encode(tok, r, candidates)
        lengths = [len(r["tokens"]) for r in rows]
        stats[split] = {
            "n": len(rows),
            "labels": Counter(LETTERS[r["y"]] for r in rows),
            "p50_p95_max": np.percentile(lengths, [50, 95, 100]).tolist(),
        }
        save(f"data/{split}.jsonl", rows)
        print(split, stats[split])
    save("data/stats.json", stats)
    print("Çıkarılan", len(stats["removed"]), candidates)


if __name__ == "__main__":
    main()
