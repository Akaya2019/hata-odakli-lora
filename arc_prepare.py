"""ARC-Easy: dört seçenekli, birbirinden ayrık bölümler."""
from collections import Counter
from pathlib import Path
import subprocess

import pyarrow.parquet as pq
from transformers import AutoTokenizer
from common import save
from prepare import key

REV = "210d026faf9955653af8916fad021475a3f00453"
ROOT = Path("runs/arc")
LETTERS = "ABCD"


def encode(tok, r, candidates):
    options = "\n".join(f"{c}. {t}" for c, t in zip(LETTERS, r["choices"]))
    prompt = "Answer with only the letter A, B, C or D.\n" + r["question"] + "\n" + options
    prefix = tok.apply_chat_template([{"role": "user", "content": prompt}],
                                     tokenize=False, add_generation_prompt=True)
    ids = tok.encode(prefix, add_special_tokens=False)
    for c, token in zip(LETTERS, candidates):
        assert tok.encode(prefix+c, add_special_tokens=False) == ids + [token]
    return ids


def main():
    subprocess.run(["sha256sum", "-c", "arc.sha256"], check=True)
    data = ROOT / "data"
    data.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained("weights", local_files_only=True)
    candidates = [tok.convert_tokens_to_ids(c) for c in LETTERS]
    stats = dict(candidates=candidates, pad=tok.pad_token_id, removed=[],
                 config=dict(dataset="allenai/ai2_arc/ARC-Easy", data_revision=REV))
    seen, ids = set(), set()
    for src, split in (("test","test"), ("validation","dev"), ("train","train")):
        rows = []
        for r in pq.read_table(f"raw/arc/{src}.parquet").to_pylist():
            labels = r["choices"]["label"]
            if len(labels) != 4 or key(r) in seen or r["id"] in ids:
                stats["removed"].append([src, r["id"], "options" if len(labels)!=4 else "duplicate"])
                continue
            assert "".join(labels) in ("ABCD", "1234") and len(r["choices"]["text"]) == 4
            seen.add(key(r))
            ids.add(r["id"])
            row = dict(id=r["id"], question=r["question"], choices=r["choices"]["text"],
                       y=labels.index(r["answerKey"]))
            row["tokens"] = encode(tok, row, candidates)
            rows.append(row)
        assert len(rows) >= (2000 if split == "train" else 500)
        stats[split] = dict(n=len(rows), labels=Counter(r["y"] for r in rows),
                            max_tokens=max(len(r["tokens"]) for r in rows))
        print(split, stats[split])
        save(data / f"{split}.jsonl", rows)
    save(data / "stats.json", stats)


if __name__ == "__main__":
    main()
