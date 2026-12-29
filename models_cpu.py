"""Temel modellerin CPU ölçümlerini GPU sonuçlarından ayrı kaydeder."""

import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM

import experiment
from common import align, read, save
from report import load


@torch.inference_mode()
def evaluate(key):
    root = Path("runs/models") / key
    out = root / "cpu/base"
    out.mkdir(exist_ok=True, parents=True)
    if (out / "dev.json").exists():
        return
    source = Path(".") if key == "reference" else root
    info = load(source / "data/stats.json")
    rows = read(source / "data/dev.jsonl")
    assert len(rows) == 1000
    experiment.DEVICE = "cpu"
    model = AutoModelForCausalLM.from_pretrained(
        source / "weights", local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa"
    ).eval()
    preds = []
    seconds = 0
    for start in range(0, len(rows), 40):
        block = out / f"part_{start}.json"
        if not block.exists():
            t = time.perf_counter()
            records = []
            for i in range(start, start + 40, 8):
                batch = rows[i : i + 8]
                probs = experiment.last_logits(model, batch, info).softmax(-1)
                assert torch.isfinite(probs).all()
                for row, p in zip(batch, probs):
                    records.append(
                        {
                            "id": row["id"],
                            "choices": row["choices"],
                            "y": row["y"],
                            "pred": int(p.argmax()),
                            "p": p.tolist(),
                        }
                    )
            save(block, {"seconds": time.perf_counter() - t, "records": records})
        result = load(block)
        preds.extend(result["records"])
        seconds += result["seconds"]
        print(key, len(preds), round(seconds, 2))
    save(out / "dev.jsonl", align(rows, preds))
    save(
        out / "dev.json",
        {
            "seconds": seconds,
            "correct": sum(r["pred"] == r["y"] for r in preds),
            "device": "cpu",
            "batch": 8,
            "dtype": "bf16",
        },
    )


if __name__ == "__main__":
    for key in sys.argv[1:]:
        evaluate(key)
