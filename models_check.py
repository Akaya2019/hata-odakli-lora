"""Şık puanlarını modelin tam sözlük çıktısıyla karşılaştırır."""

import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM

import experiment
from common import read
from report import load


@torch.inference_mode()
def check(key):
    path = Path("runs/models") / key
    model = AutoModelForCausalLM.from_pretrained(
        path / "weights", local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa"
    ).eval()
    info = load(path / "data/stats.json")
    rows = read(path / "data/dev.jsonl")
    experiment.DEVICE = "cpu"
    t = time.perf_counter()
    score = experiment.last_logits(model, rows[:2], info)
    ids = torch.tensor([rows[0]["tokens"]])
    full = (
        model(input_ids=ids, use_cache=False, logits_to_keep=1)
        .logits[0, -1, info["candidates"]]
        .float()
    )
    single = experiment.last_logits(model, rows[:1], info)[0]
    print(key, "süre", time.perf_counter() - t, "en büyük fark", (single - full).abs().max().item())
    torch.testing.assert_close(single, full, rtol=0.01, atol=0.125)
    assert torch.isfinite(score).all() and full.argmax() == single.argmax()


if __name__ == "__main__":
    for key in sys.argv[1:]:
        check(key)
