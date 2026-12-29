"""En uzun girdilerle eğitim ve çıkarım için gereken belleği ölçer."""

import argparse
from pathlib import Path

import numpy as np
import torch

from common import CFG, read
from experiment import fresh, score, train
from report import load


def new_adapter(base, seed):
    model = fresh(base, seed)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    return model


def probe(key, micro=4):
    folder = Path("runs/models") / key
    CFG.update(load(folder / "config.json"))
    CFG.update(micro=micro, accum=16 // micro)
    info = load(folder / "data/stats.json")
    rows = sorted(read(folder / "data/train.jsonl"), key=lambda r: -len(r["tokens"]))[:16]
    out = folder / ("probe" if micro == 4 else f"probe_{micro}")
    out.mkdir(exist_ok=True)
    if (out / "check.json").exists():
        print(key, load(out / "training.json"), load(out / "check.json"))
        return
    from transformers import AutoModelForCausalLM

    torch.cuda.reset_peak_memory_stats()
    base = AutoModelForCausalLM.from_pretrained(
        folder / "weights", local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa"
    ).to("cuda")
    model = new_adapter(base, CFG["seed"])
    train(model, out, rows, np.ones(16), info, CFG["seed"], 1)
    assert any(p.detach().count_nonzero() for n, p in model.named_parameters() if "lora_B" in n)
    score(model, out, rows, info, "check")
    print(key, load(out / "training.json"), load(out / "check.json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=["m7", "q4"])
    parser.add_argument("--micro",type=int,choices=(4,8,16),default=4)
    args=parser.parse_args()
    probe(args.model,args.micro)
