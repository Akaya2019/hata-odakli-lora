"""Aynı gizli durumdan hesaplanan BF16 ve FP32 şık puanlarını karşılaştırır."""

import json
from pathlib import Path

import numpy as np
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM

from common import CFG, read, save
from diagnose import load


@torch.no_grad()
def measure():
    rows = read("data/dev.jsonl")
    y = np.array([r["y"] for r in rows])
    info = json.loads(Path("data/stats.json").read_text())
    batch = CFG["eval_batch"]
    base = AutoModelForCausalLM.from_pretrained(
        "weights", local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa"
    ).cuda()
    torch.set_float32_matmul_precision("highest")
    outputs = {}
    result = {}
    for name in ("A", "B0", "C0", "B", "C"):
        model = PeftModel.from_pretrained(base, Path("runs/lambda1") / name / "adapter").eval()
        net = model.get_base_model()
        head = net.lm_head.weight[info["candidates"]]
        old, new = [], []
        for start in range(0, len(rows), batch):
            subset = rows[start : start + batch]
            seq = [torch.tensor(r["tokens"]) for r in subset]
            x = torch.nn.utils.rnn.pad_sequence(
                seq, batch_first=True, padding_value=info["pad"]
            ).cuda()
            length = torch.tensor([len(s) for s in seq], device="cuda")
            mask = torch.arange(x.size(1), device="cuda")[None, :] < length[:, None]
            states = net.model(
                input_ids=x, attention_mask=mask.long(), use_cache=False
            ).last_hidden_state
            h = states[torch.arange(len(seq), device="cuda"), length - 1]
            old.append((h @ head.T).float().softmax(-1).cpu())
            new.append((h.float() @ head.float().T).softmax(-1).cpu())
        old = torch.cat(old).numpy()
        original = load(rows, name, "dev")
        assert np.allclose(old, original, atol=1e-6)
        outputs[name] = torch.cat(new).numpy().astype(float)
        base = model.unload()
    for name, members in {"E3": ["A", "B0", "C0"], "E4": ["A", "B", "C"]}.items():
        outputs[name] = np.mean([outputs[k] for k in members], axis=0)
    for name, p in outputs.items():
        result[name] = {
            "correct": int(sum(p.argmax(1) == y)),
            "ties": int(sum((p == p.max(1, keepdims=True)).sum(1) > 1)),
        }
    print(result)
    save(Path("runs/diagnosis/precision.json"), result)


if __name__ == "__main__":
    measure()
