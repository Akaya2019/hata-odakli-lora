"""16 eğitim sorusuyla CPU üzerinde iki LoRA güncellemesini sınar."""
import json
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM
from common import read
from experiment import fresh, last_logits, loss, weights
from prepare import key

data = Path("runs/arc/data")
info = json.loads((data/"stats.json").read_text())
parts = [read(data/f"{s}.jsonl") for s in ("train","dev","test")]
rows = sum(parts, [])
assert len(rows) == len(set(map(key,rows))) == len({r["id"] for r in rows})
assert all(len(r["choices"]) == 4 and 0 <= r["y"] < 4 for r in rows)
sample = parts[0][:16]
labels = torch.tensor([r["y"] for r in sample])
errors = []
for seed in (42,43):
    base = AutoModelForCausalLM.from_pretrained("weights", local_files_only=True,
                                                dtype=torch.bfloat16,attn_implementation="sdpa")
    model = fresh(base, seed)
    model.train()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                            lr=1e-4,weight_decay=0)
    _, w = weights(len(sample), errors, 1)
    print(seed, "weights", sorted(set(w)),flush=True)
    if errors:
        assert len(set(w)) == 2 and abs(w.mean()-1)<1e-6
    logits = last_logits(model, sample, info)
    assert logits.shape == (16,4)
    obj = loss(logits, labels, torch.tensor(w,dtype=torch.float32), len(sample))
    assert torch.isfinite(obj)
    obj.backward()
    assert any(p.grad is not None and p.grad.abs().sum()>0 for p in model.parameters())
    opt.step()
    model.eval()
    with torch.no_grad():
        pred = last_logits(model, sample, info).argmax(1)
        errors.append((pred != labels).tolist())
        print("loss", obj.item(), "errors",sum(errors[-1]),flush=True)
    del base,model,opt,obj,logits
print("OK")
