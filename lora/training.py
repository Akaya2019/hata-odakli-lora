"""LoRA eğitimi, puanlama ve eşlenmiş adaptör grupları."""

import json
import random
import time
from pathlib import Path
from shutil import copyfile

import numpy as np
import torch
from peft import LoraConfig, PeftModel, get_peft_model
from torch.nn import functional as F
from transformers import AutoModelForCausalLM

from lora.common import CFG, align, read, save

# Ad -> seed farkı, epoch sayısı, hata geçmişi
PLAN = {
    "A": (0, 1, []),
    "B": (1, 1, ["A"]),
    "C": (2, 1, ["A", "B"]),
    "B0": (1, 1, []),
    "C0": (2, 1, []),
    "long": (0, 3, []),
}
DEVICE = "cuda"


def weights(n, errors, strength):
    rate = np.mean(errors, axis=0) if errors else np.zeros(n)
    raw = 1 + strength * rate
    return rate, raw / raw.mean()


def fresh(base, seed, *, checkpointing=False):
    torch.manual_seed(seed)
    names = {name.split(".")[-1] for name, _ in base.named_modules()}
    assert set(CFG["targets"]) <= names
    config = LoraConfig(
        r=CFG["rank"],
        lora_alpha=CFG["alpha"],
        lora_dropout=CFG["dropout"],
        target_modules=CFG["targets"],
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(base, config)
    assert all("lora_" in k for k, v in model.named_parameters() if v.requires_grad)
    if checkpointing or CFG.get("gradient_checkpointing", False):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    return model


def last_logits(model, rows, info):
    # Sağdan dolgu. Doğru harfi tahmin eden konum, prompt'un son tokenıdır.
    net = model.get_base_model() if isinstance(model, PeftModel) else model
    width = max(len(r["tokens"]) for r in rows)
    ids = [r["tokens"] + [info["pad"]] * (width - len(r["tokens"])) for r in rows]
    x = torch.tensor(ids, device=net.device)
    lengths = torch.tensor([len(r["tokens"]) for r in rows], device=x.device)
    mask = torch.arange(width, device=x.device)[None, :] < lengths[:, None]
    h = net.model(input_ids=x, attention_mask=mask.long(), use_cache=False).last_hidden_state
    last = h[torch.arange(len(rows), device=x.device), lengths - 1]
    return F.linear(last, net.lm_head.weight[info["candidates"]]).float()


def loss(logits, labels, w, total):
    ce = F.cross_entropy(logits, labels, reduction="none")
    return (ce * w).sum() / total


def elapsed(start):
    torch.cuda.synchronize()
    return time.perf_counter() - start


def train(model, folder, rows, w, info, seed, epochs):
    model.train()
    params = {k: v for k, v in model.named_parameters() if v.requires_grad}
    opt = torch.optim.AdamW(params.values(), lr=CFG["lr"], weight_decay=0)
    checkpoint = folder / "resume.pt"
    done, seconds = 0, 0
    if checkpoint.exists():
        state = torch.load(checkpoint, map_location=DEVICE, weights_only=True)
        with torch.no_grad():
            for k, v in params.items():
                v.copy_(state["params"][k])
        opt.load_state_dict(state["opt"])
        torch.cuda.set_rng_state(state["rng"].cpu())
        torch.set_rng_state(state["cpu"].cpu())
        done, seconds = state["step"], state["seconds"]
    start = time.perf_counter()
    batch = CFG["micro"] * CFG["accum"]
    step = 0
    for epoch in range(epochs):
        order = list(range(len(rows)))
        random.Random(seed + epoch).shuffle(order)
        for pos in range(0, len(rows), batch):
            step += 1
            if step <= done:
                continue
            group = order[pos : pos + batch]
            opt.zero_grad(set_to_none=True)
            for j in range(0, len(group), CFG["micro"]):
                idx = group[j : j + CFG["micro"]]
                subset = [rows[i] for i in idx]
                logits = last_logits(model, subset, info)
                y = torch.tensor([r["y"] for r in subset], device=DEVICE)
                ww = torch.tensor(w[idx], dtype=torch.float, device=DEVICE)
                loss(logits, y, ww, len(group)).backward()
            opt.step()
            if step % CFG["save_every"] == 0 or pos + batch >= len(rows):
                torch.save(
                    {
                        "step": step,
                        "params": params,
                        "opt": opt.state_dict(),
                        "rng": torch.cuda.get_rng_state(),
                        "cpu": torch.get_rng_state(),
                        "seconds": seconds + elapsed(start),
                    },
                    folder / "next.pt",
                )
                (folder / "next.pt").replace(checkpoint)
                print(folder, step, round(seconds + elapsed(start), 2), flush=True)
    model.save_pretrained(folder / "adapter", save_embedding_layers=False)
    save(
        folder / "training.json",
        {
            "seconds": seconds + elapsed(start),
            "steps": step,
            "peak_MiB": torch.cuda.max_memory_allocated() / 2**20,
            "seed": seed,
            "epochs": epochs,
            "trainable": sum(v.numel() for v in params.values()),
        },
    )


@torch.no_grad()
def score(model, folder, rows, info, split):
    model.eval()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    out = []
    for i in range(0, len(rows), CFG["eval_batch"]):
        subset = rows[i : i + CFG["eval_batch"]]
        probs = last_logits(model, subset, info).softmax(-1).tolist()
        for r, p in zip(subset, probs):
            out.append(
                {
                    "id": r["id"],
                    "choices": r["choices"],
                    "y": r["y"],
                    "p": p,
                    "pred": int(np.argmax(p)),
                }
            )
    seconds = elapsed(start)
    save(folder / f"{split}.jsonl", out)
    save(
        folder / f"{split}.json",
        {
            "seconds": seconds,
            "ms": 1000 * seconds / len(rows),
            "peak_MiB": torch.cuda.max_memory_allocated() / 2**20,
            "error": sum(r["pred"] != r["y"] for r in out) / len(rows),
        },
    )


def run(root, name, stage, smoke):
    folder = root / name
    folder.mkdir(parents=True, exist_ok=True)
    info = json.loads(Path("data/stats.json").read_text())
    assert all(CFG[k] == v for k, v in info["config"].items())
    save(
        root / "settings.json",
        {"config": CFG, "smoke": smoke, "dtype": "bf16", "scheduler": "constant"},
    )
    if stage == "final" and (smoke or not (root / "frozen.json").exists()):
        raise ValueError("Önce geliştirme sonuçlarını inceleyip ayarları sabitle")
    if stage == "final":
        from lora.evaluation import snapshot

        if snapshot(root) != json.loads((root / "frozen.json").read_text()):
            raise ValueError("Sabitlenen deney değişmiş")
    marker = folder / ("training.json" if stage == "fit" else stage + ".json")
    if stage != "fit" and name != "base" and not (folder / "training.json").exists():
        raise ValueError("Önce adaptör eğitimini tamamla")
    if marker.exists():
        return
    rows = read(f"data/{'train' if stage == 'fit' else stage}.jsonl")
    if smoke:
        rows = rows[: 19 if stage in ("fit", "train") else 12]
    if stage == "fit" and name == "base":
        raise ValueError("Temel model donmuş kalır. A veya diğer adaptörleri seç.")
    if stage == "fit":
        offset, epochs, history = PLAN[name]
        errors = []
        for prior in history:
            preds = align(rows, read(root / prior / "train.jsonl"))
            errors.append([p["pred"] != p["y"] for p in preds])
        rate, w = weights(len(rows), errors, CFG["lambda"])
        save(
            folder / "weights.jsonl",
            [{"id": r["id"], "rate": a, "weight": b} for r, a, b in zip(rows, rate, w)],
        )
        print(name, np.unique(w, return_counts=True), flush=True)
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Bu koşu BF16 destekli bir CUDA aygıtı gerektirir.")
    torch.cuda.reset_peak_memory_stats()
    base = AutoModelForCausalLM.from_pretrained(
        "weights", local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa"
    ).to(DEVICE)
    if stage == "fit":
        seed = CFG["seed"] + offset
        train(fresh(base, seed), folder, rows, w, info, seed, epochs)
    else:
        model = base if name == "base" else PeftModel.from_pretrained(base, folder / "adapter")
        score(model, folder, rows, info, stage)


ROOT = Path("runs/E10")


def fit_member(folder, name, rescore=False):
    run(folder, name, "fit", False)
    run(folder, name, "dev", False)
    if rescore:
        run(folder, name, "train", False)


def train_group(seed, output=ROOT):
    root = output / str(seed)
    CFG.update({"seed": seed, "lambda": 1})
    # E3 ve E4 aynı A'yı kullanır. B0 ve C0 eşit ağırlıklı kontrollerdir.
    for name in ("A", "B0", "C0", "B", "C"):
        fit_member(root, name, rescore=name in ("A", "B"))

    # E6 için sadece A'nın eğitim tahminleri gerekli.
    alt = root / "E6"
    (alt / "A").mkdir(parents=True, exist_ok=True)
    src, dst = root / "A/train.jsonl", alt / "A/train.jsonl"
    if not dst.exists():
        copyfile(src, dst)
    if src.read_bytes() != dst.read_bytes():
        raise ValueError("Paylaşılan A tahminleri uyuşmuyor")
    save(alt / "shared.json", {"A": str(root / "A")})
    CFG["lambda"] = 0.5
    for name in ("B", "C"):
        fit_member(alt, name, rescore=name == "B")
