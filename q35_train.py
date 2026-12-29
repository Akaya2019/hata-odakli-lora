"""Qwen3.5 modellerini aynı eğitim ve geliştirme sorularıyla karşılaştırır."""

import argparse
import gc
import json
from pathlib import Path

import numpy as np
import torch
from peft import PeftModel
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
)

from common import CFG, LETTERS, align, read, save
from experiment import PLAN, last_logits, score, train, weights
from models_fetch import verify
from models_probe import new_adapter
from prepare import encode

SPECS = json.loads(Path("q35.json").read_text())


def prepare(root):
    tok = AutoTokenizer.from_pretrained(root / "weights", local_files_only=True)
    candidates = [tok.encode(c, add_special_tokens=False)[0] for c in LETTERS]
    assert len(set(candidates)) == 5 and tok.pad_token_id is not None
    msg = [{"role": "user", "content": "Example"}]
    prefix = tok.apply_chat_template(
        msg, add_generation_prompt=True, enable_thinking=False, tokenize=False
    )
    for c in LETTERS:
        answer = tok.apply_chat_template(
            msg + [{"role": "assistant", "content": c}], enable_thinking=False, tokenize=False
        )
        assert answer.startswith(prefix + c)
    info = {"candidates": candidates, "pad": tok.pad_token_id, "enable_thinking": False}
    data = root / "data"
    data.mkdir(exist_ok=True)
    parts = {}
    seen = set()
    for split in ("train", "dev"):
        rows = read(f"data/{split}.jsonl")
        assert len(rows) == CFG[split]
        for r in rows:
            assert r["id"] not in seen
            seen.add(r["id"])
            r["tokens"] = encode(tok, r, candidates, enable_thinking=False)
        info[split] = {"n": len(rows), "max": max(len(r["tokens"]) for r in rows)}
        save(data / f"{split}.jsonl", rows)
        parts[split] = rows
    save(data / "stats.json", info)
    print(info)
    return parts, info


def load_base(root):
    path = root / "weights"
    cfg = AutoConfig.from_pretrained(path, local_files_only=True).text_config
    opts = {}
    if CFG["nf4"]:
        opts["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
    model, diagnostics = AutoModelForCausalLM.from_pretrained(
        path,
        config=cfg,
        local_files_only=True,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        device_map={"": 0},
        output_loading_info=True,
        **opts,
    )
    for field in ("missing_keys", "mismatched_keys", "error_msgs"):
        if diagnostics.get(field):
            raise ValueError(str(diagnostics[field])[:500])
    assert bool(getattr(model, "is_loaded_in_4bit", False)) == CFG["nf4"]
    model.requires_grad_(False)
    assert all(p.device.type == "cuda" for p in model.parameters())
    count = cfg.layer_types.count("full_attention")
    for name in CFG["targets"]:
        assert sum(k.endswith("." + name) for k, _ in model.named_modules()) == count
    return model


@torch.no_grad()
def validate(model, row, info):
    model.eval()
    ids = torch.tensor([row["tokens"]], device="cuda")
    full = model(
        input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False, logits_to_keep=1
    ).logits
    ref = full[0, -1, info["candidates"]].float()
    fast = last_logits(model, [row], info)[0]
    torch.testing.assert_close(fast, ref, rtol=0.01, atol=0.125)
    assert ref.argmax() == fast.argmax()
    return float((ref - fast).abs().max())


def probe(root, rows, info):
    out = root / f"probe_{CFG['micro']}"
    out.mkdir(exist_ok=True)
    if (out / "ok.json").exists():
        return
    torch.cuda.reset_peak_memory_stats()
    base = load_base(root)
    subset = sorted(rows, key=lambda r: -len(r["tokens"]))[:16]
    diff = validate(base, subset[0], info)
    model = new_adapter(base, 42)
    train(model, out, subset, np.ones(16), info, 42, 1)
    changed = [p for n, p in model.named_parameters() if "lora_B" in n]
    assert (
        changed
        and all(torch.isfinite(p).all() for p in changed)
        and any(p.count_nonzero() for p in changed)
    )
    score(model, out, subset, info, "check")
    save(out / "ok.json", {"max_logit_diff": diff, "targets": len(changed)})
    print("PROBE", root, (out / "training.json").read_text())


def member(root, folder, name, parts, info, strength):
    folder.mkdir(exist_ok=True, parents=True)
    needs_train = name in ("A", "B")
    todo = ["dev"] + (["train"] if needs_train else [])
    todo = [split for split in todo if not (folder / f"{split}.json").exists()]
    if not todo:
        return
    torch.cuda.reset_peak_memory_stats()
    base = load_base(root)
    model = base
    if name != "base":
        offset, epochs, prior = PLAN[name]
        rows = parts["train"]
        history = []
        for prev in prior:
            path = (
                folder.parent.parent / "A"
                if prev == "A" and strength == 0.5
                else folder.parent / prev
            )
            preds = align(rows, read(path / "train.jsonl"))
            history.append([p["pred"] != p["y"] for p in preds])
        rate, w = weights(len(rows), history, strength)
        save(
            folder / "weights.jsonl",
            [{"id": r["id"], "rate": a, "weight": b} for r, a, b in zip(rows, rate, w)],
        )
        if not (folder / "training.json").exists():
            seed = CFG["seed"] + offset
            model = new_adapter(base, seed)
            train(model, folder, rows, w, info, seed, epochs)
        else:
            model = PeftModel.from_pretrained(base, folder / "adapter")
    for split in todo:
        score(model, folder, parts[split], info, split)
        print(folder, split, (folder / f"{split}.json").read_text())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("key", choices=SPECS)
    parser.add_argument(
        "--mode", choices=["prepare", "probe", "base", "train", "e2"], default="train"
    )
    parser.add_argument("--micro", type=int, choices=[1, 2, 4, 8, 16], default=16)
    parser.add_argument("--seed", type=int, choices=[42, 52, 62], default=42)
    args = parser.parse_args()
    spec = SPECS[args.key]
    root = Path("runs/models") / args.key
    CFG.update(
        model=spec["model"],
        revision=spec["revision"],
        nf4=args.key == "q359",
        micro=args.micro,
        accum=16 // args.micro,
        eval_batch=8,
        seed=args.seed,
        gradient_checkpointing=True,
    )
    verify(root / "weights", spec)
    parts, info = prepare(root)
    if args.mode == "prepare":
        return
    assert torch.cuda.is_bf16_supported()
    probe(root, parts["train"], info)
    if args.mode == "probe":
        return
    dest = root / str(args.seed)
    dest.mkdir(exist_ok=True)
    save(dest / "settings.json", {"config": CFG, "E3": 0, "E4": 1, "E6": 0.5})
    if args.mode == "e2":
        member(root, dest / "long", "long", parts, info, 0)
        return
    if args.seed == 42:
        gc.collect()
        torch.cuda.empty_cache()
        member(root, dest / "base", "base", parts, info, 0)
    if args.mode == "base":
        return
    for strength, names in ((0, ["A", "B0", "C0"]), (1, ["B", "C"]), (0.5, ["B", "C"])):
        for name in names:
            gc.collect()
            torch.cuda.empty_cache()
            folder = dest / "E6" / name if strength == 0.5 else dest / name
            member(root, folder, name, parts, info, strength)


if __name__ == "__main__":
    main()
