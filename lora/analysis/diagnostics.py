"""Eğitim hataları, sıcaklık kalibrasyonu ve sayısal hassasiyet."""

import json
from pathlib import Path

import numpy as np
import torch
from peft import PeftModel
from scipy.optimize import minimize_scalar
from scipy.special import softmax
from sklearn.model_selection import KFold
from transformers import AutoModelForCausalLM

from lora.common import CFG, align, read, save


def load(rows, name, split, run="lambda1"):
    records = align(rows, read(f"runs/{run}/{name}/{split}.jsonl"))
    p = np.array([r["p"] for r in records])
    assert np.allclose(p.sum(1), 1) and (p >= 0).all()
    assert np.array_equal(p.argmax(1), [r["pred"] for r in records])
    return p


def analyze(split):
    rows = read(f"data/{split}.jsonl")
    y = np.array([r["y"] for r in rows])
    idx = np.arange(len(y))
    p = {k: load(rows, k, split) for k in ("A", "B0", "C0", "B", "C")}
    if split == "dev":
        p.update({k + "2": load(rows, k, split, "main") for k in ("B", "C")})
    groups = {"E3": ["A", "B0", "C0"], "E4": ["A", "B", "C"]}
    if split == "dev":
        groups["lambda2"] = ["A", "B2", "C2"]
    result = {}
    for name, members in groups.items():
        probs = np.stack([p[k] for k in members])
        mean = probs.mean(0)
        p[name] = mean
        correct = mean.argmax(1) == y
        votes = (probs.argmax(2) == y).sum(0)
        result[name] = {
            "correct": int(correct.sum()),
            "by_correct_members": [
                [int(sum(votes == i)), int(sum((votes == i) & correct))] for i in range(4)
            ],
            "unanimous": int((probs.argmax(2) == probs[0].argmax(1)).all(0).sum()),
            "rescued": int(sum(correct & (p["A"].argmax(1) != y))),
            "lost": int(sum(~correct & (p["A"].argmax(1) == y))),
        }
        if split == "dev":
            logs = np.log(probs.clip(1e-30))
            rules = {
                "equal": mean,
                "geometric": logs.mean(0),
                "majority": np.eye(5)[probs.argmax(2)].sum(0) + mean * 0.1,
                "double_A": (mean * 3 + probs[0]) / 4,
            }
            result[name]["dev_rules"] = {k: int(sum(v.argmax(1) == y)) for k, v in rules.items()}
    result["models"] = {}
    for k, v in p.items():
        pred = v.argmax(1)
        result["models"][k] = {
            "correct": int(sum(pred == y)),
            "mean_top": round(v.max(1).mean(), 4),
            "nll": round(-np.log(v[idx, y].clip(1e-30)).mean(), 4),
            "pred_counts": np.bincount(pred, minlength=5).tolist(),
        }
    changes = []
    for a, b in (("B0", "B"), ("C0", "C"), ("E3", "E4")):
        x, z = p[a].argmax(1), p[b].argmax(1)
        result[a + "_" + b] = {
            "fixed": int(sum((x != y) & (z == y))),
            "lost": int(sum((x == y) & (z != y))),
            "changed": int(sum(x != z)),
        }
    for i in np.where(x != z)[0]:
        r = rows[i]
        changes.append(
            {
                "id": r["id"],
                "question": r["question"],
                "choices": r["choices"],
                "y": r["y"],
                "E3": int(x[i]),
                "E4": int(z[i]),
                "votes": {k: int(p[k][i].argmax()) for k in ("A", "B0", "C0", "B", "C")},
                "margins": {k: float(np.diff(np.sort(p[k][i])[-2:])[0]) for k in ("E3", "E4")},
            }
        )
    save(Path("runs/diagnosis") / f"{split}_changes.jsonl", changes)
    return result


def training():
    rows = read("data/train.jsonl")
    y = np.array([r["y"] for r in rows])
    p = {
        k: load(rows, k, "train", "diagnosis" if k.endswith("0") else "lambda1")
        for k in ("A", "B0", "C0", "B", "C")
    }
    ok = {k: v.argmax(1) == y for k, v in p.items()}
    out = {}
    tied = p["A"] == p["A"].max(1, keepdims=True)
    out["A_top_ties"] = int(sum(tied.sum(1) > 1))
    out["A_gold_tied_but_lost"] = int(sum(tied[np.arange(len(y)), y] & ~ok["A"]))
    for k in ("B", "C"):
        errors = (~ok["A"]).astype(int)
        if k == "C":
            errors += ~ok["B"]
        ref = ok[k + "0"]
        for i in range(errors.max() + 1):
            mask = errors == i
            out[k + str(i) + "errors"] = {
                "n": int(sum(mask)),
                "control": int(sum(mask & ref)),
                "weighted": int(sum(mask & ok[k])),
                "fixed": int(sum(mask & ~ref & ok[k])),
                "lost": int(sum(mask & ref & ~ok[k])),
            }
    ranks = (p["A"] > p["A"][np.arange(len(y)), y, None]).sum(1)
    for n in range(5):
        mask = (ranks == n) & ~ok["A"]
        out[f"A_wrong_{n}_higher"] = {
            "n": int(sum(mask)),
            "control": int(sum(mask & ok["B0"])),
            "weighted": int(sum(mask & ok["B"])),
        }
    return out


def analyze_errors():
    root = Path("runs/diagnosis")
    root.mkdir(exist_ok=True)
    for split in ("dev", "final", "train"):
        result = training() if split == "train" else analyze(split)
        save(root / f"{split}_analysis.json", result)
        print(split, result)


def evaluate(probabilities, y):
    idx = np.arange(len(y))
    return {
        "correct": int(sum(probabilities.argmax(1) == y)),
        "nll": float(-np.log(probabilities[idx, y].clip(1e-30)).mean()),
    }


def calibrate(p, y):
    logits = np.log(p.clip(1e-30))
    calibrated = np.zeros_like(p)
    temperatures = []
    for train, test in KFold(5, shuffle=True, random_state=42).split(y):

        def objective(t, train=train):
            return evaluate(softmax(logits[train] / t, axis=1), y[train])["nll"]

        fit = minimize_scalar(objective, bounds=(0.25, 3), method="bounded")
        assert fit.success
        temperatures.append(float(fit.x))
        calibrated[test] = softmax(logits[test] / fit.x, axis=1)
    return calibrated, temperatures


def temperature():
    rows = read("data/dev.jsonl")
    y = np.array([r["y"] for r in rows])
    p = {k: load(rows, k, "dev") for k in ("A", "B0", "C0", "B", "C")}
    outputs = {k: calibrate(v, y) for k, v in p.items()}
    result = {"temperature": {k: t for k, (_, t) in outputs.items()}}
    for name, group in {"E3": ["A", "B0", "C0"], "E4": ["A", "B", "C"]}.items():
        raw = np.mean([p[k] for k in group], axis=0)
        adjusted = np.mean([outputs[k][0] for k in group], axis=0)
        result[name] = {"raw": evaluate(raw, y), "adjusted": evaluate(adjusted, y)}
        print(name, result[name])
    save(Path("runs/diagnosis/calibration.json"), result)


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
