"""CommonsenseQA sonuçları, protokol denetimi ve hata analizi."""

import csv
import hashlib
import io
import json
from collections import Counter
from itertools import combinations
from pathlib import Path
from statistics import mean

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import torch
from peft import PeftModel
from scipy.optimize import minimize_scalar
from scipy.special import softmax
from scipy.stats import binomtest
from sklearn.metrics import f1_score
from sklearn.model_selection import KFold
from transformers import AutoModelForCausalLM

from lora.data import CFG, align, read, save, source_files

matplotlib.use("Agg")


def ensemble(vectors):
    p = np.asarray(vectors)
    if p.shape[-1] != 5 or np.any(p < 0) or not np.allclose(p.sum(-1), 1, atol=1e-6):
        raise ValueError("Olasılık dağılımı geçersiz")
    return p.mean(0)


def compare(first, second):
    a = int(sum(first & ~second))
    b = int(sum(~first & second))
    return {
        "both_right": int(sum(first & second)),
        "both_wrong": int(sum(~first & ~second)),
        "lost": a,
        "fixed": b,
        "net": b - a,
        "pp": 100 * (b - a) / len(first),
        "mcnemar": binomtest(b, a + b).pvalue if a + b else 1.0,
    }


def load(file):
    return json.loads(file.read_text())


def report(root, split):
    rows = read(f"data/{split}.jsonl")
    if load(root / "settings.json")["smoke"]:
        rows = rows[:12]
    out = root / split
    out.mkdir(exist_ok=True)
    members = {
        "E0": ["base"],
        "E1": ["A"],
        "E2": ["long"],
        "E3": ["A", "B0", "C0"],
        "E4": ["A", "B", "C"],
        "A+B": ["A", "B"],
        "A+B0": ["A", "B0"],
    }
    singles = ["base", "A", "B0", "C0", "B", "C", "long"]
    members.update({m: [m] for m in singles})
    preds, times, fits = {}, {}, {}
    for m in singles:
        pred = align(rows, read(root / m / f"{split}.jsonl"))
        preds[m] = [r["p"] for r in pred]
        assert np.array_equal(np.argmax(preds[m], axis=1), [r["pred"] for r in pred])
        times[m] = load(root / m / f"{split}.json")
        fits[m] = load(root / m / "training.json") if m != "base" else {"seconds": 0, "peak_MiB": 0}
    gold = np.array([r["y"] for r in rows])
    correct, metrics = {}, []
    for name, group in members.items():
        p = ensemble([preds[m] for m in group])
        y = p.argmax(1)
        correct[name] = y == gold
        if len(group) > 1:
            save(
                out / f"{name}.jsonl",
                [
                    {
                        "id": r["id"],
                        "choices": r["choices"],
                        "y": r["y"],
                        "pred": int(t),
                        "p": v.tolist(),
                    }
                    for r, t, v in zip(rows, y, p)
                ],
            )
        # C'nin tekrar puanlaması yalnızca tanı amaçlıdır.
        history = {"E4": ["A", "B"], "A+B": ["A"]}.get(name, [])
        extra = sum(load(root / m / "train.json")["seconds"] for m in history)
        metrics.append(
            {
                "model": name,
                "correct": int(sum(y == gold)),
                "wrong": int(sum(y != gold)),
                "accuracy": float(np.mean(y == gold)),
                "macro_f1": f1_score(gold, y, labels=range(5), average="macro", zero_division=0),
                "fit_s": sum(fits[m]["seconds"] for m in group),
                "rescore_s": extra,
                "total_s": sum(fits[m]["seconds"] for m in group) + extra,
                "peak_MiB": max(max(fits[m]["peak_MiB"], times[m]["peak_MiB"]) for m in group),
                "ms_per_question": sum(times[m]["ms"] for m in group),
            }
        )
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=metrics[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(metrics)
    path = out / "metrics.csv"
    if path.exists() and path.read_text() != stream.getvalue():
        raise FileExistsError(path)
    path.write_text(stream.getvalue())
    print(stream.getvalue())
    pairs = {f"{a}_{b}": compare(correct[a], correct[b]) for a, b in combinations(correct, 2)}
    save(out / "pairs.json", pairs)
    print(pairs["E3_E4"])
    for name in ("E3", "E4"):
        group = members[name]
        counts = np.sum([~correct[m] for m in group], axis=0)
        save(out / f"{name}_errors.json", {"hist": np.bincount(counts, minlength=4).tolist()})
    fig, ax = plt.subplots(figsize=(7, 3.6), layout="constrained")
    values = [100 * m["accuracy"] for m in metrics[:5]]
    bars = ax.bar(
        ["Temel", "Tek LoRA", "Üç epoch", "Bağımsız", "Hata odaklı"],
        values,
        color=["#738394"] * 3 + ["#17456b", "#098476"],
    )
    ax.bar_label(bars, fmt="%.2f", padding=3)
    ax.set(
        ylim=(0, 100),
        ylabel="Doğruluk (%)",
        title=("Teknik deneme · " if len(rows) < 500 else "") + f"{split} · {len(rows)} soru",
    )
    ax.spines[["right", "top"]].set_visible(False)
    fig.savefig(out / "accuracy.png", dpi=180)


def probabilities(rows, folder, split):
    records = align(rows, read(folder / f"{split}.jsonl"))
    p = np.array([r["p"] for r in records])
    assert p.shape == (len(rows), 5)
    assert np.allclose(p.sum(1), 1) and np.all(p >= 0)
    assert np.array_equal(p.argmax(1), [r["pred"] for r in records])
    return p


def write_csv(path, records):
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=records[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(records)
    if path.exists() and path.read_text() != buf.getvalue():
        raise FileExistsError(path)
    path.write_text(buf.getvalue())


def audit(root):
    settings = json.loads((root / "settings.json").read_text())
    cfg = settings["config"]
    rows = read("data/train.jsonl")
    if settings["smoke"]:
        rows = rows[:19]
    result = {}
    history = []
    examples = {}
    for name in ("A", "B", "C"):
        records = read(root / name / "weights.jsonl")
        actual = {r["id"]: r["weight"] for r in records}
        assert len(records) == len(actual) == len(rows)
        expected = []
        for i, row in enumerate(rows):
            count = sum(h[i] for h in history)
            expected.append(1 + cfg["lambda"] * count / max(1, len(history)))
            if name == "C" and count not in examples:
                examples[count] = {
                    "id": row["id"],
                    "question": row["question"],
                    "choices": row["choices"],
                    "label": row["y"],
                    "weights": {},
                }
        norm = mean(expected)
        for row, weight in zip(rows, expected):
            assert abs(actual[row["id"]] - weight / norm) < 1e-6
        preds = align(rows, read(root / name / "train.jsonl"))
        wrong = [p["pred"] != r["y"] for p, r in zip(preds, rows)]
        result[name] = {
            "wrong": sum(wrong),
            "error": mean(wrong),
            "weights": Counter(actual.values()),
        }
        if history:
            prev = history[-1]
            result[name].update(
                fixed=sum(a and not b for a, b in zip(prev, wrong)),
                lost=sum(b and not a for a, b in zip(prev, wrong)),
                overlap=sum(a and b for a, b in zip(prev, wrong)),
            )
        history.append(wrong)
    for name in "ABC":
        by_id = {r["id"]: r for r in read(root / name / "weights.jsonl")}
        for row in examples.values():
            row["weights"][name] = by_id[row["id"]]["weight"]
    result["examples"] = examples
    print(json.dumps(result, indent=2))
    save(root / "audit.json", result)


def snapshot(root):
    settings = json.loads((root / "settings.json").read_text())
    if settings["smoke"] or settings["config"] != CFG:
        raise ValueError("Ayarlar veya koşu türü uyuşmuyor")
    files = [
        root / "dev/metrics.csv",
        *source_files(),
        Path("data/final.jsonl"),
        Path("configs/checksums.txt"),
    ]
    files.extend(
        root / name / "adapter/adapter_model.safetensors"
        for name in ("A", "B", "C", "long", "B0", "C0")
    )
    files.extend(
        root / name / "adapter/adapter_config.json" for name in ("A", "B", "C", "long", "B0", "C0")
    )
    return {
        "settings": settings,
        "primary": "E4 - E3",
        "methods": ["E0", "E1", "E2", "E3", "E4"],
        "hashes": {str(f): hashlib.sha256(f.read_bytes()).hexdigest() for f in files},
    }


def run_probabilities(rows, name, split, run="lambda1"):
    return probabilities(rows, Path("runs") / run / name, split)


def analyze(split):
    rows = read(f"data/{split}.jsonl")
    y = np.array([r["y"] for r in rows])
    idx = np.arange(len(y))
    p = {k: run_probabilities(rows, k, split) for k in ("A", "B0", "C0", "B", "C")}
    if split == "dev":
        p.update({k + "2": run_probabilities(rows, k, split, "main") for k in ("B", "C")})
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
        k: run_probabilities(rows, k, "train", "diagnosis" if k.endswith("0") else "lambda1")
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
    p = {k: run_probabilities(rows, k, "dev") for k in ("A", "B0", "C0", "B", "C")}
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
        original = run_probabilities(rows, name, "dev")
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
