"""E11 için çapraz doğrulamayla adaptör ağırlığı seçimi."""

from pathlib import Path
from statistics import mean, stdev

import numpy as np
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold

from lora.common import read, save
from lora.evaluation import compare, probabilities, write_csv
from lora.studies.seeds import SEEDS, locations

ROOT = Path("runs/E11")
METHODS = ("E3", "E4", "E6", "E9")
RULES = ("equal", "E11", "proportional", "vote", "logloss")


def weight_grid():
    # Puanlar eşitse argmax ilk üçlüyü seçer. Bu yüzden dengeli ağırlıklar önce gelir.
    triples = [(a, b, 20 - a - b) for a in range(21) for b in range(21 - a)]
    triples.sort(key=lambda w: sum(x * x for x in w))
    return np.array(triples) / 20


def folds(y, seed=42):
    result = np.full(len(y), -1)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    for k, (_, test) in enumerate(cv.split(result, y)):
        result[test] = k
    assert np.all(result >= 0)
    return result


def learn(p, y):
    # p eksenleri sırasıyla soru, adaptör ve şıktır.
    grid = weight_grid()
    probs = np.einsum("wa,nac->wnc", grid, p)
    correct = (probs.argmax(2) == y).sum(1)
    loss = -np.log(probs[:, np.arange(len(y)), y].clip(1e-30)).mean(1)
    counts = (p.argmax(2) == y[:, None]).sum(0)
    return {
        "E11": grid[correct.argmax()],
        "logloss": grid[loss.argmin()],
        "proportional": counts / counts.sum() if counts.sum() else np.ones(3) / 3,
    }


def crossfit(p, y, fold):
    avg = p.mean(1)
    votes = np.eye(5)[p.argmax(2)].sum(1)
    # 0,1 katsayısı yalnızca oylar eşitse sonucu etkiler.
    pred = {"equal": avg.argmax(1), "vote": (votes + 0.1 * avg).argmax(1)}
    wlog = []
    outputs = {k: np.zeros_like(avg) for k in ("E11", "logloss", "proportional")}
    for k in range(5):
        test = fold == k
        for rule, w in learn(p[~test], y[~test]).items():
            outputs[rule][test] = np.einsum("a,nac->nc", w, p[test])
            wlog.append({"fold": k, "rule": rule, "A": w[0], "B": w[1], "C": w[2]})
    for rule, prob in outputs.items():
        np.testing.assert_allclose(prob.sum(1), 1, atol=1e-6)
        pred[rule] = prob.argmax(1)
    return pred, wlog, outputs["E11"]


def report():
    rows = read("data/dev.jsonl")
    assert len(rows) == len({r["id"] for r in rows}) == 1000
    y = np.array([r["y"] for r in rows])
    fold = folds(y)
    ROOT.mkdir(exist_ok=True)
    save(ROOT / "folds.jsonl", [{"id": r["id"], "fold": int(k)} for r, k in zip(rows, fold)])
    metrics, weights = [], []
    for seed in SEEDS:
        paths = locations(seed)
        base = Path("runs/E9") / str(seed)
        paths["E9"] = (paths["E4"][0], base / "B", base / "C")
        for method, folders in paths.items():
            p = np.stack([probabilities(rows, f, "dev") for f in folders], axis=1)
            pred, log, probs = crossfit(p, y, fold)
            archive = (
                probabilities(rows, base, "dev_ensemble")
                if method == "E9"
                else probabilities(rows, Path("runs/E10") / str(seed) / "comparison", method)
            )
            np.testing.assert_allclose(p.mean(1), archive)
            weights.extend({"seed": seed, "method": method, **item} for item in log)
            for rule in RULES:
                ok = pred[rule] == y
                metrics.append(
                    {
                        "seed": seed,
                        "method": method,
                        "rule": rule,
                        "correct": int(ok.sum()),
                        "accuracy_pct": int(ok.sum()) / 10,
                        "macro_f1": float(f1_score(y, pred[rule], average="macro")),
                        **compare(pred["equal"] == y, ok),
                    }
                )
            save(
                ROOT / f"{seed}_{method}.jsonl",
                [
                    {
                        "id": row["id"],
                        "y": row["y"],
                        "choices": row["choices"],
                        "fold": int(fold[i]),
                        "p": probs[i].tolist(),
                        "pred": int(pred["E11"][i]),
                        "decisions": {rule: int(pred[rule][i]) for rule in RULES},
                    }
                    for i, row in enumerate(rows)
                ],
            )
    summary = []
    for method in METHODS:
        for rule in RULES:
            group = [r for r in metrics if r["method"] == method and r["rule"] == rule]
            scores = [r["accuracy_pct"] for r in group]
            summary.append(
                {
                    "method": method,
                    "rule": rule,
                    **{str(r["seed"]): r["correct"] for r in group},
                    "mean_pct": round(mean(scores), 6),
                    "sample_sd": round(stdev(scores), 6),
                    "delta_pp": round(mean(r["pp"] for r in group), 6),
                    "macro_f1": round(mean(r["macro_f1"] for r in group), 6),
                }
            )
    for name, data in (("summary", summary), ("metrics", metrics), ("weights", weights)):
        write_csv(ROOT / f"{name}.csv", data)


def sensitivity():
    rows = read("data/dev.jsonl")
    gold = np.array([r["y"] for r in rows])
    output = []
    for seed in SEEDS:
        paths = locations(seed)
        base = ROOT.parent / "E9" / str(seed)
        paths["E9"] = (paths["E4"][0], base / "B", base / "C")
        for method, folders in paths.items():
            p = np.stack([probabilities(rows, f, "dev") for f in folders], axis=1)
            for split_seed in range(42, 52):
                pred, _, _ = crossfit(p, gold, folds(gold, split_seed))
                output.append(
                    {
                        "seed": seed,
                        "method": method,
                        "split_seed": split_seed,
                        "net": int(sum(pred["E11"] == gold) - sum(pred["equal"] == gold)),
                    }
                )
    write_csv(ROOT / "sensitivity.csv", output)
    for name in METHODS:
        total = [
            sum(r["net"] for r in output if r["method"] == name and r["split_seed"] == s)
            for s in range(42, 52)
        ]
        print(name, total, "mean pp", np.mean(total) / 30)
