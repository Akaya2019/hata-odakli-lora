"""E3, E4 ve E6–E8 için eşlenmiş geliştirme karşılaştırması."""

import argparse
import csv
import io
from itertools import combinations
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score

from common import align, read, save
from report import compare, ensemble, load
from variants_dev import SOURCE, STRENGTH


def probabilities(rows, folder, split):
    records = align(rows, read(folder / f"{split}.jsonl"))
    p = np.array([r["p"] for r in records])
    assert p.shape == (len(rows), 5)
    assert np.allclose(p.sum(1), 1) and np.all(p >= 0)
    assert np.array_equal(p.argmax(1), [r["pred"] for r in records])
    return p


def verify_weights(method, root):
    """Saklanan katsayıları eğitim tahminlerinden vektörel olarak yeniden hesapla."""
    rows = read("data/train.jsonl")
    y = np.array([r["y"] for r in rows])
    history = []
    stats = {}
    for member, prior in (("B", SOURCE / "A"), ("C", root / "B")):
        p = probabilities(rows, prior, "train")
        gold = p[np.arange(len(y)), y]
        wrong = p.argmax(1) != y
        if method == "E7":
            score = wrong * np.where((p > gold[:, None]).sum(1) == 1, 1.0, 0.25)
        elif method == "E8":
            score = wrong * (1 - p.max(1) + gold)
        else:
            score = wrong.astype(float)
        history.append(score)
        rate = np.mean(history, axis=0)
        raw = 1 + STRENGTH.get(method, 1) * rate
        stored = read(root / member / "weights.jsonl")
        values = {r["id"]: r for r in stored}
        assert len(values) == len(stored) == len(rows)
        w = np.array([values[r["id"]]["weight"] for r in rows])
        np.testing.assert_allclose([values[r["id"]]["rate"] for r in rows], rate, atol=1e-10)
        np.testing.assert_allclose(w, raw / raw.mean(), atol=1e-10)
        stats[member] = {
            "min": float(w.min()),
            "max": float(w.max()),
            "mean": float(w.mean()),
            "std": float(w.std()),
            "A_wrong_share": float(w[history[0] > 0].sum() / w.sum()),
        }
    return stats


def write_csv(path, records):
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=records[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(records)
    if path.exists() and path.read_text() != buf.getvalue():
        raise FileExistsError(path)
    path.write_text(buf.getvalue())


def evaluate(methods):
    out = Path("runs/dev_comparison")
    out.mkdir(exist_ok=True)
    rows = read("data/dev.jsonl")
    y = np.array([r["y"] for r in rows])
    assert len(rows) == len({r["id"] for r in rows}) == 1000
    summary, decisions, stats = [], {}, {}
    for method in ["E3", "E4", *methods]:
        root = Path("runs") / method if method in STRENGTH else SOURCE
        settings = load(root / "settings.json")
        expected = load(SOURCE / "settings.json")
        if method in STRENGTH:
            expected["config"].update({"method": method, "lambda": STRENGTH[method]})
        assert settings == expected
        if method != "E3":
            stats[method] = verify_weights(method, root)
        folders = (
            [SOURCE / "A", SOURCE / "B0", SOURCE / "C0"]
            if method == "E3"
            else [SOURCE / "A", root / "B", root / "C"]
        )
        fits = [load(folder / "training.json") for folder in folders]
        assert [f["seed"] for f in fits] == [42, 43, 44]
        assert all(f["steps"] == 375 and f["epochs"] == 1 for f in fits)
        vectors = np.stack([probabilities(rows, f, "dev") for f in folders])
        p = ensemble(vectors)
        pred = p.argmax(1)
        right = pred == y
        decisions[method] = right
        if method in STRENGTH:
            save(
                root / "dev_ensemble.jsonl",
                [
                    {
                        "id": r["id"],
                        "choices": r["choices"],
                        "y": r["y"],
                        "p": v.tolist(),
                        "pred": int(v.argmax()),
                    }
                    for r, v in zip(rows, p)
                ],
            )
        else:
            np.testing.assert_allclose(p, probabilities(rows, SOURCE / "dev", method))
        members = vectors.argmax(2) == y
        extra = 0 if method == "E3" else sum(load(f / "train.json")["seconds"] for f in folders[:2])
        summary.append(
            {
                "method": method,
                "correct": int(right.sum()),
                "wrong": int((~right).sum()),
                "accuracy": right.mean(),
                "macro_f1": f1_score(y, pred, average="macro"),
                "nll": -np.log(p[np.arange(len(y)), y].clip(1e-30)).mean(),
                "A": int(members[0].sum()),
                "B": int(members[1].sum()),
                "C": int(members[2].sum()),
                "AB": int((vectors[:2].mean(0).argmax(1) == y).sum()),
                "all_wrong": int((~members.any(0)).sum()),
                "rescued_vs_A": int((right & ~members[0]).sum()),
                "lost_vs_A": int((~right & members[0]).sum()),
                "fit_s": sum(f["seconds"] for f in fits),
                "rescore_s": extra,
                "total_s": sum(f["seconds"] for f in fits) + extra,
                "peak_MiB": max(f["peak_MiB"] for f in fits),
                "ms_per_question": sum(load(f / "dev.json")["ms"] for f in folders),
            }
        )
    pairs = {f"{a}_{b}": compare(decisions[a], decisions[b]) for a, b in combinations(decisions, 2)}
    for r in summary:
        print(r["method"], r["correct"], r["macro_f1"], r["B"], r["C"], r["all_wrong"])
    for k, v in pairs.items():
        print(k, v["fixed"], v["lost"], v["net"], round(v["mcnemar"], 4))
    if set(methods) == set(STRENGTH):
        write_csv(out / "metrics.csv", summary)
        save(out / "pairs.json", pairs)
        save(out / "weights.json", stats)
        write_csv(
            out / "decisions.csv",
            [
                {"id": r["id"], **{k: int(v[i]) for k, v in decisions.items()}}
                for i, r in enumerate(rows)
            ],
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--through", choices=list(STRENGTH), default="E8")
    args = parser.parse_args()
    names = list(STRENGTH)
    evaluate(names[: names.index(args.through) + 1])
