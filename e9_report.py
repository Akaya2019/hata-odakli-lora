"""E9’u aynı A adaptörünü kullanan E3, E4 ve E6 ile karşılaştırır."""

import argparse
from statistics import mean

import numpy as np
from sklearn.metrics import f1_score

from common import read, save
from compare_dev import probabilities, write_csv
from e9_audit import ROOT, audit
from e10_report import SEEDS, locations, summarize
from report import compare, ensemble, load


def costs(folders, method, root):
    main = [load(folder / "training.json") for folder in folders]
    extra = []
    rescoring = []
    if method == "E9":
        for i in range(3):
            inner = root / f"inner_{i}"
            extra.append(load(inner / "training.json"))
            rescoring.extend(load(inner / f"fold_{j}.json") for j in range(3) if i != j)
            for name in ("A", "B"):
                aux = root / f"{name}_{i}"
                extra.append(load(aux / "training.json"))
                rescoring.append(load(aux / "held.json"))
    elif method != "E3":
        rescoring = [load(f / "train.json") for f in folders[:2]]
    fit = sum(f["seconds"] for f in main)
    auxiliary = sum(f["seconds"] for f in extra)
    score = sum(f["seconds"] for f in rescoring)
    return {
        "steps": sum(f["steps"] for f in main + extra),
        "fit_s": fit,
        "aux_fit_s": auxiliary,
        "rescore_s": score,
        "total_s": fit + auxiliary + score,
        "peak_MiB": max(f["peak_MiB"] for f in main + extra),
        "ms_per_question": sum(load(f / "dev.json")["ms"] for f in folders),
    }


def evaluate(seed):
    print("Audit", seed, audit(seed))
    root = ROOT / str(seed)
    dev = read("data/dev.jsonl")
    y = np.array([r["y"] for r in dev])
    paths = locations(seed)
    paths["E9"] = (paths["E4"][0], root / "B", root / "C")
    metrics = []
    correct = {}
    for name, folders in paths.items():
        vectors = np.stack([probabilities(dev, f, "dev") for f in folders])
        p = ensemble(vectors)
        if name != "E9":
            archived = probabilities(dev, ROOT.parent / "E10" / str(seed) / "comparison", name)
            np.testing.assert_allclose(p, archived)
        else:
            save(
                root / "dev_ensemble.jsonl",
                [
                    {
                        "id": r["id"],
                        "choices": r["choices"],
                        "y": r["y"],
                        "pred": int(v.argmax()),
                        "p": v.tolist(),
                    }
                    for r, v in zip(dev, p)
                ],
            )
        pred = p.argmax(1)
        ok = pred == y
        correct[name] = ok
        member_ok = vectors.argmax(2) == y
        metrics.append(
            {
                "seed": seed,
                "method": name,
                "correct": int(sum(ok)),
                "wrong": int(sum(~ok)),
                "accuracy_pct": int(sum(ok)) / 10,
                "macro_f1": float(f1_score(y, pred, average="macro")),
                "A": int(sum(member_ok[0])),
                "B": int(sum(member_ok[1])),
                "C": int(sum(member_ok[2])),
                "AB": int(sum(vectors[:2].mean(0).argmax(1) == y)),
                "all_wrong": int(sum(~member_ok.any(0))),
                **costs(folders, name, root),
            }
        )
    pairs = [
        {"seed": seed, "contrast": f"E9-{name}", **compare(correct[name], correct["E9"])}
        for name in ("E3", "E4", "E6")
    ]
    write_csv(root / "metrics.csv", metrics)
    write_csv(root / "pairs.csv", pairs)
    print(seed, [(r["method"], r["correct"]) for r in metrics])
    return metrics, pairs


def report(seeds):
    metrics, pairs = [], []
    for seed in seeds:
        per_seed, contrasts = evaluate(seed)
        metrics.extend(per_seed)
        pairs.extend(contrasts)
    if seeds != SEEDS:
        return
    summary = []
    for name in ("E3", "E4", "E6", "E9"):
        group = [r for r in metrics if r["method"] == name]
        summary.append(
            {
                "method": name,
                **summarize([r["accuracy_pct"] for r in group]),
                **{
                    k: mean(r[k] for r in group)
                    for k in (
                        "macro_f1",
                        "all_wrong",
                        "fit_s",
                        "aux_fit_s",
                        "rescore_s",
                        "total_s",
                        "ms_per_question",
                    )
                },
            }
        )
    differences = []
    for name in ("E9-E3", "E9-E4", "E9-E6"):
        delta = [r["pp"] for r in pairs if r["contrast"] == name]
        differences.append(
            {
                "contrast": name,
                **summarize(delta),
                "wins": sum(v > 0 for v in delta),
                "ties": delta.count(0),
                "losses": sum(v < 0 for v in delta),
            }
        )
    for name, values in (
        ("metrics", metrics),
        ("pairs", pairs),
        ("summary", summary),
        ("differences", differences),
    ):
        write_csv(ROOT / f"{name}.csv", values)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", choices=SEEDS, type=int)
    args = parser.parse_args()
    report([args.seed] if args.seed else SEEDS)
