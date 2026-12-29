"""Kaydedilen tahminlerden soru ağırlıklarını yeniden hesaplayıp kontrol eder."""

import json
import sys
from collections import Counter
from pathlib import Path
from statistics import mean

from common import align, read, save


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


if __name__ == "__main__":
    audit(Path("runs") / sys.argv[1])
