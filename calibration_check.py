"""Her soruda, diğer dört katta öğrenilen sıcaklık değerini kullanır."""

from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import softmax
from sklearn.model_selection import KFold

from common import read, save
from diagnose import load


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


if __name__ == "__main__":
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
