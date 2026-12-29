"""Her yöntemin E3’e göre kazandığı ve kaybettiği soruları gösterir."""

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

folder = Path("runs/dev_comparison")
with (folder / "metrics.csv").open() as data:
    results = list(csv.DictReader(data))
pairs = json.loads((folder / "pairs.json").read_text())
fig, ax = plt.subplots(figsize=(9, 4.6))
fig.subplots_adjust(left=0.25, right=0.88, top=0.73, bottom=0.16)
fig.text(
    0.035,
    0.9,
    "Bağımsız üçlüye göre değişen doğru yanıtlar",
    size=17,
    weight="bold",
    color="#112f48",
)
fig.text(
    0.035,
    0.815,
    f"Geliştirme kümesi   /   1.000 soru   /   E3 bağımsız üçlü   {results[0]['correct']} doğru",
    color="#415969",
    size=11,
)
labels = ["E4   Hata odaklı", "E6   Düşük ağırlık", "E7   Şık sırası", "E8   Olasılık farkı"]
bound = max(max(pairs["E3_" + r["method"]][k] for k in ("lost", "fixed")) for r in results[1:]) + 2
for i, r in enumerate(results[1:]):
    pair = pairs["E3_" + r["method"]]
    for value, color in [(-pair["lost"], "#b45133"), (pair["fixed"], "#007568")]:
        ax.barh(i, value, height=0.48, color=color)
        ax.text(
            value + (0.4 if value > 0 else -0.4),
            i,
            str(abs(value)),
            va="center",
            ha="left" if value > 0 else "right",
            color=color,
            weight="bold",
        )
    ax.text(
        bound + 1,
        i,
        f"{pair['net']:+d}",
        va="center",
        ha="center",
        weight="bold",
        size=12,
        color="#112f48",
    )
ax.set(xlim=(-bound, bound), ylim=(3.6, -0.6), yticks=range(4), yticklabels=labels, xticks=[])
ax.axvline(0, color="#9daab2", lw=0.8)
ax.tick_params(length=0, labelsize=11)
ax.spines[:].set_visible(False)
for x, label, color in [
    (-bound / 2, "Kaybedilen", "#b45133"),
    (bound / 2, "Kazanılan", "#007568"),
    (bound + 1, "Net", "#112f48"),
]:
    ax.text(x, -0.75, label, ha="center", weight="bold", color=color)
fig.text(
    0.035,
    0.05,
    "Kazanılan sorularda yalnız ilgili yöntem, kaybedilen sorularda yalnız E3 doğru yanıt verdi.",
    size=10,
    color="#415969",
)
fig.savefig(folder / "comparison.png", dpi=160)
