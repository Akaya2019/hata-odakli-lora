"""Aynı 1.000 soruda eğitim verisi ve yöntem değiştikçe doğru sayısını karşılaştırır."""

import csv

import matplotlib.pyplot as plt

from e12_report import ROOT, SEEDS

with (ROOT / "changes.csv").open() as f:
    changes = list(csv.DictReader(f))

labels = {
    "E3 8000-6000": "E3   ·   8.000 − 6.000",
    "E6 8000-6000": "E6   ·   8.000 − 6.000",
    "6000 E6-E3": "6.000   ·   E6 − E3",
    "8000 E6-E3": "8.000   ·   E6 − E3",
}
limit = max(abs(int(r["net"])) for r in changes) + 2
fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
for ax, rule, title in zip(axes, ("equal", "vote"), ("Olasılık ortalaması", "Çoğunluk oyu")):
    ax.axvline(0, color="#8693a5", lw=1)
    ax.axhline(1.5, color="#dce3eb")
    for i, (seed, color) in enumerate(zip(SEEDS, ("#205696", "#b6501e", "#007768"))):
        values = {
            r["contrast"]: int(r["net"])
            for r in changes
            if int(r["seed"]) == seed and r["rule"] == rule
        }
        x = [values[k] for k in labels]
        y = [3 - j + (1 - i) * 0.22 for j in range(4)]
        ax.scatter(x, y, color=color, label=f"{seed}–{seed + 2}", s=40)
        for a, b in zip(x, y):
            ax.text(
                a + limit * 0.045, b, f"{a:+}" if a else "0", va="center", color=color, fontsize=9
            )
    ax.set(
        yticks=range(4),
        yticklabels=list(labels.values())[::-1],
        xlim=(-limit, limit),
        ylim=(-0.5, 3.5),
    )
    ax.set_title(title, pad=12)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0)
    ax.set_xlabel("Net doğru farkı (1.000 soru)")
fig.suptitle("E12   |   Eğitim boyutu ve yöntem farkları", weight="bold", fontsize=15)
fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False)
fig.tight_layout(rect=(0, 0.08, 1, 0.97))
fig.savefig(ROOT / "comparison.png", dpi=180)
