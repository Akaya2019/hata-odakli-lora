"""Rank 8 ve 16 için doğru sayısı farklarını tohum grubuna göre gösterir."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path("runs/E13")
with (root / "rank_changes.csv").open() as f:
    changes = list(csv.DictReader(f))
ink = "#163450"
fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
fig.subplots_adjust(left=0.15, right=0.98, bottom=0.24, top=0.68, wspace=0.12)
fig.text(
    0.04,
    0.89,
    "Rank 16 ile doğru yanıt sayısı nasıl değişti?",
    fontsize=19,
    color=ink,
    weight="bold",
)
fig.text(
    0.04,
    0.81,
    "Her hücre aynı 1.000 geliştirme sorusunda rank 16 ile rank 8 arasındaki farkı gösterir.",
    fontsize=11,
    color=ink,
)
labels = ["E3   Bağımsız", "E4   λ = 1", "E6   λ = 0,5"]
limit = max(1, max(abs(int(r["net"])) for r in changes))
for ax, rule, title in zip(axes, ("equal", "vote"), ("Olasılık ortalaması", "Çoğunluk oyu")):
    ax.set_title(title, fontsize=14, pad=12, color=ink, weight="bold")
    ax.set(
        xticks=[0, 1, 2],
        xticklabels=["42–44", "52–54", "62–64"],
        yticks=[0, 1, 2],
        yticklabels=labels,
    )
    ax.set_xlim(-0.5, 2.5)
    ax.set_ylim(2.5, -0.5)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=8, colors=ink, labelsize=11)
    for i, m in enumerate(("E3", "E4", "E6")):
        for j, seed in enumerate(("42", "52", "62")):
            row = next(r for r in changes if (r["method"], r["rule"], r["seed"]) == (m, rule, seed))
            v = int(row["net"])
            color = "#007065" if v > 0 else "#ac4129" if v < 0 else "#7a8692"
            ax.add_patch(
                plt.Rectangle(
                    (j - 0.49, i - 0.48),
                    0.98,
                    0.96,
                    color=color,
                    alpha=0.09 + 0.70 * abs(v) / limit,
                    lw=0,
                )
            )
            ax.text(
                j,
                i,
                f"{v:+d}" if v else "0",
                ha="center",
                va="center",
                fontsize=16,
                weight="bold",
                color="white" if abs(v) / limit > 0.7 else ink,
            )
fig.text(
    0.04,
    0.055,
    "Sütunlar eğitim tohumlarını gösterir. Pozitif değerler rank 16 lehine, negatif değerler rank 8 lehine.",
    fontsize=10,
    color=ink,
)
fig.savefig(root / "comparison.png", dpi=150)
