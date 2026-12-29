"""Qwen3.5 geliştirme doğruluğunu ve hata türlerini gösterir."""

import csv

import matplotlib.pyplot as plt
import numpy as np

from q35_report import ROOT

fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), layout="constrained")
names = ["E0", "E1", "E3", "E4", "E6"]
colors = ["#166880", "#B34F22"]
for i, key in enumerate(("q35", "q359")):
    with (ROOT / key / "42/metrics.csv").open() as f:
        rows = {r["method"]: r for r in csv.DictReader(f) if r["rule"] == "equal"}
    scores = [float(rows[m]["accuracy_pct"]) for m in names]
    x = np.arange(5)
    axes[0].scatter(
        scores, x + i * 0.22 - 0.11, color=colors[i], label=["4B BF16", "9B NF4"][i], s=50
    )
    for j, score in enumerate(scores):
        axes[0].text(
            score + 0.25,
            j + i * 0.22 - 0.11,
            f"{score:.1f}".replace(".", ","),
            va="center",
            color=colors[i],
        )
    if key == "q359":
        y = np.arange(3)
        common = np.array([int(rows[m]["all_wrong"]) for m in names[2:]])
        other = np.array([int(rows[m]["wrong"]) for m in names[2:]]) - common
        for vals, left, color, label in (
            (common, np.zeros(3), colors[0], "Üç üye de yanlış"),
            (other, common, colors[1], "En az bir üye doğru"),
        ):
            bars = axes[1].barh(y, vals, left=left, color=color, height=0.55, label=label)
            axes[1].bar_label(bars, label_type="center", color="white", weight="bold")
        for j, v in enumerate(common + other):
            axes[1].text(v + 2, j, str(v), va="center")
axes[0].set(yticks=np.arange(5), yticklabels=names, xlim=(74, 87), xlabel="Doğruluk (%)")
axes[1].set(yticks=np.arange(3), yticklabels=names[2:], xlim=(0, 170), xlabel="Yanlış cevap sayısı")
for ax, title in zip(
    axes, ["1.000 geliştirme sorusunda doğruluk", "9B topluluklarının yanlış cevapları"]
):
    ax.invert_yaxis()
    ax.set_title(title, weight="bold", pad=15)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), frameon=False, ncol=2)
    ax.spines[:].set_visible(False)
    ax.grid(axis="x", alpha=0.18)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
fig.savefig(ROOT / "comparison/q35/results.png", dpi=175)
