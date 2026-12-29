"""E3’e göre doğruluk farklarını ve güven aralıklarını gösterir."""

import csv

import matplotlib.pyplot as plt

from q35_summary import OUT

with (OUT / "paired.csv").open() as f:
    rows = list(csv.DictReader(f))

fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True, layout="constrained")
for ax, rule, title in zip(axes, ("equal", "vote"), ("Olasılık ortalaması", "Çoğunluk oyu")):
    ax.axvline(0, color="#939EAE", lw=1)
    ax.axhline(1.5, color="#DFE4EA")
    ax.set_title(title, weight="bold", pad=14)
    for i, r in enumerate(x for x in rows if x["rule"] == rule):
        x, lo, hi = [float(r[k]) for k in ("mean_pp", "low", "high")]
        color = "#14677d" if i < 2 else "#ad4319"
        ax.plot([lo, hi], [3 - i] * 2, color=color, lw=2)
        ax.scatter(x, 3 - i, color=color, s=55, zorder=3)
        ax.text(x, 3 - i + 0.17, f"{x:+.2f}".replace(".", ","), ha="center", color=color)
    ax.set(
        xlim=(-1.4, 0.65),
        ylim=(-0.4, 3.55),
        yticks=[3, 2, 1, 0],
        yticklabels=["4B   E4 − E3", "4B   E6 − E3", "9B   E4 − E3", "9B   E6 − E3"],
        xlabel="Doğruluk farkı (yüzde puan)",
    )
    ax.tick_params(length=0)
    ax.spines[:].set_visible(False)
fig.suptitle("Qwen3.5   |   Üç tohum grubunun ortalama farkı ve %95 güven aralığı", weight="bold")
fig.savefig(OUT / "comparison.png", dpi=180)
