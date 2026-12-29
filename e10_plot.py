"""E10 doğruluklarını ve tohum grupları arasındaki değişimi gösterir."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

root = Path("runs/E10")


def load_csv(name):
    with (root / name).open() as file:
        return list(csv.DictReader(file))


def fmt(x):
    return f"{x:.2f}".replace(".", ",")


metrics = load_csv("metrics.csv")
summary = load_csv("summary.csv")
fig, (ax, table) = plt.subplots(1, 2, figsize=(11, 4.8), gridspec_kw={"width_ratios": [1.7, 1]})
fig.subplots_adjust(left=0.1, right=0.98, bottom=0.23, top=0.72, wspace=0.12)
ink = "#153249"
fig.text(
    0.04, 0.90, "LoRA topluluklarının geliştirme doğruluğu", fontsize=18, weight="bold", color=ink
)
fig.text(
    0.04,
    0.814,
    "Her yöntem aynı 1.000 soruda, üç farklı eğitim tohumu grubuyla değerlendirildi.",
    fontsize=11,
    color=ink,
)
colors = ["#3555a6", "#037165", "#b64c16"]
offsets = [-0.11, 0, 0.11]
labels = ["E3   Bağımsız", "E4   λ = 1", "E6   λ = 0,5"]
table.axis("off")
table.set(xlim=(0, 1), ylim=(-0.6, 2.65))
for x, header in [(0, "Yöntem"), (0.68, "Ort. (%)"), (0.98, "SS (yp)")]:
    table.text(x, 2.6, header, weight="bold", ha="left" if x == 0 else "right", color=ink)
for i, row in enumerate(summary):
    values = [float(r["accuracy_pct"]) for r in metrics if r["method"] == row["method"]]
    ax.scatter(
        [k + offsets[i] for k in range(3)], values, s=95, color=colors[i], label=labels[i], zorder=3
    )
    table.text(0, 1.95 - i, labels[i], color=colors[i], weight="bold", fontsize=11)
    table.text(0.68, 1.95 - i, fmt(float(row["mean"])), ha="right", color=ink, fontsize=12)
    table.text(0.98, 1.95 - i, fmt(float(row["sample_sd"])), ha="right", color=ink, fontsize=12)
ax.set(
    xticks=range(3),
    xticklabels=["42–44", "52–54", "62–64"],
    xlim=(-0.45, 2.45),
    xlabel="Eğitim tohumları",
)
ax.yaxis.set_major_formatter(FuncFormatter(lambda v, pos: f"%{v:.1f}".replace(".", ",")))
ax.grid(axis="y", color="#d6dfe3")
ax.margins(y=0.16)
ax.spines[:].set_visible(False)
ax.tick_params(length=0, pad=7, colors=ink)
fig.text(
    0.04,
    0.045,
    "SS, üç doğruluğun örnek standart sapmasıdır (yüzde puan). Dikey eksen farkları göstermek için daraltılmıştır.",
    color=ink,
    fontsize=10,
)
fig.savefig(root / "accuracy.png", dpi=160)
