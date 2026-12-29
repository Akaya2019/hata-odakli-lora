"""E9 doğruluğunu ve hesaplama maliyetini gösterir."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

root = Path("runs/E9")


def table(name):
    with (root / f"{name}.csv").open() as f:
        return list(csv.DictReader(f))


def fmt(x):
    return f"{x:.2f}".replace(".", ",")


metrics = table("metrics")
summary = table("summary")
fig, (ax, cost) = plt.subplots(1, 2, figsize=(12, 5))
fig.subplots_adjust(left=0.105, right=0.935, bottom=0.27, top=0.71, wspace=0.36)
ink = "#17324b"
fig.text(
    0.035, 0.895, "Çapraz tahminin doğruluğa ve süreye etkisi", size=19, weight="bold", color=ink
)
fig.text(
    0.035,
    0.814,
    "1.000 geliştirme sorusu ve üç eğitim tohumu grubu. Her üçlü aynı A adaptörünü kullanıyor.",
    size=11,
    color=ink,
)
labels = ["E3  Bağımsız", "E4  λ = 1", "E6  λ = 0,5", "E9  Çapraz"]
colors = ["#345d90", "#396a76", "#866220", "#00745a"]
for i, r in enumerate(summary):
    vals = [float(s["accuracy_pct"]) for s in metrics if s["method"] == r["method"]]
    ax.scatter(vals, [i - 0.15, i, i + 0.15], s=35, color=colors[i], zorder=4)
    ax.text(
        1.03,
        i,
        fmt(float(r["mean"])),
        transform=ax.get_yaxis_transform(),
        va="center",
        weight="bold",
        color=colors[i],
    )
    left = 0
    for key, col in zip(["fit_s", "aux_fit_s", "rescore_s"], ["#345d90", "#008773", "#d99a43"]):
        width = float(r[key]) / 60
        cost.barh(i, width, left=left, color=col, height=0.55)
        left += width
    cost.text(left + 0.15, i, fmt(left), va="center", color=ink)
ax.text(1.03, 1.05, "Ort.", transform=ax.transAxes, weight="bold", color=ink)
ax.set_title("Geliştirme doğruluğu (%)", loc="left", weight="bold", color=ink, pad=13)
cost.set_title("Ortalama süre (dakika)", loc="left", weight="bold", color=ink, pad=13)
for a in (ax, cost):
    a.set(yticks=range(4), ylim=(3.55, -0.6))
    a.tick_params(length=0, pad=8, colors=ink)
    a.spines[:].set_visible(False)
    a.grid(axis="x", color="#dce4ea")
    a.set_axisbelow(True)
ax.set_yticklabels(labels)
cost.set_yticklabels([s["method"] for s in summary])
cost.set_xlim(0, max(float(r["total_s"]) / 60 for r in summary) * 1.18)
ax.margins(x=0.12)
ax.xaxis.set_major_formatter(FuncFormatter(lambda v, pos: f"{v:.1f}".replace(".", ",")))
cost.legend(
    handles=[
        matplotlib.patches.Patch(color=c, label=l)
        for c, l in zip(
            ["#345d90", "#008773", "#d99a43"], ["Ana eğitim", "Yardımcı eğitim", "Puanlama"]
        )
    ],
    ncol=3,
    loc="upper center",
    bbox_to_anchor=(0.5, -0.13),
    fontsize=9,
    frameon=False,
)
fig.text(
    0.035, 0.119, "Noktalar yukarıdan aşağıya 42–44, 52–54 ve 62–64 gruplarıdır.", size=9, color=ink
)
fig.text(
    0.035,
    0.048,
    "Süreler ortak A eğitimini ve ağırlık hesaplamak için gereken puanlamaları içerir. Model yükleme ve geliştirme çıkarımı hariçtir.",
    size=9,
    color=ink,
)
fig.savefig(root / "comparison.png", dpi=155)
