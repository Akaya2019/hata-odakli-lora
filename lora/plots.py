"""Kayıtlı karşılaştırma tablolarından grafik üretir."""

import csv
import json
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter


def variants():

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
        f"Doğrulama kümesi   /   1.000 soru   /   E3 bağımsız üçlü   {results[0]['correct']} doğru",
        color="#415969",
        size=11,
    )
    labels = ["E4   Hata odaklı", "E6   Düşük ağırlık", "E7   Şık sırası", "E8   Olasılık farkı"]
    bound = (
        max(max(pairs["E3_" + r["method"]][k] for k in ("lost", "fixed")) for r in results[1:]) + 2
    )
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


def e10():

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
        0.04,
        0.90,
        "LoRA topluluklarının doğrulama kümesindeki doğruluk",
        fontsize=18,
        weight="bold",
        color=ink,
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
            [k + offsets[i] for k in range(3)],
            values,
            s=95,
            color=colors[i],
            label=labels[i],
            zorder=3,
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


def e9():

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
        0.035,
        0.895,
        "Çapraz tahminin doğruluğa ve süreye etkisi",
        size=19,
        weight="bold",
        color=ink,
    )
    fig.text(
        0.035,
        0.814,
        "1.000 doğrulama sorusu ve üç eğitim tohumu grubu. Her üçlü aynı A adaptörünü kullanıyor.",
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
    ax.set_title("Doğrulama kümesindeki doğruluk (%)", loc="left", weight="bold", color=ink, pad=13)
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
        0.035,
        0.119,
        "Noktalar yukarıdan aşağıya 42–44, 52–54 ve 62–64 gruplarıdır.",
        size=9,
        color=ink,
    )
    fig.text(
        0.035,
        0.048,
        "Süreler ortak A eğitimini ve ağırlık hesaplamak için gereken puanlamaları içerir. Model yükleme ve doğrulama çıkarımı hariçtir.",
        size=9,
        color=ink,
    )
    fig.savefig(root / "comparison.png", dpi=155)


def e12():

    from lora.expanded import ROOT, SEEDS

    with (ROOT / "changes.csv").open() as f:
        changes = list(csv.DictReader(f))

    labels = {
        "E3 8000-6000": "E3   /   8.000 − 6.000",
        "E6 8000-6000": "E6   /   8.000 − 6.000",
        "6000 E6-E3": "6.000   /   E6 − E3",
        "8000 E6-E3": "8.000   /   E6 − E3",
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
                    a + limit * 0.045,
                    b,
                    f"{a:+}" if a else "0",
                    va="center",
                    color=color,
                    fontsize=9,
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


def e13():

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
        "Her hücre aynı 1.000 doğrulama sorusunda rank 16 ile rank 8 arasındaki farkı gösterir.",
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
                row = next(
                    r for r in changes if (r["method"], r["rule"], r["seed"]) == (m, rule, seed)
                )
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


def q35():

    from lora.qwen import ROOT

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
    axes[1].set(
        yticks=np.arange(3), yticklabels=names[2:], xlim=(0, 170), xlabel="Yanlış cevap sayısı"
    )
    for ax, title in zip(
        axes, ["1.000 doğrulama sorusunda doğruluk", "9B topluluklarının yanlış cevapları"]
    ):
        ax.invert_yaxis()
        ax.set_title(title, weight="bold", pad=15)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), frameon=False, ncol=2)
        ax.spines[:].set_visible(False)
        ax.grid(axis="x", alpha=0.18)
        ax.set_axisbelow(True)
        ax.tick_params(length=0)
    fig.savefig(ROOT / "comparison/q35/results.png", dpi=175)


def q35_repeat():

    from lora.qwen import OUT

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
    fig.suptitle(
        "Qwen3.5   |   Üç tohum grubunun ortalama farkı ve %95 güven aralığı", weight="bold"
    )
    fig.savefig(OUT / "comparison.png", dpi=180)
