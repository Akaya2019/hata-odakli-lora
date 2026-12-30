"""Proje kökünden python -m lora ile çalıştırılır."""

import argparse
import csv
import os
from contextlib import contextmanager
from pathlib import Path
from statistics import mean

from .data import CFG, save

REFERENCE = Path("runs/lambda1")
EXPERIMENTS = (
    "commonsenseqa",
    "arc",
    "qwen35",
    "variants",
    "seeds",
    "crossfit",
    "stacking",
    "expanded",
    "capacity",
)


@contextmanager
def isolated():
    """Bir aşamanın çalışma dizini ve ayarları sonraki aşamaya taşınmasın."""
    previous, folder = CFG.copy(), Path.cwd()
    try:
        yield
    finally:
        os.chdir(folder)
        CFG.clear()
        CFG.update(previous)


def results():
    def rows(path):
        with (Path("results") / path).open() as stream:
            return list(csv.DictReader(stream))

    def show(label, values):
        print(
            f"{label:35}",
            *(f"{values[k]:7.2f}" if k in values else "      —" for k in ("E3", "E4", "E6")),
        )

    print(f"{'Doğruluk (%)':35}      E3      E4      E6")
    show(
        "Qwen2.5-1.5B / test (1.221)",
        {r["model"]: 100 * float(r["accuracy"]) for r in rows("commonsenseqa/lambda1/metrics.csv")},
    )
    expanded = rows("commonsenseqa/e12/metrics.csv")
    show(
        "Qwen2.5-1.5B / E12 testi (740)",
        {
            m: mean(
                float(r["accuracy"]) for r in expanded if r["rule"] == "equal" and r["method"] == m
            )
            for m in ("E3", "E6")
        },
    )
    qwen = rows("commonsenseqa/qwen35/summary.csv")
    test = rows("commonsenseqa/qwen35/test/summary.csv")
    for key, size in (("q35", "4B"), ("q359", "9B")):
        show(
            f"Qwen3.5-{size} / doğrulama (1.000)",
            {
                r["method"]: float(r["mean_pct"])
                for r in qwen
                if r["model"] == key and r["rule"] == "equal"
            },
        )
        show(
            f"Qwen3.5-{size} / test (1.221)",
            {r["method"]: float(r["mean_pct"]) for r in test if r["model"] == key},
        )
    show(
        "ARC-Easy / resmî test (2.360)",
        {r["method"]: float(r["mean_pct"]) for r in rows("arc/test/summary.csv")},
    )


def prepare(target):
    from . import data

    data.download()
    if target == "arc":
        from . import arc

        arc.prepare()
    else:
        data.prepare()
        if target == "qwen35":
            data.fetch_models("configs/q35.json")


def reference(smoke=False):
    from . import evaluation, training

    root = Path("runs/smoke") if smoke else REFERENCE
    training.run(root, "base", "dev", smoke)
    for name in training.PLAN:
        training.run(root, name, "fit", smoke)
        if name in ("A", "B", "C"):
            training.run(root, name, "train", smoke)
        training.run(root, name, "dev", smoke)
    evaluation.audit(root)
    evaluation.report(root, "dev")


def final():
    from . import evaluation, training

    save(REFERENCE / "frozen.json", evaluation.snapshot(REFERENCE))
    for name in ("base", *training.PLAN):
        training.run(REFERENCE, name, "final", False)
    evaluation.report(REFERENCE, "final")


def experiment(target, train):
    from . import repeats

    if target == "commonsenseqa":
        if train:
            reference()
        else:
            from .evaluation import report

            report(REFERENCE, "dev")
            if (REFERENCE / "final").exists():
                report(REFERENCE, "final")
    elif target == "arc":
        from . import arc

        if train:
            with isolated():
                arc.train_all()
        arc.summarize()
    elif target == "qwen35":
        from . import qwen

        for seed in repeats.SEEDS:
            for key in qwen.SPECS:
                if train:
                    with isolated():
                        qwen.run(key, seed)
                    if seed == 42:
                        with isolated():
                            qwen.run(key, seed, mode="e2")
            qwen.compare_models(seed, list(qwen.SPECS))
        qwen.summarize()
        if not train and (qwen.TEST / "protocol.json").exists():
            qwen.test_report()
    elif target == "variants":
        from . import variants

        if train:
            for name in variants.STRENGTH:
                with isolated():
                    variants.run_variant(name)
        variants.evaluate(list(variants.STRENGTH))
    elif target == "seeds":
        if train:
            with isolated():
                repeats.repeat()
        repeats.report()
        repeats.check()
    elif target == "stacking":
        from . import stacking

        stacking.report()
        stacking.sensitivity()
    elif target == "capacity":
        if train:
            with isolated():
                repeats.run_rank()
        repeats.report_rank(repeats.SEEDS)
    else:
        from . import crossfit, expanded

        study = {"crossfit": crossfit, "expanded": expanded}[target]
        if train:
            with isolated():
                study.run()
        study.report(repeats.SEEDS)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("results", help="Yayımlanan tabloları göster (GPU gerekmez)")
    commands.add_parser(
        "smoke", help="CommonsenseQA veya ARC-Easy için teknik kontrol"
    ).add_argument("target", choices=["commonsenseqa", "arc"], nargs="?", default="commonsenseqa")
    commands.add_parser("plots", help="Tamamlanmış deneylerin grafiklerini üret")
    for name, help_text, options in [
        ("prepare", "Veriyi ve ağırlıkları hazırla", EXPERIMENTS[:3]),
        ("run", "Deneyi çalıştır ve sonuçları hesapla", EXPERIMENTS),
        ("report", "Kayıtlı tahminlerden sonuçları hesapla", EXPERIMENTS),
        (
            "final",
            "Ayarları sabitle ve testi çalıştır",
            ("commonsenseqa", "expanded", "qwen35"),
        ),
    ]:
        commands.add_parser(name, help=help_text).add_argument("target", choices=options)
    args = parser.parse_args()
    if args.command == "results":
        return results()
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    os.environ.setdefault("MPLCONFIGDIR", str(Path("runs/mpl").resolve()))
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    if args.command == "prepare":
        prepare(args.target)
    elif args.command == "smoke":
        if args.target == "arc":
            from . import arc

            arc.smoke()
        else:
            reference(smoke=True)
    elif args.command == "plots":
        from . import plots

        for plot in (
            plots.variants,
            plots.e10,
            plots.e9,
            plots.e12,
            plots.e13,
            plots.q35,
            plots.q35_repeat,
        ):
            plot()
    elif args.command == "final":
        if args.target == "commonsenseqa":
            final()
        elif args.target == "qwen35":
            from . import qwen

            qwen.final()
        else:
            from . import expanded

            expanded.final("freeze")
            expanded.final("score")
    else:
        if args.target == "qwen35":
            os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
        experiment(args.target, args.command == "run")


if __name__ == "__main__":
    main()
