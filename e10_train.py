"""E10: aynı bölümlerde iki ek tohum grubu. Sadece eğitim ve geliştirme."""

import json
from pathlib import Path
from shutil import copyfile

from common import CFG, save
from experiment import run

ROOT = Path("runs/E10")


def fit_member(folder, name, rescore=False):
    run(folder, name, "fit", False)
    run(folder, name, "dev", False)
    if rescore:
        run(folder, name, "train", False)


def train_group(seed, output=ROOT):
    root = output / str(seed)
    CFG.update({"seed": seed, "lambda": 1})
    # E3 ve E4 aynı A'yı kullanır. B0 ve C0 eşit ağırlıklı kontrollerdir.
    for name in ("A", "B0", "C0", "B", "C"):
        fit_member(root, name, rescore=name in ("A", "B"))

    # E6 için sadece A'nın eğitim tahminleri gerekli.
    alt = root / "E6"
    (alt / "A").mkdir(parents=True, exist_ok=True)
    src, dst = root / "A/train.jsonl", alt / "A/train.jsonl"
    if not dst.exists():
        copyfile(src, dst)
    if src.read_bytes() != dst.read_bytes():
        raise ValueError("Paylaşılan A tahminleri uyuşmuyor")
    save(alt / "shared.json", {"A": str(root / "A")})
    CFG["lambda"] = 0.5
    for name in ("B", "C"):
        fit_member(alt, name, rescore=name == "B")


if __name__ == "__main__":
    reference = json.loads(Path("runs/lambda1/settings.json").read_text())
    if CFG != reference["config"] or reference["smoke"]:
        raise ValueError("Ortak ayarlar 42–44 referansıyla eşleşmeli")
    for start in (52, 62):
        train_group(start)
