"""Yalnızca λ değiştiğinde ortak adaptörleri yeniden kullanır."""

import argparse
import json
from pathlib import Path
from shutil import copytree

from common import CFG, save

parser = argparse.ArgumentParser()
parser.add_argument("source")
parser.add_argument("target")
args = parser.parse_args()
src, dst = Path("runs") / args.source, Path("runs") / args.target
settings = json.loads((src / "settings.json").read_text())
old = settings["config"]
if settings["smoke"] or {**old, "lambda": CFG["lambda"]} != CFG:
    raise ValueError("Yalnız lambda değiştirilebilir")
if (src / "frozen.json").exists():
    raise ValueError("Son değerlendirme öncesinde varyant seçilmeli")
dst.mkdir()
settings["config"] = CFG
save(dst / "settings.json", settings)
save(dst / "shared.json", {"source": args.source, "strength": old["lambda"]})
for name in ("base", "A", "B0", "C0", "long"):
    if (src / name / "dev.json").exists():
        copytree(src / name, dst / name)
