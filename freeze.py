"""Son değerlendirmeden önce ayarları ve dosya özetlerini kaydeder."""

import argparse
import hashlib
import json
from pathlib import Path

from common import CFG, save


def snapshot(root):
    settings = json.loads((root / "settings.json").read_text())
    if settings["smoke"] or settings["config"] != CFG:
        raise ValueError("Ayarlar veya koşu türü uyuşmuyor")
    files = [
        root / "dev/metrics.csv",
        Path("experiment.py"),
        Path("report.py"),
        Path("common.py"),
        Path("data/final.jsonl"),
        Path("checksums.txt"),
    ]
    files.extend(
        root / name / "adapter/adapter_model.safetensors"
        for name in ("A", "B", "C", "long", "B0", "C0")
    )
    files.extend(
        root / name / "adapter/adapter_config.json" for name in ("A", "B", "C", "long", "B0", "C0")
    )
    return {
        "settings": settings,
        "primary": "E4 - E3",
        "methods": ["E0", "E1", "E2", "E3", "E4"],
        "hashes": {str(f): hashlib.sha256(f.read_bytes()).hexdigest() for f in files},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run")
    args = parser.parse_args()
    root = Path("runs") / args.run
    save(root / "frozen.json", snapshot(root))
