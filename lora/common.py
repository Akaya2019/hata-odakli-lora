"""Ortak ayarlar ve soru kimliğine göre dosya işlemleri."""

import json
from pathlib import Path

CFG = json.loads(Path("configs/config.json").read_text())
LETTERS = "ABCDE"


def save(path, content):
    path = Path(path)
    if isinstance(content, list):
        text = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in content)
    else:
        text = json.dumps(content, indent=2, ensure_ascii=False)
    if path.exists():
        if path.read_text() != text:
            raise FileExistsError(path)
        return
    tmp = path.with_suffix(".tmp")
    tmp.write_text(text)
    tmp.rename(path)


def read(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines()]


def align(rows, predictions):
    index = {p["id"]: p for p in predictions}
    if len(index) != len(predictions) or set(index) != {r["id"] for r in rows}:
        raise ValueError("Kimlikler eksik, fazla veya yinelenmiş")
    ordered = [index[r["id"]] for r in rows]
    for r, p in zip(rows, ordered):
        if r["choices"] != p["choices"] or r["y"] != p["y"]:
            raise ValueError(r["id"])
    return ordered


def source_files():
    return sorted(Path("lora").rglob("*.py"))
