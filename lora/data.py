"""Veri indirme, sürüm kontrolü ve CommonsenseQA hazırlığı."""

import hashlib
import json
import random
import re
import subprocess
from collections import Counter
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


def fetch(repo, version, name, dest):
    path = Path(dest)
    path.parent.mkdir(exist_ok=True, parents=True)
    if path.exists():
        return
    tmp = path.with_suffix(".part")
    url = f"https://huggingface.co/{repo}/resolve/{version}/{name}"
    subprocess.run(["curl", "-fsSL", "--retry", "3", "-C", "-", url, "-o", tmp], check=True)
    tmp.rename(path)


def download():
    for split in ("train", "validation", "test"):
        fetch(
            "datasets/" + CFG["dataset"],
            CFG["data_revision"],
            f"data/{split}-00000-of-00001.parquet",
            f"raw/{split}.parquet",
        )
    for name in (
        "config.json",
        "tokenizer_config.json",
        "tokenizer.json",
        "generation_config.json",
        "LICENSE",
        "model.safetensors",
    ):
        fetch(CFG["model"], CFG["revision"], name, "weights/" + name)

    subprocess.run(["sha256sum", "-c", "configs/checksums.txt"], check=True)


def verify(folder, spec):
    for name, expected in spec["files"].items():
        digest = hashlib.sha256()
        with (folder / name).open("rb") as f:
            for block in iter(lambda: f.read(2**20), b""):
                digest.update(block)
        if digest.hexdigest() != expected:
            raise ValueError(folder / name)


def fetch_models(manifest="configs/models.json"):
    for key, spec in json.loads(Path(manifest).read_text()).items():
        folder = Path("runs/models") / key / "weights"
        cache = (
            Path.home() / ".cache/huggingface/hub" / ("models--" + spec["model"].replace("/", "--"))
        )
        snapshot = cache / "snapshots" / spec["revision"]
        folder.mkdir(exist_ok=True, parents=True)
        for name in (
            "config.json",
            "tokenizer_config.json",
            "tokenizer.json",
            "chat_template.jinja" if manifest == "configs/q35.json" else "generation_config.json",
            "model.safetensors.index.json",
            *spec["files"],
        ):
            path = folder / name
            if path.exists():
                continue
            if (snapshot / name).is_file():
                path.symlink_to(snapshot / name)
                continue
            tmp = folder / (name + ".part")
            url = f"https://huggingface.co/{spec['model']}/resolve/{spec['revision']}/{name}"
            print(key, name)
            subprocess.run(["curl", "-fsSL", "--retry", "3", "-C", "-", url, "-o", tmp], check=True)
            tmp.replace(path)
        verify(folder, spec)
        print(key, "doğrulandı")


def key(row):
    return re.sub(r"[^\w]", "", row["question"].casefold())


def convert(row):
    labels = row["choices"]["label"]
    texts = row["choices"]["text"]
    if sorted(labels) != list(LETTERS) or len(texts) != 5:
        raise ValueError(row["id"])
    return {
        "id": row["id"],
        "question": row["question"],
        "choices": [texts[labels.index(c)] for c in LETTERS],
        "y": LETTERS.index(row["answerKey"]),
    }


def encode(tok, row, candidates, answer_prefix="", **template_options):
    options = "\n".join(f"{c}. {t}" for c, t in zip(LETTERS, row["choices"]))
    msg = [
        {
            "role": "user",
            "content": "Answer with only the letter A, B, C, D or E.\n"
            + row["question"]
            + "\n"
            + options,
        }
    ]
    prefix = tok.apply_chat_template(
        msg, tokenize=False, add_generation_prompt=True, **template_options
    )
    ids = tok.encode(prefix, add_special_tokens=False)
    for letter, token in zip(LETTERS, candidates):
        if tok.encode(prefix + answer_prefix + letter, add_special_tokens=False) != ids + [token]:
            raise ValueError("Tek token koşulu sağlanmadı")
    return ids


def prepare():
    import numpy as np
    import pyarrow.parquet as pq
    from transformers import AutoTokenizer

    Path("data").mkdir(exist_ok=True)
    tok = AutoTokenizer.from_pretrained("weights", local_files_only=True)
    candidates = [tok.encode(c, add_special_tokens=False)[0] for c in LETTERS]
    stats = {
        "config": {k: CFG[k] for k in ("revision", "data_revision", "split_seed", "train", "dev")},
        "candidates": candidates,
        "pad": tok.pad_token_id,
        "removed": [],
    }
    seen, ids = set(), set()
    parts = {}
    for split in ("validation", "train"):
        rows = []
        for r in pq.read_table(f"raw/{split}.parquet").to_pylist():
            if key(r) in seen or r["id"] in ids:
                stats["removed"].append([split, r["id"]])
                continue
            seen.add(key(r))
            ids.add(r["id"])
            rows.append(convert(r))
        if split == "validation":
            parts["final"] = rows
        else:
            random.Random(CFG["split_seed"]).shuffle(rows)
            n = CFG["train"]
            parts["train"], parts["dev"] = rows[:n], rows[n : n + CFG["dev"]]
    assert len(parts["train"]) == n >= 2000 and len(parts["final"]) >= 500
    assert len(parts["dev"]) == CFG["dev"]
    for split, rows in parts.items():
        for r in rows:
            r["tokens"] = encode(tok, r, candidates)
        lengths = [len(r["tokens"]) for r in rows]
        stats[split] = {
            "n": len(rows),
            "labels": Counter(LETTERS[r["y"]] for r in rows),
            "p50_p95_max": np.percentile(lengths, [50, 95, 100]).tolist(),
        }
        save(f"data/{split}.jsonl", rows)
        print(split, stats[split])
    save("data/stats.json", stats)
    print("Çıkarılan", len(stats["removed"]), candidates)
