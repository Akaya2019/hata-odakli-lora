import json
import subprocess
from pathlib import Path

cfg = json.loads(Path("config.json").read_text())


def fetch(repo, version, name, dest):
    path = Path(dest)
    path.parent.mkdir(exist_ok=True)
    if path.exists():
        return
    tmp = path.with_suffix(".part")
    url = f"https://huggingface.co/{repo}/resolve/{version}/{name}"
    subprocess.run(["curl", "-fsSL", "--retry", "3", "-C", "-", url, "-o", tmp], check=True)
    tmp.rename(path)


for split in ("train", "validation", "test"):
    fetch(
        "datasets/" + cfg["dataset"],
        cfg["data_revision"],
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
    fetch(cfg["model"], cfg["revision"], name, "weights/" + name)

subprocess.run(["sha256sum", "-c", "checksums.txt"], check=True)
