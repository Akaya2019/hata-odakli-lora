"""Eksik model dosyalarını indirir ve dosya özetlerini doğrular."""

import hashlib
import json
import subprocess
from pathlib import Path


def verify(folder, spec):
    for name, expected in spec["files"].items():
        digest = hashlib.sha256()
        with (folder / name).open("rb") as f:
            for block in iter(lambda: f.read(2**20), b""):
                digest.update(block)
        if digest.hexdigest() != expected:
            raise ValueError(folder / name)


def fetch(manifest="models.json"):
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
            "chat_template.jinja" if manifest == "q35.json" else "generation_config.json",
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


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--q35", action="store_true")
    fetch("q35.json" if parser.parse_args().q35 else "models.json")
