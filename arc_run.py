"""ARC-Easy için önceden belirlenen üç eğitim grubu, ardından test."""
import hashlib
import json
import os
from pathlib import Path

import torch
from common import CFG, save
from e10_train import train_group
from experiment import run

ROOT = Path("runs/arc")
SEEDS = (42, 52, 62)
MEMBERS = ("A", "B0", "C0", "B", "C", "E6/B", "E6/C")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    info = json.loads((ROOT / "data/stats.json").read_text())
    CFG.update(info["config"], train=info["train"]["n"], dev=info["dev"]["n"])
    protocol = dict(config=CFG.copy(), seeds=SEEDS, primary="E4-E3", secondary="E6-E3",
                    rule="mean probabilities", test=info["test"]["n"],
                    hashes={str(p): digest(p) for p in list((ROOT/"data").glob("*")) +
                            list(map(Path, ["arc_prepare.py","arc_run.py","experiment.py",
                                            "e10_train.py","config.json","arc.sha256","checksums.txt"]))})
    save(ROOT / "protocol.json", protocol)
    # Ortak deney kodunun göreli data/ ve weights/ yollarını izole et.
    weights = ROOT / "weights"
    if not weights.exists():
        weights.symlink_to("../../weights", target_is_directory=True)
    assert weights.resolve() == Path("weights").resolve()
    os.chdir(ROOT)
    print(torch.cuda.get_device_name(), flush=True)
    run(Path("reference"), "base", "dev", False)
    for seed in SEEDS:
        train_group(seed, Path("."))
    folders = [Path(str(s))/m for s in SEEDS for m in MEMBERS]
    frozen = {}
    for folder in folders:
        assert (folder/"dev.json").exists()
        for name in ("adapter/adapter_model.safetensors", "adapter/adapter_config.json",
                     "training.json", "dev.jsonl"):
            frozen[str(folder/name)] = digest(folder/name)
    save("frozen.json", frozen)
    # Test yalnız bütün adaptörler sabitlendikten sonra çalışır.
    for root, name in [(Path("reference"),"base")] + [(p.parent,p.name) for p in folders]:
        CFG.update(json.loads((root/"settings.json").read_text())["config"])
        print("test", root, name, flush=True)
        run(root, name, "test", False)


if __name__ == "__main__":
    main()
