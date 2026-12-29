"""E10’u rank 16 ile tekrarlar. Alfa 16 kaldığı için LoRA ölçeği yarıya iner."""

import json
from pathlib import Path

from common import CFG
from e10_train import train_group

if __name__ == "__main__":
    reference = json.loads(Path("runs/lambda1/settings.json").read_text())
    if CFG != reference["config"] or CFG["rank"] != 8 or CFG["alpha"] != 16:
        raise ValueError("Rank 8 referans ayarları gerekli")
    CFG["rank"] = 16
    for seed in (42, 52, 62):
        train_group(seed, output=Path("runs/E13"))
