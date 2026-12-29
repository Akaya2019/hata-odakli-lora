"""B’nin başarısını, A’nın doğru şıkkı kaçıncı sıraya koyduğuna göre inceler."""

from pathlib import Path

import numpy as np

from common import read
from compare_dev import probabilities, write_csv
from variants_dev import SOURCE, STRENGTH


def grouped_scores(split):
    rows = read(f"data/{split}.jsonl")
    y = np.array([r["y"] for r in rows])
    a = probabilities(rows, SOURCE / "A", split)
    wrong = a.argmax(1) != y
    higher = (a > a[np.arange(len(y)), y, None]).sum(1)
    groups = {
        "A_correct": ~wrong,
        "A_wrong_tied": wrong & (higher == 0),
        "A_wrong_one_higher": wrong & (higher == 1),
        "A_wrong_two_or_more_higher": wrong & (higher >= 2),
    }
    assert np.all(np.sum(list(groups.values()), axis=0) == 1)
    folders = {
        "E3": (Path("runs/diagnosis") if split == "train" else SOURCE) / "B0",
        "E4": SOURCE / "B",
    }
    folders.update({name: Path("runs") / name / "B" for name in STRENGTH})
    correct = {
        k: probabilities(rows, folder, split).argmax(1) == y for k, folder in folders.items()
    }
    return [
        {
            "split": split,
            "group": label,
            "size": int(mask.sum()),
            **{k: int(sum(v & mask)) for k, v in correct.items()},
        }
        for label, mask in groups.items()
    ]


if __name__ == "__main__":
    data = grouped_scores("train") + grouped_scores("dev")
    write_csv(Path("runs/dev_comparison/B_groups.csv"), data)
