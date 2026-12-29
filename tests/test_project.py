import unittest
from pathlib import Path

import numpy as np
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from lora.common import align, read
from lora.data import convert, key
from lora.training import fresh, last_logits, loss, weights


class Checks(unittest.TestCase):
    @unittest.skipUnless(Path("data/train.jsonl").exists(), "Gerekli veri henüz üretilmedi")
    def test_split(self):
        rows = [r for s in ("train", "dev", "final") for r in read(f"data/{s}.jsonl")]
        for field in (key, lambda r: r["id"]):
            self.assertEqual(len(set(map(field, rows))), len(rows))

    def test_labels(self):
        row = convert(
            {
                "id": "x",
                "question": "?",
                "answerKey": "C",
                "choices": {"label": list("ECABD"), "text": list("53124")},
            }
        )
        self.assertEqual(row["choices"][row["y"]], "3")
        with self.assertRaises(ValueError):
            align([row], [dict(row, choices=row["choices"][::-1])])
        for bad in ([], [row, row]):
            with self.assertRaises(ValueError):
                align([row], bad)

    def test_weight(self):
        hist = [[0, 1, 1], [0, 0, 1]]
        np.testing.assert_allclose(weights(3, hist, 2)[1], [0.5, 1, 1.5])
        np.testing.assert_allclose(weights(3, hist, 0)[1], np.ones(3))

    def test_accumulation(self):
        for n in (16, 3, 1):
            x = torch.randn(n, 5, requires_grad=True)
            y = torch.arange(n) % 5
            w = torch.linspace(0.5, 1.5, n)
            ref = -(x.log_softmax(-1)[range(n), y] * w).mean()
            (expected,) = torch.autograd.grad(ref, x)
            for i in range(n):
                loss(x[i : i + 1], y[i : i + 1], w[i : i + 1], n).backward()
            torch.testing.assert_close(x.grad, expected)

    def test_shift_and_clean(self):
        base = Qwen2ForCausalLM(
            Qwen2Config(
                vocab_size=32,
                hidden_size=16,
                intermediate_size=32,
                num_hidden_layers=1,
                num_attention_heads=2,
                num_key_value_heads=1,
                head_dim=8,
            )
        ).eval()
        info = {"pad": 0, "candidates": [3, 4, 5, 6, 7]}
        rows = [{"tokens": [1, 2]}, {"tokens": [1, 2, 3, 4]}]
        ref = torch.stack(
            [base(torch.tensor([r["tokens"] + [7]])).logits[0, -2, 3:8] for r in rows]
        )
        model = fresh(base, 42).eval()
        scores = last_logits(model, rows, info)
        torch.testing.assert_close(scores, ref)
        torch.testing.assert_close(scores.softmax(-1).sum(-1), torch.ones(2))
        scores.sum().backward()
        self.assertTrue(
            any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters())
        )
        with torch.no_grad():
            for p in model.parameters():
                if p.requires_grad:
                    p.add_(0.1)
        self.assertFalse(torch.allclose(last_logits(model, rows, info), ref))
        new = fresh(model.unload(), 43).eval()
        torch.testing.assert_close(last_logits(new, rows, info), ref)

    def test_vote(self):
        from lora.evaluation import compare, ensemble

        p = np.array([[0.51, 0.49, 0, 0, 0], [0.52, 0.48, 0, 0, 0], [0, 1, 0, 0, 0]])
        self.assertEqual(ensemble(p).argmax(), 1)
        with self.assertRaises(ValueError):
            ensemble(p / 2)
        self.assertEqual(compare(np.array([True, False]), np.array([False, True]))["net"], 0)

    def test_resume(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import patch

        from lora import training as ex

        def new_model():
            torch.manual_seed(9)
            config = Qwen2Config(
                vocab_size=32,
                hidden_size=16,
                intermediate_size=32,
                num_hidden_layers=1,
                num_attention_heads=2,
                num_key_value_heads=1,
                head_dim=8,
            )
            return fresh(Qwen2ForCausalLM(config), 42)

        rows = [{"tokens": [1, i + 2], "y": i % 5} for i in range(7)]
        args = rows, np.ones(len(rows)), {"pad": 0, "candidates": [3, 4, 5, 6, 7]}, 42, 1
        with (
            TemporaryDirectory() as tmp,
            patch.object(ex, "DEVICE", "cpu"),
            patch.dict(ex.CFG, micro=1, accum=3, save_every=1),
            patch.object(torch.cuda, "synchronize"),
            patch.object(torch.cuda, "get_rng_state", return_value=torch.get_rng_state()),
            patch.object(torch.cuda, "set_rng_state"),
            patch.object(torch.cuda, "max_memory_allocated", return_value=0),
        ):
            root = Path(tmp)
            (root / "control").mkdir()
            model = new_model()
            ex.train(model, root / "control", *args)
            calls = 0

            def interrupt(*values):
                nonlocal calls
                calls += 1
                if calls == 5:
                    raise InterruptedError
                return last_logits(*values)

            with patch.object(ex, "last_logits", interrupt), self.assertRaises(InterruptedError):
                ex.train(new_model(), root, *args)
            resumed = new_model()
            ex.train(resumed, root, *args)
            for a, b in zip(model.parameters(), resumed.parameters()):
                torch.testing.assert_close(a, b, atol=0, rtol=0)
