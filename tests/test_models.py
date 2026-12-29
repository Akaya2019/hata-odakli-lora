import unittest
from pathlib import Path

import torch
from transformers import (
    MistralConfig,
    MistralForCausalLM,
    Qwen3Config,
    Qwen3ForCausalLM,
)

from lora.common import read
from lora.evaluation import load
from lora.models.baseline_results import ROOT, paths
from lora.training import fresh


class ModelTests(unittest.TestCase):
    def test_adapter(self):
        for config, cls in ((MistralConfig, MistralForCausalLM), (Qwen3Config, Qwen3ForCausalLM)):
            cfg = config(
                vocab_size=64,
                hidden_size=32,
                num_hidden_layers=2,
                intermediate_size=64,
                num_attention_heads=4,
                num_key_value_heads=2,
                head_dim=8,
            )
            model = fresh(cls(cfg), 42, checkpointing=True)
            self.assertTrue(model.is_gradient_checkpointing)
            model.train()
            x = torch.tensor([[5, 6, 7, 8]])
            model(input_ids=x, labels=x, use_cache=False).loss.backward()
            self.assertTrue(
                any(
                    p.grad is not None and p.grad.abs().sum() > 0
                    for n, p in model.named_parameters()
                    if "lora_B" in n
                )
            )

    def test_same_questions(self):
        for key in ("q4", "m7"):
            path = ROOT / key
            if not (path / "data/stats.json").exists():
                self.skipTest("Önce veriyi hazırla")
            cfg = load(path / "config.json")
            self.assertEqual(cfg["micro"] * cfg["accum"], 16)
            for split in ("train", "dev"):
                left = read(Path("data") / (split + ".jsonl"))
                right = read(path / "data" / (split + ".jsonl"))
                for a, b in zip(left, right, strict=True):
                    a.pop("tokens")
                    b.pop("tokens")
                    self.assertEqual(a, b)

    def test_design(self):
        for seed in (42, 52, 62):
            for stage in ("core", "rank", "expanded"):
                p = paths("m7", stage, seed)
                self.assertEqual(set(p["E3"]) & set(p["E6"]), {p["E3"][0]})
                if stage != "expanded":
                    self.assertEqual(len(set(p["E3"] + p["E4"] + p["E6"])), 7)
