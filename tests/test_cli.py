import os
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from lora.__main__ import CFG, experiment, isolated
from lora.data import source_files


class CommandTests(unittest.TestCase):
    def test_results_without_dependencies(self):
        text = subprocess.check_output([sys.executable, "-S", "-m", "lora", "results"], text=True)
        self.assertIn("90.59", text)
        self.assertEqual(text.count("/ test (1.221)"), 3)
        self.assertEqual(text.count("doğrulama (1.000)"), 2)
        self.assertIn("E12 testi (740)", text)
        self.assertIn("Qwen3.5-9B", text)

    def test_restore_after_failure(self):
        cwd, config = Path.cwd(), CFG.copy()
        with TemporaryDirectory() as folder:
            with self.assertRaises(RuntimeError), isolated():
                CFG["rank"] = 99
                os.chdir(folder)
                raise RuntimeError()
        self.assertEqual(CFG, config)
        self.assertEqual(Path.cwd(), cwd)

    def test_report_does_not_train(self):
        with patch("lora.arc.train_all") as train, patch("lora.arc.summarize") as summary:
            experiment("arc", train=False)
        train.assert_not_called()
        summary.assert_called_once()

    def test_snapshot_includes_studies(self):
        self.assertIn(Path("lora/expanded.py"), source_files())
