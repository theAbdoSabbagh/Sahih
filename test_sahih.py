"""Run with python -m unittest after preparation and training."""
import unittest
from pathlib import Path

from sahih.infer import correct, load
from sahih.metrics import score
from sahih.model import read


class Metrics(unittest.TestCase):
    def test_wer_is_micro_averaged(self):
        result = score(["أ ب ج", "د"], ["أ ج", "د"])
        self.assertEqual(result["wer"], 25)
        self.assertEqual(result["exact"], 50)

    def test_reject_truncation(self):
        with self.assertRaises(ValueError):
            score(["أ"], [])


@unittest.skipUnless(Path("data/splits/test.json").exists(), "prepare data first")
class Splits(unittest.TestCase):
    def test_disjoint(self):
        strings = []
        cfg = read("config.json")
        for part in ("train", "dev", "test"):
            rows = read(f"data/splits/{part}.json")
            self.assertEqual(len(rows), cfg[part])
            strings.extend(s for pair in rows for s in pair)
        self.assertEqual(len(strings), len(set(strings)))


@unittest.skipUnless(Path("artifacts/adapter.safetensors").exists(), "train first")
class Inference(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = load(Path("artifacts"))

    def test_untouched(self):
        text = "صباح الخير!  2026\nHello."
        self.assertEqual(correct(self.model, text), text)

    def test_positions(self):
        text = "في  البيت، ثم إلى العمل."
        sites = list(self.model.sites(text))
        self.assertEqual([text[a:b] for (a, b), *_ in sites], ["في", "ثم", "إلى"])
        for _, _, pos, tokens in sites:
            self.assertEqual(tokens[pos], self.model.tokenizer.mask_token_id)

    def test_context_limit(self):
        sites = list(self.model.sites("بيت " * 300 + "من " + "بيت " * 300))
        self.assertEqual(len(sites[0][-1]), self.model.cfg["window"])
