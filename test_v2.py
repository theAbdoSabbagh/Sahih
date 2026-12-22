"""Sahih v2 edit and end-to-end invariants."""

import itertools
import unittest
from pathlib import Path

from sahih.bench import interval, measure
from sahih.decode import Edit, render
from sahih.edits import KEEP, aligned, apply, script, vocabulary
from sahih.infer import load
from sahih.model import read


class Transformations(unittest.TestCase):
    def test_round_trip(self):
        for old, new in [
            ("قلمان", "قلم"),
            ("جميل", "جميلة"),
            ("هذا", "هذه"),
            ("ذهب", "ذهب"),
            ("على", "من"),
        ]:
            self.assertEqual(apply(old, script(old, new)), new)

    def test_transfer(self):
        rule = script("قلمان", "قلم")
        self.assertEqual(apply("كتابان", rule), "كتاب")
        self.assertEqual(apply("كتاب", rule), "كتاب")
        self.assertEqual(apply("ان", rule), "ان")

    def test_support(self):
        rows = [("في", "عن"), ("في", "عن"), ("من", "إلى")]
        self.assertEqual(vocabulary(rows, 2), [KEEP, ":عن"])

    def test_alignment(self):
        self.assertEqual(
            list(aligned("هذا  بيت .", "هذه دار .")), [(3, script("هذا", "هذه")), (8, ":دار")]
        )

    def test_unicode_spans_and_margin(self):
        text = "🌙  هذا، في\n"
        changes = [Edit(3, 6, "هذه", 3), Edit(8, 10, "عن", 1)]
        self.assertEqual(render(text, changes, 1), "🌙  هذه، في\n")
        self.assertEqual(render(text, changes, 4), text)

    def test_regressions(self):
        stats, dist = measure(["a", "b"], ["c", "d"], ["c", "x y", "c", "b"])
        self.assertEqual((stats["improved"], stats["worsened"], stats["clean_changed"]), (1, 1, 1))
        self.assertEqual(dist, [0, 2])
        self.assertEqual(interval(dist, dist, ["c", "d"]), [0, 0])


@unittest.skipUnless(Path("data/v2/fresh.json").exists(), "prepare v2 first")
class Data(unittest.TestCase):
    def test_isolation(self):
        cfg = read("v2.json")
        seen = set()
        for name in ("train", "dev", "test", "fresh"):
            rows = read(f"data/v2/{name}.json")
            self.assertEqual(len(rows), cfg[name])
            for pair in rows:
                seen.update(pair)
            legacy = Path(f"data/splits/{name}.json")
            if legacy.exists():
                old = read(legacy)
                self.assertEqual(rows[: len(old)], old)
        self.assertEqual(len(seen), 2 * sum(cfg[k] for k in ("train", "dev", "test", "fresh")))


@unittest.skipUnless(Path("artifacts/best/config.json").exists(), "select v2 first")
class Release(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = load()

    def test_preserve_non_arabic(self):
        texts = ["   ", "123.\nABC 🐈", "🎈 " * 300]
        self.assertEqual(self.model.predict(texts), texts)

    def test_long_windows(self):
        text = "هذا فتاة جميلة. " * 90
        edits = self.model.candidates([text])[0]
        self.assertTrue(all(a.end <= b.start for a, b in itertools.pairwise(edits)))
        self.assertTrue(any(e.start > len(text) * 0.8 for e in edits))

    def test_modes(self):
        self.assertGreaterEqual(self.model.cfg["careful"], self.model.cfg["balanced"])
        self.assertTrue(self.model.cfg["delta"])

    def test_arabic_api_offsets(self):
        from unittest.mock import patch

        from sahih.demo import Request, suggest

        text = "🌙  هذا فتاة جميلة.\nأبحث من كتاب جديد."
        with patch("sahih.demo.get_model", return_value=self.model):
            response = suggest(Request(text=text))
        rebuilt = text
        for edit in reversed(response["changes"]):
            start, end = edit["start"], edit["end"]
            self.assertEqual(text[start:end], edit["before"])
            rebuilt = rebuilt[:start] + edit["after"] + rebuilt[end:]
        self.assertEqual(response["correction"], rebuilt)
        self.assertEqual(rebuilt, self.model.predict([text])[0])
