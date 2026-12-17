"""Checks on the dataset and its metric helpers. Run with python -m unittest discover -s tests.

No model, image or network is needed.
"""
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from common import (ROOT, TECHNIQUE_COLUMNS, bootstrap_interval, caption_text, check_paper_disjoint, exact_match,
                       f1, load_split, macro_f1, micro_f1, paired_difference)


class Dataset(unittest.TestCase):
    def test_splits_share_no_paper(self):
        frames = {split: load_split(split) for split in ("train", "val", "test", "rare_test")}
        for held in ("val", "test", "rare_test"):
            check_paper_disjoint(frames["train"], frames[held])
        check_paper_disjoint(frames["val"], frames["test"])
        self.assertEqual({split: len(frames[split][0]) for split in ("train", "val", "test")},
                         {"train": 2635, "val": 566, "test": 565})

    def test_technique_tables(self):
        self.assertEqual(len(TECHNIQUE_COLUMNS), 16)
        for split in ("train", "val", "test"):
            detection, techniques = load_split(split)
            scientific = set(detection.figure_id[detection.is_scientific.astype(bool)])
            self.assertTrue(scientific <= set(techniques.figure_id))        # train also holds rare-technique figures
            self.assertTrue(techniques[TECHNIQUE_COLUMNS].isin([0, 1, True, False]).all().all())

    def test_shared_paper_is_rejected(self):
        detection, _ = load_split("val")
        with self.assertRaises(ValueError):
            check_paper_disjoint([detection], [detection])


class Metrics(unittest.TestCase):
    truth = np.array([[1, 0, 0], [0, 1, 0], [1, 1, 0], [0, 0, 0]], dtype=bool)
    chosen = np.array([[1, 0, 0], [0, 0, 1], [1, 1, 0], [0, 0, 0]], dtype=bool)

    def test_f1_scores(self):
        self.assertAlmostEqual(f1(self.truth[:, 0], self.chosen[:, 0]), 1.0)
        self.assertAlmostEqual(micro_f1(self.truth, self.chosen), 2 * 3 / (4 + 4))
        self.assertAlmostEqual(macro_f1(self.truth, self.chosen), (1.0 + 2 / 3) / 2)   # third technique is absent
        self.assertAlmostEqual(exact_match(self.truth, self.chosen), 0.75)
        self.assertIsNone(macro_f1(np.zeros((2, 3), dtype=bool), np.zeros((2, 3), dtype=bool)))

    def test_bootstrap_resamples_whole_papers(self):
        papers = np.array(["a", "a", "b", "b"])
        seen = set()
        interval = bootstrap_interval(papers, lambda rows: seen.add(tuple(sorted(rows))) or float(len(rows)), draws=50)
        self.assertEqual(interval, [4.0, 4.0])
        self.assertTrue(all(sum(row in (0, 1) for row in rows) % 2 == 0 for rows in seen))
        self.assertIsNone(bootstrap_interval(papers, lambda rows: None, draws=5))

    def test_paired_difference(self):
        papers = np.array(["a", "b", "c", "d"])
        result = paired_difference(papers, lambda rows: 0.25, lambda rows: 0.75)
        self.assertAlmostEqual(result["difference"], 0.5)
        self.assertEqual(result["interval_95"], [0.5, 0.5])

    def test_caption_text(self):
        self.assertEqual(caption_text(SimpleNamespace(caption=" SEM image ", in_text_mentions=["See Fig. 1."])),
                         "SEM image See Fig. 1.")
        self.assertEqual(caption_text(SimpleNamespace(caption=None, in_text_mentions=None)), "")


class Results(unittest.TestCase):
    def test_reported_numbers_match_saved_metrics(self):
        test = json.loads((ROOT / "metrics/finetuned/test.json").read_text())
        self.assertEqual(test["evaluation"], "test")
        self.assertFalse(test["smoke_test"])
        self.assertAlmostEqual(test["fine_tuned"]["scientific"]["f1"], 0.899, places=3)
        self.assertAlmostEqual(test["fine_tuned"]["categories_on_known_positives"]["micro_f1"], 0.619, places=3)
        self.assertAlmostEqual(test["frozen"]["scientific"]["f1"], 0.876, places=3)


if __name__ == "__main__":
    unittest.main()
