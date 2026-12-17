"""Checks on the model-side helpers of the scripts: class weights, the starting head, caption fusion, the technique
cutoff, the chunk locks of the corpus scorer and the lab x technique counts. Run with
python -m unittest discover -s tests.

No model weights, image or network are needed; the data are small synthetic arrays.
"""
import os
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from finetune import (TECHNIQUE_CUTOFFS, best_technique_cutoff, fit_fusion, fused_probabilities,  # noqa: E402
                         head_from_frozen_features, positive_weights)


class ClassWeights(unittest.TestCase):
    def test_square_root_of_the_ratio_clipped_to_1_and_5(self):
        targets = np.zeros((100, 4), dtype=bool)
        targets[:1, 0] = True          # 99 negatives per positive: sqrt = 9.95, clipped to 5
        targets[:10, 1] = True         # 9 per positive: 3
        targets[:50, 2] = True         # 1 per positive: 1
        targets[:90, 3] = True         # more positives than negatives: below 1, clipped to 1
        np.testing.assert_allclose(positive_weights(targets), [5.0, 3.0, 1.0, 1.0])


class StartingHead(unittest.TestCase):
    def test_equals_the_standardized_logistic_regression(self):
        rng = np.random.default_rng(0)
        x = rng.normal(2.0, 3.0, size=(200, 5))
        targets = np.column_stack([x[:, 0] + rng.normal(size=200) > 2, np.zeros(200, dtype=bool)])
        weight, bias = head_from_frozen_features(x, targets, np.array([2.0, 1.0]))
        scaler = StandardScaler().fit(x)
        model = LogisticRegression(C=0.01, class_weight={0: 1.0, 1: 2.0}, max_iter=3000).fit(scaler.transform(x), targets[:, 0])
        np.testing.assert_allclose(x @ weight[0] + bias[0], model.decision_function(scaler.transform(x)), atol=1e-6)
        # An output without any positive example stays off.
        self.assertTrue(np.all(weight[1] == 0) and bias[1] == -10.0)


class CaptionFusion(unittest.TestCase):
    def test_outputs_with_too_few_positives_keep_the_image_score(self):
        rng = np.random.default_rng(1)
        image, text = rng.normal(size=(60, 2)), rng.normal(size=(60, 2))
        has_text = (rng.random(60) > 0.3).astype(float)
        targets = np.column_stack([image[:, 0] + text[:, 0] * has_text > 0, np.zeros(60, dtype=bool)])
        targets[:2, 1] = True          # two positives: fewer than three, so no fusion model
        models = fit_fusion(image, text, has_text, targets, np.ones(2))
        self.assertIsNotNone(models[0])
        self.assertIsNone(models[1])
        fused = fused_probabilities(models, image.copy(), text, has_text)
        np.testing.assert_allclose(fused[:, 1], expit(image[:, 1]))
        self.assertTrue(np.all((fused[:, 0] > 0) & (fused[:, 0] < 1)))

    def test_text_is_ignored_without_text(self):
        rng = np.random.default_rng(2)
        image, text = rng.normal(size=(80, 1)), rng.normal(size=(80, 1))
        has_text = np.r_[np.ones(60), np.zeros(20)]
        targets = (image[:, 0] + text[:, 0] > 0)[:, None]
        models = fit_fusion(image, text, has_text, targets, np.ones(1))
        changed = text.copy()
        changed[60:] = 100.0           # caption logits of figures without text must not matter
        np.testing.assert_allclose(fused_probabilities(models, image.copy(), text, has_text)[60:],
                                   fused_probabilities(models, image.copy(), changed, has_text)[60:])


class TechniqueCutoff(unittest.TestCase):
    def test_picks_the_best_micro_f1_among_the_grid(self):
        truth = np.array([[True, False], [False, True], [True, True], [False, False]])
        scores = np.array([[0.65, 0.2], [0.1, 0.45], [0.75, 0.55], [0.35, 0.1]])
        best = best_technique_cutoff(truth, scores)
        self.assertIn(best, TECHNIQUE_CUTOFFS)
        self.assertLessEqual(best, 0.4)  # every true label is above 0.4 and every false one below it


class ChunkLocks(unittest.TestCase):
    def test_a_chunk_is_claimed_once_and_stale_locks_are_taken_over(self):
        from score_corpus import claim
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder) / "chunk_00001.parquet"
            self.assertTrue(claim(target))
            self.assertFalse(claim(target))                    # held by a running process (this one)
            stale = Path(folder) / "chunk_00002.parquet"
            stale.with_suffix(".lock").write_text("999999")    # a process id that does not run
            try:
                os.kill(999999, 0)
                self.skipTest("process 999999 exists on this machine")
            except ProcessLookupError:
                pass
            self.assertTrue(claim(stale))
            self.assertEqual(stale.with_suffix(".lock").read_text(), str(os.getpid()))


class LabTechniqueCounts(unittest.TestCase):
    def test_counts_unknown_and_papers_of_several_labs(self):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "report"))
        from make_figures import CONFIDENCE, STRICTNESS, corpus_counts
        from common import TECHNIQUE_COLUMNS
        rows = []
        for figure, (p, fluorescence, units) in enumerate([(0.9, 0.9, ["A", "B"]), (0.9, 0.1, ["A"]), (0.1, 0.9, ["B"])]):
            row = {"figure_id": f"f{figure}", "paper_id": f"p{figure}", "units": units, "p_scientific": p}
            row.update({column: 0.0 for column in TECHNIQUE_COLUMNS})
            row["fluorescence_imaging"] = fluorescence
            rows.append(row)
        self.assertTrue(0.1 < CONFIDENCE < 0.9 and 0.1 < STRICTNESS < 0.9)
        table, summary = corpus_counts(pd.DataFrame(rows))
        self.assertEqual(table.loc["A", "fluorescence imaging"], 1)
        self.assertEqual(table.loc["B", "fluorescence imaging"], 1)   # the paper of two labs counts for both
        self.assertEqual(table.loc["A", "Unknown"], 1)                # scientific, but no technique above strictness
        self.assertEqual(summary, {"figures": 3, "papers": 3, "scientific": 2, "papers_with_scientific": 2, "unknown": 1})


if __name__ == "__main__":
    unittest.main()
