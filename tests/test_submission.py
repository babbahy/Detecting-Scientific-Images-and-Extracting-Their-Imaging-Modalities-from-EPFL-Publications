"""Run with python -m unittest discover -s tests. No network or PDFs required."""
import hashlib
from io import BytesIO
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from categories.head import CATEGORIES, UNKNOWN, CategoryHead, caption_evidence, select, targets  # noqa: E402
from download_papers_infoscience_api import get
from methods.current import ROOT, load_head, verify_artifacts
from run import index_mentions, near_dup_clusters
from train import (BENCHMARK, archived, benchmark, binary_metrics, category_metrics, main, match_crops,
                   score_predictions, task_labels, tune_categories)


class Labels(unittest.TestCase):
    def test_task_tables(self):
        columns = ["figure_id", "is_scientific_image", "is_mixed_figure", "modalities"]
        packaged = pd.read_parquet(BENCHMARK, columns=columns + ["split"])
        for version in ("v1", "v2"):
            for split in ("training", "validation"):
                reference = pd.read_parquet(BytesIO(archived(f"{split}_set_{version}.parquet")), columns=columns)
                table = task_labels(version, split, "original")
                self.assertEqual(set(table.figure_id), set(reference.figure_id))
                reference = reference.set_index("figure_id").loc[table.figure_id]
                self.assertEqual(table.is_scientific_image.tolist(), reference.is_scientific_image.tolist())
                self.assertEqual(table.modalities.map(set).tolist(), reference.modalities.map(targets).tolist())
            for split, cohort in (("validation", "development"), ("testing", "test")):
                table = task_labels(version, split, "benchmark").set_index("figure_id")
                reference = packaged.loc[packaged.split == cohort].set_index("figure_id")
                self.assertEqual(set(table.index), set(reference.index))
                if version == "v1":
                    table = table.loc[reference.index]
                    self.assertEqual(table.is_scientific_image.tolist(), reference.is_scientific_image.tolist())
                    self.assertEqual(table.is_mixed_figure.tolist(), reference.is_mixed_figure.tolist())
                    self.assertEqual(table.modalities.tolist(), reference.modalities.map(list).tolist())

    def test_fixed_benchmark(self):
        from PIL import Image
        old = pd.read_parquet(BytesIO(archived("figures_manifest.parquet")), columns=["paper_id"])
        dev, test = benchmark("development"), benchmark("test")
        self.assertEqual((len(dev), len(test)), (129, 523))
        self.assertEqual((test.paper_id.nunique(), test.unit.nunique()), (111, 36))
        self.assertFalse(set(dev.paper_id) & set(test.paper_id))
        self.assertFalse(set(dev.doi) & set(test.doi))
        self.assertLessEqual(test.unit.value_counts().max(), 26)
        self.assertGreaterEqual(test.modalities.explode().value_counts().min(), 4)
        self.assertEqual(set(test.modalities.explode().dropna()), set(CATEGORIES))
        data = pd.concat([dev, test])
        self.assertFalse(set(old.paper_id) & set(data.paper_id))
        self.assertTrue(data.figure_id.is_unique and data.png.is_unique)
        self.assertLessEqual(data.paper_id.value_counts().max(), 6)
        for r in data.itertuples():
            self.assertEqual(targets(r.modalities), set(r.modalities))
            self.assertEqual(bool(r.is_scientific_image), bool(len(r.modalities)))
            self.assertLessEqual(r.is_mixed_figure, r.is_scientific_image)
            with Image.open(BytesIO(r.png)) as im:
                self.assertEqual((im.size, im.mode), ((384, 384), "RGB"))
                im.verify()
        with self.assertRaisesRegex(ValueError, "development"):
            tune_categories(test, None, None)

    def test_caption_evidence_and_cutoffs(self):
        cues = caption_evidence(["Mean ± SEM", "SEM micrograph", "Confocal GFP image", ""])
        self.assertFalse(cues[[0, 3]].any())
        self.assertTrue(cues[1, CATEGORIES.index("electron microscopy")])
        self.assertTrue(cues[2, CATEGORIES.index("fluorescence imaging")])
        self.assertEqual(list(select([[.45], [.45]], ("a",), [.4, .5])),
                         [[("a", .45)], [(UNKNOWN, None)]])

    def test_probe_specific_terms(self):
        self.assertEqual(targets(["Cryo-electron ptychography"]), {"electron microscopy"})
        self.assertEqual(targets(["Electron ptychography"]), {"electron microscopy"})
        self.assertEqual(targets(["Ptychography"]), set())
        for label in ("X-ray phase-contrast nanotomography", "X-ray holographic nanotomography", "X-ray ptychography"):
            self.assertEqual(targets([label]), {"x-ray imaging"})
        self.assertEqual(targets(["SEM", "optical microscopy", "unmapped"]), {"electron microscopy", "optical imaging"})

    def test_unknown(self):
        scores = [[0.2, 0.49], [0.5, 0.8], [0.7, 0.7]]
        self.assertEqual(list(select(scores, ("a", "b"), 0.5)),
                         [[(UNKNOWN, None)], [("b", 0.8), ("a", 0.5)], [("a", 0.7), ("b", 0.7)]])
        for bad in ([[-0.2]], [[np.nan]], [[1.1]]):
            with self.assertRaises(ValueError):
                list(select(bad, ("a",), 0.5))


class Evaluation(unittest.TestCase):
    def test_binary_metrics(self):
        result = binary_metrics([1, 1, 0, 0], [.9, .7, .8, .1], [1, 1, 1, 0])
        self.assertEqual(result["accuracy"], 0.75)
        self.assertEqual(result["micro_f1"], 0.75)
        self.assertAlmostEqual(result["macro_f1"], (0.8 + 2/3) / 2)
        self.assertEqual(result["per_class"]["positive"]["false_positives"], 1)

    def test_multilabel(self):
        a, b = CATEGORIES[:2]
        result = category_metrics([{a, b}, {a}, set()], [{a}, {UNKNOWN}, {b}])
        self.assertEqual(result["accuracy"], 0)
        self.assertEqual(result["unknown"], 1)
        self.assertEqual(result["false_positives"], 1)
        self.assertEqual(result["false_negatives"], 2)
        self.assertAlmostEqual(result["macro_f1"], 1/3)
        self.assertAlmostEqual(result["micro_f1"], 0.4)

    def test_gate_and_head_are_separate(self):
        frame = pd.DataFrame({"is_scientific_image": [1, 0], "is_mixed_figure": [0, 0],
                              "modalities": [["SEM"], []]})
        prediction = {"pred_sci": False, "p_sci": 0.1, "pred_mixed": False, "p_mixed": 0.1,
                      "categories": [], "head_categories": [("electron microscopy", 0.8)]}
        result = score_predictions(frame, [prediction, prediction])
        self.assertEqual(result["categories_on_known_positives"]["micro_f1"], 1)
        self.assertEqual(result["categories"]["micro_f1"], 0)
        self.assertEqual(result["categories"]["accuracy"], 0.5)


class Preprocessing(unittest.TestCase):
    def test_verification_page_stops_downloads(self):
        session = Mock()
        response = session.get.return_value
        response.headers = {"Content-Type": "text/html"}
        response.text = "<title>Human Verification</title>"
        with self.assertRaisesRegex(SystemExit, "human verification"):
            get(session, "authn/status")
        response.close.assert_called_once()

    @patch("train.Detector")
    @patch("train.verify_artifacts")
    def test_prepare_and_evaluate_round_trip(self, verify, detector):
        # Exercise the real labels, joins and file outputs without claiming a model score.
        def predict(rows, compare_captions):
            empty = [dict(figure_id=r.figure_id, p_sci=0.1, pred_sci=False, p_mixed=0.1,
                          pred_mixed=False, categories=[], head_categories=[(UNKNOWN, None)]) for r in rows]
            return empty, empty

        detector.return_value.predict.side_effect = predict
        with TemporaryDirectory() as directory:
            tmp = Path(directory)
            manifest = pd.read_parquet(BytesIO(archived("figures_manifest.parquet")))
            manifest.to_parquet(tmp / "manifest.parquet")
            hashes = dict(zip(manifest.image_path, manifest.phash))
            with patch("train._phash", side_effect=lambda path: (path, int(hashes[path], 16))):
                main(["prepare", "--split", "testing_set_v2", "--manifest", str(tmp / "manifest.parquet"),
                      "--out", str(tmp / "prepared.parquet")])
            main(["evaluate", "--dataset", str(tmp / "prepared.parquet"), "--out", str(tmp / "metrics.json")])
            results = json.loads((tmp / "metrics.json").read_text())
            full = results["with_captions"]
            self.assertEqual(full["scientific"]["n"], 200)
            self.assertEqual(full["categories_on_known_positives"]["unknown"], 94)
            self.assertEqual(results["excluded_training_matches"], 7)
            verify.assert_called_once()

    def test_deduplication_and_mentions(self):
        self.assertEqual(near_dup_clusters(np.array([0, 1, 3, 3, 255]), ["a", "b", "b", "c", "d"]).tolist(),
                         [3, 3, 3, 3, 1])
        self.assertEqual(set(index_mentions("See Figs. 2–4 for details.")), {"2", "3", "4"})

    @patch("train._phash", return_value=("crop.png", 0))
    def test_renumbered_crops(self, _):
        roster = pd.DataFrame({"paper_id": ["id"], "figure_id": ["id_fig01"]})
        original = pd.DataFrame([dict(width=100, height=101, phash="0", caption="original", in_text_mentions=[])],
                                index=["id_fig01"])
        row = dict(paper_id="id", figure_id="id_fig02", image_path="crop.png", width=100,
                   height=101, docling_label=None, page=1)
        found = match_crops(roster, pd.DataFrame([row]), original)
        self.assertEqual(found.caption.tolist(), ["original"])
        self.assertEqual(found.figure_id.tolist(), ["id_fig01"])
        with self.assertRaises(ValueError):
            match_crops(roster, pd.DataFrame([row, dict(row, figure_id="id_fig03")]), original)


@unittest.skipUnless((ROOT / "models").exists(), "Release bundle not installed")
class Release(unittest.TestCase):
    def test_fitted_head(self):
        verify_artifacts(ROOT / "models")
        settings = json.loads((ROOT / "models/fitted.json").read_text())
        if "data_sha256" in settings["modality_head"]:
            self.assertEqual(settings["modality_head"]["data_sha256"],
                             hashlib.sha256(archived("training_set_v2.parquet")).hexdigest())
        head = CategoryHead(load_head(ROOT / "models/modality_head.joblib"))
        scores = head.probabilities(np.zeros((2, 1536), dtype=np.float32))
        self.assertEqual(scores.shape, (2, len(CATEGORIES)))
        self.assertTrue(np.isfinite(scores).all())
        self.assertEqual(head.threshold, 0.5)
