"""Shared pieces of the experiments: loading splits, cached frozen features and metrics.

Used by `baselines.py` (frozen encoders) and `finetune.py` (fine-tuned SigLIP 2).
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from categories.head import CATEGORIES, UNKNOWN
from methods.current import TextEncoder
from methods.siglip2 import encode
from train import binary_metrics, category_metrics

ROOT = Path(__file__).resolve().parents[1]   # the repository root (this file is in src/)
DATASET = ROOT / "datasets"
FEATURE_CACHE = ROOT / "data" / "baselines"
INPUT_COLUMNS = ["figure_id", "image_path", "caption", "in_text_mentions"]
# One boolean column per technique, in the order of categories.head.CATEGORIES.
TECHNIQUE_COLUMNS = [
    "fluorescence_imaging", "optical_imaging", "electron_microscopy", "natural_images", "xray_imaging",
    "spectroscopic_imaging", "scanning_probe_microscopy", "magnetic_resonance_imaging", "gel_blot_imaging",
    "histology", "diffraction_patterns", "infrared_imaging", "signal_maps", "remote_sensing", "astronomy",
    "depth_imaging",
]
assert len(TECHNIQUE_COLUMNS) == len(CATEGORIES)


# ---------------------------------------------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------------------------------------------

def load_split(split):
    """Return (all figures with `is_scientific`, scientific figures with the 16 technique columns).

    `rare_test` holds scientific figures only, so both frames are the same there.
    """
    techniques = pd.read_parquet(DATASET / "modality" / f"{split}.parquet").reset_index(drop=True)
    file = DATASET / "detection" / f"{split}.parquet"
    detection = pd.read_parquet(file).reset_index(drop=True) if file.exists() else techniques.copy()
    return detection, techniques


def check_paper_disjoint(train_frames, held_frames):
    train_papers = set().union(*(frame.paper_id for frame in train_frames))
    held_papers = set().union(*(frame.paper_id for frame in held_frames))
    if train_papers & held_papers:
        raise ValueError("A paper appears in both the training and the held-out split.")


def caption_text(row):
    """Caption followed by the sentences that cite the figure; empty when the figure has no text."""
    caption = row.caption.strip() if isinstance(row.caption, str) else ""
    mentions = [str(m) for m in row.in_text_mentions] if row.in_text_mentions is not None else []
    return " ".join([caption, *mentions]).strip()


# ---------------------------------------------------------------------------------------------------------------
# Frozen features
# ---------------------------------------------------------------------------------------------------------------

def frozen_features(name, frame, images, device=None, batch_size=16, cache=FEATURE_CACHE, offline=False):
    """Map figure_id to a frozen feature vector, encoding each figure once and caching it on disk.

    `name` is an image encoder (resnet50, dinov2, siglip2), `bge` for the caption text (a zero vector when the
    figure has no text), or several joined by `+` to concatenate their vectors. With `offline`, encoder weights
    must already be in the local caches; otherwise they are downloaded on first use.
    """
    if "+" in name:
        parts = [frozen_features(part, frame, images, device, batch_size, cache, offline) for part in name.split("+")]
        return {figure: np.concatenate([part[figure] for part in parts]) for figure in frame.figure_id}
    file = cache / f"{name}.npz"
    known = {}
    if file.exists():
        saved = np.load(file, allow_pickle=False)
        known = dict(zip(saved["ids"].tolist(), saved["x"]))
    todo = frame[~frame.figure_id.isin(known)]
    if len(todo):
        if name == "bge":
            encoder = TextEncoder(device, offline=offline)
            texts = [caption_text(row) for row in todo.itertuples()]
            new = np.concatenate([encoder.encode(texts[i:i + batch_size]) for i in range(0, len(texts), batch_size)])
        else:
            new = encode([str(images / path) for path in todo.image_path], offline, device, name, batch_size)
        known.update(zip(todo.figure_id.tolist(), new))
        cache.mkdir(parents=True, exist_ok=True)
        np.savez(file, ids=np.array(list(known)), x=np.stack(list(known.values())))
    return known


def stack(table, frame):
    """Feature matrix for the rows of `frame`, in order."""
    return np.stack([table[figure] for figure in frame.figure_id])


# ---------------------------------------------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------------------------------------------

def technique_sets(matrix):
    """Boolean matrix (figures x 16) to one set of technique names per figure."""
    return [{name for name, hit in zip(CATEGORIES, row) if hit} for row in matrix]


def f1(truth, predicted):
    return 2 * (truth & predicted).sum() / max(1, truth.sum() + predicted.sum())


def micro_f1(truth, chosen):
    """F1 over every (figure, technique) decision pooled together."""
    return f1(truth, chosen)


def macro_f1(truth, chosen):
    """Mean F1 over the techniques that occur in `truth`."""
    present = truth.any(axis=0)
    if not present.any():
        return None
    return float(np.mean([f1(truth[:, k], chosen[:, k]) for k in np.flatnonzero(present)]))


def micro_precision(truth, chosen):
    """Share of the assigned techniques that are correct."""
    return (truth & chosen).sum() / max(1, chosen.sum())


def roc_auc(truth, scores):
    """ROC AUC, or None when only one class is present."""
    return float(roc_auc_score(truth, scores)) if 0 < truth.sum() < len(truth) else None


def exact_match(truth, chosen):
    return float((truth == chosen).all(axis=1).mean())


def bootstrap_interval(papers, statistic, draws=1000):
    """95% percentile interval of `statistic(rows)` when whole papers are resampled with replacement."""
    groups = [np.flatnonzero(papers == paper) for paper in pd.unique(papers)]
    rng = np.random.default_rng(0)
    values = []
    for _ in range(draws):
        rows = np.concatenate([groups[i] for i in rng.integers(len(groups), size=len(groups))])
        value = statistic(rows)
        if value is not None:
            values.append(value)
    if not values:      # the statistic is undefined, for example ROC AUC with a single class
        return None
    return [float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))]


def paired_difference(papers, before, after):
    """`after - before` on all rows, with its interval over the same resampled papers.

    Resamples where either score is undefined are skipped; the result is None when it is undefined on all rows.
    """
    def difference(rows):
        first, second = before(rows), after(rows)
        return None if first is None or second is None else float(second - first)

    overall = difference(np.arange(len(papers)))
    return {"difference": overall, "interval_95": None if overall is None else bootstrap_interval(papers, difference)}


def detection_report(papers, truth, scores, predicted):
    """Scientific-or-not metrics with bootstrap intervals."""
    def auc(rows):
        return roc_auc(truth[rows], scores[rows])

    return {
        **binary_metrics(truth, scores, predicted),
        "interval_95": {
            "f1": bootstrap_interval(papers, lambda rows: f1(truth[rows], predicted[rows])),
            "accuracy": bootstrap_interval(papers, lambda rows: float((truth[rows] == predicted[rows]).mean())),
            "roc_auc": bootstrap_interval(papers, auc),
        },
    }


def technique_report(papers, truth, chosen):
    """Technique metrics with bootstrap intervals. A figure with no chosen technique counts as abstained."""
    guesses = [tags or {UNKNOWN} for tags in technique_sets(chosen)]
    return {
        **category_metrics(technique_sets(truth), guesses),
        "interval_95": {
            "micro_f1": bootstrap_interval(papers, lambda rows: micro_f1(truth[rows], chosen[rows])),
            "macro_f1": bootstrap_interval(papers, lambda rows: macro_f1(truth[rows], chosen[rows])),
        },
    }


def summary_line(name, report):
    s, c = report["scientific"], report["categories_on_known_positives"]
    auc = "n/a" if s["roc_auc"] is None else f"{s['roc_auc']:.3f}"
    return (f"{name}: scientific F1 {s['f1']:.3f} acc {s['accuracy']:.3f} AUC {auc} | "
            f"techniques micro-F1 {c['micro_f1']:.3f} macro-F1 {c['macro_f1']:.3f} exact {c['accuracy']:.3f}")
