"""Frozen-encoder baselines on our dataset: fit on train, score on a held-out split.

Every encoder is frozen. A logistic regression is fitted on its pooled features, with the protocol of
`train.py compare`:
  - scientific or not: standardized logistic regression; C from (0.01, 0.03, 0.1) by out-of-fold ROC AUC and the
    cutoff by out-of-fold F1, over five stratified paper-grouped folds of train (seed 0);
  - 16 techniques: balanced one-vs-rest logistic regression, C = 0.01, threshold 0.5, fitted on the scientific
    train figures and scored on the scientific held-out figures, without the detector in front.

Rows: `resnet50`, `dinov2` and `siglip2` use the image only; `bge` uses the caption and in-text mentions only;
`siglip2+bge` concatenates the two frozen vectors.

  python src/baselines.py
  python src/baselines.py --backbones bge siglip2+bge

Figure images are read from `downloads/` in this folder unless `--images` names another root.
`--split test` is for the single final evaluation.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from categories.head import CATEGORIES, CategoryHead
from methods.siglip2 import fit_baseline, predict
from train import category_model
from common import (
    FEATURE_CACHE, INPUT_COLUMNS, ROOT, TECHNIQUE_COLUMNS, check_paper_disjoint, detection_report, frozen_features,
    load_split, stack, summary_line, technique_report,
)

IMAGE_ENCODERS = ["resnet50", "dinov2", "siglip2"]
OTHER_ROWS = ["resnet18", "bge", "siglip2+bge"]


def majority_row(train_tags, held_scientific, held_tags, detection_papers, technique_papers):
    """Predict "not scientific" for every figure, and the most frequent train technique for every positive."""
    nothing = np.zeros(len(held_scientific), dtype=bool)
    frequent = int(train_tags.sum(axis=0).argmax())
    always = np.zeros_like(held_tags)
    always[:, frequent] = True
    return {
        "scientific": detection_report(detection_papers, held_scientific, nothing.astype(float), nothing),
        "most_frequent_category": CATEGORIES[frequent],
        "categories_on_known_positives": technique_report(technique_papers, held_tags, always),
    }


def encoder_row(train_x, train_scientific, train_papers, held_x, held_scientific, detection_papers,
                technique_train_x, train_tags, technique_held_x, held_tags, technique_papers):
    """Fit both logistic-regression heads on frozen features and score the held-out split."""
    detector = fit_baseline(train_x, train_scientific, train_papers)
    scores, predicted = predict(detector, held_x)

    head = CategoryHead(category_model(technique_train_x, train_tags, c=0.01, dropout=0, tau=0.5))
    chosen = head.probabilities(technique_held_x) >= head.threshold
    # An all-zero vector means the text-only model has no input at all, so it abstains.
    chosen[~technique_held_x.any(axis=1)] = False

    return {
        "C": detector["C"], "threshold": detector["threshold"], "out_of_fold": detector["out_of_fold"],
        "scientific": detection_report(detection_papers, held_scientific, scores, predicted),
        "categories_on_known_positives": technique_report(technique_papers, held_tags, chosen),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--images", type=Path, default=ROOT, help="Folder that the dataset's image_path values are relative to")
    parser.add_argument("--offline", action="store_true", help="Use only cached public encoder weights")
    parser.add_argument("--split", choices=["val", "test", "rare_test"], default="val")
    parser.add_argument("--backbones", nargs="+", default=IMAGE_ENCODERS, choices=[*IMAGE_ENCODERS, *OTHER_ROWS])
    parser.add_argument("--device", choices=["cpu", "cuda", "mps"])
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--cache", type=Path, default=FEATURE_CACHE)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    out = args.out or ROOT / "metrics" / "baselines" / f"{args.split}.json"

    detection_train, technique_train = load_split("train")
    detection_held, technique_held = load_split(args.split)
    check_paper_disjoint([detection_train, technique_train], [detection_held, technique_held])
    figures = pd.concat([frame[INPUT_COLUMNS] for frame in (detection_train, detection_held, technique_train, technique_held)])
    figures = figures.drop_duplicates("figure_id")

    train_scientific = detection_train.is_scientific.to_numpy(dtype=bool)
    held_scientific = detection_held.is_scientific.to_numpy(dtype=bool)
    train_tags = technique_train[TECHNIQUE_COLUMNS].to_numpy(dtype=bool)
    held_tags = technique_held[TECHNIQUE_COLUMNS].to_numpy(dtype=bool)
    detection_papers = detection_held.paper_id.to_numpy()
    technique_papers = technique_held.paper_id.to_numpy()

    results = {
        "dataset": "datasets", "evaluation": args.split,
        "detection_data": {"train_figures": len(detection_train), "train_scientific": int(train_scientific.sum()),
                           "held_out_figures": len(detection_held), "held_out_scientific": int(held_scientific.sum()),
                           "held_out_papers": int(detection_held.paper_id.nunique())},
        "technique_data": {"train_figures": len(technique_train), "held_out_figures": len(technique_held),
                           "held_out_without_text": int((~stack(frozen_features("bge", figures, args.images, args.device,
                                                                                 args.batch_size, args.cache, args.offline),
                                                                 technique_held).any(axis=1)).sum()),
                           "held_out_support": dict(zip(CATEGORIES, map(int, held_tags.sum(axis=0))))},
        "majority": majority_row(train_tags, held_scientific, held_tags, detection_papers, technique_papers),
    }
    if out.exists():  # keep rows from earlier runs of other encoders
        earlier = json.loads(out.read_text())
        results.update({name: row for name, row in earlier.items() if name in [*IMAGE_ENCODERS, *OTHER_ROWS]})

    for name in args.backbones:
        table = frozen_features(name, figures, args.images, args.device, args.batch_size, args.cache, args.offline)
        results[name] = encoder_row(
            stack(table, detection_train), train_scientific, detection_train.paper_id.to_numpy(),
            stack(table, detection_held), held_scientific, detection_papers,
            stack(table, technique_train), train_tags, stack(table, technique_held), held_tags, technique_papers,
        )
        print(summary_line(name, results[name]), flush=True)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(results, indent=2))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
