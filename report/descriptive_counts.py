"""Recompute the descriptive and error-analysis counts quoted in the report text (Sections II-C and IV-D).

  python report/descriptive_counts.py
  python report/descriptive_counts.py --downloads /path/to/downloads   # also recount the corpus publications

Reads only the dataset and the prediction files written by finetune.py (data/models/predictions_<split>.parquet);
scores with intervals come from the metrics/ folder instead. The unique corpus publications of Section II-A
(a publication listed by two labs counts once) are counted from the download folder, <lab>/<publication id>/meta.json
and <lab>/<publication id>/docling/figures.json, and saved to datasets/corpus_publication_counts.json; without
--downloads that file is read instead.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from categories.head import CATEGORIES                     # noqa: E402
from common import ROOT, TECHNIQUE_COLUMNS, load_split  # noqa: E402

NAMES = dict(zip(TECHNIQUE_COLUMNS, CATEGORIES))


COUNTS = ROOT / "datasets" / "corpus_publication_counts.json"


def corpus(downloads):
    if downloads is not None:
        listed = {path.parent.name for path in downloads.glob("*/*/meta.json")}
        converted = {path.parent.parent.name for path in downloads.glob("*/*/docling/figures.json")}
        with_pdf = {path.parent.name for path in downloads.glob("*/*/*.pdf")}
        labs = {path.parent.parent.name for path in downloads.glob("*/*/meta.json")}
        COUNTS.write_text(json.dumps({"lab_folders": len(labs), "unique_publications_listed": len(listed), "unique_publications_with_pdf": len(with_pdf),
                                      "unique_publications_converted": len(converted)}, indent=2) + "\n")
    counts = json.loads(COUNTS.read_text())
    print(f"Corpus: {counts['unique_publications_listed']} unique publications listed in {counts['lab_folders']} lab "
          f"folders, {counts['unique_publications_with_pdf']} with a PDF, {counts['unique_publications_converted']} "
          f"converted by Docling")


def predictions(split):
    return pd.read_parquet(ROOT / "data" / "models" / f"predictions_{split}.parquet").set_index("figure_id")


def exploratory():
    detection = pd.concat([load_split(split)[0] for split in ("train", "val", "test")], ignore_index=True)
    scientific = detection[detection.is_scientific.astype(bool)]
    print(f"Figures {len(detection)}, scientific {len(scientific)}; Docling calls {(scientific.docling_label == 'photograph').sum()} "
          f"of them photographs and {(scientific.docling_label == 'line_chart').sum()} line charts")
    share = detection.groupby("unit").is_scientific.agg(["mean", "size"])
    share = share[share["size"] >= 50]["mean"]
    print(f"Scientific share in labs with at least 50 figures: {share.min():.1%} ({share.idxmin()}) to "
          f"{share.max():.1%} ({share.idxmax()}), {len(share)} labs")
    no_text = detection.caption.fillna("").str.strip().eq("") & detection.in_text_mentions.map(lambda m: m is None or len(m) == 0)
    print(f"No caption and no mention: {no_text.sum()} of {len(detection)} (1 in {len(detection) / no_text.sum():.1f})")
    _, techniques = load_split("test")
    count = techniques[TECHNIQUE_COLUMNS].sum(axis=1)
    print(f"Test scientific figures with one technique {int((count == 1).sum())}, several {int((count > 1).sum())}")


def errors():
    detection, techniques = load_split("test")
    saved = predictions("test")
    truth = techniques.set_index("figure_id")
    chosen = saved.loc[truth.index, "fine_tuned_techniques"].map(set)
    optical, fluorescence = truth.optical_imaging.astype(bool), truth.fluorescence_imaging.astype(bool)
    missed = optical & ~chosen.map(lambda c: "optical imaging" in c)
    print(f"Optical test figures {optical.sum()}, missed {missed.sum()}: abstained {(missed & chosen.map(len).eq(0)).sum()}, "
          f"answered fluorescence {(missed & chosen.map(lambda c: 'fluorescence imaging' in c)).sum()} "
          f"(truly fluorescence too: {(missed & fluorescence & chosen.map(lambda c: 'fluorescence imaging' in c)).sum()})")
    false_optical = ~optical & chosen.map(lambda c: "optical imaging" in c)
    print(f"False optical labels {false_optical.sum()}, on fluorescence figures {(false_optical & fluorescence).sum()}")
    for split in ("test", "val"):
        frame = load_split(split)[0].set_index("figure_id")
        found = predictions(split).loc[frame.index, "fine_tuned_scientific"].astype(bool)
        positive, mixed = frame.is_scientific.astype(bool), frame.is_mixed.astype(bool)
        print(f"{split}: missed scientific {int((positive & ~found).sum())}, of which mixed {int((positive & ~found & mixed).sum())}; "
              f"recall image-only {found[positive & ~mixed].mean():.3f} ({int((positive & ~mixed).sum())} figures), "
              f"mixed {found[positive & mixed].mean():.3f} ({int((positive & mixed).sum())})")
    _, rare = load_split("rare_test")
    saved = predictions("rare_test").loc[rare.figure_id]
    diffraction = rare.diffraction_patterns.astype(bool).to_numpy()
    for name in ("frozen", "fine_tuned"):
        sets = saved[f"{name}_techniques"].map(set).to_numpy()
        print(f"Rare set, {name}: abstains on {sum(len(s) == 0 for s in sets)}, misses "
              f"{sum('diffraction patterns' not in s for s in sets[diffraction])} of {diffraction.sum()} diffraction figures")


def labeller_reference():
    """Appendix C: agreement between the two blind language-model labellers (Haiku against Opus) on the test split."""
    from common import f1, micro_f1
    detection, techniques = load_split("test")
    opus, haiku = detection.opus_is_scientific.astype(bool).to_numpy(), detection.haiku_is_scientific.astype(bool).to_numpy()
    opus_tags = techniques[[f"opus_{c}" for c in TECHNIQUE_COLUMNS]].fillna(False).to_numpy(dtype=bool)
    haiku_tags = techniques[[f"haiku_{c}" for c in TECHNIQUE_COLUMNS]].fillna(False).to_numpy(dtype=bool)
    print(f"Haiku against Opus on test: detection F1 {f1(opus, haiku):.3f}, technique micro-F1 "
          f"{micro_f1(opus_tags, haiku_tags):.3f}")


def dashboard_errors():
    """Ethics section: the dashboard model (fine-tuned + BGE), end to end on the test split."""
    detection, techniques = load_split("test")
    saved = predictions("test")
    truth = detection.set_index("figure_id")
    tags = techniques.set_index("figure_id")
    model = "fine_tuned+bge"
    found = saved.loc[truth.index, f"{model}_scientific"].astype(bool)
    positive, mixed = truth.is_scientific.astype(bool), truth.is_mixed.astype(bool)
    print(f"Dashboard model on test: {found.sum()} figures detected, {int((found & ~positive).sum())} not scientific "
          f"({(found & ~positive).sum() / found.sum():.1%}); recall image-only {found[positive & ~mixed].mean():.3f}, "
          f"mixed {found[positive & mixed].mean():.3f}")
    true_sets = {figure: {NAMES[c] for c in TECHNIQUE_COLUMNS if bool(tags.loc[figure, c])} for figure in tags.index}
    assigned = wrong = 0
    for figure in truth.index[found]:
        chosen = set(saved.loc[figure, f"{model}_techniques"])
        assigned += len(chosen)
        wrong += len(chosen - true_sets.get(figure, set()))
    print(f"Behind the detector: {assigned} techniques assigned, {wrong} wrong (precision {1 - wrong / assigned:.3f})")
    optical = tags.optical_imaging.astype(bool)
    recognised = [figure for figure in tags.index[optical] if found[figure]
                  and "optical imaging" in set(saved.loc[figure, f"{model}_techniques"])]
    print(f"Optical test figures {optical.sum()}, detected and labelled optical {len(recognised)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--downloads", type=Path, help="Folder of the downloaded corpus (<lab>/<publication id>/)")
    args = parser.parse_args()
    corpus(args.downloads)
    exploratory()
    errors()
    dashboard_errors()
    labeller_reference()


if __name__ == "__main__":
    main()
