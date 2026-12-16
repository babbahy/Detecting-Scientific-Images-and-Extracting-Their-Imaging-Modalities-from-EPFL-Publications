"""Separate the two changes made for techniques: fine-tuning, and milder class weights.

The frozen SigLIP 2 baseline of baselines.py weighs each technique's positives by n-/n+ ("balanced", 2.5 to 83).
The fine-tuned model changed two things at once: it fine-tunes the last four blocks and uses the milder weight
w_k = clip(sqrt(n-/n+), 1, 5). This script scores the missing middle row: frozen SigLIP 2 features with the mild
weights, i.e. the logistic regressions that initialise the fine-tuned head (finetune.head_from_frozen_features),
fitted on all training figures. Its cutoff is chosen like the fine-tuned model's, by out-of-fold micro-F1 on the
training figures (without rare-technique top-up figures). Nothing is trained on the held-out splits.

  python ablation.py            # writes metrics/ablation/{val,test,rare_test}.json
  python ablation.py --folds    # detection ROC AUC of each fold model alone (metrics/ablation/single_folds.json)
  python ablation.py --wider-c     # frozen detectors of all three encoders with the best C of the wider grid (wider_c.json)
  python ablation.py --enrichment  # technique heads with and without the 110 rare-technique figures (enrichment.json)
  python ablation.py --rules    # baselines without learning: Docling's figure label, caption keywords (rules.json)
  python ablation.py --fitting  # train vs out-of-fold AUC along C, validation scores vs training size (fitting.json)
  python ablation.py --overlap  # held-out papers already in the earlier label set; test scores without them
                                   #   (metrics/ablation/overlap.json, from the saved predictions)
  python ablation.py --checks   # three checks on frozen features, no GPU (metrics/ablation/checks.json):
                                   #   a stricter cutoff instead of milder weights, a wider C grid for detection,
                                   #   and paired tests SigLIP 2 vs DINOv2 and fine-tuned vs frozen SigLIP 2 + BGE

Detection is not affected by the weights: its classifiers are unweighted, frozen and fine-tuned alike. But the
fine-tuned detector averages five fold models while the frozen baseline is one model; `--folds` scores each fold
model alone on the cached validation and test tokens, to separate fine-tuning from averaging.
"""
import argparse
from copy import deepcopy
import json

import numpy as np
import pandas as pd
from scipy.special import expit

from categories.head import CATEGORIES
from finetune import (FOLDS, Tuned, best_technique_cutoff, head_from_frozen_features, load_held_out,
                         load_training_set, logits_of, positive_weights, pretrained_suffix)
from common import (INPUT_COLUMNS, ROOT, TECHNIQUE_COLUMNS, exact_match, frozen_features, load_split, micro_f1,
                       micro_precision, paired_difference, stack, technique_report)

OUT = ROOT / "metrics" / "ablation"


def siglip2(frame):
    """Frozen SigLIP 2 vectors from the cache written by baselines.py."""
    return stack(frozen_features("siglip2", frame[INPUT_COLUMNS], ROOT, offline=True), frame)


def logits(head, x):
    weight, bias = head
    return x @ weight.T + bias


def fit_mild_frozen(train, frozen_x):
    """Mild-weight logistic regressions on all training figures, and a cutoff chosen out of fold."""
    tags = train.tags.astype(np.float32)
    out_of_fold = np.empty(tags.shape)
    for fold in range(FOLDS):
        fit_rows, held = train.tag_folds != fold, train.tag_folds == fold
        head = head_from_frozen_features(frozen_x[fit_rows], tags[fit_rows], positive_weights(tags[fit_rows]))
        out_of_fold[held] = logits(head, frozen_x[held])
    cutoff = best_technique_cutoff(train.tags[train.sampled], expit(out_of_fold[train.sampled]))
    return head_from_frozen_features(frozen_x, tags, positive_weights(tags)), cutoff


def saved_choices(split, name, figures):
    """Technique decisions of a model scored by finetune.py, as a boolean matrix in the order of `figures`."""
    saved = pd.read_parquet(ROOT / "data" / "models" / f"predictions_{split}.parquet").set_index("figure_id")
    sets = saved.loc[figures, f"{name}_techniques"]
    return np.array([[category in set(chosen) for category in CATEGORIES] for chosen in sets])


def single_folds():
    """ROC AUC of each fine-tuned detection fold model alone, from the token caches written by finetune.py."""
    import torch
    from methods.current import get_device
    from common import roc_auc
    device, work = get_device(), ROOT / "data" / "models"
    suffix = pretrained_suffix(offline=True)
    results = {}
    for split in ("val", "test"):
        held = load_held_out(split)
        ids = json.loads((work / f"tokens_{split}.ids.json").read_text())
        assert ids == held.detection.figure_id.tolist()
        tokens, rows = np.load(work / f"tokens_{split}.npy", mmap_mode="r"), np.arange(len(ids))
        aucs, total = [], 0
        for fold in range(FOLDS):
            member = Tuned(deepcopy(suffix).float(), 1)
            member.load_state_dict(torch.load(work / f"scientific_fold{fold}.pt", map_location="cpu", weights_only=True))
            logit = logits_of(member.float().to(device).eval(), tokens, rows, device, 16)[:, 0]
            aucs.append(roc_auc(held.scientific, logit))
            total = total + logit
        results[split] = {"single_fold_roc_auc": aucs, "five_model_roc_auc": roc_auc(held.scientific, total / FOLDS)}
        print(f"{split}: single folds {min(aucs):.3f}-{max(aucs):.3f} (mean {np.mean(aucs):.3f}); "
              f"five-model average {results[split]['five_model_roc_auc']:.3f}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "single_folds.json").write_text(json.dumps(results, indent=2))


def frozen(name, frame):
    return stack(frozen_features(name, frame[INPUT_COLUMNS], ROOT, offline=True), frame)


def interval(values):
    return {"difference": values["difference"], "interval_95": values["interval_95"]}


def checks():
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedGroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from categories.head import CategoryHead
    from methods.siglip2 import fit_baseline, predict
    from train import category_model
    from common import detection_report, f1, roc_auc
    results = {}
    train = load_training_set()

    # 1. Balanced weights with a cutoff chosen out of fold, instead of the fixed 0.5.
    x = frozen("siglip2", train.techniques)
    out_of_fold = np.empty(train.tags.shape)
    for fold in range(FOLDS):
        fit_rows, held_rows = train.tag_folds != fold, train.tag_folds == fold
        head = CategoryHead(category_model(x[fit_rows], train.tags[fit_rows], c=0.01, dropout=0, tau=0.5))
        out_of_fold[held_rows] = head.probabilities(x[held_rows])
    cutoffs = (0.5, 0.6, 0.7, 0.8, 0.9)
    cutoff = max(cutoffs, key=lambda c: micro_f1(train.tags[train.sampled], out_of_fold[train.sampled] >= c))
    head = CategoryHead(category_model(x, train.tags, c=0.01, dropout=0, tau=0.5))
    results["balanced_tuned_cutoff"] = {"cutoff": cutoff, "out_of_fold_micro_f1": {
        str(c): float(micro_f1(train.tags[train.sampled], out_of_fold[train.sampled] >= c)) for c in cutoffs}}
    for split in ("val", "test", "rare_test"):
        held = load_held_out(split)
        chosen = head.probabilities(frozen("siglip2", held.techniques)) >= cutoff
        report = technique_report(held.techniques.paper_id.to_numpy(), held.tags, chosen)
        results["balanced_tuned_cutoff"][split] = {k: report[k] for k in
            ("micro_f1", "macro_f1", "micro_precision", "micro_recall", "accuracy", "false_positives", "unknown")}
    print("balanced weights, cutoff chosen out of fold:", json.dumps(results["balanced_tuned_cutoff"])[:600])

    # 2. Detection C grid extended below 0.01 (out-of-fold ROC AUC on train only; nothing held out is scored).
    detection = train.detection
    scientific = detection.is_scientific.to_numpy(dtype=bool)
    folds = list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0)
                 .split(scientific, scientific, detection.paper_id.to_numpy()))
    results["c_grid"] = {}
    for name in ("resnet50", "dinov2", "siglip2"):
        features = frozen(name, detection)
        results["c_grid"][name] = {}
        for c in (0.0003, 0.001, 0.003, 0.01, 0.03, 0.1):
            scores = np.empty(len(scientific))
            for fit_rows, held_rows in folds:
                model = make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=3000)).fit(features[fit_rows], scientific[fit_rows])
                scores[held_rows] = model.predict_proba(features[held_rows])[:, 1]
            results["c_grid"][name][str(c)] = float(roc_auc_score(scientific, scores))
        print("C grid", name, results["c_grid"][name])

    # 2b. Frozen SigLIP 2 detector refitted with the best C of the wider grid, against the fine-tuned detector.
    from train import best_f1_threshold
    features = frozen("siglip2", detection)
    best_c = max(results["c_grid"]["siglip2"], key=results["c_grid"]["siglip2"].get)
    scores = np.empty(len(scientific))
    for fit_rows, held_rows in folds:
        model = make_pipeline(StandardScaler(), LogisticRegression(C=float(best_c), max_iter=3000)).fit(features[fit_rows], scientific[fit_rows])
        scores[held_rows] = model.predict_proba(features[held_rows])[:, 1]
    threshold = best_f1_threshold(scientific, scores)
    model = make_pipeline(StandardScaler(), LogisticRegression(C=float(best_c), max_iter=3000)).fit(features, scientific)
    results["siglip2_wider_c"] = {"C": float(best_c), "threshold": float(threshold)}
    for split in ("val", "test"):
        held = load_held_out(split)
        papers = held.detection.paper_id.to_numpy()
        frozen_scores = model.predict_proba(frozen("siglip2", held.detection))[:, 1]
        saved = pd.read_parquet(ROOT / "data" / "models" / f"predictions_{split}.parquet").set_index("figure_id").loc[held.detection.figure_id]
        tuned_scores, tuned_decisions = saved["fine_tuned_score"].to_numpy(), saved["fine_tuned_scientific"].to_numpy(dtype=bool)
        report = detection_report(papers, held.scientific, frozen_scores, frozen_scores >= threshold)
        results["siglip2_wider_c"][split] = {
            "f1": float(f1(held.scientific, frozen_scores >= threshold)), "roc_auc": roc_auc(held.scientific, frozen_scores),
            "accuracy": report["accuracy"], "precision": report["precision"], "recall": report["recall"],
            "fine_tuned_minus_this": {
                "scientific_f1": interval(paired_difference(papers, lambda r: f1(held.scientific[r], frozen_scores[r] >= threshold),
                                                            lambda r: f1(held.scientific[r], tuned_decisions[r]))),
                "scientific_roc_auc": interval(paired_difference(papers, lambda r: roc_auc(held.scientific[r], frozen_scores[r]),
                                                                 lambda r: roc_auc(held.scientific[r], tuned_scores[r]))),
            },
        }
    print("siglip2 with wider C grid:", json.dumps(results["siglip2_wider_c"]))

    # 3. Paired tests: frozen SigLIP 2 vs frozen DINOv2; fine-tuned vs frozen SigLIP 2 + BGE (techniques).
    results["paired"] = {}
    detectors = {name: fit_baseline(frozen(name, detection), scientific, detection.paper_id.to_numpy())
                 for name in ("dinov2", "siglip2")}
    heads = {name: CategoryHead(category_model(frozen(name, load_split("train")[1]), load_split("train")[1][TECHNIQUE_COLUMNS].to_numpy(dtype=bool),
                                               c=0.01, dropout=0, tau=0.5)) for name in ("dinov2", "siglip2", "siglip2+bge")}
    for split in ("val", "test"):
        held = load_held_out(split)
        det_papers, tech_papers = held.detection.paper_id.to_numpy(), held.techniques.paper_id.to_numpy()
        det = {name: predict(model, frozen(name, held.detection)) for name, model in detectors.items()}
        tech = {name: head.probabilities(frozen(name, held.techniques)) >= head.threshold for name, head in heads.items()}
        tech["fine_tuned"] = saved_choices(split, "fine_tuned", held.techniques.figure_id)

        def det_f1(name):
            return lambda r: f1(held.scientific[r], det[name][1][r])

        def det_auc(name):
            return lambda r: roc_auc(held.scientific[r], det[name][0][r])

        def tech_metric(name, metric):
            return lambda r: metric(held.tags[r], tech[name][r])

        results["paired"][split] = {
            "siglip2 minus dinov2": {
                "scientific_f1": interval(paired_difference(det_papers, det_f1("dinov2"), det_f1("siglip2"))),
                "scientific_roc_auc": interval(paired_difference(det_papers, det_auc("dinov2"), det_auc("siglip2"))),
                "technique_micro_f1": interval(paired_difference(tech_papers, tech_metric("dinov2", micro_f1), tech_metric("siglip2", micro_f1))),
            },
            "fine_tuned minus siglip2+bge": {
                metric.__name__: interval(paired_difference(tech_papers, tech_metric("siglip2+bge", metric), tech_metric("fine_tuned", metric)))
                for metric in (micro_f1, micro_precision, exact_match)
            },
        }
        print(split, json.dumps(results["paired"][split]))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "checks.json").write_text(json.dumps(results, indent=2))


def earlier_papers():
    """Papers of the earlier label set (labeled_data/labels.zip and benchmark.parquet), on which the fine-tuning
    settings were chosen, by the earlier split they were in."""
    import io
    import zipfile
    sets = {}
    with zipfile.ZipFile(ROOT / "labeled_data" / "labels.zip") as archive:
        for name, member in [("training", "training_set_v2.parquet"), ("validation", "validation_set_v2.parquet"),
                             ("testing", "testing_set_v2.parquet")]:
            sets[name] = set(pd.read_parquet(io.BytesIO(archive.read(member))).paper_id)
    sets["benchmark"] = set(pd.read_parquet(ROOT / "labeled_data" / "benchmark.parquet").paper_id)
    return sets


def overlap():
    """How many held-out papers were in the earlier label set, and the test scores on the other papers only."""
    from common import detection_report, f1, roc_auc
    sets = earlier_papers()
    seen = set().union(*sets.values())
    results = {}
    for split in ("val", "test"):
        held = load_held_out(split)
        papers = set(held.detection.paper_id)
        results[split] = {"papers": len(papers), "figures": len(held.detection),
                          "in_earlier_set": {name: len(papers & ids) for name, ids in sets.items()},
                          "papers_in_any": len(papers & seen),
                          "figures_in_any": int(held.detection.paper_id.isin(seen).sum())}
    held = load_held_out("test")
    keep = ~held.detection.paper_id.isin(seen).to_numpy()
    keep_tags = ~held.techniques.paper_id.isin(seen).to_numpy()
    saved = pd.read_parquet(ROOT / "data" / "models" / "predictions_test.parquet").set_index("figure_id")
    detection, techniques = saved.loc[held.detection.figure_id], saved.loc[held.techniques.figure_id]
    truth, tags = held.scientific[keep], held.tags[keep_tags]
    papers, tag_papers = held.detection.paper_id.to_numpy()[keep], held.techniques.paper_id.to_numpy()[keep_tags]
    chosen = {name: np.array([[CATEGORIES[k] in set(row) for k in range(len(CATEGORIES))]
                              for row in techniques[f"{name}_techniques"]])[keep_tags]
              for name in ("frozen", "fine_tuned", "fine_tuned+bge")}
    clean = {"papers": int(len(set(papers))), "figures": int(keep.sum()), "scientific": int(truth.sum())}
    for name in ("frozen", "fine_tuned", "fine_tuned+bge"):
        scores = detection[f"{name}_score"].to_numpy()[keep]
        decided = detection[f"{name}_scientific"].to_numpy(dtype=bool)[keep]
        tech = technique_report(tag_papers, tags, chosen[name])
        clean[name] = {"scientific_f1": float(f1(truth, decided)), "scientific_roc_auc": roc_auc(truth, scores),
                       "technique_micro_f1": tech["micro_f1"], "technique_precision": tech["micro_precision"],
                       "false_labels": tech["false_positives"]}
    before = detection["frozen_score"].to_numpy()[keep], detection["frozen_scientific"].to_numpy(dtype=bool)[keep]
    after = detection["fine_tuned_score"].to_numpy()[keep], detection["fine_tuned_scientific"].to_numpy(dtype=bool)[keep]
    clean["fine_tuned minus frozen"] = {
        "scientific_f1": interval(paired_difference(papers, lambda r: f1(truth[r], before[1][r]), lambda r: f1(truth[r], after[1][r]))),
        "scientific_roc_auc": interval(paired_difference(papers, lambda r: roc_auc(truth[r], before[0][r]),
                                                         lambda r: roc_auc(truth[r], after[0][r]))),
        "technique_micro_f1": interval(paired_difference(tag_papers, lambda r: micro_f1(tags[r], chosen["frozen"][r]),
                                                         lambda r: micro_f1(tags[r], chosen["fine_tuned"][r]))),
        "technique_precision": interval(paired_difference(tag_papers, lambda r: micro_precision(tags[r], chosen["frozen"][r]),
                                                          lambda r: micro_precision(tags[r], chosen["fine_tuned"][r]))),
    }
    results["test_without_earlier_papers"] = clean
    print(json.dumps(results, indent=1))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "overlap.json").write_text(json.dumps(results, indent=2))


def fitting():
    """Over- or underfitting of the frozen SigLIP 2 classifiers, from cached features only (no GPU):
    training against out-of-fold ROC AUC along the C grid, and validation scores against the share of training papers."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedGroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from categories.head import CategoryHead
    from train import category_model
    detection, techniques = load_split("train")
    x, y = frozen("siglip2", detection), detection.is_scientific.to_numpy(dtype=bool)
    groups = detection.paper_id.to_numpy()
    folds = list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0).split(x, y, groups))
    results = {"c_path": {}, "learning_curve": {}}
    for c in (0.0003, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3):
        inside, outside = [], np.empty(len(y))
        for fit_rows, held_rows in folds:
            model = make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=3000)).fit(x[fit_rows], y[fit_rows])
            inside.append(roc_auc_score(y[fit_rows], model.predict_proba(x[fit_rows])[:, 1]))
            outside[held_rows] = model.predict_proba(x[held_rows])[:, 1]
        results["c_path"][str(c)] = {"train_auc": float(np.mean(inside)), "out_of_fold_auc": float(roc_auc_score(y, outside))}
        print("C", c, results["c_path"][str(c)])
    val_detection, val_techniques = load_split("val")
    val_x, val_y = frozen("siglip2", val_detection), val_detection.is_scientific.to_numpy(dtype=bool)
    tag_x, tags = frozen("siglip2", techniques), techniques[TECHNIQUE_COLUMNS].to_numpy(dtype=bool)
    val_tag_x, val_tags = frozen("siglip2", val_techniques), val_techniques[TECHNIQUE_COLUMNS].to_numpy(dtype=bool)
    papers = np.random.default_rng(0).permutation(np.unique(groups))
    for share in (0.25, 0.5, 0.75, 1.0):
        chosen = set(papers[:int(round(share * len(papers)))])
        rows = np.isin(groups, list(chosen))
        tag_rows = techniques.paper_id.isin(chosen).to_numpy()
        model = make_pipeline(StandardScaler(), LogisticRegression(C=0.01, max_iter=3000)).fit(x[rows], y[rows])
        head = CategoryHead(category_model(tag_x[tag_rows], tags[tag_rows], c=0.01, dropout=0, tau=0.5))
        results["learning_curve"][str(share)] = {
            "train_figures": int(rows.sum()), "technique_train_figures": int(tag_rows.sum()),
            "train_auc": float(roc_auc_score(y[rows], model.predict_proba(x[rows])[:, 1])),
            "val_auc": float(roc_auc_score(val_y, model.predict_proba(val_x)[:, 1])),
            "train_micro_f1": float(micro_f1(tags[tag_rows], head.probabilities(tag_x[tag_rows]) >= 0.5)),
            "val_micro_f1": float(micro_f1(val_tags, head.probabilities(val_tag_x) >= 0.5)),
        }
        print("share", share, results["learning_curve"][str(share)])
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "fitting.json").write_text(json.dumps(results, indent=2))


# Caption keywords per technique, written from the labelling rubric's definitions (not tuned on any split).
KEYWORDS = {
    "fluorescence_imaging": r"fluoresc|confocal|\bdapi\b|\bgfp\b|immunostain|two-photon|light-sheet|\bfish\b",
    "optical_imaging": r"bright-?field|optical micro|light micro|phase[- ]contrast|\bdic\b|stereomicro|dark-?field",
    "electron_microscopy": r"\bsem\b|\btem\b|\bstem\b|electron micro|cryo-?em|\bfib\b|micrograph",
    "natural_images": r"photograph|\bphoto\b|camera image|picture of",
    "xray_imaging": r"x-ray|micro-?ct|\bct\b|tomogra|radiograph|synchrotron",
    "spectroscopic_imaging": r"raman|hyperspectral|spectroscopic imag|maldi|mass spectrometry imag|\beds\b|\bedx\b|\beels\b",
    "scanning_probe_microscopy": r"\bafm\b|atomic force|\bstm\b|scanning tunnel|scanning probe|\bkpfm\b|\bsnom\b",
    "magnetic_resonance_imaging": r"\bmri\b|\bfmri\b|magnetic resonance|t1-weighted|t2-weighted",
    "gel_blot_imaging": r"western blot|\bblot|\bgel\b|electrophoresis",
    "histology": r"histolog|h&e|hematoxylin|haematoxylin|immunohistochem|\bihc\b",
    "diffraction_patterns": r"diffraction|\bxrd\b|\bsaed\b|\bleed\b|\brheed\b|laue",
    "infrared_imaging": r"infrared|thermal (?:camera|imag)|thermograph|\bir camera",
    "signal_maps": r"spectrogram|\beeg\b|\becog\b|electrophysiolog|activity map",
    "remote_sensing": r"satellite|aerial|remote sensing|landsat|sentinel-|\buav\b|drone",
    "astronomy": r"telescope|galax|astronom|hubble|nebula",
    "depth_imaging": r"depth (?:map|imag|camera)|lidar|rgb-?d\b|kinect|time-of-flight",
}


def rules():
    """Baselines without learning: Docling's own figure label as a detector (the set of labels chosen on train for
    F1), and caption keywords for the techniques (figures without text abstain)."""
    import re
    from common import detection_report, f1
    detection, _ = load_split("train")
    truth = detection.is_scientific.to_numpy(dtype=bool)
    share = detection.groupby("docling_label").is_scientific.mean().sort_values(ascending=False)
    best = max(range(1, len(share) + 1), key=lambda k: f1(truth, detection.docling_label.isin(share.index[:k]).to_numpy()))
    labels = list(share.index[:best])
    results = {"docling_labels": labels}

    def text(frame):
        mentions = frame.in_text_mentions.map(lambda m: " ".join(m) if m is not None and len(m) else "")
        return (frame.caption.fillna("") + " " + mentions).str.lower()

    for split in ("val", "test"):
        held = load_held_out(split)
        decided = held.detection.docling_label.isin(labels).to_numpy()
        report = detection_report(held.detection.paper_id.to_numpy(), held.scientific, decided.astype(float), decided)
        words = text(held.techniques)
        chosen = np.column_stack([words.str.contains(KEYWORDS[c], regex=True).to_numpy() for c in TECHNIQUE_COLUMNS])
        tech = technique_report(held.techniques.paper_id.to_numpy(), held.tags, chosen)
        results[split] = {"docling": {k: report[k] for k in ("f1", "precision", "recall", "accuracy")},
                          "keywords": {k: tech[k] for k in ("micro_f1", "macro_f1", "micro_precision", "micro_recall",
                                                            "accuracy", "false_positives", "unknown")}}
        print(split, json.dumps(results[split]))
    print("Docling labels taken as scientific:", labels)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "rules.json").write_text(json.dumps(results, indent=2))


def wider_c():
    """Frozen detectors of all three encoders refitted with the best C of the wider grid (checks.json, c_grid)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedGroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from train import best_f1_threshold
    from common import detection_report, f1, roc_auc
    grid = json.loads((OUT / "checks.json").read_text())["c_grid"]
    detection = load_training_set().detection
    scientific = detection.is_scientific.to_numpy(dtype=bool)
    folds = list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0)
                 .split(scientific, scientific, detection.paper_id.to_numpy()))
    results = {}
    for name in ("resnet50", "dinov2", "siglip2"):
        features = frozen(name, detection)
        best_c = float(max(grid[name], key=grid[name].get))
        scores = np.empty(len(scientific))
        for fit_rows, held_rows in folds:
            model = make_pipeline(StandardScaler(), LogisticRegression(C=best_c, max_iter=3000)).fit(features[fit_rows], scientific[fit_rows])
            scores[held_rows] = model.predict_proba(features[held_rows])[:, 1]
        threshold = best_f1_threshold(scientific, scores)
        model = make_pipeline(StandardScaler(), LogisticRegression(C=best_c, max_iter=3000)).fit(features, scientific)
        results[name] = {"C": best_c, "threshold": float(threshold)}
        for split in ("val", "test"):
            held = load_held_out(split)
            held_scores = model.predict_proba(frozen(name, held.detection))[:, 1]
            report = detection_report(held.detection.paper_id.to_numpy(), held.scientific, held_scores, held_scores >= threshold)
            results[name][split] = {"f1": float(f1(held.scientific, held_scores >= threshold)),
                                    "roc_auc": roc_auc(held.scientific, held_scores), "accuracy": report["accuracy"],
                                    "precision": report["precision"], "recall": report["recall"]}
        print(name, json.dumps(results[name]))
    (OUT / "wider_c.json").write_text(json.dumps(results, indent=2))


def enrichment():
    """Frozen SigLIP 2 technique classifiers trained with and without the 110 added rare-technique figures."""
    from categories.head import CategoryHead
    from train import category_model
    from finetune import positive_weights
    _, techniques = load_split("train")
    results = {}
    for name, rows in [("with_enrichment", np.ones(len(techniques), dtype=bool)),
                       ("without_enrichment", (techniques.source != "enrichment").to_numpy())]:
        frame = techniques[rows]
        x, tags = frozen("siglip2", frame), frame[TECHNIQUE_COLUMNS].to_numpy(dtype=bool)
        balanced = CategoryHead(category_model(x, tags, c=0.01, dropout=0, tau=0.5))
        weights = positive_weights(tags)
        weight, bias = head_from_frozen_features(x, tags, weights)
        results[name] = {"train_figures": int(len(frame))}
        for split in ("val", "test", "rare_test"):
            held = load_held_out(split)
            held_x = frozen("siglip2", held.techniques)
            papers = held.techniques.paper_id.to_numpy()
            row = {}
            for head_name, chosen in [("balanced", balanced.probabilities(held_x) >= 0.5),
                                      ("mild_weights", expit(held_x @ weight.T + bias) >= 0.5)]:
                report = technique_report(papers, held.tags, chosen)
                row[head_name] = {k: report[k] for k in ("micro_f1", "macro_f1", "micro_precision", "micro_recall",
                                                         "false_positives", "unknown")}
            results[name][split] = row
        print(name, json.dumps(results[name]))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "enrichment.json").write_text(json.dumps(results, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--folds", action="store_true", help="Score each detection fold model alone")
    parser.add_argument("--checks", action="store_true", help="Cutoff, C-grid and paired checks on frozen features")
    parser.add_argument("--overlap", action="store_true", help="Held-out papers seen in the earlier label set")
    parser.add_argument("--wider-c", action="store_true", help="Frozen detectors of all encoders with the best C of the wider grid")
    parser.add_argument("--enrichment", action="store_true", help="Technique heads with and without the added figures")
    parser.add_argument("--rules", action="store_true", help="Baselines without learning (Docling label, keywords)")
    parser.add_argument("--fitting", action="store_true", help="Over/underfitting of the frozen classifiers (C path, learning curve)")
    args = parser.parse_args()
    if args.fitting:
        return fitting()
    if args.rules:
        return rules()
    if args.enrichment:
        return enrichment()
    if args.wider_c:
        return wider_c()
    if args.overlap:
        return overlap()
    if args.folds:
        return single_folds()
    if args.checks:
        return checks()
    train = load_training_set()
    frozen_x = siglip2(train.techniques)
    head, cutoff = fit_mild_frozen(train, frozen_x)
    print(f"Mild-weight frozen cutoff (out of fold): {cutoff}")
    OUT.mkdir(parents=True, exist_ok=True)
    for split in ("val", "test", "rare_test"):
        held = load_held_out(split)
        papers, truth = held.techniques.paper_id.to_numpy(), held.tags
        rows = {
            "frozen": saved_choices(split, "frozen", held.techniques.figure_id),
            "frozen_mild_weights": expit(logits(head, siglip2(held.techniques))) >= cutoff,
            "fine_tuned": saved_choices(split, "fine_tuned", held.techniques.figure_id),
        }
        results = {"evaluation": split, "cutoff": cutoff, "figures": len(truth)}
        for name, chosen in rows.items():
            results[name] = technique_report(papers, truth, chosen)
            report = results[name]
            print(f"{split} {name}: micro-F1 {report['micro_f1']:.3f} precision {report['micro_precision']:.3f} "
                  f"recall {report['micro_recall']:.3f} exact {report['accuracy']:.3f} "
                  f"false labels {report['false_positives']} abstained {report['unknown']}")

        def score(name, metric):
            return lambda r: metric(truth[r], rows[name][r])

        results["paired_differences"] = {
            f"{after} minus {before}": {metric.__name__: paired_difference(papers, score(before, metric), score(after, metric))
                                        for metric in (micro_f1, micro_precision, exact_match)}
            for before, after in (("frozen", "frozen_mild_weights"), ("frozen_mild_weights", "fine_tuned"))
        }
        for comparison, values in results["paired_differences"].items():
            print("  " + comparison + ": " + "; ".join(
                f"{metric} {v['difference']:+.3f} [{v['interval_95'][0]:+.3f}, {v['interval_95'][1]:+.3f}]"
                for metric, v in values.items()))
        (OUT / f"{split}.json").write_text(json.dumps(results, indent=2))
    print(f"Metrics in {OUT}")


if __name__ == "__main__":
    main()
