"""Prepare archived splits, fit the final model, and evaluate held-out figures."""
from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from zipfile import ZipFile

import joblib
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
import torch

from categories.head import CATEGORIES, CategoryHead, UNKNOWN, targets, select, caption_evidence
from download_papers_infoscience_api import download
from methods.current import (
    Detector, Fold, Suffix, TextEncoder, artifact_hashes, calibrated_scores, caption_text,
    combine_evidence, encode_prefix, get_device, letterbox, load_head, to_tensor, load_vision, lr_score, verify_artifacts,
)
from run import (
    DATA, NON_BIO, ROOT, _phash, convert_papers, load_paper, paper_directories, workspace_build_lock, write_json, write_parquet,
)

LABELS = ROOT / "labeled_data/labels.zip"
BENCHMARK = LABELS.with_name("benchmark.parquet")
INPUT_COLUMNS = ["figure_id", "image_path", "caption", "in_text_mentions", "page", "docling_label"]
TARGETS = ["is_scientific_image", "is_mixed_figure"]
TRAINING = "training_set_v2"
VALIDATION = "validation_set_v2"
# Label versions share the same figures within each set.
SPLITS = {
    TRAINING: "training_set",
    VALIDATION: "validation_set",
    "validation_set_v1": "validation_set",
    "testing_set_v1": "testing_set",
    "testing_set_v2": "testing_set",
}
JUNK = r"logo|journal cover|cover of|cover with|watermark|accepted manuscript|graphical abstract|headshot|author portrait|author photo"


def archived(name):
    with ZipFile(LABELS) as bundle:
        return bundle.read(name)


def membership(split):
    table = pd.read_parquet(BytesIO(archived("split_membership.parquet")))
    return table.loc[table.split.eq(SPLITS[split]), ["figure_id", "paper_id", "unit"]]


def label_files(split):
    name = f"{split}.parquet"
    return LABELS.with_name(name), DATA / name


def read_labels(split, path):
    if path is not None:
        return pd.read_parquet(path)
    packaged, local = label_files(split)
    for candidate in (packaged, local):
        if candidate.is_file():
            return pd.read_parquet(candidate)
    try:
        content = archived(packaged.name)
    except KeyError:
        raise FileNotFoundError(f"Save {split} labels as {local} or supply their path with --labels.") from None
    return pd.read_parquet(BytesIO(content))


def check_ids(table, expected, name):
    if "figure_id" not in table or table.figure_id.isna().any() or not table.figure_id.is_unique:
        raise ValueError(f"{name} must have one row per figure_id.")
    got = set(table.figure_id)
    missing, extra = expected - got, got - expected
    if missing or extra:
        raise ValueError(f"{name} differs from the archived split ({len(missing)} missing, {len(extra)} extra).")


def match_crops(roster, extracted, original):
    """Docling numbering can drift. Match within each paper and reject uncertain substitutions."""
    matches = []
    groups = {paper: rows for paper, rows in extracted.groupby("paper_id")} if not extracted.empty else {}
    missing = []
    for paper, group in roster.groupby("paper_id"):
        candidates = {}
        if paper in groups:
            for row in groups[paper].itertuples():
                _, digest = _phash(row.image_path)
                if digest is not None:
                    candidates[row.figure_id] = (row, digest)
        for fid in group.figure_id:
            target = original.loc[fid]
            digest = int(target.phash, 16)
            # Prefer an unchanged ID. Only remap when there is one unambiguous visual match.
            nearby = [key for key, (row, h) in candidates.items()
                      if (h ^ digest).bit_count() <= 4 and abs(row.width - target.width) <= 3
                      and abs(row.height - target.height) <= 3]
            if fid not in nearby and len(nearby) != 1:
                missing.append(fid)
                continue
            row, _ = candidates.pop(fid if fid in nearby else nearby[0])
            matches.append({"figure_id": fid, "image_path": row.image_path, "page": row.page,
                            "docling_label": row.docling_label, "caption": target.caption,
                            "in_text_mentions": target.in_text_mentions})
    if missing:
        raise ValueError(f"{len(missing)} archived crops missing or ambiguous, including {missing[0]}. "
                         "Supply the original crops with --manifest.")
    return pd.DataFrame(matches)


def figure_inputs(roster, manifest, workers=3, download_mode=None):
    wanted = set(roster.figure_id)
    if manifest:
        if download_mode:
            raise ValueError("Choose either an original --manifest or --download to regenerate figures.")
        inputs = pd.read_parquet(manifest)
        if "figure_id" not in inputs:
            raise ValueError("The figure manifest needs a figure_id column.")
        inputs = inputs.loc[inputs.figure_id.isin(wanted)]
        if "image_path" not in inputs:
            raise ValueError("The figure manifest needs image_path.")
        expected = pd.read_parquet(BytesIO(archived("figures_manifest.parquet")),
                                   columns=["figure_id", "phash"]).set_index("figure_id").phash
        for row in inputs.itertuples():
            _, actual = _phash(row.image_path)
            if actual is None or (actual ^ int(expected.at[row.figure_id], 16)).bit_count() > 4:
                raise ValueError(f"Missing or mismatched crop for {row.figure_id}: {row.image_path}")
    else:
        paper_units = roster.drop_duplicates("paper_id").set_index("paper_id").unit.fillna("unassigned").to_dict()
        public_only = download_mode == "public"
        with workspace_build_lock():
            available = paper_directories(papers=paper_units, public_only=public_only)
            missing = paper_units.keys() - available.keys()
            if missing and download_mode:
                requested = {uid: paper_units[uid] for uid in sorted(missing)}
                available.update((path.name, path) for path in download(public_only=public_only, paper_units=requested))
                missing = paper_units.keys() - available.keys()
            if missing:
                raise ValueError(f"{len(missing)}/{len(paper_units)} papers are missing. Use --download with a token "
                                 "that can access them, or supply the original figure manifest and crops.")
            convert_papers(sorted(available.values()), workers)
            extracted = pd.DataFrame(row for folder in available.values()
                                     for row in load_paper(folder, folder.parent.name))
            original = pd.read_parquet(BytesIO(archived("figures_manifest.parquet"))).set_index("figure_id")
            inputs = match_crops(roster, extracted, original)
    check_ids(inputs, wanted, "Extracted figures")
    return inputs


def prepare(args):
    split = args.split
    source_paths = (LABELS, *label_files(split), args.labels, args.manifest)
    if args.out.resolve() in {path.resolve() for path in source_paths if path is not None}:
        raise ValueError("Choose a separate --out path to preserve the original inputs.")
    roster = membership(split)
    labels = read_labels(split, args.labels)
    check_ids(labels, set(roster.figure_id), "Labels")
    if "paper_id" in labels:
        ids = roster.set_index("figure_id").paper_id.reindex(labels.figure_id)
        if not np.array_equal(ids.to_numpy(), labels.paper_id.to_numpy()):
            raise ValueError("The label paper IDs disagree with the archived split.")
    if "unit" in labels:
        roster["unit"] = roster.unit.fillna(roster.figure_id.map(labels.set_index("figure_id").unit))
    for target in TARGETS:
        if target not in labels or not labels[target].isin([0, 1]).all():
            raise ValueError(f"Labels need a binary {target} column.")
    if labels.is_mixed_figure.gt(labels.is_scientific_image).any():
        raise ValueError("A mixed figure must be scientific.")
    if "modalities" not in labels or (split == TRAINING and "evidence_quote" not in labels):
        raise ValueError("Use the original modality annotations and, for training, teacher evidence quotes.")

    if not labels.modalities.map(pd.api.types.is_list_like).all():
        raise ValueError("Each figure needs a list of modality strings.")
    if (labels.is_scientific_image.eq(0) & labels.modalities.map(len).gt(0)).any():
        raise ValueError("Non-scientific figures cannot have modality targets.")
    inputs = figure_inputs(roster, args.manifest, args.workers, args.download)
    if not {"image_path", "caption", "in_text_mentions"} <= set(inputs):
        raise ValueError("The figure manifest must contain image_path, caption and in_text_mentions.")
    inputs = inputs.reindex(columns=INPUT_COLUMNS)
    columns = ["figure_id", *TARGETS, "modalities"]
    if split == TRAINING:
        columns.append("evidence_quote")
    # Left joins preserve the row order in the supplied original label file.
    prepared = labels[columns].merge(roster, on="figure_id", validate="one_to_one")
    prepared = prepared.merge(inputs, on="figure_id", validate="one_to_one")
    prepared["caption"] = prepared.caption.fillna("")
    prepared["in_text_mentions"] = prepared.in_text_mentions.map(lambda xs: list(xs) if pd.api.types.is_list_like(xs) else [])
    prepared["broad_categories"] = prepared.modalities.map(lambda xs: sorted(targets(xs)))
    prepared["split"] = split
    if split == TRAINING:
        folds = json.loads(archived("folds.json"))["folds"]
        prepared["fold"] = prepared.figure_id.map(folds)
        prepared["junk"] = (prepared.is_scientific_image.eq(0)
                            & prepared.evidence_quote.fillna("").str.contains(JUNK, case=False, regex=True))
    write_parquet(prepared, args.out)
    print(f"Prepared {len(prepared):,} figures from {prepared.paper_id.nunique():,} papers in {args.out}")


def training_arrays(frame, scratch, device, offline, batch_size):
    dtype = torch.float32 if device.type == "cpu" else torch.float16
    vision = load_vision(offline=offline, dtype=dtype)
    embedding = vision.embeddings.to(device)
    prefix = vision.encoder.layers[:23].to(device)
    frozen = Suffix(vision.encoder.layers[23:], vision.post_layernorm, vision.head).eval().to(device)
    text_encoder = TextEncoder(device, offline=offline)
    image_vectors, texts = [], []
    tokens = None
    rows = list(frame.itertuples(index=False))
    for start in range(0, len(rows), batch_size):
        batch = rows[start:start + batch_size]
        with torch.inference_mode():
            hidden = encode_prefix(batch, embedding, prefix, device, dtype)
            image_vectors.append(frozen(hidden).cpu().numpy())
            texts.append(text_encoder.encode([caption_text(row) for row in batch]))
        if tokens is None:
            # The 23 frozen blocks are shared across folds. Keep their outputs on disk.
            tokens = np.lib.format.open_memmap(scratch / "prefix.npy", mode="w+", dtype=np.float16,
                                               shape=(len(rows), *hidden.shape[1:]))
        tokens[start:start + len(batch)] = hidden.cpu().numpy()
        if not start or start + len(batch) == len(rows) or start % (20 * batch_size) == 0:
            print(f"Encoded {start + len(batch)}/{len(rows)} training figures", flush=True)
    tokens.flush()
    return tokens, np.concatenate(image_vectors), np.concatenate(texts), frozen.cpu()


def blank(features):
    values = features.copy()
    values[:, 1152:] = 0
    return values


def augment(features, labels, probability):
    selected = np.random.default_rng(99).random(len(features)) < probability
    return np.concatenate((features, blank(features[selected]))), np.concatenate((labels, labels[selected]))


def fit_lr(features, labels, c, dropout=0):
    if dropout:
        features, labels = augment(features, labels, dropout)
    scaler = StandardScaler().fit(features)
    model = LogisticRegression(C=c, max_iter=3000).fit(scaler.transform(features), labels)
    return SimpleNamespace(sc=scaler, m=model)


def train_fold(frozen, tokens, text, labels, train, validation, reference, fold, device, batch_size, out):
    torch.manual_seed(fold)
    random = np.random.default_rng(fold)
    member = Fold(deepcopy(frozen).float()).to(device)
    weights = reference.m.coef_ / reference.sc.scale_
    bias = reference.m.intercept_ - weights @ reference.sc.mean_
    with torch.no_grad():
        member.head.weight.copy_(torch.as_tensor(weights))
        member.head.bias.copy_(torch.as_tensor(bias))
    optimiser = torch.optim.AdamW([
        {"params": member.head.parameters(), "weight_decay": 0},
        {"params": member.suffix.parameters(), "weight_decay": 0.05},
    ])
    steps = (len(train) + batch_size - 1) // batch_size
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimiser, max_lr=[1e-3, 2e-5], total_steps=2 * steps, pct_start=0.1,
    )
    order = random.permutation(train)
    member.train()
    for i in range(0, len(order), batch_size):
        idx = order[i:i + batch_size]
        hidden = torch.as_tensor(tokens[idx], dtype=torch.float32, device=device)
        captions = torch.as_tensor(text[idx], device=device)
        keep = torch.as_tensor(random.random(len(idx)) >= 0.3, device=device)
        truth = torch.as_tensor(labels[idx], dtype=torch.float32, device=device)
        optimiser.zero_grad()
        logits = member(hidden, captions * keep[:, None])
        torch.nn.functional.binary_cross_entropy_with_logits(logits, truth).backward()
        optimiser.step()
        schedule.step()
    member.eval()
    # Archive and score the same half-precision suffix used in deployment.
    state = {name: value.detach().cpu().half() for name, value in member.state_dict().items()}
    torch.save(state, out / f"sci_fold{fold}.pt")
    member.load_state_dict(state, assign=True)
    dtype = next(frozen.parameters()).dtype
    member.suffix.to(device=device, dtype=dtype)
    member.head.float().to(device)
    present, masked = [], []
    with torch.inference_mode():
        for i in range(0, len(validation), batch_size):
            idx = validation[i:i + batch_size]
            visual = member.suffix(torch.as_tensor(tokens[idx], device=device, dtype=dtype))
            captions = torch.as_tensor(text[idx], device=device)
            present.append(member.head(torch.cat((visual, captions), dim=1)).flatten().cpu().numpy())
            masked.append(member.head(torch.cat((visual, torch.zeros_like(captions)), dim=1)).flatten().cpu().numpy())
    print(f"Trained fold {fold + 1}/5, scored {len(validation)} held-out figures", flush=True)
    return np.concatenate(present), np.concatenate(masked)


def best_f1_threshold(y, probabilities):
    thresholds = np.unique(np.round(probabilities, 6))
    predicted = probabilities[:, None] >= thresholds
    true_positives = (predicted & y.astype(bool)[:, None]).sum(axis=0)
    f1 = 2 * true_positives / np.maximum(predicted.sum(axis=0) + y.sum(), 1)
    return float(thresholds[f1.argmax()])


def class_scores(tp, fp, fn):
    tp, fp, fn = int(tp), int(fp), int(fn)
    return {
        "support": tp + fn, "true_positives": tp, "false_positives": fp, "false_negatives": fn,
        "precision": tp / max(1, tp + fp), "recall": tp / max(1, tp + fn),
        "f1": 2 * tp / max(1, 2 * tp + fp + fn),
    }


def binary_counts(tp, fp, fn, tn):
    positive = class_scores(tp, fp, fn)
    negative = class_scores(tn, fn, fp)
    n = int(tp + fp + fn + tn)
    accuracy = float(tp + tn) / n
    return {
        "n": n, "positives": positive["support"], "accuracy": accuracy, "micro_f1": accuracy,
        "macro_f1": (positive["f1"] + negative["f1"]) / 2,
        **{k: positive[k] for k in ("precision", "recall", "f1")},
        "per_class": {"negative": negative, "positive": positive},
    }


def binary_metrics(y, scores, predicted):
    y = np.asarray(y, dtype=bool)
    predicted = np.asarray(predicted, dtype=bool)
    if y.ndim != 1 or not y.size or y.shape != predicted.shape or y.shape != np.shape(scores):
        raise ValueError("Expected equally sized nonempty binary targets, scores and predictions.")
    both = y.any() and not y.all()
    return {
        **binary_counts((y & predicted).sum(), (~y & predicted).sum(), (y & ~predicted).sum(),
                        (~y & ~predicted).sum()),
        "roc_auc": float(roc_auc_score(y, scores)) if both else None,
        "average_precision": float(average_precision_score(y, scores)) if both else None,
    }


def category_metrics(truth, predicted):
    """Exact set accuracy. Unknown abstains and cannot earn a technique hit."""
    pairs = list(zip(truth, predicted, strict=True))
    if not pairs:
        raise ValueError("Expected at least one figure.")
    actual = np.array([[name in target for name in CATEGORIES] for target, _ in pairs])
    chosen = np.array([[name in labels for name in CATEGORIES] for _, labels in pairs])
    tp = (actual & chosen).sum(axis=0)
    fp = (~actual & chosen).sum(axis=0)
    fn = (actual & ~chosen).sum(axis=0)
    by_class = {name: class_scores(t, p, n) for name, t, p, n in zip(CATEGORIES, tp, fp, fn, strict=True)}
    pooled = class_scores(tp.sum(), fp.sum(), fn.sum())
    supported = [c["f1"] for c in by_class.values() if c["support"]]
    return {
        "n": len(pairs), "accuracy": float(np.all(actual == chosen, axis=1).mean()),
        "unknown": sum(UNKNOWN in labels for _, labels in pairs),
        "true_positives": pooled["true_positives"], "false_positives": pooled["false_positives"],
        "false_negatives": pooled["false_negatives"], "micro_precision": pooled["precision"],
        "micro_recall": pooled["recall"], "micro_f1": pooled["f1"],
        "macro_f1": sum(supported) / len(supported) if supported else None,
        "supported_classes": len(supported), "per_class": by_class,
    }


def calibrate(y, logits):
    model = LogisticRegression(C=1e6, max_iter=3000).fit(logits[:, None], y)
    a, b = float(model.coef_[0, 0]), float(model.intercept_[0])
    calibrated = a * logits + b
    threshold = float(np.clip(best_f1_threshold(y, expit(calibrated)), 1e-6, 1 - 1e-6))
    distance = np.abs(calibrated - np.log(threshold / (1 - threshold)))
    return {"platt": {"a": a, "b": b}, "t_sci": threshold, "provisional_delta": float(np.quantile(distance, 0.2))}


def choose_fusion(y, tuned, reference, nonbio, natural):
    reference_auc = roc_auc_score(y[nonbio], reference[nonbio])
    positive_scores = np.sort(reference[y])
    attempts = []
    for weight in (1.0, 0.75, 0.5, 0.25):
        logits = weight * tuned + (1 - weight) * reference
        settings = calibrate(y, logits)
        predicted = expit(settings["platt"]["a"] * logits + settings["platt"]["b"]) >= settings["t_sci"]
        detected = int(predicted[y].sum())
        matched = reference >= positive_scores[-detected] if detected else np.zeros_like(y)
        f1 = f1_score(y[nonbio], predicted[nonbio], zero_division=0)
        auc = roc_auc_score(y[nonbio], logits[nonbio])
        natural_drop = float(matched[natural].mean() - predicted[natural].mean())
        passed = bool(f1 >= 0.79 and auc >= reference_auc - 0.005 and natural_drop <= 0.05)
        attempts.append({"w": weight, "passed": passed, "nonbio_f1": f1, "nonbio_auc": auc,
                         "frozen_nonbio_auc": reference_auc, "natural_recall_drop": natural_drop})
        if passed:
            return {**settings, "late_fusion": {"w": weight, "attempts": attempts, "passed": True}}
    return {**calibrate(y, 0.5 * (tuned + reference)),
            "late_fusion": {"w": 0.5, "attempts": attempts, "passed": False}}


def category_model(features, labels, c, dropout, tau):
    features, labels = augment(features, labels, dropout) if dropout else (features, labels)
    scaler = StandardScaler().fit(features)
    values = scaler.transform(features)
    models = [LogisticRegression(C=c, class_weight="balanced", max_iter=2000).fit(values, target)
              if 0 < target.sum() < len(target) else None for target in labels.T]
    return SimpleNamespace(sc=scaler, models=models, vocab=list(CATEGORIES), tau=tau)


def fit_categories(features, truth, folds):
    labels = np.array([[name in mentions for name in CATEGORIES] for mentions in truth])
    best = None
    for c, dropout in [(0.01, 0.0), (0.01, 0.3), (0.1, 0.0), (0.1, 0.3)]:
        normal = np.empty(labels.shape)
        masked = np.empty(labels.shape)
        for index in range(5):
            train, val = folds != index, folds == index
            if not val.any():
                continue
            head = CategoryHead(category_model(features[train], labels[train], c, dropout, 0.5))
            normal[val] = head.probabilities(features[val])
            masked[val] = head.probabilities(blank(features[val]))
        for tau in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8):
            values = [category_metrics(truth, [{name for name, _ in row} for row in select(scores, CATEGORIES, tau)])
                      for scores in (normal, masked)]
            score = sum(value["micro_f1"] for value in values) / 2
            if best is None or score > best["mean_oof_micro_f1"]:
                best = {"vocab": list(CATEGORIES), "tau": tau, "C": c, "text_dropout_aug": dropout,
                        "mean_oof_micro_f1": score, "oof_with_captions": values[0], "oof_captions_masked": values[1]}
    return category_model(features, labels, best["C"], best["text_dropout_aug"], best["tau"]), best


def load_prepared(path, expected_split=None):
    frame = pd.read_parquet(path)
    splits = frame.split.unique()
    split = splits[0] if len(splits) == 1 else None
    if split not in SPLITS or (expected_split and split != expected_split):
        raise ValueError(f"Expected the prepared {expected_split or 'held-out'} split.")
    roster = membership(split).set_index("figure_id")
    check_ids(frame, set(roster.index), "Prepared data")
    actual = frame.set_index("figure_id")
    expected = roster.loc[actual.index]
    paper_matches = actual.paper_id.eq(expected.paper_id).fillna(False)
    unit_matches = actual.unit.eq(expected.unit).fillna(False) | expected.unit.isna()
    if not (paper_matches & unit_matches).all():
        raise ValueError("Prepared data must preserve the archived paper and unit IDs.")
    return frame, split


def fit(args):
    frame, _ = load_prepared(args.dataset, TRAINING)
    by_id = json.loads(archived("folds.json"))["folds"]
    folds = frame.figure_id.map(by_id).to_numpy()
    if set(folds) != set(range(5)) or not np.array_equal(folds, frame.fold.to_numpy()):
        raise ValueError("Prepared training data must preserve the five archived folds.")
    for field in ("unit", "paper_id"):
        if frame.groupby(field).fold.nunique().gt(1).any():
            raise ValueError(f"Training folds overlap by {field}.")
    if args.out.exists():
        raise ValueError(f"{args.out} already exists. Choose a new --out directory.")
    y = frame.is_scientific_image.to_numpy(dtype=bool)
    mixed = frame.is_mixed_figure.to_numpy(dtype=bool)
    junk = frame.junk.to_numpy(dtype=bool)
    categories = frame.modalities.map(targets).tolist()
    nonbio = frame.unit.isin(NON_BIO).to_numpy()
    natural = np.array(["natural images" in row for row in categories]) & y
    device = get_device(args.device)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.out.parent) as directory:
        scratch = Path(directory)
        bundle = scratch / "bundle"
        bundle.mkdir()
        tokens, images, captions, frozen = training_arrays(frame, scratch, device, args.offline, args.batch_size)
        features = np.concatenate((images, captions), axis=1)
        tuned = np.empty((len(y), 2))
        reference = np.empty_like(tuned)
        mixed_scores = np.empty(len(y))
        for index in range(5):
            train, val = folds != index, folds == index
            init = fit_lr(features[train], y[train], 0.001, dropout=0.3)
            reference[val, 0] = lr_score(init, features[val], logit=True)
            reference[val, 1] = lr_score(init, blank(features[val]), logit=True)
            tuned[val, 0], tuned[val, 1] = train_fold(
                frozen, tokens, captions, y, np.flatnonzero(train), np.flatnonzero(val), init, index, device,
                args.batch_size, bundle,
            )
            head = fit_lr(features[train & y], mixed[train & y], 0.01)
            mixed_scores[val & y] = lr_score(head, features[val & y])
        settings = choose_fusion(y, tuned[:, 0], reference[:, 0], nonbio, natural)
        settings["t_mixed"] = best_f1_threshold(mixed[y], mixed_scores[y])
        known = y & np.array([bool(row) for row in categories])
        modality, settings["modality_head"] = fit_categories(
            features[known], [row for row, keep in zip(categories, known) if keep], folds[known],
        )
        junk_head = LogisticRegression(C=1, class_weight="balanced", max_iter=3000).fit(images, junk)
        for name, head in (
            ("frozen_ref_lr", fit_lr(features, y, 0.001, dropout=0.3)),
            ("mixed_lr", fit_lr(features[y], mixed[y], 0.01)), ("junk_lr", junk_head), ("modality_head", modality),
        ):
            joblib.dump(head, bundle / f"{name}.joblib")
        write_json(bundle / "fitted.json", {key: {"value": value} for key, value in settings.items()})
        out_of_fold = {}
        for stage, column in (("caption_masked", 1), ("with_captions", 0)):
            scores, predicted, _ = calibrated_scores(tuned[:, column, None], reference[:, column], settings)
            out_of_fold[stage] = binary_metrics(y, scores, predicted)
        with args.dataset.open("rb") as file:
            data_hash = hashlib.file_digest(file, "sha256").hexdigest()
        write_json(bundle / "train_report.json", {
            "figures": len(frame), "papers": frame.paper_id.nunique(), "device": str(device),
            "batch_size": args.batch_size, "prepared_data_sha256": data_hash,
            "out_of_fold": out_of_fold, "checkpoint_sha256": artifact_hashes(bundle),
        })
        del tokens
        bundle.rename(args.out)
    print(f"Fitted checkpoints and cross-validation metrics in {args.out}")


def score_predictions(frame, predictions):
    y = frame.is_scientific_image.to_numpy(dtype=bool)
    mixed = frame.is_mixed_figure.to_numpy(dtype=bool)
    truth = [targets(row) if positive else set() for row, positive in zip(frame.modalities, y)]
    known = [i for i, tags in enumerate(truth) if tags]
    eligible = [i for i, tags in enumerate(truth) if tags or not y[i]]

    def categories(indices, field):
        return category_metrics([truth[i] for i in indices],
                                [{tag for tag, _ in predictions[i][field]} for i in indices])

    return {
        "scientific": binary_metrics(y, [row["p_sci"] for row in predictions], [row["pred_sci"] for row in predictions]),
        "mixed": binary_metrics(y & mixed, [row["p_mixed"] for row in predictions],
                                [row["pred_mixed"] for row in predictions]),
        "categories": categories(eligible, "categories"),
        "categories_on_known_positives": categories(known, "head_categories") if known else None,
        "unscorable_positives": len(frame) - len(eligible),
    }


def held_out(frame, split):
    train = membership(TRAINING)
    if split == TRAINING or set(frame.paper_id) & set(train.paper_id):
        raise ValueError("Prepare a held-out split for evaluation.")
    # A paper may republish an earlier figure. Exclude matches before scoring any model.
    hashes = pd.read_parquet(BytesIO(archived("figures_manifest.parquet")),
                             columns=["figure_id", "phash"]).set_index("figure_id").phash.map(lambda h: int(h, 16))
    reference = hashes.loc[train.figure_id].tolist()
    duplicate = frame.figure_id.map(hashes).map(lambda h: any((h ^ other).bit_count() <= 4 for other in reference))
    return frame.loc[~duplicate], int(duplicate.sum())


def task_labels(version, split, source):
    """Join the binary decisions and multi-label table for one cohort."""
    def read(name):
        table = pd.read_csv(BytesIO(archived(f"{version}/{split}/{name}.csv")), keep_default_na=False)
        if not table.figure_id.is_unique or not table.source.isin(["original", "benchmark"]).all():
            raise ValueError(f"Invalid {name} roster.")
        return table.loc[table.source.eq(source)].set_index("figure_id")

    binary, tags = read("scientific"), read("techniques")
    columns = [*CATEGORIES, UNKNOWN]
    if not binary[TARGETS].isin([0, 1]).all().all() or not tags[columns].isin([0, 1]).all().all():
        raise ValueError("Use 0 or 1 in all label columns.")
    if binary.is_mixed_figure.gt(binary.is_scientific_image).any():
        raise ValueError("A mixed figure must be scientific.")
    positives = binary.loc[binary.is_scientific_image.eq(1)]
    ids = ["paper_id", "unit"]
    if not tags[ids].sort_index().equals(positives[ids].sort_index()):
        raise ValueError("Techniques must cover exactly the scientific positives.")
    active = tags[list(CATEGORIES)]
    if not active.sum(axis=1).eq(0).eq(tags[UNKNOWN].eq(1)).all():
        raise ValueError("Choose supported techniques or Unknown, exclusively.")
    labels = {idx: sorted(active.columns[row.astype(bool)]) for idx, row in zip(active.index, active.to_numpy())}
    binary["modalities"] = [labels.get(idx, []) for idx in binary.index]
    return binary.reset_index()


def benchmark(split, version="v2"):
    """Read the fixed, paper-disjoint development or test roster, including pixels."""
    with BENCHMARK.open("rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
    if digest != json.loads((ROOT / "metrics/current/results.json").read_text())["benchmark_sha256"]:
        raise ValueError("Benchmark checksum mismatch. Restore labeled_data/benchmark.parquet.")
    frame = pd.read_parquet(BENCHMARK, filters=[("split", "=", split)])
    labels = task_labels(version, "testing" if split == "test" else "validation", "benchmark")
    keys = ["figure_id", "paper_id", "unit"]
    if not frame[keys].sort_values("figure_id").reset_index(drop=True).equals(
            labels[keys].sort_values("figure_id").reset_index(drop=True)):
        raise ValueError("The labels must preserve all benchmark IDs and units.")
    frame = frame.drop(columns=[*TARGETS, "modalities"]).merge(labels, on=keys, validate="one_to_one")
    frame["page"] = None
    frame["docling_label"] = None
    return frame


def tune_categories(frame, features, head):
    """Select global cutoffs and cue strength using development positives only."""
    if set(frame.split) != {"development"} or not frame.is_scientific_image.eq(1).all():
        raise ValueError("Technique calibration requires development positives only.")
    gold = frame.modalities.map(set)
    evidence = caption_evidence(frame.caption)
    rule, report = {}, {}
    for mode, vectors in (("with_text", features), ("without_text", blank(features))):
        scores = head.probabilities(vectors)
        best = -1
        for weight in ((0, .25, .5, .75) if mode == "with_text" else (0,)):
            adjusted = combine_evidence(scores, evidence, weight)
            for cutoff in (.5, .4, .6, .3, .7):
                tags = [{name for name, _ in row} for row in select(adjusted, CATEGORIES, cutoff)]
                metrics = category_metrics(gold, tags)
                summary = {key: metrics[key] for key in ("accuracy", "micro_f1", "macro_f1", "unknown")}
                if weight == 0 and cutoff == head.threshold:
                    report[mode + "_original"] = summary
                value = (metrics["micro_f1"] + metrics["macro_f1"]) / 2
                if value > best:
                    best = value
                    rule[mode] = cutoff
                    if mode == "with_text":
                        rule["weight"] = weight
                    report[mode] = summary
    return {"rule": rule, "development": report}


@torch.inference_mode()
def tune(args):
    frame = benchmark("development", args.label_version)
    frame = frame.loc[frame.modalities.map(bool)]
    verify_artifacts(args.models)
    head = CategoryHead(load_head(args.models / "modality_head.joblib"))
    device = get_device(args.device)
    vision = load_vision(args.offline).to(device)
    text = TextEncoder(device, offline=args.offline)
    features = []
    rows = list(frame.itertuples())
    for start in range(0, len(rows), args.batch_size):
        batch = rows[start:start + args.batch_size]
        pixels = torch.stack([to_tensor(letterbox(BytesIO(r.png))) for r in batch])
        images = torch.nn.functional.normalize(vision(pixel_values=pixels.to(device)).pooler_output)
        captions = text.encode([caption_text(r) for r in batch])
        features.append(np.column_stack([images.cpu().numpy(), captions]))
    result = tune_categories(frame, np.vstack(features), head)
    print(json.dumps(result, indent=2))
    if args.out:
        write_json(args.out, result)


def evaluate(args):
    if args.dataset:
        frame, split = load_prepared(args.dataset)
        frame, excluded = held_out(frame, split)
    else:
        frame, split, excluded = benchmark("test", args.label_version), "test", 0
        if args.baseline:
            raise ValueError("--baseline needs a prepared --dataset with original image paths.")
    checkpoints = verify_artifacts(args.models)
    detector = Detector(args.models, device=args.device, offline=args.offline)
    rows = list(frame.itertuples(index=False))
    results = {"split": split, "figures": len(frame), "papers": frame.paper_id.nunique(),
               "units": frame.unit.nunique(), "excluded_training_matches": excluded}
    stages = {"with_captions": [], "caption_masked": []}
    if not args.dataset:
        results["label_version"] = args.label_version
    partial = args.out.with_suffix(".partial.json")
    if args.resume:
        if args.dataset:
            raise ValueError("--resume is only available for the fixed benchmark.")
        signature = hashlib.sha256()
        for source in ("src/train.py", "src/methods/current.py", "src/categories/head.py", "uv.lock"):
            signature.update((ROOT / source).read_bytes())
        signature.update(json.dumps([checkpoints, str(detector.device), args.batch_size],
                                    sort_keys=True).encode())
        signature.update(hashlib.sha256(BENCHMARK.read_bytes()).digest())
        if partial.exists():
            saved = json.loads(partial.read_text())
            if saved["signature"] != signature.hexdigest():
                raise ValueError("Incompatible partial evaluation. Start without --resume or choose a new --out.")
            stages = saved["stages"]
            size = len(stages["with_captions"])
            for predictions in stages.values():
                if [p["figure_id"] for p in predictions] != frame.figure_id.tolist()[:size]:
                    raise ValueError("Wrong partial evaluation figure order.")
    for start in range(len(stages["with_captions"]), len(rows), args.batch_size):
        full, masked = detector.predict(rows[start:start + args.batch_size], compare_captions=True)
        if not args.dataset:
            # Compare calibration against the same head at its original cutoff.
            features = [p["image_vector"] + p["caption_vector"] for p in full]
            base = detector.categories.predict(np.asarray(features, dtype=np.float32))
            for prediction, tags in zip(full, base, strict=True):
                prediction["original"] = tags
        for stage, batch in (("with_captions", full), ("caption_masked", masked)):
            for prediction in batch:
                prediction.pop("caption_vector", None)
                prediction.pop("image_vector", None)
            stages[stage].extend(batch)
        if args.resume:
            write_json(partial, {"signature": signature.hexdigest(), "stages": stages})
        print(f"Scored {len(stages['with_captions'])}/{len(rows)}", flush=True)
    del detector
    for stage, predictions in stages.items():
        results[stage] = score_predictions(frame, predictions)
    if not args.dataset:
        positives = [(set(m), {tag for tag, _ in p["original"]})
                     for m, p in zip(frame.modalities, stages["with_captions"], strict=True) if len(m)]
        results["original_head_on_known_positives"] = category_metrics(*zip(*positives))
    if args.baseline:
        from methods.siglip2 import encode, predict

        model = joblib.load(args.baseline)
        scores, positive = predict(model, encode(frame.image_path.tolist(), args.offline, args.device))
        results["frozen_image_only"] = binary_metrics(frame.is_scientific_image, scores, positive)
    write_json(args.out, results)
    if args.resume:
        partial.unlink(missing_ok=True)
    print(f"Evaluation metrics in {args.out}")


def caption_frame(split):
    labels = pd.read_parquet(BytesIO(archived(f"{split}.parquet")))
    inputs = pd.read_parquet(BytesIO(archived("figures_manifest.parquet")),
                             columns=["figure_id", "caption", "in_text_mentions"])
    frame = labels.merge(inputs, on="figure_id", how="left", validate="one_to_one")
    frame["caption"] = frame.caption.fillna("")
    return frame


def compare(args):
    from methods.siglip2 import encode, fit_baseline, predict

    split = VALIDATION
    if args.text:
        train, val = caption_frame(TRAINING), caption_frame(split)
    else:
        train, _ = load_prepared(prepared_file(TRAINING), TRAINING)
        val, _ = load_prepared(prepared_file(split), split)
    val, _ = held_out(val, split)
    frames = pd.concat([train, val], ignore_index=True)
    y = train.is_scientific_image.to_numpy(dtype=bool)
    results = {"training": TRAINING, "evaluation": split, "figures": len(val)}
    # Compare the heads without errors from the scientific-image detector.
    train_tags = train.modalities.map(targets)
    known = y & train_tags.map(bool).to_numpy()
    labels = np.array([[tag in row for tag in CATEGORIES] for row in train_tags])
    gold = val.modalities.map(targets)
    mask = val.is_scientific_image.eq(1) & gold.map(bool)
    frequent = CATEGORIES[labels[known].sum(axis=0).argmax()]
    results["most_frequent_category"] = frequent
    results["frequency_baseline"] = category_metrics(gold[mask], [{frequent}] * int(mask.sum()))
    for name in (["bge"] if args.text else ["resnet18", "dinov2", "siglip2"]):
        if args.text:
            encoder = TextEncoder(args.device, offline=args.offline)
            texts = [caption_text(row) for row in frames.itertuples()]
            features = np.concatenate([encoder.encode(texts[i:i + args.batch_size])
                                       for i in range(0, len(texts), args.batch_size)])
        else:
            features = encode(frames.image_path.tolist(), args.offline, args.device, name, args.batch_size)
        x, held = features[:len(train)], features[len(train):]
        fitted = fit_baseline(x, y, train.paper_id)
        scores, predicted = predict(fitted, held)
        results[name] = {key: fitted[key] for key in ("C", "threshold", "out_of_fold")}
        results[name]["scientific"] = binary_metrics(val.is_scientific_image, scores, predicted)
        head = CategoryHead(category_model(x[known], labels[known], c=0.01, dropout=0, tau=0.5))
        # A text-only classifier has no evidence at all when the text is missing.
        guesses = [{tag for tag, _ in row} if vector.any() else {UNKNOWN}
                   for vector, row in zip(held[mask], head.predict(held[mask]), strict=True)]
        results[name]["categories_on_known_positives"] = category_metrics(gold[mask], guesses)
    if args.out:
        write_json(args.out, results)
    else:
        print(json.dumps(results, indent=2))


def prepared_file(split):
    return DATA / f"prepared_{split}.parquet"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare", help="Join original labels, split IDs and figure inputs")
    prep.add_argument("--split", default=TRAINING, choices=SPLITS)
    prep.add_argument("--labels", type=Path)
    prep.add_argument("--manifest", type=Path, help="Original figure manifest, with image paths relative to this repo or absolute")
    prep.add_argument("--download", choices=["authenticated", "public"], nargs="?", const="authenticated",
                      help="Download only the missing papers in this split before extracting figures")
    prep.add_argument("--workers", type=int, default=3)
    prep.add_argument("--out", type=Path)
    training = commands.add_parser("fit", help="Train and calibrate the final five-fold detector and category head")
    training.add_argument("--dataset", type=Path, default=prepared_file(TRAINING))
    training.add_argument("--out", type=Path, default=DATA / "trained_models")
    tuning = commands.add_parser("tune", help="Reproduce the technique calibration on development positives")
    tuning.add_argument("--models", type=Path, default=ROOT / "models")
    tuning.add_argument("--out", type=Path)
    evaluation = commands.add_parser("evaluate", help="Evaluate held-out figures with and without captions")
    evaluation.add_argument("--dataset", type=Path, help="Override the packaged test with a prepared archive split")
    evaluation.add_argument("--models", type=Path, default=ROOT / "models")
    evaluation.add_argument("--baseline", type=Path, help="Optional fitted frozen SigLIP2 checkpoint for a three-method comparison")
    evaluation.add_argument("--out", type=Path, default=DATA / "evaluation.json")
    evaluation.add_argument("--resume", action="store_true", help="Save and resume a partial benchmark evaluation")
    comparison = commands.add_parser("compare", help="Compare frozen encoders on the same validation figures")
    comparison.add_argument("--text", action="store_true", help="Use BGE on packaged captions and mentions only")
    comparison.add_argument("--out", type=Path, help="Optional JSON output, defaults to stdout")
    for command in (tuning, evaluation):
        command.add_argument("--label-version", choices=("v1", "v2"), default="v2",
                             help="Task tables to use with the packaged benchmark")
    for command in (training, evaluation, comparison, tuning):
        command.add_argument("--device", choices=["cpu", "cuda", "mps"])
        command.add_argument("--offline", action="store_true", help="Use only cached public encoder weights")
        command.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args(argv)
    if args.command == "prepare":
        if args.workers < 1:
            parser.error("--workers must be positive")
        args.out = args.out or prepared_file(args.split)
    elif args.batch_size < 1:
        parser.error("--batch-size must be positive")
    try:
        {"prepare": prepare, "fit": fit, "tune": tune, "evaluate": evaluate, "compare": compare}[args.command](args)
    except (FileNotFoundError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
