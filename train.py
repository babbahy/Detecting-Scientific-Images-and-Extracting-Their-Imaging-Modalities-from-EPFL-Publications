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
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
import torch

from categories.head import CATEGORIES, CategoryHead, parent_set, select
from download_papers_infoscience_api import download
from methods.current import (
    Detector, Fold, Suffix, TextEncoder, artifact_hashes, calibrated_scores, caption_text,
    encode_prefix, get_device, load_vision, lr_score, verify_artifacts,
)
from run import (
    DATA, NON_BIO, ROOT, convert_papers, load_paper, paper_directories, workspace_build_lock, write_json, write_parquet,
)

LABELS = ROOT / "labeled_data/labels.zip"
INPUT_COLUMNS = ["figure_id", "image_path", "caption", "in_text_mentions", "page", "docling_label"]
TARGETS = ["is_scientific_image", "is_mixed_figure"]
TRAINING = "training_set_v2"
VALIDATION = "validation_set_v1"
# Label versions share the same figures within each set.
SPLITS = {
    TRAINING: "training_set",
    VALIDATION: "validation_set",
    "validation_set_v2": "validation_set",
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


def figure_inputs(roster, manifest, workers=3, download_mode=None):
    wanted = set(roster.figure_id)
    if manifest:
        if download_mode:
            raise ValueError("Choose either an original --manifest or --download to regenerate figures.")
        inputs = pd.read_parquet(manifest)
        if "figure_id" not in inputs:
            raise ValueError("The figure manifest needs a figure_id column.")
        inputs = inputs.loc[inputs.figure_id.isin(wanted)]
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
            inputs = pd.DataFrame(row for folder in available.values() for row in load_paper(folder, folder.parent.name)
                                  if row["figure_id"] in wanted)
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
    if "modalities" not in labels or (split == TRAINING and "evidence_quote" not in labels):
        raise ValueError("Use the original modality annotations and, for training, teacher evidence quotes.")

    inputs = figure_inputs(roster, args.manifest, args.workers, args.download)
    if not {"image_path", "caption", "in_text_mentions"} <= set(inputs):
        raise ValueError("The figure manifest must contain image_path, caption and in_text_mentions.")
    inputs = inputs.reindex(columns=INPUT_COLUMNS)
    missing_images = [path for path in inputs.image_path if not isinstance(path, str) or not (ROOT / path).is_file()]
    if missing_images:
        raise ValueError(f"{len(missing_images)} image crops from the manifest are missing.")
    columns = ["figure_id", *TARGETS, "modalities"]
    if split == TRAINING:
        columns.append("evidence_quote")
    # Left joins preserve the row order in the supplied original label file.
    prepared = labels[columns].merge(roster, on="figure_id", validate="one_to_one")
    prepared = prepared.merge(inputs, on="figure_id", validate="one_to_one")
    prepared["caption"] = prepared.caption.fillna("")
    prepared["in_text_mentions"] = prepared.in_text_mentions.map(lambda xs: list(xs) if pd.api.types.is_list_like(xs) else [])
    prepared["broad_categories"] = prepared.modalities.map(lambda xs: sorted(parent_set(xs)) if pd.api.types.is_list_like(xs) else [])
    prepared["split"] = split
    if split == TRAINING:
        folds = json.loads(archived("folds.json"))["folds"]
        prepared["fold"] = prepared.figure_id.map(folds)
        prepared["junk"] = (prepared.is_scientific_image.eq(0)
                            & prepared.evidence_quote.fillna("").str.contains(JUNK, case=False, regex=True))
    write_parquet(prepared, args.out)
    print(f"Prepared {len(prepared):,} figures from {prepared.paper_id.nunique():,} papers in {args.out}")


def training_arrays(frame, scratch, device, offline, batch_size):
    vision = load_vision(offline=offline, dtype=torch.float16)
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
            hidden = encode_prefix(batch, embedding, prefix, device, torch.float16)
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
    member.suffix.to(device)
    member.head.float().to(device)
    present, masked = [], []
    with torch.inference_mode():
        for i in range(0, len(validation), batch_size):
            idx = validation[i:i + batch_size]
            visual = member.suffix(torch.as_tensor(tokens[idx], device=device))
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


def binary_metrics(y, scores, predicted):
    both_classes = len(np.unique(y)) == 2
    return {
        "n": len(y), "positives": int(y.sum()),
        "precision": precision_score(y, predicted, zero_division=0),
        "recall": recall_score(y, predicted, zero_division=0),
        "f1": f1_score(y, predicted, zero_division=0),
        "roc_auc": roc_auc_score(y, scores) if both_classes else None,
        "average_precision": average_precision_score(y, scores) if both_classes else None,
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


def category_metrics(truth, predicted):
    correct = sum(len(a & b) for a, b in zip(truth, predicted, strict=True))
    expected, found = sum(map(len, truth)), sum(map(len, predicted))
    return {"true_positives": correct, "false_positives": found - correct, "false_negatives": expected - correct,
            "micro_precision": correct / max(1, found), "micro_recall": correct / max(1, expected),
            "micro_f1": 2 * correct / max(1, expected + found)}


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
    categories = frame.broad_categories.map(set).tolist()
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
        modality, settings["modality_head"] = fit_categories(features[y], [row for row, pos in zip(categories, y) if pos],
                                                              folds[y])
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


def evaluate(args):
    frame, split = load_prepared(args.dataset)
    if split == TRAINING or set(frame.paper_id) & set(membership(TRAINING).paper_id):
        raise ValueError("Prepare a held-out split for evaluation.")
    verify_artifacts(args.models)
    detector = Detector(args.models, device=args.device, offline=args.offline)
    y = frame.is_scientific_image.to_numpy(dtype=bool)
    mixed = frame.is_mixed_figure.to_numpy(dtype=bool)
    truth = [set(row) - {"other"} if positive else set() for row, positive in zip(frame.broad_categories, y)]
    rows = list(frame.itertuples(index=False))
    results = {"split": split, "figures": len(frame), "papers": frame.paper_id.nunique()}
    for stage in ("with_captions", "caption_masked"):
        if stage == "caption_masked":
            detector.text = None
        predictions = [result for start in range(0, len(rows), args.batch_size)
                       for result in detector.predict(rows[start:start + args.batch_size])]
        results[stage] = {
            "scientific": binary_metrics(y, [row["p_sci"] for row in predictions], [row["pred_sci"] for row in predictions]),
            "mixed": binary_metrics(y & mixed, [row["p_mixed"] for row in predictions],
                                    [row["pred_mixed"] for row in predictions]),
            "categories": category_metrics(truth, [{name for name, _ in row["categories"]} for row in predictions]),
        }
    if args.baseline:
        from methods.siglip2 import encode, predict

        model = joblib.load(args.baseline)
        scores, positive = predict(model, encode(frame.image_path.tolist(), args.offline, args.device))
        results["frozen_image_only"] = binary_metrics(y, scores, positive)
    write_json(args.out, results)
    print(f"Evaluation metrics in {args.out}")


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
    evaluation = commands.add_parser("evaluate", help="Evaluate held-out figures with and without captions")
    evaluation.add_argument("--dataset", type=Path, default=prepared_file(VALIDATION))
    evaluation.add_argument("--models", type=Path, default=ROOT / "models")
    evaluation.add_argument("--baseline", type=Path, help="Optional fitted frozen SigLIP2 checkpoint for a three-method comparison")
    evaluation.add_argument("--out", type=Path, default=DATA / "evaluation.json")
    for command in (training, evaluation):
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
        {"prepare": prepare, "fit": fit, "evaluate": evaluate}[args.command](args)
    except (FileNotFoundError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
