"""Fine-tune SigLIP 2 so400m on our dataset from images only, then add frozen BGE captions at the score level.

Two separate fine-tunes share one cache of the first 23 (frozen) blocks:
  - `scientific`: scientific figure or not, trained on every train figure;
  - `techniques`: the 16 imaging techniques, trained on the scientific train figures (sample and rare top-up).
Each one trains the last four blocks, the final normalisation, the pooling and a linear head for one epoch per
fold, over the five paper-grouped folds of `baselines.py`. Heads start from logistic regressions fitted on
frozen features. At prediction time the five fold models of a task are averaged.

Everything that is tuned (probability calibration, cutoffs, caption fusion) is fitted on out-of-fold train
predictions. Captions never enter the fine-tuning: a caption-only logistic regression on frozen BGE features is
combined with the image score afterwards by a three-parameter logistic regression per output.

  python src/finetune.py fit                       # train, then score validation
  python src/finetune.py evaluate --split test     # single final evaluation, from the saved models

Figure images are read from `downloads/` in this folder unless `--images` names another root. `evaluate` needs
only the held-out figures and the files written by `fit` in data/models/.

Rows in metrics/finetuned/<split>.json: `frozen` (reference), `fine_tuned` (image only), `fine_tuned+bge`.
"""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import time
from types import SimpleNamespace

import joblib
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
import torch
from torch import nn

from categories.head import CategoryHead
from methods.current import Suffix, encode_prefix, get_device, load_vision
from methods.siglip2 import fit_baseline, predict
from train import best_f1_threshold, binary_metrics, calibrate, category_model
from common import (
    INPUT_COLUMNS, ROOT, TECHNIQUE_COLUMNS, check_paper_disjoint, detection_report, exact_match, f1, frozen_features,
    load_split, micro_f1, micro_precision, paired_difference, roc_auc, stack, summary_line, technique_report, technique_sets,
)

FOLDS = 5
FROZEN_BLOCKS = 23                      # of 27; the remaining four are fine-tuned
HEAD_LR, BLOCK_LR, WEIGHT_DECAY = 1e-3, 2e-5, 0.05
TECHNIQUE_CUTOFFS = (0.3, 0.4, 0.5, 0.6, 0.7)
TASKS = {"scientific": 1, "techniques": len(TECHNIQUE_COLUMNS)}   # task name -> number of outputs


# ---------------------------------------------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------------------------------------------

def load_training_set(limit=None):
    """Train figures of both tasks in one pool, with their targets and paper-grouped folds.

    `pool` holds every figure that needs cached blocks: all detection figures first, then the rare-technique
    top-up figures, which only the technique task uses.
    """
    detection, techniques = load_split("train")
    if limit:  # smoke test
        detection = detection.sample(limit, random_state=0).reset_index(drop=True)
        top_up = techniques[techniques.source.eq("enrichment")].sample(30, random_state=0)
        techniques = pd.concat([techniques[techniques.figure_id.isin(detection.figure_id)], top_up]).reset_index(drop=True)
    extra = techniques.loc[~techniques.figure_id.isin(detection.figure_id), INPUT_COLUMNS]
    pool = pd.concat([detection[INPUT_COLUMNS], extra], ignore_index=True)
    position = {figure: i for i, figure in enumerate(pool.figure_id)}

    scientific = detection.is_scientific.to_numpy(dtype=bool)
    # Same detection folds as baselines.py. A technique figure follows its paper; top-up papers are spread evenly.
    folds = np.empty(len(detection), dtype=int)
    splitter = StratifiedGroupKFold(n_splits=FOLDS, shuffle=True, random_state=0)
    for index, (_, held) in enumerate(splitter.split(scientific, scientific, detection.paper_id.to_numpy())):
        folds[held] = index
    paper_fold = dict(zip(detection.paper_id, folds))
    others = sorted(set(techniques.paper_id) - set(paper_fold))
    paper_fold.update({paper: int(i % FOLDS) for i, paper in enumerate(np.random.default_rng(0).permutation(others))})

    return SimpleNamespace(
        detection=detection, techniques=techniques, pool=pool,
        scientific=scientific, scientific_rows=np.arange(len(detection)), scientific_folds=folds,
        tags=techniques[TECHNIQUE_COLUMNS].to_numpy(dtype=bool),
        tag_rows=np.array([position[figure] for figure in techniques.figure_id]),
        tag_folds=techniques.paper_id.map(paper_fold).to_numpy(),
        sampled=techniques.source.eq("sample").to_numpy(),   # not a top-up figure
    )


def load_held_out(split, limit=None):
    detection, techniques = load_split(split)
    if limit:
        detection = detection.sample(64, random_state=0).reset_index(drop=True)
        techniques = techniques[techniques.figure_id.isin(detection.figure_id)].reset_index(drop=True)
    position = {figure: i for i, figure in enumerate(detection.figure_id)}
    return SimpleNamespace(
        detection=detection, techniques=techniques,
        scientific=detection.is_scientific.to_numpy(dtype=bool),
        tags=techniques[TECHNIQUE_COLUMNS].to_numpy(dtype=bool),
        tag_rows=np.array([position[figure] for figure in techniques.figure_id]),  # rows of `detection`
    )


# ---------------------------------------------------------------------------------------------------------------
# Vision model: cached frozen blocks and the trainable suffix
# ---------------------------------------------------------------------------------------------------------------

def cache_frozen_blocks(frame, images, path, device, batch_size, offline):
    """Token outputs of the frozen blocks for every figure, as a float16 memory map shared by all folds."""
    ids = path.with_suffix(".ids.json")
    if path.exists() and ids.exists() and json.loads(ids.read_text()) == frame.figure_id.tolist():
        return np.load(path, mmap_mode="r")
    dtype = torch.float32 if device.type == "cpu" else torch.float16
    vision = load_vision(offline=offline, dtype=dtype)
    embedding, blocks = vision.embeddings.to(device), vision.encoder.layers[:FROZEN_BLOCKS].to(device)
    rows = [SimpleNamespace(image_path=str(images / path_)) for path_ in frame.image_path]
    path.parent.mkdir(parents=True, exist_ok=True)
    tokens, started = None, time.time()
    for start in range(0, len(rows), batch_size):
        with torch.inference_mode():
            hidden = encode_prefix(rows[start:start + batch_size], embedding, blocks, device, dtype)
        if tokens is None:
            tokens = np.lib.format.open_memmap(path, mode="w+", dtype=np.float16, shape=(len(rows), *hidden.shape[1:]))
        tokens[start:start + len(hidden)] = hidden.float().cpu().numpy()
        if start % (40 * batch_size) == 0:
            print(f"  cached {start + len(hidden)}/{len(rows)} figures in {time.time() - started:.0f}s", flush=True)
    tokens.flush()
    ids.write_text(json.dumps(frame.figure_id.tolist()))
    return np.load(path, mmap_mode="r")


def pretrained_suffix(offline):
    """The last four blocks, final normalisation and pooling of the pretrained model."""
    vision = load_vision(offline=offline, dtype=torch.float32)
    return Suffix(vision.encoder.layers[FROZEN_BLOCKS:], vision.post_layernorm, vision.head).eval()


class Tuned(nn.Module):
    """Trainable suffix followed by a linear head on the pooled 1,152-dimensional image vector."""

    def __init__(self, suffix, outputs):
        super().__init__()
        self.suffix = suffix
        self.head = nn.Linear(1152, outputs)

    def forward(self, tokens):
        return self.head(self.suffix(tokens))


@torch.inference_mode()
def logits_of(member, tokens, rows, device, batch_size):
    out = [member(torch.as_tensor(np.asarray(tokens[rows[i:i + batch_size]]), dtype=torch.float32, device=device))
           .float().cpu().numpy() for i in range(0, len(rows), batch_size)]
    return np.concatenate(out) if out else np.zeros((0, member.head.out_features))


# ---------------------------------------------------------------------------------------------------------------
# Fine-tuning
# ---------------------------------------------------------------------------------------------------------------

def positive_weights(targets):
    """Mild class weights: square root of the negative-to-positive ratio, between 1 and 5."""
    positives = targets.sum(axis=0)
    return np.clip(np.sqrt((len(targets) - positives) / np.maximum(positives, 1)), 1, 5)


def head_from_frozen_features(features, targets, weights):
    """Linear layer equal to standardized logistic regressions on frozen features, used as the starting head."""
    scaler = StandardScaler().fit(features)
    values = scaler.transform(features)
    weight = np.zeros((targets.shape[1], features.shape[1]))
    bias = np.full(targets.shape[1], -10.0)     # an output with no positive example stays off
    for k, target in enumerate(targets.T):
        if 0 < target.sum() < len(target):
            model = LogisticRegression(C=0.01, class_weight={0: 1.0, 1: float(weights[k])}, max_iter=3000).fit(values, target)
            weight[k] = model.coef_[0] / scaler.scale_
            bias[k] = model.intercept_[0] - weight[k] @ scaler.mean_
    return weight, bias


def fine_tune(suffix, tokens, rows, targets, weights, start, seed, device, batch_size):
    """One epoch of AdamW on the suffix and head, with a warm-up to the peak rates followed by cosine decay."""
    torch.manual_seed(seed)
    random = np.random.default_rng(seed)
    member = Tuned(deepcopy(suffix).float(), targets.shape[1]).to(device)
    with torch.no_grad():
        member.head.weight.copy_(torch.as_tensor(start[0], dtype=torch.float32))
        member.head.bias.copy_(torch.as_tensor(start[1], dtype=torch.float32))
    optimiser = torch.optim.AdamW([
        {"params": member.head.parameters(), "weight_decay": 0},
        {"params": member.suffix.parameters(), "weight_decay": WEIGHT_DECAY},
    ])
    steps = (len(rows) + batch_size - 1) // batch_size
    # As in train.py, the schedule spans two epochs and training stops after the first.
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, max_lr=[HEAD_LR, BLOCK_LR],
                                                   total_steps=max(2 * steps, 20), pct_start=0.1)
    weight = torch.as_tensor(weights, dtype=torch.float32, device=device)
    order = random.permutation(len(rows))
    member.train()
    for i in range(0, len(order), batch_size):
        batch = np.sort(order[i:i + batch_size])
        hidden = torch.as_tensor(np.asarray(tokens[rows[batch]]), dtype=torch.float32, device=device)
        truth = torch.as_tensor(targets[batch], dtype=torch.float32, device=device)
        optimiser.zero_grad()
        nn.functional.binary_cross_entropy_with_logits(member(hidden), truth, pos_weight=weight).backward()
        optimiser.step()
        schedule.step()
    return member.eval()


def cross_fit(task, suffix, tokens, rows, targets, folds, frozen_x, weighted, work, device, batch_size):
    """Fine-tune one model per fold, save it, and return the out-of-fold logits of every training figure."""
    out_of_fold = np.empty(targets.shape)
    for fold in range(FOLDS):
        started = time.time()
        train, held = folds != fold, folds == fold
        fold_targets = targets[train].astype(np.float32)
        weights = positive_weights(fold_targets) if weighted else np.ones(targets.shape[1])
        start = head_from_frozen_features(frozen_x[rows[train]], fold_targets, weights)
        member = fine_tune(suffix, tokens, rows[train], fold_targets, weights, start, fold, device, batch_size)
        out_of_fold[held] = logits_of(member, tokens, rows[held], device, batch_size)
        # Half precision halves the checkpoint size; evaluation reloads these files.
        torch.save({k: v.detach().cpu().half() for k, v in member.state_dict().items()}, work / f"{task}_fold{fold}.pt")
        del member
        print(f"{task}: fold {fold + 1}/{FOLDS} trained in {time.time() - started:.0f}s", flush=True)
    return out_of_fold


def ensemble_logits(task, suffix, tokens, work, device, batch_size):
    """Mean logit of the five saved fold models for every row of `tokens`."""
    rows = np.arange(len(tokens))
    total = np.zeros((len(rows), TASKS[task]))
    for fold in range(FOLDS):
        member = Tuned(deepcopy(suffix).float(), TASKS[task])
        member.load_state_dict(torch.load(work / f"{task}_fold{fold}.pt", map_location="cpu", weights_only=True))
        total += logits_of(member.float().to(device).eval(), tokens, rows, device, batch_size)
        del member
    return total / FOLDS


# ---------------------------------------------------------------------------------------------------------------
# Captions: a text-only classifier, combined with the image score afterwards
# ---------------------------------------------------------------------------------------------------------------

def fit_caption_models(text_x, targets, weights):
    """One standardized logistic regression per output on frozen BGE vectors (None without enough examples)."""
    models = []
    for k, target in enumerate(targets.T):
        if 0 < target.sum() < len(target):
            scaler = StandardScaler().fit(text_x)
            model = LogisticRegression(C=0.01, class_weight={0: 1.0, 1: float(weights[k])}, max_iter=3000)
            models.append((scaler, model.fit(scaler.transform(text_x), target)))
        else:
            models.append(None)
    return models


def caption_logits(models, text_x):
    out = np.full((len(text_x), len(models)), -10.0)
    for k, fitted in enumerate(models):
        if fitted is not None:
            scaler, model = fitted
            out[:, k] = model.decision_function(scaler.transform(text_x))
    return out


def caption_logits_out_of_fold(text_x, targets, folds, weights):
    out = np.full(targets.shape, -10.0)
    for fold in range(FOLDS):
        train, held = folds != fold, folds == fold
        if held.any():
            out[held] = caption_logits(fit_caption_models(text_x[train], targets[train], weights), text_x[held])
    return out


def fusion_inputs(image_logits, text_logits, has_text, k):
    """Image logit, caption logit (zero when the figure has no text) and a has-text indicator."""
    return np.column_stack([image_logits[:, k], text_logits[:, k] * has_text, has_text])


def fit_fusion(image_logits, text_logits, has_text, targets, weights):
    """Three-parameter logistic regression per output; None (image only) with fewer than three positives."""
    models = []
    for k, target in enumerate(targets.T):
        model = None
        if 3 <= target.sum() < len(target):
            model = LogisticRegression(C=1.0, class_weight={0: 1.0, 1: float(weights[k])}, max_iter=3000)
            model.fit(fusion_inputs(image_logits, text_logits, has_text, k), target)
        models.append(model)
    return models


def fused_probabilities(models, image_logits, text_logits, has_text):
    out = expit(image_logits)
    for k, model in enumerate(models):
        if model is not None:
            out[:, k] = model.predict_proba(fusion_inputs(image_logits, text_logits, has_text, k))[:, 1]
    return out


def best_technique_cutoff(truth, probabilities):
    return max(TECHNIQUE_CUTOFFS, key=lambda cutoff: micro_f1(truth, probabilities >= cutoff))


# ---------------------------------------------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------------------------------------------

def features(name, frame, args, device):
    """Frozen feature matrix (`siglip2` image vectors or `bge` caption vectors) for the rows of `frame`."""
    table = frozen_features(name, frame[INPUT_COLUMNS], args.images, device, args.batch_size, offline=args.offline)
    return stack(table, frame)


def fit_frozen_feature_models(train, frozen_x, text_x):
    """Everything fitted on frozen features of the whole train set and reused unchanged at evaluation:
    the caption-only classifiers, and the frozen-SigLIP 2 reference row (as in baselines.py)."""
    one, weights = np.ones(1), positive_weights(train.tags.astype(np.float32))
    return {
        "technique_weights": weights,
        "scientific_caption": fit_caption_models(text_x[train.scientific_rows], train.scientific[:, None], one),
        "technique_caption": fit_caption_models(text_x[train.tag_rows], train.tags, weights),
        "frozen_scientific": fit_baseline(frozen_x[train.scientific_rows], train.scientific, train.detection.paper_id.to_numpy()),
        "frozen_techniques": category_model(frozen_x[train.tag_rows], train.tags, c=0.01, dropout=0, tau=0.5),
    }


def fit(args):
    device = get_device(args.device)
    train = load_training_set(args.limit)
    frozen_x = features("siglip2", train.pool, args, device)
    text_x = features("bge", train.pool, args, device)
    has_text = text_x.any(axis=1).astype(float)

    print("Caching the frozen blocks", flush=True)
    tokens = cache_frozen_blocks(train.pool, args.images, args.work / "tokens_train.npy", device, args.batch_size, args.offline)
    suffix = pretrained_suffix(args.offline)
    scientific = train.scientific[:, None]
    scientific_oof = cross_fit("scientific", suffix, tokens, train.scientific_rows, scientific, train.scientific_folds,
                               frozen_x, False, args.work, device, args.batch_size)[:, 0]
    tag_oof = cross_fit("techniques", suffix, tokens, train.tag_rows, train.tags, train.tag_folds,
                        frozen_x, True, args.work, device, args.batch_size)

    # Image only: probability calibration and cutoffs. The technique cutoff ignores the top-up figures, whose
    # rare-technique frequency is not that of real papers.
    calibration = calibrate(train.scientific, scientific_oof)
    platt = calibration["platt"]
    calibrated_oof = platt["a"] * scientific_oof + platt["b"]
    cutoff = best_technique_cutoff(train.tags[train.sampled], expit(tag_oof[train.sampled]))

    # Captions: text-only scores out of fold, then the fusion and its cutoffs.
    models = fit_frozen_feature_models(train, frozen_x, text_x)
    one, weights = np.ones(1), models["technique_weights"]
    scientific_text = caption_logits_out_of_fold(text_x[train.scientific_rows], scientific, train.scientific_folds, one)
    scientific_fusion = fit_fusion(calibrated_oof[:, None], scientific_text, has_text[train.scientific_rows], scientific, one)
    scientific_fused = fused_probabilities(scientific_fusion, calibrated_oof[:, None], scientific_text,
                                           has_text[train.scientific_rows])[:, 0]
    tag_text = caption_logits_out_of_fold(text_x[train.tag_rows], train.tags, train.tag_folds, weights)
    tag_fusion = fit_fusion(tag_oof, tag_text, has_text[train.tag_rows], train.tags, weights)
    tag_fused = fused_probabilities(tag_fusion, tag_oof, tag_text, has_text[train.tag_rows])

    settings = {
        "platt": platt, "t_sci": calibration["t_sci"], "tau": cutoff,
        "t_sci_with_captions": best_f1_threshold(train.scientific, scientific_fused),
        "tau_with_captions": best_technique_cutoff(train.tags[train.sampled], tag_fused[train.sampled]),
        "out_of_fold_scientific": binary_metrics(train.scientific, expit(calibrated_oof),
                                                 expit(calibrated_oof) >= calibration["t_sci"]),
        "out_of_fold_technique_micro_f1": float(micro_f1(train.tags[train.sampled], expit(tag_oof[train.sampled]) >= cutoff)),
    }
    joblib.dump({"settings": settings, "scientific_fusion": scientific_fusion, "technique_fusion": tag_fusion, **models},
                args.work / "fitted.joblib")
    np.savez(args.work / "out_of_fold.npz", scientific=scientific_oof, techniques=tag_oof)
    evaluate(args, "val")


def evaluate(args, split):
    device = get_device(args.device)
    held = load_held_out(split, args.limit)
    check_paper_disjoint(load_split("train"), [held.detection])
    fitted = joblib.load(args.work / "fitted.joblib")
    settings = fitted["settings"]

    frozen_held = features("siglip2", held.detection, args, device)
    text_held = features("bge", held.detection, args, device)
    has_text = text_held.any(axis=1).astype(float)

    # Fine-tuned ensembles, image only.
    tokens = cache_frozen_blocks(held.detection, args.images, args.work / f"tokens_{split}.npy", device, args.batch_size, args.offline)
    suffix = pretrained_suffix(args.offline)
    scientific_logits = ensemble_logits("scientific", suffix, tokens, args.work, device, args.batch_size)
    scientific_logits = settings["platt"]["a"] * scientific_logits + settings["platt"]["b"]
    tag_logits = ensemble_logits("techniques", suffix, tokens, args.work, device, args.batch_size)

    # Captions added at the score level, with the fusion fitted in `fit`.
    scientific_text = caption_logits(fitted["scientific_caption"], text_held)
    tag_text = caption_logits(fitted["technique_caption"], text_held)
    scientific_fused = fused_probabilities(fitted["scientific_fusion"], scientific_logits, scientific_text, has_text)[:, 0]
    tag_fused = fused_probabilities(fitted["technique_fusion"], tag_logits, tag_text, has_text)

    # Frozen reference: the `siglip2` row of baselines.py, scored here so paired differences use the same figures.
    reference_scores, reference_predicted = predict(fitted["frozen_scientific"], frozen_held)
    head = CategoryHead(fitted["frozen_techniques"])

    # name -> (scientific score, scientific decision, technique decisions for every held-out figure)
    probability = expit(scientific_logits[:, 0])
    rows = {
        "frozen": (reference_scores, reference_predicted, head.probabilities(frozen_held) >= head.threshold),
        "fine_tuned": (probability, probability >= settings["t_sci"], expit(tag_logits) >= settings["tau"]),
        "fine_tuned+bge": (scientific_fused, scientific_fused >= settings["t_sci_with_captions"],
                           tag_fused >= settings["tau_with_captions"]),
    }

    detection_papers, technique_papers = held.detection.paper_id.to_numpy(), held.techniques.paper_id.to_numpy()
    tags_everywhere = np.zeros((len(held.scientific), len(TECHNIQUE_COLUMNS)), dtype=bool)
    tags_everywhere[held.tag_rows] = held.tags       # non-scientific figures have no technique
    results = {
        "dataset": "datasets", "evaluation": split, "smoke_test": bool(args.limit),
        "figures": {"held_out": len(held.detection), "held_out_scientific": len(held.techniques)},
        "fitted": settings,
    }
    for name, (scores, predicted, chosen) in rows.items():
        results[name] = {
            "scientific": detection_report(detection_papers, held.scientific, scores, predicted),
            # Techniques on the true scientific figures, then behind the model's own scientific decision.
            "categories_on_known_positives": technique_report(technique_papers, held.tags, chosen[held.tag_rows]),
            "categories_end_to_end": technique_report(detection_papers, tags_everywhere, chosen & predicted[:, None]),
        }
        print(summary_line(name, results[name]), flush=True)

    def decision_f1(name):
        return lambda r: f1(held.scientific[r], rows[name][1][r])

    def ranking(name):
        return lambda r: roc_auc(held.scientific[r], rows[name][0][r])

    def technique_score(name, metric):
        return lambda r: metric(held.tags[r], rows[name][2][held.tag_rows][r])

    results["paired_differences"] = {
        f"{after} minus {before}": {
            "scientific_f1": paired_difference(detection_papers, decision_f1(before), decision_f1(after)),
            "scientific_roc_auc": paired_difference(detection_papers, ranking(before), ranking(after)),
            "technique_micro_f1": paired_difference(technique_papers, technique_score(before, micro_f1), technique_score(after, micro_f1)),
            "technique_micro_precision": paired_difference(technique_papers, technique_score(before, micro_precision), technique_score(after, micro_precision)),
            "technique_exact_match": paired_difference(technique_papers, technique_score(before, exact_match), technique_score(after, exact_match)),
        } for before, after in (("frozen", "fine_tuned"), ("fine_tuned", "fine_tuned+bge"))
    }

    out = args.out or ROOT / "metrics" / "finetuned" / ("smoke.json" if args.limit else f"{split}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2))
    predictions = pd.DataFrame({"figure_id": held.detection.figure_id, "is_scientific": held.scientific})
    for name, (scores, predicted, chosen) in rows.items():
        predictions[f"{name}_score"] = scores
        predictions[f"{name}_scientific"] = predicted
        predictions[f"{name}_techniques"] = [sorted(tags) for tags in technique_sets(chosen)]
    predictions.to_parquet(args.work / f"predictions_{split}.parquet")
    print(f"Metrics in {out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["fit", "evaluate"])
    parser.add_argument("--images", type=Path, default=ROOT, help="Folder that the dataset's image_path values are relative to")
    parser.add_argument("--offline", action="store_true", help="Use only cached public encoder weights")
    parser.add_argument("--split", choices=["val", "test", "rare_test"], default="val", help="Held-out split for `evaluate`")
    parser.add_argument("--device", choices=["cpu", "cuda", "mps"])
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--limit", type=int, help="Smoke test on this many train figures")
    parser.add_argument("--work", type=Path, default=ROOT / "data" / "models", help="Checkpoints and caches")
    parser.add_argument("--out", type=Path, help="Metrics file, by default metrics/finetuned/<split>.json")
    args = parser.parse_args()
    args.work.mkdir(parents=True, exist_ok=True)
    if args.command == "fit":
        fit(args)
    else:
        evaluate(args, args.split)


if __name__ == "__main__":
    main()
