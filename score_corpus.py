"""Score every corpus figure with the dashboard model: fine-tuned SigLIP 2 + BGE captions, for both tasks.

The model is the `fine_tuned+bge` row of finetune.py, read from data/models/ (the ten fold checkpoints and
fitted.joblib): the mean logit of the five fold models of each task, Platt scaling of the detection logit, then the
caption fusion. For every figure it stores the probability that the figure is scientific and one score per technique.
It stores scores, not decisions: the dashboard applies the thresholds the user picks.

  python score_corpus.py --check val --images <folder with downloads/>   # same numbers as finetune.py on val
  python score_corpus.py --images <folder with downloads/>               # all figures of data/corpus_manifest.parquet
  python score_corpus.py --manifest <work>/data/corpus_manifest.parquet --out <work>/data/corpus   # see pipeline.py

The corpus run works in chunks and resumes where it stopped; it also writes a 256-pixel thumbnail of each figure for
the dashboard gallery. Outputs go to data/corpus/: scores.parquet (corpus), val_scores.parquet (validation split,
used by the dashboard to show precision and recall at the chosen thresholds) and thumbs/.
"""
import argparse
import os
from pathlib import Path
import time
from types import SimpleNamespace

import joblib
import numpy as np
import pandas as pd
from PIL import Image
from scipy.special import expit
import torch

from finetune import FOLDS, FROZEN_BLOCKS, TASKS, Tuned, caption_logits, fused_probabilities, logits_of, pretrained_suffix
from methods.current import encode_prefix, get_device, load_vision
from common import INPUT_COLUMNS, ROOT, TECHNIQUE_COLUMNS, frozen_features, load_split, stack

MODELS = ROOT / "data" / "models"
OUT = ROOT / "data" / "corpus"
MANIFEST = ROOT / "data" / "corpus_manifest.parquet"
THUMBNAIL = 256                         # longest side, pixels
MIN_SCIENTIFIC = 0.05                   # technique scores are computed only above this detection probability,
                                        # the lowest "confidence" the dashboard offers
METADATA = ["figure_id", "paper_id", "unit", "units", "year", "title", "infoscience_url", "page", "caption",
            "image_path", "docling_label", "split"]


class DashboardModel:
    """The frozen first 23 blocks, the ten fine-tuned fold models and the fitted caption fusion, kept in memory."""

    def __init__(self, device, offline, batch_size, half=False):
        self.device, self.batch_size, self.half = device, batch_size, half
        self.dtype = torch.float32 if device.type == "cpu" else torch.float16   # as in finetune.cache_frozen_blocks
        vision = load_vision(offline=offline, dtype=self.dtype)
        self.embedding = vision.embeddings.to(device)
        self.blocks = vision.encoder.layers[:FROZEN_BLOCKS].to(device)
        suffix = pretrained_suffix(offline)
        self.members = {task: [self.member(task, fold, suffix) for fold in range(FOLDS)] for task in TASKS}
        self.fitted = joblib.load(MODELS / "fitted.joblib")

    def member(self, task, fold, suffix):
        from copy import deepcopy
        model = Tuned(deepcopy(suffix).float(), TASKS[task])
        model.load_state_dict(torch.load(MODELS / f"{task}_fold{fold}.pt", map_location="cpu", weights_only=True))
        model = model.float()
        if self.half:                    # half-precision blocks, full-precision head (checked with --check)
            model.suffix.half()
        return model.to(self.device).eval()

    @torch.inference_mode()
    def tokens(self, paths):
        """Outputs of the frozen blocks, rounded to float16 like the cache used in training and evaluation."""
        out = []
        for start in range(0, len(paths), self.batch_size):
            rows = [SimpleNamespace(image_path=str(path)) for path in paths[start:start + self.batch_size]]
            out.append(encode_prefix(rows, self.embedding, self.blocks, self.device, self.dtype).float().cpu().numpy())
        return np.concatenate(out).astype(np.float16)

    def ensemble(self, task, tokens, rows):
        members = self.members[task]
        if not len(rows):
            return np.zeros((0, TASKS[task]))
        if self.half:
            tokens = torch.as_tensor(tokens).half()
            return np.mean([self.half_logits(m, tokens, rows) for m in members], axis=0)
        return np.mean([logits_of(m, tokens, rows, self.device, self.batch_size) for m in members], axis=0)

    @torch.inference_mode()
    def half_logits(self, member, tokens, rows):
        return np.concatenate([member(tokens[rows[i:i + self.batch_size]].to(self.device)).float().cpu().numpy()
                               for i in range(0, len(rows), self.batch_size)])

    def scores(self, paths, text_x, every_figure=False):
        """Detection probability and 16 technique scores per figure (techniques only where the detection
        probability reaches MIN_SCIENTIFIC, unless `every_figure`)."""
        tokens = self.tokens(paths)
        settings, fitted = self.fitted["settings"], self.fitted
        scientific = settings["platt"]["a"] * self.ensemble("scientific", tokens, np.arange(len(paths))) + settings["platt"]["b"]
        has_text = text_x.any(axis=1).astype(float)
        frame = pd.DataFrame({
            "p_scientific": fused_probabilities(fitted["scientific_fusion"], scientific,
                                                caption_logits(fitted["scientific_caption"], text_x), has_text)[:, 0],
            "p_scientific_image_only": expit(scientific[:, 0]),
            "has_text": has_text.astype(bool),
        })
        rows = np.arange(len(paths)) if every_figure else np.flatnonzero(frame.p_scientific.to_numpy() >= MIN_SCIENTIFIC)
        techniques = np.full((len(paths), len(TECHNIQUE_COLUMNS)), np.nan)
        if len(rows):
            techniques[rows] = fused_probabilities(fitted["technique_fusion"], self.ensemble("techniques", tokens, rows),
                                                   caption_logits(fitted["technique_caption"], text_x[rows]), has_text[rows])
        for k, column in enumerate(TECHNIQUE_COLUMNS):
            frame[column] = techniques[:, k]
        return frame


def write_thumbnails(frame, images, folder):
    folder.mkdir(parents=True, exist_ok=True)
    for figure, path in zip(frame.figure_id, frame.image_path):
        target = folder / f"{figure}.jpg"
        if not target.exists():
            with Image.open(images / path) as image:
                image = image.convert("RGB")
                image.thumbnail((THUMBNAIL, THUMBNAIL))
                image.save(target, quality=80)


def text_features(frame, args, device):
    """Frozen BGE vectors of caption and mentions (zero without text), cached in <--out>/bge.npz."""
    table = frozen_features("bge", frame[INPUT_COLUMNS], args.images, device, 64, cache=args.out, offline=args.offline)
    return stack(table, frame)


def check(args, model, device, split):
    """Score a labelled split through this script and compare with the predictions saved by finetune.py."""
    detection, _ = load_split(split)
    scores = model.scores([args.images / path for path in detection.image_path], text_features(detection, args, device),
                          every_figure=True)
    scores.insert(0, "figure_id", detection.figure_id.to_numpy())
    args.out.mkdir(parents=True, exist_ok=True)
    scores.to_parquet(args.out / f"{split}_scores.parquet", index=False)
    saved_file = MODELS / f"predictions_{split}.parquet"
    if not saved_file.exists():           # written by `finetune.py evaluate`; not part of models.zip
        print(f"{split}: {len(scores)} figures scored, written to {args.out} ({saved_file.name} not found, so no "
              f"comparison with finetune.py)")
        return
    saved = pd.read_parquet(saved_file).set_index("figure_id").loc[scores.figure_id]
    settings = model.fitted["settings"]
    difference = np.abs(scores.p_scientific.to_numpy() - saved["fine_tuned+bge_score"].to_numpy())
    same_detection = (scores.p_scientific.to_numpy() >= settings["t_sci_with_captions"]) == saved["fine_tuned+bge_scientific"].to_numpy()
    chosen = scores[TECHNIQUE_COLUMNS].to_numpy() >= settings["tau_with_captions"]
    sets = [sorted(t for t, keep in zip(TECHNIQUE_COLUMNS, row) if keep) for row in chosen]
    from categories.head import CATEGORIES
    names = dict(zip(TECHNIQUE_COLUMNS, CATEGORIES))
    same_techniques = [sorted(names[t] for t in s) == sorted(old) for s, old in zip(sets, saved["fine_tuned+bge_techniques"])]
    print(f"{split}: {len(scores)} figures; largest detection-probability difference {difference.max():.2e}; "
          f"same detection decision {same_detection.mean():.4f}; same technique set {np.mean(same_techniques):.4f}")


def claim(target):
    """Reserve a chunk for this process with a lock file, so that several scoring processes can share the corpus.
    A lock whose process no longer runs (a stopped or crashed run) is taken over."""
    lock = target.with_suffix(".lock")
    try:
        handle = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        try:
            os.kill(int(lock.read_text()), 0)
        except ProcessLookupError:
            lock.unlink(missing_ok=True)
            return claim(target)
        except (ValueError, FileNotFoundError, PermissionError):
            pass        # being written right now, or released meanwhile: leave it to the other process
        return False
    os.write(handle, str(os.getpid()).encode())
    os.close(handle)
    return True


def score_corpus(args, model, device):
    manifest = pd.read_parquet(args.manifest)
    if args.limit:
        manifest = manifest.head(args.limit)
    text_x = text_features(manifest, args, device)
    chunks = args.out / "chunks"
    chunks.mkdir(parents=True, exist_ok=True)
    started, done = time.time(), 0
    starts = list(range(0, len(manifest), args.chunk))
    # Random chunk order, so that the figures scored so far are a random sample of the corpus.
    for number in np.random.default_rng(0).permutation(len(starts)):
        start = starts[number]
        target = chunks / f"chunk_{number:05d}.parquet"
        part = manifest.iloc[start:start + args.chunk]
        if target.exists() and pd.read_parquet(target, columns=["figure_id"]).figure_id.tolist() == part.figure_id.tolist():
            continue
        if not claim(target):
            continue
        scores = model.scores([args.images / path for path in part.image_path], text_x[start:start + len(part)])
        scores.insert(0, "figure_id", part.figure_id.to_numpy())
        write_thumbnails(part, args.images, args.out / "thumbs")
        scores.to_parquet(target.with_suffix(".tmp"), index=False)
        target.with_suffix(".tmp").replace(target)
        target.with_suffix(".lock").unlink(missing_ok=True)
        done += len(part)
        finished = len(list(chunks.glob("chunk_*.parquet")))
        print(f"  chunk {number}: {done} figures by this process ({done / (time.time() - started):.1f}/s); "
              f"{finished} of {len(starts)} chunks done", flush=True)
    missing = [n for n in range(len(starts)) if not (chunks / f"chunk_{n:05d}.parquet").exists()]
    if missing:      # other processes are still scoring; the last one to finish writes the merged file
        print(f"{len(missing)} chunks still being scored by other processes")
        return
    scores = pd.concat([pd.read_parquet(chunks / f"chunk_{n:05d}.parquet")
                        for n in range((len(manifest) + args.chunk - 1) // args.chunk)], ignore_index=True)
    assert scores.figure_id.tolist() == manifest.figure_id.tolist()
    out = manifest[METADATA].merge(scores, on="figure_id")
    final = args.out / ("scores_smoke.parquet" if args.limit else "scores.parquet")
    out.to_parquet(final.with_suffix(f".{os.getpid()}.tmp"), index=False)
    final.with_suffix(f".{os.getpid()}.tmp").replace(final)
    print(f"{len(out)} figures scored, written to {args.out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--images", type=Path, default=ROOT, help="Folder that the image_path values are relative to")
    parser.add_argument("--check", choices=["val", "test"], help="Score a labelled split and compare with finetune.py")
    parser.add_argument("--offline", action="store_true", help="Use only cached public encoder weights")
    parser.add_argument("--device", choices=["cpu", "cuda", "mps"])
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--chunk", type=int, default=512, help="Figures per saved chunk")
    parser.add_argument("--limit", type=int, help="Smoke test on the first figures of the manifest")
    parser.add_argument("--half", action="store_true", help="Run the fine-tuned blocks in half precision (faster)")
    parser.add_argument("--manifest", type=Path, default=MANIFEST, help="Figures to score (default: the corpus; "
                        "pipeline.py writes one for any set of papers)")
    parser.add_argument("--out", type=Path, default=OUT, help="Output folder (default data/corpus)")
    args = parser.parse_args()
    needed = [MODELS / "fitted.joblib", *(MODELS / f"{task}_fold{fold}.pt" for task in TASKS for fold in range(FOLDS))]
    missing = [path.name for path in needed if not path.exists()]
    if missing:
        raise SystemExit(f"Model weights missing in {MODELS} ({len(missing)} of {len(needed)} files). Unzip "
                         "models.zip in the repository root (README, Setup), or retrain with "
                         "`python finetune.py fit` (needs the figures of figures.zip).")
    device = get_device(args.device)
    model = DashboardModel(device, args.offline, args.batch_size, half=args.half)
    if args.check:
        check(args, model, device, args.check)
    else:
        score_corpus(args, model, device)


if __name__ == "__main__":
    main()
