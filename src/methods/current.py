"""SigLIP2/BGE scientific-figure detector using the fitted five-fold release artifacts."""
from __future__ import annotations

import hashlib
from io import BytesIO
import json
from pathlib import Path
from types import SimpleNamespace

from joblib.numpy_pickle import NumpyUnpickler
import numpy as np
import torch
from PIL import Image
from scipy.special import expit
from torch import nn
from torch.nn.functional import normalize

from categories.head import CategoryHead, select, caption_evidence

ROOT = Path(__file__).resolve().parents[2]   # the repository root (this file is in src/methods/)
IMAGE_MODEL = "google/siglip2-so400m-patch14-384"
IMAGE_REVISION = "e8e487298228002f3d8a82e0cd5c8ea9c567f57f"
TEXT_MODEL = "BAAI/bge-small-en-v1.5"
TEXT_REVISION = "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"
ARTIFACTS = ("fitted.json", "frozen_ref_lr.joblib", "modality_head.joblib", "mixed_lr.joblib",
             "junk_lr.joblib", *(f"sci_fold{i}.pt" for i in range(5)))


def verify_artifacts(directory):
    missing = [name for name in ARTIFACTS if not (directory / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Model files missing in {directory}: {', '.join(missing)}")
    report = directory / "train_report.json"
    record = json.loads(report.read_text()).get("checkpoint_sha256") if report.is_file() else None
    if record is None:
        frozen = json.loads((ROOT / "metrics/current/results.json").read_text())["release_checkpoint_sha256"]
        record = {name: frozen[f"models/{name}"] for name in ARTIFACTS}
    elif not isinstance(record, dict) or set(record) != set(ARTIFACTS):
        raise ValueError(f"Invalid checkpoint manifest in {report}")
    actual = artifact_hashes(directory)
    if actual != record:
        mismatched = [name for name in ARTIFACTS if actual[name] != record.get(name)]
        raise ValueError(f"Checkpoint manifest mismatch in {directory}: {', '.join(mismatched)}")
    return actual


def artifact_hashes(directory):
    hashes = {}
    for name in ARTIFACTS:
        with (directory / name).open("rb") as file:
            hashes[name] = hashlib.file_digest(file, "sha256").hexdigest()
    return hashes


def letterbox(path, size: int = 384) -> Image.Image:
    """Centre the whole crop on a white square before bicubic resizing."""
    with Image.open(path) as source:
        im = source.convert("RGB")
    w, h = im.size
    s = max(w, h)
    c = Image.new("RGB", (s, s), (255, 255, 255))
    c.paste(im, ((s - w) // 2, (s - h) // 2))
    return c.resize((size, size), Image.BICUBIC)


def to_tensor(im, mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)):
    x = torch.from_numpy(np.asarray(im).copy()).permute(2, 0, 1).float() / 255.0
    return (x - torch.tensor(mean)[:, None, None]) / torch.tensor(std)[:, None, None]


def encode_prefix(rows, embedding, layers, device, dtype):
    pixels = torch.stack([to_tensor(letterbox(BytesIO(row.png) if hasattr(row, "png") else ROOT / row.image_path))
                          for row in rows])
    tokens = embedding(pixels.to(device=device, dtype=dtype))
    for layer in layers:
        tokens = layer(tokens, None)
    return tokens


def caption_text(row):
    return " ".join([row.caption.strip(), *row.in_text_mentions]).strip()


def get_device(requested=None):
    if requested:
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_vision(offline=False, dtype=torch.float32):
    from transformers import SiglipVisionModel

    class VisionEncoder(SiglipVisionModel):
        _keys_to_ignore_on_load_unexpected = [r"^text_model\.", r"^logit_(scale|bias)$"]

    return VisionEncoder.from_pretrained(
        IMAGE_MODEL, revision=IMAGE_REVISION, dtype=dtype, local_files_only=offline, use_kernels=False
    ).eval()


class TextEncoder:
    def __init__(self, device=None, offline=True):
        from transformers import AutoModel, AutoTokenizer

        self.device = get_device(device)
        self.tokenizer = AutoTokenizer.from_pretrained(TEXT_MODEL, revision=TEXT_REVISION, local_files_only=offline)
        self.model = AutoModel.from_pretrained(
            TEXT_MODEL, revision=TEXT_REVISION, local_files_only=offline, use_kernels=False
        ).eval().to(self.device)

    @torch.inference_mode()
    def encode(self, texts):
        result = np.zeros((len(texts), 384), dtype=np.float32)
        indices = [i for i, text in enumerate(texts) if text.strip()]
        if indices:
            inputs = self.tokenizer([texts[i] for i in indices], max_length=256, padding=True, truncation=True,
                                    return_tensors="pt").to(self.device)
            result[indices] = normalize(self.model(**inputs).last_hidden_state[:, 0].float()).cpu().numpy()
        return result


class Suffix(nn.Module):
    def __init__(self, layers, post, pool):
        super().__init__()
        self.layers = nn.ModuleList(layers)
        self.post = post
        self.pool = pool

    def forward(self, tokens):
        for layer in self.layers:
            tokens = layer(tokens, None)
        return normalize(self.pool(self.post(tokens)).float())


class Fold(nn.Module):
    def __init__(self, suffix):
        super().__init__()
        self.suffix = suffix
        self.head = nn.Linear(1536, 1)

    def forward(self, tokens, texts):
        return self.head(torch.cat((self.suffix(tokens), texts), dim=1)).squeeze(-1)


class FrozenHeadReader(NumpyUnpickler):
    """Restore the fitted state saved by the original project's head wrappers."""

    def find_class(self, module, name):
        if module == "src.models.heads" and name in {"ScaledLR", "ModalityHead"}:
            return SimpleNamespace
        return super().find_class(module, name)


def load_head(path):
    with path.open("rb") as stream:
        return FrozenHeadReader(str(path), stream, ensure_native_byte_order=True).load()


def lr_score(artifact, features, *, logit=False):
    if isinstance(artifact, SimpleNamespace):
        features = artifact.sc.transform(features)
        artifact = artifact.m
    return artifact.decision_function(features) if logit else artifact.predict_proba(features)[:, 1]


def calibrated_scores(logits, reference, fitted):
    mean = logits.mean(axis=1)
    weight = fitted["late_fusion"]["w"]
    used = weight * mean + (1 - weight) * reference
    platt = fitted["platt"]
    calibrated = platt["a"] * used + platt["b"]
    probability = expit(calibrated)
    threshold = fitted["t_sci"]
    threshold_logit = np.log(threshold / (1 - threshold))
    return probability, probability >= threshold, np.abs(calibrated - threshold_logit) <= fitted["provisional_delta"]


def combine_evidence(scores, cues, weight):
    """Interpolate toward a named technique only when its caption cue is present."""
    return scores + weight * cues * (1 - scores)


class Detector:
    def __init__(self, directory, device=None, offline=False, use_captions=True):
        from copy import deepcopy

        self.device = get_device(device)
        self.dtype = torch.float32 if self.device.type == "cpu" else torch.float16
        self.fitted = {key: item["value"] for key, item in json.loads((directory / "fitted.json").read_text()).items()}
        self.reference, self.mixed, self.junk = (load_head(directory / f"{name}.joblib")
                                                for name in ("frozen_ref_lr", "mixed_lr", "junk_lr"))
        category = load_head(directory / "modality_head.joblib")
        settings = self.fitted["modality_head"]
        if category.vocab != settings["vocab"] or category.tau != settings["tau"]:
            raise ValueError("The category head and fitted settings disagree on vocabulary or threshold.")
        self.categories = CategoryHead(category)
        self.text = TextEncoder(self.device, offline=offline) if use_captions else None
        vision = load_vision(offline=offline, dtype=self.dtype)
        self.embedding = vision.embeddings.eval().to(device=self.device, dtype=self.dtype)
        self.prefix = vision.encoder.layers[:23].eval().to(device=self.device, dtype=self.dtype)
        frozen = Suffix(vision.encoder.layers[23:], vision.post_layernorm, vision.head)
        self.folds = []
        for i in range(5):
            member = Fold(deepcopy(frozen))
            checkpoint = torch.load(directory / f"sci_fold{i}.pt", map_location="cpu",
                                    mmap=True, weights_only=True)
            member.load_state_dict(checkpoint, assign=True)
            member.suffix.to(device=self.device, dtype=self.dtype)
            member.head.to(device=self.device, dtype=torch.float32)
            self.folds.append(member.eval())
        self.frozen = frozen.eval().to(device=self.device, dtype=self.dtype)

    @torch.inference_mode()
    def predict(self, rows, *, compare_captions=False):
        """Share all six vision passes across the two text conditions during evaluation."""
        if self.text is None:
            captions = np.zeros((len(rows), 384), dtype=np.float32)
        else:
            captions = self.text.encode([caption_text(row) for row in rows])
        tokens = encode_prefix(rows, self.embedding, self.prefix, self.device, self.dtype)
        visual = self.frozen(tokens).cpu().numpy()
        tuned = [fold.suffix(tokens) for fold in self.folds]
        normal = self._score(rows, visual, tuned, captions)
        if compare_captions:
            return normal, self._score(rows, visual, tuned, np.zeros_like(captions))
        return normal

    def _score(self, rows, visual, tuned, captions):
        text = torch.from_numpy(captions).to(self.device)
        logits = torch.cat([fold.head(torch.cat((image, text), dim=1))
                            for fold, image in zip(self.folds, tuned, strict=True)], dim=1).cpu().numpy()
        features = np.concatenate([visual, captions], axis=1)
        ref = lr_score(self.reference, features, logit=True)
        p_sci, scientific, provisional = calibrated_scores(logits, ref, self.fitted)
        p_mixed = lr_score(self.mixed, features)
        p_junk = lr_score(self.junk, visual)
        scores = self.categories.probabilities(features)
        thresholds = self.categories.threshold
        rule = self.fitted.get("technique_calibration", {})
        if rule:
            has_text = captions.any(axis=1)
            cues = caption_evidence([row.caption for row in rows]) & has_text[:, None]
            scores = combine_evidence(scores, cues, rule["weight"])
            thresholds = np.where(has_text, rule["with_text"], rule["without_text"])
        category_rows = select(scores, self.categories.vocabulary, thresholds)
        result = []
        for row, p, is_sci, flag, mixed, junk, image, caption in zip(
                rows, p_sci, scientific, provisional, p_mixed, p_junk, visual, captions):
            is_junk = (row.page == 1 and not row.caption.strip()
                       and (junk >= 0.5 or row.docling_label in {"logo", "icon", "page_thumbnail", "stamp"}))
            labels = next(category_rows)
            result.append({"figure_id": row.figure_id, "p_sci": float(p), "pred_sci": bool(is_sci),
                           "provisional": bool(flag), "p_mixed": float(mixed),
                           "pred_mixed": bool(is_sci and mixed >= self.fitted["t_mixed"]), "is_junk": bool(is_junk),
                           "categories": labels if is_sci else [], "head_categories": labels,
                           "image_vector": image.tolist(), "caption_vector": caption.tolist()})
        return result
