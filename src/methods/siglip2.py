"""Frozen SigLIP2 image features with the original logistic regression baseline."""
from __future__ import annotations

import argparse
from io import BytesIO
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch.nn.functional import normalize

from methods.current import ROOT, get_device, letterbox, load_vision, to_tensor

CHECKPOINT = ROOT / "data" / "siglip2_image_lr.joblib"
THRESHOLD = 0.42356


@torch.inference_mode()
def encode(paths, offline, device=None, backbone="siglip2", batch_size=16):
    """Frozen pooled features using the same full crop for each backbone."""
    device = get_device(device)
    size = 224
    mean, std = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
    if backbone == "siglip2":
        vision = load_vision(offline=offline)
        size, mean, std = 384, (0.5,) * 3, (0.5,) * 3
    elif backbone in ("resnet18", "resnet50"):
        from torchvision import models

        weights = (models.ResNet18_Weights.IMAGENET1K_V1 if backbone == "resnet18"
                   else models.ResNet50_Weights.IMAGENET1K_V2)
        if offline and not (Path(torch.hub.get_dir()) / "checkpoints" / Path(weights.url).name).is_file():
            raise FileNotFoundError(f"{backbone} weights are missing from the torch cache.")
        vision = getattr(models, backbone)(weights=weights)
        vision.fc = torch.nn.Identity()
    elif backbone == "dinov2":
        from transformers import AutoModel

        vision = AutoModel.from_pretrained("facebook/dinov2-base",
            revision="f9e44c814b77203eaa57a6bdbbd535f21ede1415", local_files_only=offline, use_kernels=False)
    else:
        raise ValueError(f"Unknown backbone {backbone}")
    vision.eval().to(device)
    vectors = []
    for i in range(0, len(paths), batch_size):
        images = torch.stack([to_tensor(letterbox(ROOT / path, size), mean, std)
                              for path in paths[i:i + batch_size]])
        output = vision(images.to(device))
        pooled = output if backbone.startswith("resnet") else output.pooler_output
        vectors.append(normalize(pooled.float()).cpu().numpy())
    return np.concatenate(vectors)


def predict(checkpoint, features):
    model, threshold = ((checkpoint["model"], checkpoint["threshold"]) if isinstance(checkpoint, dict)
                        else (checkpoint, THRESHOLD))
    scores = model.predict_proba(features)[:, 1]
    return scores, scores >= threshold


def fit_baseline(features, truth, papers):
    from train import best_f1_threshold, binary_metrics

    folds = list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0).split(features, truth, papers))
    best = None
    for c in (0.01, 0.03, 0.1):
        model = make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=3000))
        scores = np.empty(len(truth))
        for train, val in folds:
            model.fit(features[train], truth[train])
            scores[val] = model.predict_proba(features[val])[:, 1]
        auc = roc_auc_score(truth, scores)
        if best is None or auc > best["out_of_fold"]["roc_auc"]:
            threshold = best_f1_threshold(truth, scores)
            best = {"model": model.fit(features, truth), "C": c, "threshold": threshold,
                    "out_of_fold": binary_metrics(truth, scores, scores >= threshold)}
    return best


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--fit", type=Path, nargs="?", const=True,
                        help="Fit with the archived Training Set v1 targets or an explicit Parquet label file")
    action.add_argument("--image", type=Path, help="Figure to score")
    parser.add_argument("--manifest", type=Path, help="Original training manifest with image paths")
    parser.add_argument("--download", choices=["authenticated", "public"], nargs="?", const="authenticated",
                        help="Download only the missing training papers before extracting figures")
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--device", choices=["cpu", "cuda", "mps"])
    args = parser.parse_args()
    if args.fit:
        from train import TRAINING, archived, check_ids, figure_inputs, membership

        if args.checkpoint.exists():
            parser.error(f"{args.checkpoint} already exists. Choose a new --checkpoint.")
        try:
            source = BytesIO(archived("training_set_v1.parquet")) if args.fit is True else args.fit
            roster = membership(TRAINING)
            labels = pd.read_parquet(source)
            check_ids(labels, set(roster.figure_id), "Baseline labels")
            if args.manifest or args.download or "image_path" not in labels:
                paths = figure_inputs(roster, args.manifest, download_mode=args.download)[["figure_id", "image_path"]]
                labels = labels.drop(columns="image_path", errors="ignore")
                labels = labels.merge(paths, on="figure_id", validate="one_to_one")
        except (FileNotFoundError, ValueError, KeyError) as error:
            parser.error(str(error))
        if "is_scientific_image" not in labels or not labels.is_scientific_image.isin([0, 1]).all():
            parser.error("Baseline labels need a binary is_scientific_image column.")
        missing = sum(not isinstance(path, str) or not (ROOT / path).is_file() for path in labels.image_path)
        if missing:
            parser.error(f"{missing} original image crops are missing.")
        checkpoint = fit_baseline(encode(labels.image_path.tolist(), args.offline, args.device),
                                  labels.is_scientific_image.to_numpy(),
                                  roster.set_index("figure_id").loc[labels.figure_id, "paper_id"])
        args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(checkpoint, args.checkpoint)
        print(args.checkpoint)
        print(json.dumps({key: checkpoint[key] for key in ("C", "threshold", "out_of_fold")}, indent=2))
    else:
        if not args.checkpoint.is_file():
            parser.error(f"Missing {args.checkpoint}. Use --fit with the archived labels and original image crops.")
        features = encode([args.image.resolve()], args.offline, args.device)
        scores, predicted = predict(joblib.load(args.checkpoint), features)
        print(json.dumps({"scientific_figure_probability": float(scores[0]), "scientific_figure": bool(predicted[0])}))


if __name__ == "__main__":
    main()
