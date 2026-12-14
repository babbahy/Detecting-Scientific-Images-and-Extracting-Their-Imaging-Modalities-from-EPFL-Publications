# Scientific figures in EPFL publications

Detect scientific images in Infoscience PDFs and assign them to 16 broad imaging categories. SigLIP2 encodes the images, BGE encodes captions and in-text mentions, and one-vs-rest logistic regression predicts the categories.

## Run the dashboard

1. Install [uv](https://docs.astral.sh/uv/) and set `INFOSCIENCE_TOKEN` in a local `.env` file. [Token instructions](https://help-infoscience.epfl.ch/api.html#bearer-token)
2. Copy the ten files listed under [What is in the model bundle?](#what-is-in-the-model-bundle) into `models/`. [Versioned bundle on EPFL GitLab](https://gitlab.epfl.ch/center-for-imaging/ml4science-2026/-/tree/10c7625bb089bb5faee70ededb7db1141e4b91e2/models) · [Checksums](metrics/current/results.json)

```sh
uv run --locked --python 3.14 python run.py
```

The runner searches [43 EPFL units](units.txt), downloads one accessible PDF per publication, and scores eligible figures with no per-paper cap. The dashboard opens at `http://127.0.0.1:8501`. Use `--skip-download` for existing PDFs or `--public-only` for public access. The first run downloads the pretrained encoders and Docling models.

## Results

The three configurations were compared on the same 167 figures in Validation Set v1.

| Configuration | F1 | ROC AUC |
|---|---:|---:|
| [Frozen SigLIP2, image-only baseline](metrics/siglip2/results.json) | 0.868 | 0.963 |
| [Fine-tuned ensemble with captions masked](metrics/siglip2_finetuned/results.json) | 0.909 | 0.979 |
| [Fine-tuned ensemble with BGE captions](metrics/current/results.json) | 0.912 | 0.980 |

**Detecting scientific images.** In the original test run, the final model found 94 of 96 scientific figures and incorrectly flagged 10 other figures. That gives **0.940 F1** on Testing Set v2, which contained 207 figures. F1 combines precision and recall. [Saved test results](metrics/current/results.json)

**Assigning imaging categories.** The category classifier scored **0.581 micro-F1** on Validation Set v2. A figure can have several categories, so this measure pools all correct, extra, and missed category assignments before calculating F1.

## What is in the model bundle?

The `.pt` files store trained PyTorch weights. The `.joblib` files store fitted scikit-learn classifiers that use features from the pretrained encoders.

| File | What it does |
|---|---|
| `sci_fold0.pt` to `sci_fold4.pt` | Each stores the last four fine-tuned SigLIP2 blocks, normalization and pooling weights, and a scientific-image prediction layer from one training fold. The two fine-tuned configurations combine all five predictions. |
| `frozen_ref_lr.joblib` | Adds a scientific-image score from frozen image and caption features to the ensemble score. |
| `mixed_lr.joblib` | Flags scientific figures that also contain other content, such as a plot. |
| `junk_lr.joblib` | Helps flag incidental crops such as logos. |
| `modality_head.joblib` | Uses 16 logistic regressions to assign one or more imaging categories to a scientific figure. |
| `fitted.json` | Stores the learned settings, including how scores are combined and where the decision thresholds are set. |

Fitting the image-only baseline creates `models/siglip2_image_lr.joblib` separately.

## Reproduce the experiments

- [labels.zip](labeled_data/labels.zip) contains the original v1 and v2 labels for Training, Validation, and Testing, plus the split IDs and training folds. The scripts read the labels directly from the archive.
- **Start from PDFs.** The commands below reuse local PDFs and fetch missing ones with your Infoscience token. Docling extracts the crops, captions, and mentions. For an exact rerun with the original crops, extract `figures_manifest.parquet` from the archive and pass its path with `--manifest` in place of `--download`. The crops need to be available at the paths listed in the manifest.

V1 and v2 keep the same figures. Claude Haiku generated the initial labels. Claude Opus audited Validation Set v1 and Testing Set v1. For v2, Claude Opus re-reviewed selected training and validation figures and the full test set, with human feedback on ambiguous cases. The revised labels were saved in separate v2 files.

Use `--split testing_set_v1` to evaluate the earlier annotations for the same 207 test figures. Testing Set v2 is the headline evaluation.

Set up the locked Python 3.14 environment once for the commands below.

```sh
uv sync --locked --python 3.14
. .venv/bin/activate
```

**Rerun the validation comparison.** Fit the image-only baseline and evaluate all three configurations with the frozen ensemble in `models/`.

```sh
python -m methods.siglip2 --fit --download
python train.py prepare --split validation_set_v1 --download
python train.py evaluate --baseline models/siglip2_image_lr.joblib --out data/validation_results.json
```

**Retrain the final model.** The new bundle and cross-validation metrics go to `data/trained_models/`.

```sh
python train.py prepare --download
python train.py fit
```

**Rerun the headline test.** Testing Set v2 contains 207 figures from 28 papers. To download missing PDFs, use an Infoscience token with access to the test papers. After the downloader connects, it reports any unavailable papers by Infoscience ID in `data/ingest/split_download.json`.

```sh
python train.py prepare --split testing_set_v2 --download --workers 1
python train.py evaluate --dataset data/prepared_testing_set_v2.parquet --out data/test_results.json
```

The evaluation uses the original bundle in `models/` by default. Pass `--models data/trained_models` to use a retrained bundle. The preparation command uses one Docling worker to limit memory use. Processing the PDFs again can produce slightly different crops and text, which can affect the scores.

## Code map

- [run.py](run.py) handles downloading, figure extraction, scoring, and the dashboard. Docling extracts crops and text. Corpus preparation filters unreadable and small crops and cross-paper near-duplicates.
- [train.py](train.py) prepares the labeled splits, generates features, trains, and evaluates. The baseline uses five paper-grouped folds. The final model uses five unit-grouped folds, with calibration and threshold selection from out-of-fold predictions. The training recipe was reconstructed from the original specification.
- [methods/](methods/) contains the three scoring configurations. [categories/head.py](categories/head.py) handles broad categories. [metrics/](metrics/) has one short result summary per configuration, with references to the original evaluation records.

The release pins the encoder checkpoints and Python dependencies. [SigLIP2 checkpoint](https://huggingface.co/google/siglip2-so400m-patch14-384/tree/e8e487298228002f3d8a82e0cd5c8ea9c567f57f) · [BGE checkpoint](https://huggingface.co/BAAI/bge-small-en-v1.5/tree/5c38ec7c405ec4b44b94cc5a9bb96e735b38267a) · [Docling](https://github.com/docling-project/docling) · [Dependency lock](uv.lock)
