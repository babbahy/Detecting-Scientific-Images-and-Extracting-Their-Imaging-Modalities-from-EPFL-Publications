# Scientific images and imaging techniques in EPFL papers

The system detects scientific images in EPFL publications and assigns one or more imaging categories to each positive figure. It returns **Unknown** when no technique reaches the fitted threshold. Negative figures receive no technique.

## Reproduce the submission

The repository includes the exact test inputs and labels. Get the final weights and checksum from the team's SWITCH FileSender delivery. Put both files in the repository root. On Linux or WSL with [uv](https://docs.astral.sh/uv/), run

```sh
uv sync --locked --python 3.14
. .venv/bin/activate
sha256sum -c final-weights.zip.sha256
unzip final-weights.zip
export HF_HOME="$PWD/data/hf"
python -m unittest discover -s tests -v
OMP_NUM_THREADS=10 OPENBLAS_NUM_THREADS=1 python train.py evaluate --offline --device cpu --batch-size 4 --resume
```

The last command evaluates both caption settings in one pass and writes `data/evaluation.json`. Repeat it after an interruption to resume. For GPU inference use `--device cuda`. Floating-point results may vary across devices. The test needs no Infoscience token, PDFs or encoder downloads. The locked dependencies must be installed first.

The SHA-256 of `final-weights.zip` is `00aa6b57525c60de97c9d36ed120ade70f794e0e5b67e9c8df50361134622b73`. The archive contains one ensemble and its two pretrained encoders. Five fine-tuned vision suffixes share a backbone. The remaining files in `models/` hold the reference, mixed, junk and technique classifiers and their calibration. Only load trusted checkpoints.

## Label versions and tasks

[labels.zip](labeled_data/labels.zip) contains two folders, `v1/` and `v2/`. Each has `training/`, `validation/` and `testing/`. In each split, join `scientific.csv` (binary detection, all figures) to `techniques.csv` (one column per technique, scientific positives only) by `figure_id`. A positive with no supported target is marked `Unknown`. It is excluded from supervised technique fitting. Multiple techniques can be present together.

| Split and source | Binary rows per version | Technique rows v1 | Technique rows v2 |
|---|---:|---:|---:|
| Training, original | 2,554 | 858 | 857 |
| Validation, original | 167 | 67 | 66 |
| Validation, benchmark development | 129 | 67 | 67 |
| Testing, benchmark | 523 | 257 | 257 |

Use the validation `source` column to distinguish the original comparisons from benchmark development. The two cohorts have separate purposes and scores. The Parquet files at the ZIP root retain historical inputs, including evidence for training. The old 207-row testing table is for historical comparisons only.

V1 records the supplied original annotations and the first AI-assisted pass on the new benchmark. V2 retains the supplied revisions on original data. **Human review of new benchmark labels is pending.** Those v2 rows currently match v1. For review, keep IDs fixed and edit the two v2 tables together. The benchmark commands read v2 by default. Use `--label-version v1` with `tune` or `evaluate` to select the first pass. Recompute metrics after any label corrections.

## Independent benchmark

[benchmark.parquet](labeled_data/benchmark.parquet) stores the 384×384 RGB input as lossless PNG bytes, the source, caption, mentions, labels and fixed split for each figure. The evaluation checks its SHA-256 before loading data.

| Split | Labs | Papers | Figures | Scientific | Techniques present |
|---|---:|---:|---:|---:|---:|
| Development | 27 | 27 | 129 | 67 | 13 |
| Test | 36 | 111 | 523 | 257 | 16 |

The original training and validation papers remain separate. We excluded archived paper IDs and matching titles, screened image hashes against the archive and removed near duplicates within the new pool at Hamming distance ≤4. The split holds out entire papers. We took up to six figures per paper. For labs with at least three papers, we sampled up to one development paper per lab over 1,500 trials (NumPy seed 2026). Selection maximized the sum of development class counts capped at three per class while keeping at least four positives per technique in test. Ties favored more development papers and then counts closest to 18% of each class. The largest test lab contributes 26 figures (5%). The sample deliberately targets rare techniques. It does not estimate their prevalence across EPFL. Four positives still give a very uncertain recall estimate.

**Sources and credits.** We selected CC BY papers from [EPFL Infoscience](https://infoscience.epfl.ch/), matching DOIs through [Europe PMC](https://europepmc.org/) and [NCBI](https://pmc.ncbi.nlm.nih.gov/tools/idconv/) to the [PMC Open Access collection](https://pmc.ncbi.nlm.nih.gov/tools/pmcaws/). The `authors`, `title`, `doi` and `license` fields credit each paper. For PMC records, append `figure_id` to `https://pmc-oa-opendata.s3.amazonaws.com/` for the source image. We used the published figure caption and up to three paragraphs citing the figure. For selected additional EPFL PDFs we cropped the figure and retained a caption excerpt. The ID includes publication UUID, page, figure number and crop coordinates in a 215-unit-wide page. This extends the original units with LASTRO, CCLAB, CRYOS and LMTS. All images were padded and resized as described below. This benchmark evaluates classification on extracted figures. It does not measure Docling extraction quality.

**Labels.** AI-assisted annotation used the images and accompanying text before inference. Human review is pending. An acquired image or spatial measurement counts as scientific, including when mixed with diagrams or plots. Schematic-only figures, simulations, equipment photographs and plots alone are negative. Positive figures can have multiple supported techniques. Unclear examples were excluded. The labels are provisional and may share evidence with the caption model.

**Calibration.** Run `python train.py tune --offline --device cpu --batch-size 4` to reproduce the search on the 67 scientific development figures. The classification head combines its output with explicit technique terms in the caption. For a named technique, the adjusted score is `p + weight × (1 − p)`. The search maximizes the mean of macro- and micro-F1 on development positives. The selected weight of 0.5 lifts every explicit match above the 0.4 text-enabled cutoff. This can recover rare labels but also adds false positives when the caption refers to another panel. With no text, the cutoff stays at 0.5 and both text features and cues are disabled. These scores are used for ranking and thresholding. No test predictions are used in selection.

| Development (67 scientific figures) | Exact-set accuracy | Macro-F1 | Micro-F1 | Unknown |
|---|---:|---:|---:|---:|
| Original head with captions | .373 | .486 | .625 | 11 |
| Selected rule with captions | .403 | .681 | .745 | 5 |
| Captions masked | .358 | .418 | .630 | 10 |

## Original data and tasks

[labels.zip](labeled_data/labels.zip) contains the annotations, split IDs, folds, crop paths, captions, mentions and perceptual hashes. The image files come from the original PDFs. Claude Haiku generated the initial annotations and Claude Opus revised them with human feedback on ambiguous cases. Versions v1 and v2 refer to the same crops.

| V2 split | Papers | Detection examples | Scientific | Scientific with a supported technique |
|---|---:|---:|---:|---:|
| Training | 369 | 2,554 | 857 | 855 |
| Validation | 23 | 167 | 66 | 66 |
| Test before filtering | 28 | 207 | 96 | 96 |
| Test after filtering | 28 | 200 | 94 | 94 |

- **Detection** uses all eligible crops. A mixed figure contains an acquired image alongside plots, diagrams or renders. A plot or schematic alone is negative.
- **Technique classification** uses scientific positives with supported labels. [The mapping](categories/head.py) groups free-text annotations into 16 categories, covering 855 of 857 training positives. Generic tomography and ultrasound have no supported target. Electron ptychography maps to electron microscopy. X-ray phase contrast and X-ray holography map to X-ray imaging.
- **Splits** are disjoint by paper. Seven test figures have a perceptual hash within four bits of a training figure. Evaluation excludes them before scoring any model. Only nine categories occur in this original test. The independent benchmark above replaces it for final evaluation.

## Preprocessing

1. [The downloader](download_papers_infoscience_api.py) uses the [Infoscience API](https://help-infoscience.epfl.ch/api.html#bearer-token) to fetch one accessible PDF per publication UUID. Training and evaluation request only the selected split.
2. [Docling](convert_papers_docling.py) extracts pictures and captions at 2× scale in batches of 32 pages, with OCR and table structure recognition disabled. Limits are 200 MiB and 500 pages per PDF. Figure numbers link up to eight body sentences of at most 600 characters each.
3. [Corpus indexing](run.py) drops unreadable crops and crops with a side below 100 pixels. It links perceptual hashes within four bits and removes clusters spanning three or more papers. Labeled reconstruction instead matches archived crops within a paper using the hash and dimensions (±3 pixels). Renumbered figures require a unique match. The archived text is retained.
4. Center each RGB crop on white square padding, resize bicubically to 384×384 and normalize each channel by `(x/255 - 0.5)/0.5`. [SigLIP 2](https://huggingface.co/google/siglip2-so400m-patch14-384/tree/e8e487298228002f3d8a82e0cd5c8ea9c567f57f) produces a normalized 1,152-dimensional image vector. [BGE-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5/tree/5c38ec7c405ec4b44b94cc5a9bb96e735b38267a) encodes the caption followed by mentions, truncated at 256 tokens. The normalized 384-dimensional CLS vector is replaced by zeros when text is missing.

## Reconstruct the original experiments

Set `INFOSCIENCE_TOKEN` in an untracked `.env` file. Use `--download public` for public access. Existing PDFs and metadata in `downloads/<unit>/<paper UUID>/` are reused. With original crops, replace `--download` with `--manifest path/to/figures_manifest.parquet` from the ZIP. Crop paths can be absolute or relative to the repository.

```sh
python train.py prepare --download --workers 1
python train.py prepare --split validation_set_v2 --download --workers 1
python train.py compare
python train.py evaluate --dataset data/prepared_validation_set_v2.parquet --out data/validation.json
python train.py prepare --split testing_set_v2 --download --workers 1
python train.py evaluate --dataset data/prepared_testing_set_v2.parquet --out data/test.json
```

**Baselines.** The comparison uses [ResNet-18](https://pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html), [DINOv2-base](https://huggingface.co/facebook/dinov2-base/tree/f9e44c814b77203eaa57a6bdbbd535f21ede1415) and SigLIP 2 on identical v2 figures. ResNet and DINO use 224-pixel inputs with ImageNet normalization. Standardized logistic regression uses normalized pooled features and five stratified paper-grouped folds (seed 0). Out-of-fold ROC AUC selects C from 0.01, 0.03 and 0.1. Out-of-fold F1 determines the cutoff. Technique baselines use balanced one-vs-rest regression with C=0.01 and threshold 0.5. Comparison prints metrics without saving checkpoints. The supplied model uses SigLIP 2 because its fine-tuned layers and calibration are specific to that backbone.

**Retraining.** Run `python train.py fit` after training preparation. [train.py](train.py) caches the first 23 vision blocks and trains the last four blocks, normalization, pooling and binary head for one epoch per unit-grouped fold with 30% text dropout. Out-of-fold predictions determine fusion, calibration and cutoffs. The modality head selects regularization, text masking and cutoff by mean micro-F1 with and without text. Use `--models data/trained_models` to evaluate the new bundle. The corrected targets and abstention rule can change the fitted parameters.

## Historical results

The [original detection results](metrics/) used Training v1 for the baseline and Training v2 for the ensemble. Masking removes captions and mentions at inference from the same ensemble. The original test score includes the seven overlapping crops and does not describe the filtered test.

| Detection | Evaluation | Accuracy | Macro-F1 | Micro-F1 | Scientific F1 | ROC AUC |
|---|---|---:|---:|---:|---:|---:|
| Frozen SigLIP 2 | Validation v1 | .898 | .893 | .898 | .868 | .963 |
| Fine-tuned, text masked | Validation v1 | .928 | .925 | .928 | .909 | .979 |
| Fine-tuned + BGE | Validation v1 | .928 | .926 | .928 | .912 | .980 |
| Fine-tuned + BGE | Original test v2, 207 figures | .942 | .942 | .942 | .940 | .980 |

BGE adds a compact frozen English representation. Captions can identify visually similar techniques but may be missing or describe a different panel. On Validation v1, text recovered two additional scientific figures and added two false alarms, leaving accuracy unchanged.

**Text alone.** Run `python train.py compare --text` using the packaged captions and mentions. On Validation v2, the text-only detector achieved .667 scientific F1 and .641 accuracy. The separate technique classifier abstained on 14 scientific crops with missing text and two more below the cutoff.

| Validation v2, 66 scientific figures | Exact-set accuracy | Macro-F1 | Micro-F1 |
|---|---:|---:|---:|
| Always predict fluorescence | .258 | .057 | .344 |
| BGE text only | .288 | .403 | .516 |

**Technique metrics.** Evaluation reports both end-to-end results and results on known scientific positives before detector gating. Accuracy requires an exact set match. Micro-F1 pools assignments. Macro-F1 averages over categories with reference support. Per-class results include support, precision, recall and F1. Unknown counts as an abstention and missed reference techniques remain false negatives. The original .581 validation micro-F1 used forced predictions and the earlier mapping.

## Local dashboard

Run `python run.py` to index [43 units](units.txt) and open the existing dashboard. Use `--skip-download` to reuse papers or `--dashboard-only` to open an existing index.

The implementation uses [Docling](https://github.com/docling-project/docling), [PyTorch](https://pytorch.org/), [Transformers](https://github.com/huggingface/transformers), [scikit-learn](https://scikit-learn.org/), [ImageHash](https://github.com/JohannesBuchner/imagehash), [DuckDB](https://duckdb.org/) and [Streamlit](https://streamlit.io/). Versions are pinned in [uv.lock](uv.lock).
