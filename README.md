# Scientific images and imaging techniques in EPFL papers

CS-433 Project 2 (ML4Science), hosted by the EPFL Center for Imaging. The system answers two questions about a figure extracted from an EPFL publication:

1. **Scientific or not:** does the figure contain an image acquired by an instrument (a micrograph, a scan, a photograph used as data), as opposed to a plot, a schematic or a render?
2. **Technique:** which of 16 imaging techniques produced it? Several can apply; the model answers **Unknown** when none is confident enough.

The report is in [report/report.pdf](report/report.pdf). This README explains how to reproduce its tables, figure and counts; the labels themselves come from language models and cannot be regenerated exactly (see [the datasheet](datasets/DATASHEET.md)).

## For the marker: run our model

**[Download the project archives from SWITCH FileSender](https://filesender.switch.ch/filesender2/?s=download&token=15a7a912-b30f-4272-8ed5-08bd775b74f2)**

| Archive | Contents | Size |
|---|---|---:|
| `models.zip` | Final trained model weights | 1.52 GB |
| `figures.zip` | Training and evaluation images | 0.89 GB |
| `dashboard.zip` | Predictions and thumbnails for 34,305 figures | 0.36 GB |

Place the downloaded archives in the repository root. The setup below uses macOS or Linux, Python 3.14 and [uv](https://docs.astral.sh/uv/). For the dashboard alone (option C), you only need `dashboard.zip` and can skip `unzip models.zip`.

```sh
uv sync --locked --python 3.14 && . .venv/bin/activate
shasum -a 256 -c --ignore-missing archives.sha256   # checks the archives you downloaded
unzip models.zip                                     # our model, in data/models/
```

The first run downloads the public SigLIP 2 and BGE-small encoders from Hugging Face (and, for option B, Docling's models).

**A. On our dataset, already available.** `figures.zip` holds the images of the 3,766 labelled figures; their labels are in `datasets/`.

```sh
unzip figures.zip
python finetune.py evaluate --split test   # our model on the 565 test figures, a few minutes
python tables.py --split test              # results table, next to the baselines: metrics/results_test.md
```

`--split val` and `--split rare_test` do the same for validation and the rare-technique set. The scores are in `metrics/finetuned/<split>.json` and the prediction for every figure in `data/models/predictions_<split>.parquet`.

**B. On papers retrieved from Infoscience.** No `figures.zip` needed, but downloading needs an Infoscience API token: `cp .env.example .env`, then paste a token (the file says how to get one).

```sh
python pipeline.py all --work data/demo --units LBEN --papers 3 --new-only --max-pages 30
```

This downloads the three newest LBEN papers that are not in our dataset, extracts their figures with Docling, runs our model on every figure and opens the dashboard on http://localhost:8501, in a few minutes. Any lab code of `units.txt` works; leave out `--units` and `--papers` to process every paper ([details](#run-the-whole-system-papers--docling--our-model--dashboard)). Without a token, save a PDF from its Infoscience page in a browser and use it instead:

```sh
python pipeline.py add paper.pdf --uuid <id at the end of its Infoscience link> --unit LBEN --work data/demo
python pipeline.py all --work data/demo --skip-download
```

**C. The delivered results on the imaging labs' papers.** `dashboard.zip` (0.36 GB) holds our model's scores and thumbnails for the 34,305 corpus figures (at most 10 per paper) of 4,973 papers from the 38 labs that have publications:

```sh
unzip dashboard.zip && streamlit run dashboard.py
```

## Results

Test split of our dataset (565 figures from 103 papers, 194 scientific). The models below were scored on it once, after all choices were made (validation chose the encoder; cutoffs, calibration and caption fusion were fitted out of fold on the training set); the rows marked check or ablation, and the dashboard's choice of the caption variant, came after (`ablation.py`). 44 of the 103 test papers were in the earlier label set on which the fine-tuning settings were chosen; without them the conclusions hold (`python ablation.py --overlap`). Full tables with intervals and per-technique scores: [validation](metrics/results_val.md), [test](metrics/results_test.md), [rare techniques](metrics/results_rare_test.md).

| Model | Scientific F1 | ROC AUC | Technique micro-F1 | Technique exact match |
|---|---:|---:|---:|---:|
| Majority class / most frequent technique | 0.000 | 0.500 | 0.326 | 0.247 |
| ResNet-50, frozen | 0.755 | 0.910 | 0.445 | 0.222 |
| DINOv2-base, frozen | 0.829 | 0.957 | 0.496 | 0.247 |
| SigLIP 2 so400m, frozen | 0.876 | 0.973 | 0.599 | 0.345 |
| SigLIP 2 frozen, wider C grid (C = 0.003, check) | 0.890 | 0.977 | – | – |
| SigLIP 2 frozen, balanced weights, cutoff 0.6 (check) | – | – | 0.611 | 0.371 |
| SigLIP 2 frozen, mild class weights (ablation) | – | – | 0.618 | 0.387 |
| BGE-small, caption only | 0.675 | 0.859 | 0.530 | 0.227 |
| SigLIP 2 frozen + BGE | 0.873 | 0.973 | 0.634 | 0.397 |
| **SigLIP 2 fine-tuned (image only)** | 0.899 | 0.983 | 0.619 | 0.402 |
| SigLIP 2 fine-tuned + BGE | 0.908 | 0.984 | 0.662 | 0.485 |

The image-only fine-tuned model was selected on validation; the dashboard uses the fine-tuned + BGE model, a choice made after seeing the test split. The ablation row uses the fine-tuned model's milder class weights on frozen features: it shows that the weights alone remove 44% of false technique labels (122 to 68), and fine-tuning five more (`ablation.py`; `python ablation.py --checks` adds a tuned cutoff for the balanced weights, a wider C grid and paired tests). Labels were produced by language models (see [the datasheet](datasets/DATASHEET.md)); a team member reviewed 67 validation figures and agreed with every label (detection, mixed flag and techniques). `experiments/dataset/verify/verify.py` re-checks the dataset independently of the scripts that built it ([report](datasets/VERIFICATION_REPORT.md)).

## Setup

Tested on macOS (Apple silicon) with Python 3.14 and [uv](https://docs.astral.sh/uv/) 0.11. All package versions are pinned in `uv.lock`.

```sh
uv sync --locked --python 3.14
. .venv/bin/activate
python -m unittest discover -s tests
```

Download the archives you need from [SWITCH FileSender](https://filesender.switch.ch/filesender2/?s=download&token=15a7a912-b30f-4272-8ed5-08bd775b74f2) and place them in the repository root. Verify their checksums and extract the downloaded files.

```sh
shasum -a 256 -c --ignore-missing archives.sha256
unzip figures.zip      # downloads/ (3,944 figure images, 0.89 GB) and data/corpus_manifest.parquet: the dataset's images
unzip models.zip       # data/models/ (10 fine-tuned fold models and fitted.joblib, 1.5 GB): our model
unzip dashboard.zip    # data/corpus/ (scores and thumbnails of the 34,305 corpus figures, 0.36 GB): for the dashboard
```

The public encoders (SigLIP 2 so400m-patch14-384, DINOv2-base, BGE-small-en-v1.5 from Hugging Face; ResNet-50 from torchvision) are downloaded on first use. Add `--offline` to any command to forbid downloads once they are cached.

## Reproduce the results

Run from the repository root. Figure images are read from `downloads/`; pass `--images <folder>` if they live elsewhere.

```sh
# 1. Baselines: frozen encoders + logistic regression (about 15 min on a laptop, features are cached)
python baselines.py --split val  --backbones resnet50 dinov2 siglip2 bge siglip2+bge
python baselines.py --split test --backbones resnet50 dinov2 siglip2 bge siglip2+bge

# 2. Our model, from the delivered weights (about 5 min per split)
python finetune.py evaluate --split val
python finetune.py evaluate --split test
python finetune.py evaluate --split rare_test
python baselines.py --split rare_test --backbones resnet50 dinov2 siglip2 bge siglip2+bge

# 3. Checks made after the test evaluation (metrics/ablation/), each in seconds on the CPU except --folds:
python ablation.py            # class-weight ablation (frozen SigLIP 2 with the milder weights)
python ablation.py --checks   # tuned cutoff for the balanced weights, wider C grid, paired tests
python ablation.py --rules    # baselines without learning: Docling's figure label, caption keywords
python ablation.py --enrichment  # technique classifiers with and without the 110 added rare-technique figures
python ablation.py --wider-c     # frozen detectors of all three encoders refitted with the best C of the wider grid
python ablation.py --fitting  # over/underfitting: train vs out-of-fold AUC along C, learning curve
python ablation.py --overlap  # held-out papers that were in the earlier label set; test scores without them
python ablation.py --folds    # each detection fold model alone (about 7 min, uses the token caches of step 2)

# 4. Tables in metrics/results_<split>.md
python tables.py --split val
python tables.py --split test
python tables.py --split rare_test

# 5. Compile the report with pdfLaTeX (IEEEtran and TikZ). Tables, plots and references are in report.tex.
(cd report && pdflatex report.tex && pdflatex report.tex)
```

To retrain instead of using the delivered weights (about one hour on an Apple-silicon laptop; overwrites `data/models/`):

```sh
python finetune.py fit
```

`python finetune.py fit --limit 160 --work data/models_smoke` runs the whole training path on 160 figures in a few minutes as a check. Floating-point results can differ slightly between devices.

`data/models/` also keeps, as a record, the copies of the scripts saved when the models were trained and, in `test_run_code.sha256`, the hashes of the scripts used for the single test run. Both differ from the scripts at the repository root, which were tidied and extended afterwards (for example the rare-technique evaluation and the checks of `ablation.py`).

## Dashboard

`dashboard.py` lets the Center for Imaging browse the scientific images of the corpus (34,305 figures from 4,973 papers of the labs in `units.txt`) by lab and technique: a lab × technique map, a gallery of thumbnails linked to Infoscience, and per-technique reliability. Two sliders set the thresholds, "confidence" for scientific-or-not and "strictness" for techniques, and the page shows the precision and recall on the validation split at those thresholds. Techniques with fewer than 10 validation figures are flagged as unreliable.

```sh
# Scores already computed (data/corpus/, delivered in dashboard.zip):
streamlit run dashboard.py
```

To compute these scores yourself, from the papers, see the next section.

## Run the whole system: papers → Docling → our model → dashboard

`pipeline.py` runs every stage on EPFL papers. It needs the setup above and `models.zip` unzipped (our model in `data/models/`; `figures.zip` is not needed). Downloading papers needs an Infoscience API token: `cp .env.example .env`, then paste a token (the file says how to get one). Without a token Infoscience answers automated requests with a CAPTCHA. Every step resumes where it stopped and skips work already done.

```sh
# A quick check on a few papers, in a separate folder (a few minutes):
python pipeline.py all --work data/demo --units LBEN --papers 3 --new-only --max-pages 30

# Everything: all papers of the 43 labs in units.txt (about 5,000 PDFs, 44 GB), then the dashboard.
python pipeline.py all --workers 2 --processes 3 --half
```

`all` runs the steps below in order and then opens the dashboard on http://localhost:8501. Each step can also be run on its own (add the same `--work` folder to each):

| Step | Command | Writes (under `--work`, by default the repository root) |
|---|---|---|
| 1. Papers | `python pipeline.py download` (options `--units LBEN LSENS`, `--papers N` per lab, newest first, `--new-only` to skip papers of our dataset, `--max-pages P`) | `downloads/<lab>/<paper uuid>/`: the PDF and `meta.json` |
| 1, by hand | `python pipeline.py add paper.pdf --uuid <uuid> --unit LBEN --title "..." --year 2024`, for a PDF saved in a browser from `https://infoscience.epfl.ch/entities/publication/<uuid>` | the same |
| 2. Docling | `python pipeline.py convert --workers 2` | `downloads/.../docling/`: figure images, captions, markdown |
| 3. Figure table | `python pipeline.py manifest`: drops figures under 100 pixels and near-duplicates found in 3+ papers, links the sentences that cite each figure, marks figures of our dataset | `data/corpus_manifest.parquet` |
| 4. Our model | `python pipeline.py score --processes 3 --half`: fine-tuned SigLIP 2 + BGE captions, the probability that each figure is scientific and 16 technique scores | `data/corpus/scores.parquet`, `data/corpus/thumbs/` |
| 5. Dashboard | `python pipeline.py dashboard` (or `streamlit run dashboard.py -- --data <work>/data/corpus`) | – |

`python pipeline.py status` shows how far each step got. Steps 2 to 4 are the code that built the delivered corpus: on three papers, Docling re-extracted 18 of their 19 kept figures pixel for pixel. Docling and scoring dominate the run time; on an Apple-silicon laptop the full corpus takes about a day. `--workers` (PDFs converted at the same time, about 3 GB of memory each, default 2) and `--processes` (copies of our model sharing the figures in chunks of 512, about 4 GB each, default 1) only make the run faster: the scores are the same with any number. The dashboard's precision and recall on validation need the validation figures: when they are available (`figures.zip`, or a full run at the repository root), `score` also writes `data/corpus/val_scores.parquet`; without them the dashboard says so.

## Code organisation

| File | Role |
|---|---|
| `common.py` | Loads the dataset, extracts and caches frozen features, computes all metrics and bootstrap intervals. |
| `baselines.py` | Majority class and the frozen-encoder baselines (ResNet-50, DINOv2, SigLIP 2, BGE, SigLIP 2 + BGE). |
| `finetune.py` | Partial fine-tuning of SigLIP 2 (one model per task, five paper-grouped folds), calibration, caption fusion, evaluation. |
| `tables.py` | Turns the JSON metrics into the Markdown tables above. |
| `ablation.py` | Checks run after the test evaluation: frozen SigLIP 2 with the fine-tuned model's class weights, single fold models, a tuned cutoff, a wider C grid and paired tests. |
| `score_corpus.py` | Scores every corpus figure with the dashboard model (fine-tuned SigLIP 2 + BGE) and writes thumbnails. |
| `dashboard.py` | Streamlit dashboard over those scores (`--data` picks another scored folder). |
| `pipeline.py` | Runs the whole system on any set of papers: Infoscience download, Docling, figure table, our model, dashboard. |
| `report/` | PDF and self-contained LaTeX source. Tables and plots use the saved results in `metrics/`. |
| `datasets/` | The dataset: `detection/` and `modality/` tables, `DATASHEET.md`, the labelling rubric in `prompts/`, and the raw model labels in `work/`. |
| `experiments/dataset/` | Scripts that built the dataset (see below). |
| `methods/`, `categories/`, `train.py` | Code of the earlier pipeline. The scripts above reuse its helpers (image preprocessing, encoders, classifier heads, calibration); `train.py` itself imports `run.py`, the earlier pipeline's entry point, so both stay in the root. |
| `download_papers_infoscience_api.py`, `convert_papers_docling.py` | Download papers from Infoscience and extract figures and captions with Docling (used by `pipeline.py`). |

## Method in brief

- **Preprocessing:** each figure is pasted on a white square, resized (bicubic) to the encoder's input size and normalised. Text is the caption plus the sentences citing the figure, truncated to 256 tokens.
- **Baselines:** standardised frozen features and L2 logistic regression. For scientific-or-not, C is chosen in {0.01, 0.03, 0.1} by out-of-fold ROC AUC and the cutoff by out-of-fold F1 (five folds grouped by paper). For techniques, one class-balanced classifier per technique, C = 0.01, cutoff 0.5.
- **Fine-tuning:** the first 23 of 27 SigLIP 2 blocks are frozen and their output cached; the last four blocks, the pooling head and a linear layer are trained for one epoch with AdamW (batch 16, peak learning rate 1e-3 for the linear layer and 2e-5 for the blocks, weight decay 0.05, one-cycle schedule). Two separate models are trained, one per task, each five times on paper-grouped folds; the five models are averaged at inference. Out-of-fold predictions fit the Platt calibration and the cutoffs (0.506 for scientific-or-not, 0.5 for techniques).
- **Captions:** a caption-only classifier on BGE features is combined with the image score by a logistic regression per output on three inputs (image logit, text logit, text present), fitted out of fold.
- **Evaluation:** 95% bootstrap intervals over held-out papers (1,000 resamples, seed 0) and paired bootstrap differences between models.

## Dataset

3,766 figures from 534 papers of 38 EPFL labs, split by paper into train / validation / test (2,635 / 566 / 565), plus 110 extra training figures for rare techniques and a separate 68-figure rare-technique test set. [DATASHEET.md](datasets/DATASHEET.md) documents sampling, de-duplication, labelling, annotator agreement and limitations.

The dataset tables are in the repository. To rebuild them from the corpus:

1. `python pipeline.py download` and `python pipeline.py convert` download the papers of the labs in `units.txt` and extract figures (needs an Infoscience API token in `.env`, see `.env.example`; the full corpus is 44 GB).
2. `data/corpus_manifest.parquet` (in `figures.zip`; `python pipeline.py manifest` rebuilds it from the downloaded papers) lists every extracted figure after size filtering and cross-paper de-duplication.
3. `experiments/dataset/01_sample.py` samples papers and makes the split; `02_fewshot.py` and `02_topup_candidates.py` prepare the rubric examples and rare-technique candidates; `03_assemble.py` merges the labels and writes the tables and the datasheet; `04_merge_human.py` merges human corrections made with `review_app.py`.
4. Labelling itself was done by Claude Haiku and Claude Opus with the rubric in `datasets/prompts/prompt.md`; their raw answers are kept in `datasets/work/`, so step 3 can be rerun without calling a model.

## Limitations

- Labels come from language models. A team member checked 67 validation figures and agreed with all of them; the other labels were not checked by a person.
- Learning rates and the number of frozen blocks were taken from experiments on an earlier label set whose papers partly overlap our held-out splits, so the test split is not fully untouched.
- Held-out splits have about 190 scientific figures each, so intervals are wide.
- Eight techniques have fewer than five test figures; remote sensing and astronomy have too little training data to be reliable.
- `run.py` and everything in the next section belong to the earlier pipeline and use the earlier model; `dashboard.py` uses the new models.

## Earlier pipeline (historical)

The sections below describe the previous version of the project (label sets v1/v2, the 523-figure benchmark and the first fine-tuned ensemble). They are kept for reference; none of the numbers in the report come from them.

The system detects scientific images in EPFL publications and assigns one or more imaging categories to each positive figure. It returns **Unknown** when no technique reaches the fitted threshold. Negative figures receive no technique.

### Reproduce the submission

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

### Label versions and tasks

[labels.zip](labeled_data/labels.zip) contains two folders, `v1/` and `v2/`. Each has `training/`, `validation/` and `testing/`. In each split, join `scientific.csv` (binary detection, all figures) to `techniques.csv` (one column per technique, scientific positives only) by `figure_id`. A positive with no supported target is marked `Unknown`. It is excluded from supervised technique fitting. Multiple techniques can be present together.

| Split and source | Binary rows per version | Technique rows v1 | Technique rows v2 |
|---|---:|---:|---:|
| Training, original | 2,554 | 858 | 857 |
| Validation, original | 167 | 67 | 66 |
| Validation, benchmark development | 129 | 67 | 67 |
| Testing, benchmark | 523 | 257 | 257 |

Use the validation `source` column to distinguish the original comparisons from benchmark development. The two cohorts have separate purposes and scores. The Parquet files at the ZIP root retain historical inputs, including evidence for training. The old 207-row testing table is for historical comparisons only.

V1 records the supplied original annotations and the first AI-assisted pass on the new benchmark. V2 retains the supplied revisions on original data. **Human review of new benchmark labels is pending.** Those v2 rows currently match v1. For review, keep IDs fixed and edit the two v2 tables together. The benchmark commands read v2 by default. Use `--label-version v1` with `tune` or `evaluate` to select the first pass. Recompute metrics after any label corrections.

### Independent benchmark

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

### Original data and tasks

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

### Preprocessing

1. [The downloader](download_papers_infoscience_api.py) uses the [Infoscience API](https://help-infoscience.epfl.ch/api.html#bearer-token) to fetch one accessible PDF per publication UUID. Training and evaluation request only the selected split.
2. [Docling](convert_papers_docling.py) extracts pictures and captions at 2× scale in batches of 32 pages, with OCR and table structure recognition disabled. Limits are 200 MiB and 500 pages per PDF. Figure numbers link up to eight body sentences of at most 600 characters each.
3. [Corpus indexing](run.py) drops unreadable crops and crops with a side below 100 pixels. It links perceptual hashes within four bits and removes clusters spanning three or more papers. Labeled reconstruction instead matches archived crops within a paper using the hash and dimensions (±3 pixels). Renumbered figures require a unique match. The archived text is retained.
4. Center each RGB crop on white square padding, resize bicubically to 384×384 and normalize each channel by `(x/255 - 0.5)/0.5`. [SigLIP 2](https://huggingface.co/google/siglip2-so400m-patch14-384/tree/e8e487298228002f3d8a82e0cd5c8ea9c567f57f) produces a normalized 1,152-dimensional image vector. [BGE-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5/tree/5c38ec7c405ec4b44b94cc5a9bb96e735b38267a) encodes the caption followed by mentions, truncated at 256 tokens. The normalized 384-dimensional CLS vector is replaced by zeros when text is missing.

### Reconstruct the original experiments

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

### Historical results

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

### Local dashboard

Run `python run.py` to index [43 units](units.txt) and open the existing dashboard. Use `--skip-download` to reuse papers or `--dashboard-only` to open an existing index.

The implementation uses [Docling](https://github.com/docling-project/docling), [PyTorch](https://pytorch.org/), [Transformers](https://github.com/huggingface/transformers), [scikit-learn](https://scikit-learn.org/), [ImageHash](https://github.com/JohannesBuchner/imagehash), [DuckDB](https://duckdb.org/) and [Streamlit](https://streamlit.io/). Versions are pinned in [uv.lock](uv.lock).
