# Scientific images and imaging techniques in EPFL papers

CS-433 Project 2 (ML4Science), hosted by the EPFL Center for Imaging. The system answers two questions about a figure extracted from an EPFL publication:

1. **Scientific or not:** does the figure contain an image acquired by an instrument (a micrograph, a scan, a photograph used as data), as opposed to a plot, a schematic or a render?
2. **Technique:** which of 16 imaging techniques produced it? Several can apply; the model answers **Unknown** when none is confident enough.

The report is in [report/report.pdf](report/report.pdf). This README explains how to reproduce its tables, figure and counts; the labels themselves come from language models and cannot be regenerated exactly.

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

We tested on 565 figures from 103 papers, including 194 scientific figures. Validation guided encoder selection. We fitted thresholds, calibration and caption fusion on training folds. Rows marked as checks or ablations are additional analyses. The [validation](metrics/results_val.md), [test](metrics/results_test.md) and [rare technique](metrics/results_rare_test.md) tables include intervals and per-technique scores.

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

Validation favoured the fine-tuned image-only model for technique micro-F1 (0.696 versus 0.692 with captions). Applying the same class weights to frozen SigLIP 2 raised test technique micro-F1 from 0.599 to 0.618, close to 0.619 after fine-tuning.

The [datasheet](datasets/DATASHEET.md) describes the language-model labels. A team member checked 67 validation figures with pre-filled labels. The test labels are model-generated. See the [dataset checks](datasets/VERIFICATION_REPORT.md).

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

## Dashboard

We chose fine-tuned SigLIP 2 with BGE for the search application after comparing test results. The dashboard lets researchers browse 34,305 figures from 4,973 papers by lab, year and technique. The collection is for search only. It shows each figure with the label our model gave it: scientific image or not and, for a scientific image, its techniques. The gallery opens any figure with all its details (full image, caption, citing sentences, every technique score, paper and Infoscience link), and the lab × technique map gives the number of scientific images for every technique and lab, with totals, a click on a cell opening its figures. Totals at the top count the figures in the corpus, the scientific images and the figures matching the filters, with their papers and labs. The sidebar filters by model label, technique, lab, year and text and, for the figures of our dataset, by their dataset label: mixed figures and figures where the model and the dataset disagree. A slider sets the confidence for scientific-or-not (default 0.331); techniques are assigned from a score of 0.60. Search quality across the collection has not been evaluated.

```sh
# Scores already computed (data/corpus/, delivered in dashboard.zip):
streamlit run dashboard.py
```

To score a new collection, follow the next section. The distributed snapshot includes up to ten figures per paper. The pipeline processes all eligible figures, so a new run can yield different counts.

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

`python pipeline.py status` shows how far each step got. Steps 2 to 4 are the code that built the delivered corpus: on three papers, Docling re-extracted 18 of their 19 kept figures pixel for pixel. Docling and scoring dominate the run time; on an Apple-silicon laptop the full corpus takes about a day. `--workers` (PDFs converted at the same time, about 3 GB of memory each, default 2) and `--processes` (copies of our model sharing the figures in chunks of 512, about 4 GB each, default 1) only make the run faster: the scores are the same with any number.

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
| `methods/`, `categories/`, `train.py`, `run.py` | Shared image preprocessing, encoders, classifier heads and calibration. Use `pipeline.py` to process papers. |
| `download_papers_infoscience_api.py`, `convert_papers_docling.py` | Download papers from Infoscience and extract figures and captions with Docling (used by `pipeline.py`). |

## Method in brief

- **Preprocessing:** each figure is pasted on a white square, resized (bicubic) to the encoder's input size and normalised. Text is the caption plus the sentences citing the figure, truncated to 256 tokens.
- **Baselines:** standardised frozen features and L2 logistic regression. For scientific-or-not, C is chosen in {0.01, 0.03, 0.1} by out-of-fold ROC AUC and the cutoff by out-of-fold F1 (five folds grouped by paper). For techniques, one class-balanced classifier per technique, C = 0.01, cutoff 0.5.
- **Fine-tuning:** the first 23 of 27 SigLIP 2 blocks are frozen and their output cached; the last four blocks, the pooling head and a linear layer are trained for one epoch with AdamW (batch 16, peak learning rate 1e-3 for the linear layer and 2e-5 for the blocks, weight decay 0.05, one-cycle schedule). Two separate models are trained, one per task, each five times on paper-grouped folds; the five models are averaged at inference. Out-of-fold predictions fit the Platt calibration and the cutoffs (0.506 for scientific-or-not, 0.5 for techniques).
- **Captions:** a caption-only classifier on BGE features is combined with the image score by a logistic regression per output on three inputs (image logit, text logit, text present), fitted out of fold.
- **Evaluation:** 95% bootstrap intervals over held-out papers (1,000 resamples, seed 0) and paired bootstrap differences between models.

## Dataset

3,766 figures from 534 papers of 38 EPFL labs, split by paper into train / validation / test (2,635 / 566 / 565), plus 110 extra training figures for rare techniques and a separate 68-figure rare-technique test set. [DATASHEET.md](datasets/DATASHEET.md) documents sampling, de-duplication, labelling, annotator agreement and limitations.

The repository contains the split tables and saved annotations. For evaluation or retraining, use these tables and the images in `figures.zip`. You can skip the sampling and labelling scripts.

To inspect how we built the dataset, see `experiments/dataset/`. Sampling and preparing annotation tasks require the full collection of crops, including pilot and candidate images outside `figures.zip`. Rebuilding the collection requires Infoscience access and may produce different inputs. Run these steps in a separate working copy to preserve the released data.

## Limitations

- Held-out splits have about 190 scientific figures each, so intervals are wide.
- Eight techniques have fewer than five test figures; remote sensing and astronomy have too little training data to be reliable.
