[← README](../README.md)

# Code organisation

Run every script from the repository root, for example `python src/finetune.py evaluate --split test`: paths such as `data/`, `downloads/` and `metrics/` are relative to it.

## `src/`: the code

| File | Role |
|---|---|
| `src/common.py` | Loads the dataset, extracts and caches frozen features, computes all metrics and bootstrap intervals. |
| `src/baselines.py` | Majority class and the frozen-encoder baselines (ResNet-50, DINOv2, SigLIP 2, BGE, SigLIP 2 + BGE). |
| `src/finetune.py` | Partial fine-tuning of SigLIP 2 (one model per task, five paper-grouped folds), calibration, caption fusion, evaluation. |
| `src/tables.py` | Turns the JSON metrics into the Markdown tables `metrics/results_<split>.md`. |
| `src/ablation.py` | Checks run after the test evaluation: frozen SigLIP 2 with the fine-tuned model's class weights, single fold models, a tuned cutoff, a wider C grid and paired tests. |
| `src/score_corpus.py` | Scores every corpus figure with the dashboard model (fine-tuned SigLIP 2 + BGE) and writes thumbnails. |
| `src/dashboard.py` | Streamlit [dashboard](dashboard.md) over those scores (`--data` picks another scored folder). |
| `src/pipeline.py` | Runs the [whole system](pipeline.md) on any set of papers: Infoscience download, Docling, figure table, our model, dashboard. |
| `src/download_papers_infoscience_api.py`, `src/convert_papers_docling.py` | Download papers from Infoscience and extract figures and captions with Docling (used by `src/pipeline.py`). |
| `src/methods/`, `src/categories/`, `src/train.py`, `src/run.py` | Shared image preprocessing, encoders, classifier heads and calibration. Use `src/pipeline.py` to process papers. |

## Other folders

| Folder | Contents |
|---|---|
| `config/` | `units.txt`: the codes of the EPFL labs whose papers are indexed. |
| `datasets/` | The dataset: `detection/` and `modality/` tables, `DATASHEET.md`, the labelling rubric in `prompts/`, and the raw model labels in `work/`. |
| `labeled_data/` | The labelled benchmark used by `src/train.py`. |
| `metrics/` | Saved scores of every model and check, and the results tables. |
| `report/` | PDF and self-contained LaTeX source. Tables and plots use the saved results in `metrics/`. |
| `experiments/dataset/` | Scripts that built the dataset (see [Dataset](dataset.md)). |
| `tests/` | Unit tests: `python -m unittest discover -s tests`. |
| `docs/` | These documentation pages. |

`data/` and `downloads/` are created by the archives and the scripts; they are not in the repository.
