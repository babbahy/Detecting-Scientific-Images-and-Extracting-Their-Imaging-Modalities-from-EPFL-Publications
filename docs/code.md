[← README](../README.md)

# Code organisation

| File | Role |
|---|---|
| `common.py` | Loads the dataset, extracts and caches frozen features, computes all metrics and bootstrap intervals. |
| `baselines.py` | Majority class and the frozen-encoder baselines (ResNet-50, DINOv2, SigLIP 2, BGE, SigLIP 2 + BGE). |
| `finetune.py` | Partial fine-tuning of SigLIP 2 (one model per task, five paper-grouped folds), calibration, caption fusion, evaluation. |
| `tables.py` | Turns the JSON metrics into the Markdown tables `metrics/results_<split>.md`. |
| `ablation.py` | Checks run after the test evaluation: frozen SigLIP 2 with the fine-tuned model's class weights, single fold models, a tuned cutoff, a wider C grid and paired tests. |
| `score_corpus.py` | Scores every corpus figure with the dashboard model (fine-tuned SigLIP 2 + BGE) and writes thumbnails. |
| `dashboard.py` | Streamlit [dashboard](dashboard.md) over those scores (`--data` picks another scored folder). |
| `pipeline.py` | Runs the [whole system](pipeline.md) on any set of papers: Infoscience download, Docling, figure table, our model, dashboard. |
| `report/` | PDF and self-contained LaTeX source. Tables and plots use the saved results in `metrics/`. |
| `datasets/` | The dataset: `detection/` and `modality/` tables, `DATASHEET.md`, the labelling rubric in `prompts/`, and the raw model labels in `work/`. |
| `experiments/dataset/` | Scripts that built the dataset (see [Dataset](dataset.md)). |
| `methods/`, `categories/`, `train.py`, `run.py` | Shared image preprocessing, encoders, classifier heads and calibration. Use `pipeline.py` to process papers. |
| `download_papers_infoscience_api.py`, `convert_papers_docling.py` | Download papers from Infoscience and extract figures and captions with Docling (used by `pipeline.py`). |
| `docs/` | These documentation pages. |
