[← README](../README.md)

# How to run our model

Install the environment and download the archives as in [Setup](setup.md), then unzip our model (not needed for C):

```sh
. .venv/bin/activate
unzip models.zip      # our model, in data/models/
```

## A. On our dataset

`figures.zip` holds the images of the 3,766 labelled figures; their labels are in `datasets/`.

```sh
unzip figures.zip
python finetune.py evaluate --split test   # our model on the 565 test figures, a few minutes
python tables.py --split test              # results table, next to the baselines: metrics/results_test.md
```

`--split val` and `--split rare_test` do the same for validation and the rare-technique set. The scores are in `metrics/finetuned/<split>.json` and the prediction for every figure in `data/models/predictions_<split>.parquet`.

## B. On papers retrieved from Infoscience

No `figures.zip` needed, but downloading needs an Infoscience API token: `cp .env.example .env`, then paste a token (the file says how to get one).

```sh
python pipeline.py all --work data/demo --units LBEN --papers 3 --new-only --max-pages 30
```

This downloads the three newest LBEN papers that are not in our dataset, extracts their figures with Docling, runs our model on every figure and opens the dashboard on http://localhost:8501, in a few minutes. Any lab code of `units.txt` works; leave out `--units` and `--papers` to process every paper (see [Full pipeline](pipeline.md)). Without a token, save a PDF from its Infoscience page in a browser and use it instead:

```sh
python pipeline.py add paper.pdf --uuid <id at the end of its Infoscience link> --unit LBEN --work data/demo
python pipeline.py all --work data/demo --skip-download
```

## C. The delivered results on the imaging labs' papers

`dashboard.zip` (0.36 GB) holds our model's scores and thumbnails for the 34,305 corpus figures (at most 10 per paper) of 4,973 papers from the 38 labs that have publications:

```sh
unzip dashboard.zip && streamlit run dashboard.py
```

The [Dashboard](dashboard.md) page describes what it shows.
