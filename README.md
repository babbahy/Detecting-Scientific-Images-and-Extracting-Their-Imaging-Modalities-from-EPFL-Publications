# Scientific images and imaging techniques in EPFL papers

CS-433 Project 2 (ML4Science), hosted by the EPFL Center for Imaging. The system answers two questions about a figure extracted from an EPFL publication:

1. **Scientific or not:** does the figure contain an image acquired by an instrument (a micrograph, a scan, a photograph used as data), as opposed to a plot, a schematic or a render?
2. **Technique:** which of 16 imaging techniques produced it? Several can apply; the model answers **Unknown** when none is confident enough.

The report is in [report/report.pdf](report/report.pdf). This page explains how to set up and run our model; the [documentation](#documentation) explains how to reproduce the report's tables, figure and counts. The labels themselves come from language models and cannot be regenerated exactly.

## Setup

Tested on macOS (Apple silicon) with Python 3.14 and [uv](https://docs.astral.sh/uv/) 0.11. The Linux and Windows commands below follow the same steps but have not been run on those systems. All package versions are pinned in `uv.lock`, which has ready-made packages for:

| System | Requirements | Our model runs on |
|---|---|---|
| macOS | 14 or later, Apple silicon (not Intel Macs) | the Apple GPU |
| Linux | x86-64 or ARM, glibc 2.28 or later (e.g. Ubuntu 20.04+, Debian 10+) | an NVIDIA GPU if there is one, otherwise the CPU |
| Windows | 10 or 11, x86-64 | the CPU (the locked PyTorch has no GPU support on Windows), so commands take longer |

**1. Install the environment.** First [install uv](https://docs.astral.sh/uv/getting-started/installation/).

macOS and Linux:

```sh
uv sync --locked --python 3.14
. .venv/bin/activate
python -m unittest discover -s tests
```

Windows (PowerShell). Clone the repository into a short folder such as `C:\src\epfl-figures`: with the long repository name, paths inside `.venv` can exceed Windows' 260-character limit.

```powershell
uv sync --locked --python 3.14
.venv\Scripts\Activate.ps1   # if PowerShell refuses: Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
$env:PYTHONUTF8 = "1"        # read and write text files as UTF-8, as on macOS and Linux
python -m unittest discover -s tests
```

Activate the environment (and, on Windows, set `PYTHONUTF8`) again in every new terminal.

**2. Download the archives** from **[SWITCH FileSender](https://filesender.switch.ch/filesender2/?s=download&token=e02ef613-d150-4190-ab0f-3e30db3e5946)** and place the ones you need in the repository root.

| Archive | Contents | Size |
|---|---|---:|
| `models.zip` | Final trained model weights | 1.52 GB |
| `figures.zip` | Training and evaluation images | 0.89 GB |
| `dashboard.zip` | Predictions and thumbnails for 34,305 figures | 0.36 GB |

For the dashboard alone, you only need `dashboard.zip`.

- `figures.zip` extracts to `downloads/` (3,944 figure images) and `data/corpus_manifest.parquet`: the dataset's images.
- `models.zip` extracts to `data/models/` (10 fine-tuned fold models and `fitted.joblib`): our model.
- `dashboard.zip` extracts to `data/corpus/` (scores and thumbnails of the 34,305 corpus figures): for the dashboard.

**3. Check and extract the archives** you downloaded.

macOS and Linux (on Linux, install `unzip` with your package manager if it is missing):

```sh
shasum -a 256 -c --ignore-missing archives.sha256   # on Linux: sha256sum -c --ignore-missing archives.sha256
unzip figures.zip
unzip models.zip
unzip dashboard.zip
```

Windows (PowerShell):

```powershell
Get-Content archives.sha256 | ForEach-Object {
    $hash, $file = -split $_
    if (Test-Path $file) { if ((Get-FileHash $file).Hash -eq $hash) { "${file}: OK" } else { "${file}: FAILED" } }
}
tar -xf figures.zip
tar -xf models.zip
tar -xf dashboard.zip
```

The public encoders (SigLIP 2 so400m-patch14-384, DINOv2-base, BGE-small-en-v1.5 from Hugging Face; ResNet-50 from torchvision) are downloaded on first use, and so are Docling's models for the [full pipeline](docs/pipeline.md). Add `--offline` to any command to forbid downloads once they are cached.

## How to run our model

The commands are the same on macOS, Linux and Windows, in the activated environment. A and B need `models.zip` extracted (our model, in `data/models/`); C needs only `dashboard.zip`. On Windows, B has not been tried; [WSL 2](https://learn.microsoft.com/windows/wsl/install) runs it with the Linux commands.

**A. On our dataset.** `figures.zip` holds the images of the 3,766 labelled figures; their labels are in `datasets/`.

```sh
python finetune.py evaluate --split test   # our model on the 565 test figures, a few minutes
python tables.py --split test              # results table, next to the baselines: metrics/results_test.md
```

`--split val` and `--split rare_test` do the same for validation and the rare-technique set. The scores are in `metrics/finetuned/<split>.json` and the prediction for every figure in `data/models/predictions_<split>.parquet`.

**B. On papers retrieved from Infoscience.** No `figures.zip` needed, but downloading needs an Infoscience API token: `cp .env.example .env`, then paste a token (the file says how to get one).

```sh
python pipeline.py all --work data/demo --units LBEN --papers 3 --new-only --max-pages 30
```

This downloads the three newest LBEN papers that are not in our dataset, extracts their figures with Docling, runs our model on every figure and opens the dashboard on http://localhost:8501, in a few minutes. Any lab code of `units.txt` works; leave out `--units` and `--papers` to process every paper (see [Full pipeline](docs/pipeline.md)). Without a token, save a PDF from its Infoscience page in a browser and use it instead:

```sh
python pipeline.py add paper.pdf --uuid <id at the end of its Infoscience link> --unit LBEN --work data/demo
python pipeline.py all --work data/demo --skip-download
```

**C. The delivered results on the imaging labs' papers.** `dashboard.zip` (0.36 GB) holds our model's scores and thumbnails for the 34,305 corpus figures (at most 10 per paper) of 4,973 papers from the 38 labs that have publications:

```sh
streamlit run dashboard.py
```

The [Dashboard](docs/dashboard.md) page describes what it shows.

## Documentation

| Page | What it covers |
|---|---|
| [Results](docs/results.md) | Test scores of our model and the baselines, and limitations |
| [Reproduce the results](docs/reproduce.md) | Every command behind the report's numbers, and retraining |
| [Dashboard](docs/dashboard.md) | Browsing 34,305 figures of EPFL papers by lab, year and technique |
| [Full pipeline](docs/pipeline.md) | Papers → Docling → our model → dashboard, on any set of papers |
| [Method](docs/method.md) | Preprocessing, baselines, fine-tuning, captions and evaluation |
| [Dataset](docs/dataset.md) | The 3,766 labelled figures, their splits and how they were built |
| [Code organisation](docs/code.md) | What each file and folder does |
