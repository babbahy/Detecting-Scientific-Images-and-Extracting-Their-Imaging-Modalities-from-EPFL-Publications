# Scientific images and imaging techniques in EPFL papers

CS-433 Project 2 (ML4Science), hosted by the EPFL Center for Imaging. The system answers two questions about a figure extracted from an EPFL publication:

1. **Scientific or not:** does the figure contain an image acquired by an instrument (a micrograph, a scan, a photograph used as data), as opposed to a plot, a schematic or a render?
2. **Technique:** which of 16 imaging techniques produced it? Several can apply; the model answers **Unknown** when none is confident enough.

The report is in [report/report.pdf](report/report.pdf). The pages below explain how to run our model and reproduce the report's tables, figure and counts; the labels themselves come from language models and cannot be regenerated exactly.

**[Download the project archives from SWITCH FileSender](https://filesender.switch.ch/filesender2/?s=download&token=e02ef613-d150-4190-ab0f-3e30db3e5946)**: our model (`models.zip`), the dataset's images (`figures.zip`) and the dashboard data (`dashboard.zip`).

## Documentation

| Page | What it covers |
|---|---|
| [Setup](docs/setup.md) | Requirements, installation, the archives and their checksums |
| [How to run our model](docs/run.md) | On our dataset, on new Infoscience papers, or the delivered results in the dashboard |
| [Results](docs/results.md) | Test scores of our model and the baselines, and limitations |
| [Reproduce the results](docs/reproduce.md) | Every command behind the report's numbers, and retraining |
| [Dashboard](docs/dashboard.md) | Browsing 34,305 figures of EPFL papers by lab, year and technique |
| [Full pipeline](docs/pipeline.md) | Papers → Docling → our model → dashboard, on any set of papers |
| [Method](docs/method.md) | Preprocessing, baselines, fine-tuning, captions and evaluation |
| [Dataset](docs/dataset.md) | The 3,766 labelled figures, their splits and how they were built |
| [Code organisation](docs/code.md) | What each file and folder does |

Start with [Setup](docs/setup.md), then [How to run our model](docs/run.md).
