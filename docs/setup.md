[← README](../README.md)

# Setup

Tested on macOS (Apple silicon) with Python 3.14 and [uv](https://docs.astral.sh/uv/) 0.11. The commands below are for macOS or Linux. All package versions are pinned in `uv.lock`.

## Install

```sh
uv sync --locked --python 3.14
. .venv/bin/activate
python -m unittest discover -s tests
```

## Download the archives

**[Download the project archives from SWITCH FileSender](https://filesender.switch.ch/filesender2/?s=download&token=e02ef613-d150-4190-ab0f-3e30db3e5946)** and place the ones you need in the repository root.

| Archive | Contents | Size |
|---|---|---:|
| `models.zip` | Final trained model weights | 1.52 GB |
| `figures.zip` | Training and evaluation images | 0.89 GB |
| `dashboard.zip` | Predictions and thumbnails for 34,305 figures | 0.36 GB |

For the dashboard alone, you only need `dashboard.zip`. Verify the checksums and extract the downloaded files:

```sh
shasum -a 256 -c --ignore-missing archives.sha256   # checks the archives you downloaded
unzip figures.zip      # downloads/ (3,944 figure images, 0.89 GB) and data/corpus_manifest.parquet: the dataset's images
unzip models.zip       # data/models/ (10 fine-tuned fold models and fitted.joblib, 1.5 GB): our model
unzip dashboard.zip    # data/corpus/ (scores and thumbnails of the 34,305 corpus figures, 0.36 GB): for the dashboard
```

## Encoders

The public encoders (SigLIP 2 so400m-patch14-384, DINOv2-base, BGE-small-en-v1.5 from Hugging Face; ResNet-50 from torchvision) are downloaded on first use, and so are Docling's models for the [full pipeline](pipeline.md). Add `--offline` to any command to forbid downloads once they are cached.

Next: [How to run our model](run.md).
