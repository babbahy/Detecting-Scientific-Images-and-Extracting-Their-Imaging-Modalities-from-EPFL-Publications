[← README](../README.md)

# Dataset

3,766 figures from 534 papers of 38 EPFL labs, split by paper into train / validation / test (2,635 / 566 / 565), plus 110 extra training figures for rare techniques and a separate 68-figure rare-technique test set. [DATASHEET.md](../datasets/DATASHEET.md) documents sampling, de-duplication, labelling, annotator agreement and limitations.

The repository contains the split tables and saved annotations. For evaluation or retraining, use these tables and the images in `figures.zip` (see [Setup](../README.md#setup)). You can skip the sampling and labelling scripts.

To inspect how we built the dataset, see [`experiments/dataset/`](../experiments/dataset/). Sampling and preparing annotation tasks require the full collection of crops, including pilot and candidate images outside `figures.zip`. Rebuilding the collection requires Infoscience access and may produce different inputs. Run these steps in a separate working copy to preserve the released data.
