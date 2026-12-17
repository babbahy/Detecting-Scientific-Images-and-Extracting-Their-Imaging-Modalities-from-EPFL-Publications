[← README](../README.md)

# Reproduce the results

Needs the [Setup](../README.md#setup) with `figures.zip` and `models.zip` unzipped. Run from the repository root. Figure images are read from `downloads/`; pass `--images <folder>` if they live elsewhere.

```sh
# 1. Baselines: frozen encoders + logistic regression (about 15 min on a laptop, features are cached)
python src/baselines.py --split val  --backbones resnet50 dinov2 siglip2 bge siglip2+bge
python src/baselines.py --split test --backbones resnet50 dinov2 siglip2 bge siglip2+bge

# 2. Our model, from the delivered weights (about 5 min per split)
python src/finetune.py evaluate --split val
python src/finetune.py evaluate --split test
python src/finetune.py evaluate --split rare_test
python src/baselines.py --split rare_test --backbones resnet50 dinov2 siglip2 bge siglip2+bge

# 3. Checks made after the test evaluation (metrics/ablation/), each in seconds on the CPU except --folds:
python src/ablation.py            # class-weight ablation (frozen SigLIP 2 with the milder weights)
python src/ablation.py --checks   # tuned cutoff for the balanced weights, wider C grid, paired tests
python src/ablation.py --rules    # baselines without learning: Docling's figure label, caption keywords
python src/ablation.py --enrichment  # technique classifiers with and without the 110 added rare-technique figures
python src/ablation.py --wider-c     # frozen detectors of all three encoders refitted with the best C of the wider grid
python src/ablation.py --fitting  # over/underfitting: train vs out-of-fold AUC along C, learning curve
python src/ablation.py --folds    # each detection fold model alone (about 7 min, uses the token caches of step 2)

# 4. Tables in metrics/results_<split>.md
python src/tables.py --split val
python src/tables.py --split test
python src/tables.py --split rare_test

# 5. Compile the report with pdfLaTeX (IEEEtran and TikZ). Tables, plots and references are in report.tex.
(cd report && pdflatex report.tex && pdflatex report.tex)
```

## Retrain

To retrain instead of using the delivered weights (about one hour on an Apple-silicon laptop; overwrites `data/models/`):

```sh
python src/finetune.py fit
```

`python src/finetune.py fit --limit 160 --work data/models_smoke` runs the whole training path on 160 figures in a few minutes as a check. Floating-point results can differ slightly between devices.
