[← README](../README.md)

# Method in brief

- **Preprocessing:** each figure is pasted on a white square, resized (bicubic) to the encoder's input size and normalised. Text is the caption plus the sentences citing the figure, truncated to 256 tokens.
- **Baselines:** standardised frozen features and L2 logistic regression. For scientific-or-not, C is chosen in {0.01, 0.03, 0.1} by out-of-fold ROC AUC and the cutoff by out-of-fold F1 (five folds grouped by paper). For techniques, one class-balanced classifier per technique, C = 0.01, cutoff 0.5.
- **Fine-tuning:** the first 23 of 27 SigLIP 2 blocks are frozen and their output cached; the last four blocks, the pooling head and a linear layer are trained for one epoch with AdamW (batch 16, peak learning rate 1e-3 for the linear layer and 2e-5 for the blocks, weight decay 0.05, one-cycle schedule). Two separate models are trained, one per task, each five times on paper-grouped folds; the five models are averaged at inference. Out-of-fold predictions fit the Platt calibration and the cutoffs (0.506 for scientific-or-not, 0.5 for techniques).
- **Captions:** a caption-only classifier on BGE features is combined with the image score by a logistic regression per output on three inputs (image logit, text logit, text present), fitted out of fold.
- **Evaluation:** 95% bootstrap intervals over held-out papers (1,000 resamples, seed 0) and paired bootstrap differences between models.

The [report](../report/report.pdf) gives the full method and its motivation.
