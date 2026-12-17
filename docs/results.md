[← README](../README.md)

# Results

We tested on 565 figures from 103 papers, including 194 scientific figures. Validation guided encoder selection. We fitted thresholds, calibration and caption fusion on training folds. The [validation](../metrics/results_val.md), [test](../metrics/results_test.md) and [rare technique](../metrics/results_rare_test.md) tables include intervals and per-technique scores.

| Model | Scientific F1 | ROC AUC | Technique micro-F1 | Technique exact match |
|---|---:|---:|---:|---:|
| ResNet-50, frozen | 0.755 | 0.910 | 0.445 | 0.222 |
| DINOv2-base, frozen | 0.829 | 0.957 | 0.496 | 0.247 |
| SigLIP 2 so400m, frozen | 0.876 | 0.973 | 0.599 | 0.345 |
| BGE-small, caption only | 0.675 | 0.859 | 0.530 | 0.227 |
| **SigLIP 2 fine-tuned (image only)** | 0.899 | 0.983 | 0.619 | 0.402 |
| SigLIP 2 fine-tuned + BGE | 0.908 | 0.984 | 0.662 | 0.485 |

Validation favoured the fine-tuned image-only model for technique micro-F1 (0.696 versus 0.692 with captions).

The [datasheet](../datasets/DATASHEET.md) describes the language-model labels. A team member checked 67 validation figures with pre-filled labels. The test labels are model-generated. See the [dataset checks](../datasets/VERIFICATION_REPORT.md).

[Reproduce the results](reproduce.md) lists the commands behind these numbers.

## Limitations

- Held-out splits have about 190 scientific figures each, so intervals are wide.
- Eight techniques have fewer than five test figures; remote sensing and astronomy have too little training data to be reliable.
