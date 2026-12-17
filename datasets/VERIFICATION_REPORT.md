# Verification report: datasets

## Released dataset (2026-12-16): PASS

`python experiments/dataset/verify/verify.py` checked the released dataset (3,766 sample figures,
110 enrichment figures, 68 rare-test figures). Leakage, near-duplicates, provenance, sampling, enrichment, datasheet and
review-queue checks pass. No pair of figures from different splits has a perceptual hash distance of four bits or less. The consistency check reports one expected difference:
4 figures of `work/sample.parquet` are not in the detection tables. They are the 4 training figures removed after
labelling because a held-out figure lies within Hamming distance 8 (distances 6, 6, 6 and 8), as described in the
[datasheet](DATASHEET.md). Raw output: `experiments/dataset/verify/verify_results.json`.
