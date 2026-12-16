"""Agreement of the blind human labels (blind_review_app.py) with the language-model labels and with our models.

  python experiments/dataset/05_blind_agreement.py   # writes metrics/human/blind_test.json

For each reviewer (and for the figures both reviewers labelled, when there are two), on the labelled test figures:
  - detection: Cohen's kappa and F1 of the final, Haiku and Opus labels against the human ones;
  - techniques, on the figures the human calls scientific: micro-F1 of the same labels against the human ones;
  - our models (frozen SigLIP 2, fine-tuned, fine-tuned + BGE; data/models/predictions_test.parquet) scored
    against the human labels, next to their score against the final labels on the same figures,
with 95% bootstrap intervals over papers.
"""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from categories.head import CATEGORIES  # noqa: E402
from common import TECHNIQUE_COLUMNS, bootstrap_interval, f1, load_split, micro_f1  # noqa: E402

LABELS = ROOT / "datasets" / "review" / "blind_labels.csv"
OUT = ROOT / "metrics" / "human" / "blind_test.json"
MODELS = ("frozen", "fine_tuned", "fine_tuned+bge")


def human_table(rows):
    tags = np.array([[column in str(value).split(",") for column in TECHNIQUE_COLUMNS] for value in rows.techniques])
    return rows.is_scientific.str.lower().eq("true").to_numpy(), tags


def with_interval(papers, statistic):
    return {"value": statistic(np.arange(len(papers))), "interval_95": bootstrap_interval(papers, statistic)}


def report(rows, detection, techniques, saved):
    human, human_tags = human_table(rows)
    figures = rows.figure_id.to_numpy()
    papers = detection.loc[figures, "paper_id"].to_numpy()
    sources = {"final": "", "haiku": "haiku_", "opus": "opus_"}
    out = {"figures": len(rows), "papers": int(len(set(papers))), "human_scientific": int(human.sum())}
    scientific = np.flatnonzero(human)
    for name, prefix in sources.items():
        llm = detection.loc[figures, f"{prefix}is_scientific"].astype(bool).to_numpy()
        llm_tags = np.array([[bool(techniques.loc[f, f"{prefix}{c}"]) if f in techniques.index and
                              pd.notna(techniques.loc[f, f"{prefix}{c}"]) else False for c in TECHNIQUE_COLUMNS]
                             for f in figures])
        out[name] = {
            "detection_kappa": float(cohen_kappa_score(human, llm)),
            "detection_f1": with_interval(papers, lambda r, llm=llm: f1(human[r], llm[r])),
            "technique_micro_f1": float(micro_f1(human_tags[scientific], llm_tags[scientific])) if len(scientific) else None,
        }
    final = detection.loc[figures, "is_scientific"].astype(bool).to_numpy()
    final_tags = np.array([[bool(techniques.loc[f, c]) if f in techniques.index else False for c in TECHNIQUE_COLUMNS]
                           for f in figures])
    for model in MODELS:
        decided = saved.loc[figures, f"{model}_scientific"].astype(bool).to_numpy()
        chosen = np.array([[name in set(row) for name in CATEGORIES] for row in saved.loc[figures, f"{model}_techniques"]])
        out[model] = {
            "detection_f1_vs_human": with_interval(papers, lambda r, d=decided: f1(human[r], d[r])),
            "detection_f1_vs_final": f1(final, decided),
            "technique_micro_f1_vs_human": float(micro_f1(human_tags[scientific], chosen[scientific])) if len(scientific) else None,
            "technique_micro_f1_vs_final": float(micro_f1(final_tags[scientific], chosen[scientific])) if len(scientific) else None,
        }
    return out


def main():
    labels = pd.read_csv(LABELS, dtype=str, keep_default_na=False).drop_duplicates(["reviewer", "figure_id"], keep="last")
    detection, techniques = load_split("test")
    detection, techniques = detection.set_index("figure_id"), techniques.set_index("figure_id")
    saved = pd.read_parquet(ROOT / "data" / "models" / "predictions_test.parquet").set_index("figure_id")
    results = {reviewer: report(rows, detection, techniques, saved) for reviewer, rows in labels.groupby("reviewer")}
    reviewers = sorted(labels.reviewer.unique())
    if len(reviewers) >= 2:      # human-human agreement on the figures the first two reviewers both labelled
        first, second = (labels[labels.reviewer == r].set_index("figure_id") for r in reviewers[:2])
        common = first.index.intersection(second.index)
        a, b = (frame.loc[common, "is_scientific"].str.lower().eq("true").to_numpy() for frame in (first, second))
        results["between_reviewers"] = {"figures": len(common), "detection_kappa": float(cohen_kappa_score(a, b))}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
