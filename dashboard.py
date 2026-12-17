"""Browse the scientific images of EPFL imaging labs by lab and by technique.

  streamlit run dashboard.py
  streamlit run dashboard.py -- --data data/demo/data/corpus     # papers scored by `pipeline.py --work data/demo`

Reads the scores written by score_corpus.py in data/corpus/: scores.parquet (every corpus figure, with the
probability that it is scientific and 16 technique scores), val_scores.parquet (the same scores on the validation
split, used to show how precise and complete the selection is at the chosen thresholds) and thumbs/.

The two thresholds are set by the user:
  - confidence: minimum detection probability for a figure to count as a scientific image;
  - strictness: minimum technique score for a technique to be assigned (technique scores are not calibrated
    probabilities, hence a different name). A scientific image with no technique above it is shown as "Unknown".
Next to each slider the dashboard shows precision and recall on the validation split at that threshold, measured
against the language-model labels of our dataset. Techniques with fewer than 10 validation figures are flagged as
unreliable, because their error cannot be measured.
"""
import argparse
from pathlib import Path
import sys

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from categories.head import CATEGORIES, UNKNOWN
from common import TECHNIQUE_COLUMNS, load_split

ROOT = Path(__file__).resolve().parent
_parser = argparse.ArgumentParser()
_parser.add_argument("--data", type=Path, default=ROOT / "data" / "corpus", help="Folder written by score_corpus.py")
DATA = _parser.parse_known_args(sys.argv[1:])[0].data.resolve()
# Validation scores (from `score_corpus.py --check val`): those of the data folder, else those of the corpus run.
VALIDATION = next((f for f in (DATA / "val_scores.parquet", ROOT / "data" / "corpus" / "val_scores.parquet")
                   if f.exists()), None)
NAMES = dict(zip(TECHNIQUE_COLUMNS, CATEGORIES))
MIN_VALIDATION_FIGURES = 10            # below this, a technique's error on validation is not measurable
PAGE = 24                              # thumbnails per gallery page


def partial():
    """True while score_corpus.py is still running: only its finished chunks exist, a random sample of the corpus."""
    return not (DATA / "scores.parquet").exists() and any((DATA / "chunks").glob("chunk_*.parquet"))


@st.cache_data(ttl=600)
def load_corpus():
    if partial():
        from score_corpus import METADATA
        chunks = pd.concat(pd.read_parquet(path) for path in sorted((DATA / "chunks").glob("chunk_*.parquet")))
        manifest = pd.read_parquet(ROOT / "data" / "corpus_manifest.parquet", columns=METADATA)
        scores = manifest.merge(chunks, on="figure_id")
    else:
        scores = pd.read_parquet(DATA / "scores.parquet")
    scores["labs"] = scores.units.map(lambda units: sorted(set(units)) if units is not None and len(units) else [])
    return scores


@st.cache_data
def load_validation():
    """Validation scores joined with the dataset labels."""
    detection, techniques = load_split("val")
    scores = pd.read_parquet(VALIDATION).set_index("figure_id")
    detection = detection.set_index("figure_id")
    tags = techniques.set_index("figure_id")[TECHNIQUE_COLUMNS].astype(bool)
    # Non-scientific figures have no reference techniques. Include them so false detections count.
    return scores.loc[detection.index], detection.is_scientific.astype(bool), tags.reindex(detection.index, fill_value=False)


def precision_recall(truth, chosen):
    hits = (truth & chosen).sum()
    return hits / max(1, chosen.sum()), hits / max(1, truth.sum())


def validation_quality(confidence, strictness):
    """Precision and recall on validation at the thresholds; (None, None, counts only) without validation scores."""
    if VALIDATION is None:
        tags = load_split("val")[1][TECHNIQUE_COLUMNS].astype(bool)
        per_technique = pd.DataFrame({"technique": [NAMES[c] for c in TECHNIQUE_COLUMNS],
                                      "validation figures": tags.sum().to_numpy()})
        per_technique["reliable"] = per_technique["validation figures"] >= MIN_VALIDATION_FIGURES
        return None, None, per_technique
    scores, scientific, tags = load_validation()
    detected = scores.p_scientific.to_numpy() >= confidence
    detection = precision_recall(scientific.to_numpy(), detected)
    chosen = detected[:, None] & (scores[TECHNIQUE_COLUMNS].to_numpy() >= strictness)
    techniques = precision_recall(tags.to_numpy(), chosen)
    per_technique = pd.DataFrame({
        "technique": [NAMES[c] for c in TECHNIQUE_COLUMNS],
        "validation figures": tags.sum().to_numpy(),
        "precision": [precision_recall(tags[c].to_numpy(), chosen[:, k])[0] for k, c in enumerate(TECHNIQUE_COLUMNS)],
        "recall": [precision_recall(tags[c].to_numpy(), chosen[:, k])[1] for k, c in enumerate(TECHNIQUE_COLUMNS)],
    })
    per_technique["reliable"] = per_technique["validation figures"] >= MIN_VALIDATION_FIGURES
    return detection, techniques, per_technique


def assign(corpus, confidence, strictness):
    """Scientific images and their techniques at the chosen thresholds, one row per (figure, lab, technique)."""
    images = corpus[corpus.p_scientific >= confidence].copy()
    chosen = images[TECHNIQUE_COLUMNS].to_numpy() >= strictness
    images["techniques"] = [[NAMES[c] for c, hit in zip(TECHNIQUE_COLUMNS, row) if hit] or [UNKNOWN] for row in chosen]
    return images


def sidebar(corpus):
    st.sidebar.header("Thresholds")
    confidence = st.sidebar.slider("Confidence", 0.05, 0.95, 0.331, 0.001, format="%.3f",
                                   help="Minimum probability that a figure contains an acquired image. "
                                        "The default, 0.331, is the cutoff chosen out of fold for the model.")
    detection_box = st.sidebar.empty()
    strictness = st.sidebar.slider("Strictness", 0.10, 0.95, 0.60, 0.05,
                                   help="Minimum technique score; scores are not calibrated probabilities.")
    technique_box = st.sidebar.empty()
    detection, techniques, per_technique = validation_quality(confidence, strictness)
    if detection is None:
        detection_box.caption("Run `python score_corpus.py --check val` to see precision and recall on validation.")
    else:
        (p, r), (tp, tr) = detection, techniques
        detection_box.caption(f"On validation figures, detection precision is {p:.0%} and recall is {r:.0%}.")
        technique_box.caption(f"On validation figures, technique precision is {tp:.0%} and recall is {tr:.0%} "
                              "after both thresholds.")
    st.sidebar.header("Filters")
    labs = sorted({lab for labs in corpus.labs for lab in labs})
    chosen_labs = st.sidebar.multiselect("Labs", labs, placeholder="All labs")
    known = corpus.year.dropna()
    years = None
    if known.nunique() > 1:
        years = st.sidebar.slider("Years", int(known.min()), int(known.max()), (int(known.min()), int(known.max())))
    return confidence, strictness, per_technique, chosen_labs, years


def lab_technique_map(images, per_technique):
    rows = images.explode("labs").explode("techniques").dropna(subset=["labs"])
    counts = (rows.groupby(["labs", "techniques"])
              .agg(figures=("figure_id", "nunique"), papers=("paper_id", "nunique")).reset_index())
    flag = {name: "" if ok else " (unreliable)" for name, ok in zip(per_technique.technique, per_technique.reliable)}
    counts["technique"] = counts.techniques.map(lambda t: t + flag.get(t, ""))
    order = [t + flag[t] for t in CATEGORIES] + [UNKNOWN]
    chart = alt.Chart(counts).mark_rect(cornerRadius=2).encode(
        x=alt.X("technique:N", sort=order, title=None, axis=alt.Axis(labelAngle=-40, labelLimit=220)),
        y=alt.Y("labs:N", title=None),
        color=alt.Color("figures:Q", scale=alt.Scale(scheme="blues", type="sqrt"), title="Scientific images"),
        tooltip=["labs", "technique", "figures", "papers"],
    ).properties(height=alt.Step(16))
    st.altair_chart(chart, width="stretch")
    st.caption("Number of scientific images per lab and technique at the chosen thresholds. A paper listed under "
               "several labs counts for each. Training figures of our dataset are included; their scores are optimistic.")


def gallery(images, lab_options):
    left, right = st.columns(2)
    technique = left.selectbox("Technique", ["All", *CATEGORIES, UNKNOWN])
    lab = right.selectbox("Lab", ["All", *lab_options])
    shown = images
    if technique != "All":
        shown = shown[shown.techniques.map(lambda t: technique in t)]
    if lab != "All":
        shown = shown[shown.labs.map(lambda labs: lab in labs)]
    shown = shown.sort_values("p_scientific", ascending=False)
    pages = max(1, (len(shown) + PAGE - 1) // PAGE)
    page = st.number_input(f"Page (of {pages}, {len(shown)} images)", 1, pages, 1)
    columns = st.columns(4)
    for i, row in enumerate(shown.iloc[(page - 1) * PAGE:page * PAGE].itertuples()):
        with columns[i % 4]:
            thumbnail = DATA / "thumbs" / f"{row.figure_id}.jpg"
            if thumbnail.exists():
                st.image(str(thumbnail))
            scores = ", ".join(f"{NAMES[c]} {getattr(row, c):.2f}" for c in TECHNIQUE_COLUMNS
                               if NAMES[c] in row.techniques)
            st.caption(f"**{', '.join(row.techniques)}** ({scores or 'no technique above strictness'})  \n"
                       f"scientific {row.p_scientific:.2f} · {', '.join(row.labs)} · "
                       f"{int(row.year) if pd.notna(row.year) else 'year unknown'}  \n"
                       f"[{(row.title or 'paper')[:70]}]({row.infoscience_url}), page {row.page}")
            if row.caption:
                st.caption(row.caption[:160] + ("…" if len(row.caption) > 160 else ""))


def main():
    st.set_page_config(page_title="Scientific images in EPFL publications", layout="wide")
    st.title("Scientific images in EPFL publications")
    if not (DATA / "scores.parquet").exists() and not partial():
        st.info(f"No scores in {DATA}. Score the corpus first: `python score_corpus.py --check val` then "
                "`python score_corpus.py`, or run `python pipeline.py` (see its help).")
        st.stop()
    corpus = load_corpus()
    if partial():
        st.info(f"Scoring still running: {len(corpus):,} figures scored so far, a random sample of the corpus. "
                "Counts will grow; shares are already representative.")
    confidence, strictness, per_technique, chosen_labs, years = sidebar(corpus)
    if years:
        corpus = corpus[corpus.year.between(*years)]
    if chosen_labs:
        corpus = corpus[corpus.labs.map(lambda labs: bool(set(labs) & set(chosen_labs)))]
    images = assign(corpus, confidence, strictness)
    st.warning("Predictions of a model checked against language-model labels, not human experts. Use this page to "
               "find figures, not to judge labs. At most 10 figures per paper are scored, so long papers are "
               "under-counted. Figures remain under their papers' licences: thumbnails are for internal use.")
    a, b, c, d = st.columns(4)
    a.metric("Figures scored", f"{len(corpus):,}")
    b.metric("Scientific images", f"{len(images):,}")
    c.metric("Papers with one", f"{images.paper_id.nunique():,}")
    d.metric("Labs", f"{len({lab for labs in images.labs for lab in labs})}")
    tab_map, tab_gallery, tab_quality = st.tabs(["Lab × technique", "Gallery", "Reliability"])
    with tab_map:
        lab_technique_map(images, per_technique)
    with tab_gallery:
        gallery(images, sorted({lab for labs in images.labs for lab in labs}))
    with tab_quality:
        st.caption(f"Estimates use the labelled validation split at confidence {confidence:.3f} and strictness "
                   f"{strictness:.2f}. Techniques with fewer than {MIN_VALIDATION_FIGURES} validation examples "
                   "have too little data for a reliable estimate.")
        st.dataframe(per_technique.style.format({"precision": "{:.2f}", "recall": "{:.2f}"}, subset=[
            c for c in ("precision", "recall") if c in per_technique]), hide_index=True)


if __name__ == "__main__":
    main()
