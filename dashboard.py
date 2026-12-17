"""Browse the figures of EPFL publications with the labels our model gave them.

  streamlit run dashboard.py
  streamlit run dashboard.py -- --data data/demo/data/corpus     # papers scored by `pipeline.py --work data/demo`

Reads the scores written by score_corpus.py in data/corpus/ (scores.parquet: every corpus figure, with the
probability that it is scientific and 16 technique scores; thumbs/: their thumbnails), the paper details of
data/corpus_manifest.parquet and, for the figures that are in our dataset, the dataset's labels in datasets/.

Each figure is shown with the model's label: scientific image or not and, for a scientific image, its techniques.
A figure is labelled scientific when its probability reaches the confidence set in the sidebar (default 0.331, the
cutoff chosen out of fold), and a technique is assigned when its score reaches 0.60 (technique scores are not
calibrated probabilities); a scientific image with no technique that high is labelled "Unknown".

Two pages: a gallery, where a figure opens with all its details, and a lab x technique map over every technique,
where a cell opens its figures. The sidebar filters both by model label, technique, lab, year and text and, for the
figures of our dataset, by their dataset label: mixed figures (a scientific image combined with plots or diagrams;
the model does not predict this) and figures on which the model and the dataset disagree.
"""
import argparse
from pathlib import Path
import sys
from types import SimpleNamespace

import altair as alt
import pandas as pd
import streamlit as st

from categories.head import CATEGORIES, UNKNOWN
from common import DATASET, TECHNIQUE_COLUMNS

ROOT = Path(__file__).resolve().parent
_parser = argparse.ArgumentParser()
_parser.add_argument("--data", type=Path, default=ROOT / "data" / "corpus", help="Folder written by score_corpus.py")
DATA = _parser.parse_known_args(sys.argv[1:])[0].data.resolve()
NAMES = dict(zip(TECHNIQUE_COLUMNS, CATEGORIES))
TECHNIQUES = [*CATEGORIES, UNKNOWN]
STRICTNESS = 0.60                      # minimum technique score for a technique to be assigned
PAGE = 24                              # figures per gallery page

MODEL_LABELS = ("Scientific images", "Not scientific", "All figures")
DATASET_FILTERS = ("All figures", "In our dataset", "Not in our dataset", "Model agrees with dataset",
                   "Model disagrees with dataset")
MIXED_FILTERS = ("All figures", "Mixed only", "Not mixed")
ORDERS = ("Most confident first", "Borderline first", "Random")


def partial():
    """True while score_corpus.py is still running: only its finished chunks exist, a random sample of the corpus."""
    return not (DATA / "scores.parquet").exists() and any((DATA / "chunks").glob("chunk_*.parquet"))


def manifest_file():
    return next((f for f in (DATA.parent / "corpus_manifest.parquet", ROOT / "data" / "corpus_manifest.parquet")
                 if f.exists()), None)


@st.cache_data(ttl=600)
def load_corpus():
    if partial():
        from score_corpus import METADATA
        chunks = pd.concat(pd.read_parquet(path) for path in sorted((DATA / "chunks").glob("chunk_*.parquet")))
        manifest = pd.read_parquet(manifest_file(), columns=METADATA)
        scores = manifest.merge(chunks, on="figure_id")
    else:
        scores = pd.read_parquet(DATA / "scores.parquet")
    scores["labs"] = scores.units.map(lambda units: sorted(set(units)) if units is not None and len(units) else [])
    return scores


@st.cache_resource
def paper_details():
    """Journal, authors, abstract and citing sentences of each figure, from the corpus manifest (None without it)."""
    file = manifest_file()
    if file is None:
        return None
    columns = ["figure_id", "journal", "authors", "abstract", "in_text_mentions", "width", "height"]
    return pd.read_parquet(file, columns=columns).drop_duplicates("figure_id").set_index("figure_id")


def techniques(hits):
    """Names of the techniques whose flag is set, or Unknown when none is."""
    return [NAMES[c] for c, hit in zip(TECHNIQUE_COLUMNS, hits) if hit] or [UNKNOWN]


@st.cache_data
def dataset_labels():
    """Labels of our dataset by figure: split, scientific, mixed and techniques (no rows without datasets/)."""
    frames = []
    for kind in ("detection", "modality"):     # detection first: it also holds the figures that are not scientific
        for split in ("train", "val", "test", "rare_test"):
            file = DATASET / kind / f"{split}.parquet"
            if file.exists():
                frame = pd.read_parquet(file, columns=["figure_id", "is_scientific", "is_mixed", *TECHNIQUE_COLUMNS])
                frames.append(frame.assign(split=split.replace("_", " ")))
    if not frames:
        return pd.DataFrame(columns=["figure_id", "dataset_split", "dataset_scientific", "dataset_mixed",
                                     "dataset_techniques"])
    labels = pd.concat(frames).drop_duplicates("figure_id")
    scientific = labels.is_scientific.astype(bool).to_numpy()
    tags = labels[TECHNIQUE_COLUMNS].astype(bool).to_numpy()
    return pd.DataFrame({
        "figure_id": labels.figure_id.to_numpy(),
        "dataset_split": labels.split.to_numpy(),
        "dataset_scientific": scientific,
        "dataset_mixed": labels.is_mixed.astype(bool).to_numpy(),
        "dataset_techniques": [techniques(row) if s else [] for row, s in zip(tags, scientific)],
    })


@st.cache_data(ttl=600)
def labelled(confidence):
    """Every figure with the model's label at the confidence and, when it is in our dataset, its dataset label."""
    figures = load_corpus().merge(dataset_labels(), on="figure_id", how="left")
    figures["scientific"] = figures.p_scientific >= confidence
    chosen = figures[TECHNIQUE_COLUMNS].to_numpy() >= STRICTNESS
    figures["techniques"] = [techniques(row) if s else [] for row, s in zip(chosen, figures.scientific)]
    figures["in_dataset"] = figures.dataset_split.notna()
    figures["agrees"] = [bool(known) and s == ds and set(t) == set(dt) for known, s, ds, t, dt in zip(
        figures.in_dataset, figures.scientific, figures.dataset_scientific, figures.techniques,
        figures.dataset_techniques)]
    return figures


def capital(name):
    return name[:1].upper() + name[1:]


# ---------------------------------------------------------------------------------------------------------------
# Sidebar and filters
# ---------------------------------------------------------------------------------------------------------------

def sidebar(corpus):
    """The confidence, filters and display options chosen in the sidebar."""
    bar = st.sidebar
    bar.header("Model label")
    show = bar.radio("Model label", MODEL_LABELS, label_visibility="collapsed")
    confidence = bar.slider("Confidence", 0.05, 0.95, 0.331, 0.001, format="%.3f",
                            help="Minimum probability for a figure to be labelled a scientific image. "
                                 "The default, 0.331, is the cutoff chosen out of fold for the model.")
    chosen_techniques = bar.multiselect(
        "Techniques", TECHNIQUES, format_func=capital, placeholder="All techniques",
        disabled=show == "Not scientific", help="Scientific images labelled with any of these techniques.")
    labs = bar.multiselect("Labs", sorted({lab for labs in corpus.labs for lab in labs}), placeholder="All labs")
    bar.header("Dataset label")
    dataset = bar.selectbox("Labelled figures", DATASET_FILTERS,
                            help="Figures of our dataset carry the labels of the language models, shown under "
                                 "each figure. The model was trained on the training split, so it agrees with "
                                 "those figures more often than with the others.")
    mixed = bar.selectbox("Mixed figures", MIXED_FILTERS,
                          help="Mixed: a scientific image combined with plots or diagrams in the same figure. Only "
                               "our dataset says this, the model does not predict it, so this filter keeps only "
                               "figures of the dataset.")
    bar.header("Paper")
    known = corpus.year.dropna()
    years = None
    if known.nunique() > 1:
        first, last = int(known.min()), int(known.max())
        years = bar.slider("Years", first, last, (first, last))
        years = None if years == (first, last) else years   # untouched: keep the figures with no year too
    search = bar.text_input("Search captions and titles")
    bar.header("Display")
    order = bar.selectbox("Order", ORDERS,
                          help="Confident: the figure's detection probability is far from the confidence. "
                               "Borderline: it is close to it.")
    per_row = bar.select_slider("Figures per row", [2, 3, 4, 5, 6], 4)
    return SimpleNamespace(show=show, confidence=confidence, techniques=chosen_techniques, labs=labs,
                           dataset=dataset, mixed=mixed, years=years, search=search.strip(), order=order,
                           per_row=per_row)


def select(figures, choice):
    """The figures that pass the filters."""
    keep = pd.Series(True, index=figures.index)
    if choice.show == "Scientific images":
        keep &= figures.scientific
    elif choice.show == "Not scientific":
        keep &= ~figures.scientific
    if choice.techniques and choice.show != "Not scientific":
        keep &= figures.techniques.map(lambda t: not set(t).isdisjoint(choice.techniques))
    if choice.labs:
        keep &= figures.labs.map(lambda labs: not set(labs).isdisjoint(choice.labs))
    if choice.dataset == "In our dataset":
        keep &= figures.in_dataset
    elif choice.dataset == "Not in our dataset":
        keep &= ~figures.in_dataset
    elif choice.dataset == "Model agrees with dataset":
        keep &= figures.in_dataset & figures.agrees
    elif choice.dataset == "Model disagrees with dataset":
        keep &= figures.in_dataset & ~figures.agrees
    if choice.mixed == "Mixed only":
        keep &= figures.dataset_mixed.eq(True)
    elif choice.mixed == "Not mixed":
        keep &= figures.dataset_mixed.eq(False)
    if choice.years:
        keep &= figures.year.between(*choice.years)
    if choice.search:
        text = figures.caption.fillna("") + " " + figures.title.fillna("")
        keep &= text.str.contains(choice.search, case=False, regex=False)
    return figures[keep]


def ordered(figures, choice):
    if choice.order == "Random":
        return figures.sample(frac=1, random_state=0)
    order = (figures.p_scientific - choice.confidence).abs().to_numpy().argsort(kind="stable")
    return figures.iloc[order[::-1] if choice.order == "Most confident first" else order]


# ---------------------------------------------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------------------------------------------

def badge(color, text):
    return f":{color}-badge[{text}]"


def model_badges(row):
    if not row.scientific:
        return badge("gray", "Not scientific")
    return " ".join([badge("green", "Scientific image"), *(
        badge("orange", "Unknown technique") if t == UNKNOWN else badge("blue", capital(t)) for t in row.techniques)])


def dataset_label(row):
    if not row.dataset_scientific:
        return "not scientific"
    return " · ".join(["scientific", *(["mixed"] if row.dataset_mixed else []), *row.dataset_techniques])


def dataset_line(row):
    verdict = "the model agrees" if row.agrees else ":red[the model differs]"
    return f"Dataset ({row.dataset_split}): {dataset_label(row)}; {verdict}"


def plain(text):
    """Text shown as is in Markdown: no maths between dollar signs."""
    return str(text).replace("$", r"\$")


def original_image(row):
    if not isinstance(row.image_path, str):
        return None
    return next((folder / row.image_path for folder in (ROOT, DATA.parent.parent)
                 if (folder / row.image_path).exists()), None)


def score_chart(row):
    scores = pd.DataFrame({"technique": [capital(NAMES[c]) for c in TECHNIQUE_COLUMNS],
                           "score": [float(getattr(row, c)) for c in TECHNIQUE_COLUMNS]})
    scores["assigned"] = bool(row.scientific) & (scores.score >= STRICTNESS)
    bars = alt.Chart(scores).mark_bar(cornerRadiusEnd=2).encode(
        x=alt.X("score:Q", scale=alt.Scale(domain=[0, 1]), title="Technique score", axis=alt.Axis(tickCount=5)),
        y=alt.Y("technique:N", sort="-x", title=None, axis=alt.Axis(labelLimit=260, labelOverlap=False)),
        color=alt.condition(alt.datum.assigned, alt.value("#2563eb"), alt.value("#cbd5e1")),
        tooltip=["technique", alt.Tooltip("score:Q", format=".2f")],
    )
    cutoff = alt.Chart(pd.DataFrame({"score": [STRICTNESS]})).mark_rule(strokeDash=[4, 3], color="#64748b").encode(
        x="score:Q")
    return (bars + cutoff).properties(height=alt.Step(22))


@st.dialog("Figure", width="large")
def figure_dialog(row, confidence):
    picture, about = st.columns([3, 2])
    with picture:
        original = original_image(row)
        thumbnail = DATA / "thumbs" / f"{row.figure_id}.jpg"
        if original or thumbnail.exists():
            st.image(str(original or thumbnail), width="stretch")
        if original is None:
            st.caption("Thumbnail: the original figure file is not on this computer.")
    details = paper_details()
    paper = details.loc[row.figure_id] if details is not None and row.figure_id in details.index else None
    with about:
        st.markdown("**Model label**")
        st.markdown(model_badges(row))
        st.caption(f"Probability of a scientific image {row.p_scientific:.2f}; labelled scientific from "
                   f"{confidence:.3f}.")
        st.markdown("**Dataset label**")
        if row.in_dataset:
            st.markdown(f"{capital(dataset_label(row))} ({row.dataset_split} split); "
                        f"{'the model agrees' if row.agrees else ':red[the model differs]'}.")
        else:
            st.markdown("Not in our dataset.")
        st.markdown("**Paper**")
        st.markdown(f"[{plain(row.title or 'Infoscience record')}]({row.infoscience_url})")
        facts = [f"Labs: {', '.join(row.labs) or 'none'}",
                 f"Year: {int(row.year) if pd.notna(row.year) else 'unknown'}", f"Page {row.page}"]
        if paper is not None:
            if isinstance(paper.journal, str) and paper.journal:
                facts.insert(0, f"Journal: {plain(paper.journal)}")
            authors = [str(a) for a in paper.authors] if paper.authors is not None else []
            if authors:
                facts.insert(0, "Authors: " + plain(", ".join(authors[:8]) + (" et al." if len(authors) > 8 else "")))
            if pd.notna(paper.width) and pd.notna(paper.height):
                facts.append(f"Figure size: {int(paper.width)} × {int(paper.height)} px")
        facts += [f"Docling type: {str(row.docling_label).replace('_', ' ')}", f"Figure id: `{row.figure_id}`"]
        st.markdown("  \n".join(facts))
    st.markdown("**Caption**")
    st.markdown(plain(row.caption) if isinstance(row.caption, str) and row.caption.strip() else "*No caption.*")
    mentions = [str(m) for m in paper.in_text_mentions] if paper is not None and paper.in_text_mentions is not None \
        else []
    if mentions:
        st.markdown("**Where the paper cites it**")
        st.markdown("\n".join(f"- {plain(m)}" for m in mentions[:6]))
    st.markdown("**Technique scores**")
    st.altair_chart(score_chart(row), width="stretch")
    st.caption(f"Blue: technique assigned (score of at least {STRICTNESS:.2f}, dashed line"
               + (")." if row.scientific else "), shown only for scientific images."))
    if paper is not None and isinstance(paper.abstract, str) and paper.abstract.strip():
        with st.expander("Abstract"):
            st.markdown(plain(paper.abstract))


def card(row, choice, key):
    with st.container(border=True):
        thumbnail = DATA / "thumbs" / f"{row.figure_id}.jpg"
        if thumbnail.exists():
            st.image(str(thumbnail), width="stretch")
        else:
            st.caption("No thumbnail")
        st.markdown(model_badges(row))
        if row.in_dataset:
            st.caption(dataset_line(row))
        year = int(row.year) if pd.notna(row.year) else "year unknown"
        st.caption(f"{', '.join(row.labs) or 'No lab'} · {year}")
        if st.button("View details", key=f"{key}-{row.figure_id}", width="stretch"):
            figure_dialog(row, choice.confidence)


def turn(key, step, pages):
    st.session_state[key] = min(pages, max(1, st.session_state[key] + step))


def gallery(shown, choice, key, extra=""):
    if shown.empty:
        st.info("No figure matches these filters.")
        return
    page_key, signature = f"{key}-page", repr(vars(choice)) + extra
    pages = -(-len(shown) // PAGE)
    if st.session_state.get(f"{key}-signature") != signature:       # new filters: back to the first page
        st.session_state[f"{key}-signature"] = signature
        st.session_state[page_key] = 1
    st.session_state[page_key] = min(max(1, st.session_state.get(page_key, 1)), pages)
    left, right = st.columns([4, 1], vertical_alignment="bottom")
    right.number_input(f"Page (of {pages})", min_value=1, max_value=pages, key=page_key)
    start = (st.session_state[page_key] - 1) * PAGE
    left.caption(f"Figures {start + 1}–{min(start + PAGE, len(shown))} of {len(shown):,}. "
                 "Press View details under a figure to see everything about it.")
    rows = list(ordered(shown, choice).iloc[start:start + PAGE].itertuples())
    for first in range(0, len(rows), choice.per_row):
        for column, row in zip(st.columns(choice.per_row), rows[first:first + choice.per_row]):
            with column:
                card(row, choice, key)
    back, _, forward = st.columns([1, 4, 1])
    back.button("← Previous", key=f"{key}-back", on_click=turn, args=(page_key, -1, pages),
                disabled=st.session_state[page_key] == 1, width="stretch")
    forward.button("Next →", key=f"{key}-next", on_click=turn, args=(page_key, 1, pages),
                   disabled=st.session_state[page_key] == pages, width="stretch")


# ---------------------------------------------------------------------------------------------------------------
# Lab x technique map
# ---------------------------------------------------------------------------------------------------------------

def lab_technique_map(figures, choice, all_labs):
    """Scientific images per lab and technique, every technique shown; a cell opens its figures."""
    images = select(figures, SimpleNamespace(**{**vars(choice), "show": "Scientific images", "techniques": []}))
    labs = sorted(choice.labs) or all_labs
    rows = images[["figure_id", "labs", "techniques"]].explode("labs").explode("techniques").dropna(subset=["labs"])
    grid = pd.MultiIndex.from_product([labs, TECHNIQUES], names=["lab", "technique"])
    counts = (rows.groupby(["labs", "techniques"]).figure_id.nunique().rename_axis(["lab", "technique"])
              .reindex(grid, fill_value=0).rename("figures").reset_index())
    counts["technique"] = counts.technique.map(capital)
    cell = alt.selection_point(name="cell", fields=["lab", "technique"])
    chart = alt.Chart(counts).mark_rect(cornerRadius=2).encode(
        x=alt.X("technique:N", sort=[capital(t) for t in TECHNIQUES], title=None,
                axis=alt.Axis(labelAngle=-40, labelLimit=240, labelOverlap=False, orient="top")),
        y=alt.Y("lab:N", sort=labs, title=None, axis=alt.Axis(labelOverlap=False)),
        color=alt.condition(alt.datum.figures == 0, alt.value("rgba(148, 163, 184, 0.15)"),
                            alt.Color("figures:Q", legend=None,
                                      scale=alt.Scale(scheme={"name": "blues", "extent": [0.3, 1]}, type="sqrt"))),
        opacity=alt.condition(cell, alt.value(1.0), alt.value(0.35)),
        tooltip=[alt.Tooltip("lab:N", title="Lab"), alt.Tooltip("technique:N", title="Technique"),
                 alt.Tooltip("figures:Q", title="Scientific images")],
    ).add_params(cell).properties(height=alt.Step(18)).configure_view(stroke=None)
    st.caption("Scientific images by lab and technique; darker cells hold more figures, faint cells none. A figure "
               "with several techniques, or from a paper of several labs, appears in each cell. The sidebar's "
               "confidence, lab, dataset, year and search filters apply. Click a cell to see its figures below.")
    event = st.altair_chart(chart, on_select="rerun", selection_mode="cell", key="map", width="stretch")
    picked = (event or {}).get("selection", {}).get("cell") or []
    if not picked:
        return
    lab, technique = picked[0].get("lab"), picked[0].get("technique")
    if lab is None or technique is None:
        return
    name = {capital(t): t for t in TECHNIQUES}.get(technique, technique)
    st.subheader(f"{lab} · {technique}")
    shown = images[images.labs.map(lambda l: lab in l) & images.techniques.map(lambda t: name in t)]
    gallery(shown, choice, "map", extra=f"{lab}|{name}")


def main():
    st.set_page_config(page_title="Figures of EPFL publications", layout="wide")
    st.title("Figures of EPFL publications")
    if not (DATA / "scores.parquet").exists() and not partial():
        st.info(f"No scores in {DATA}. Score the corpus first: `python score_corpus.py`, or run "
                "`python pipeline.py` (see its help).")
        st.stop()
    st.caption("Each figure with the label our model gave it. Filter by label, technique, lab, mixed or labelled "
               "figures in the sidebar.")
    if partial():
        st.info("Scoring is still running: only the figures scored so far are shown.")
    corpus = load_corpus()
    choice = sidebar(corpus)
    figures = labelled(choice.confidence)
    tab_gallery, tab_map = st.tabs(["Gallery", "Lab × technique"])
    with tab_gallery:
        gallery(select(figures, choice), choice, "gallery")
    with tab_map:
        lab_technique_map(figures, choice, sorted({lab for labs in corpus.labs for lab in labs}))


if __name__ == "__main__":
    main()
