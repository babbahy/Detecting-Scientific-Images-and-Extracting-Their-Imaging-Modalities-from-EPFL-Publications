"""Blind human labelling of a sample of test figures.  Run:  streamlit run experiments/dataset/blind_review_app.py

Unlike review_app.py, this app shows nothing from the language models: no label, no rationale, nothing pre-filled.
The reviewer sees what the labelling models saw (the image, its caption and the sentences that cite it, but not the
lab) and answers with the rubric in datasets/prompts/. Labels are appended to
datasets/review/blind_labels.csv, one row per (reviewer, figure); each reviewer resumes where they stopped, and two
reviewers labelling the same figures also give a human-human agreement. Scores against these labels:
python experiments/dataset/05_blind_agreement.py.

The sample is whole test papers drawn at random (seed 0) until at least SAMPLE figures are reached, so the bootstrap
over papers used everywhere else still applies. It is written once to datasets/review/blind_queue.csv.
"""
import csv
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from common import TECHNIQUE_COLUMNS, load_split  # noqa: E402

REVIEW = ROOT / "datasets" / "review"
QUEUE = REVIEW / "blind_queue.csv"
OUT = REVIEW / "blind_labels.csv"
SAMPLE = 150
COLUMNS = ["figure_id", "reviewer", "is_scientific", "is_mixed", "techniques", "note"]


def queue():
    if not QUEUE.exists():
        detection, _ = load_split("test")
        papers = np.random.default_rng(0).permutation(detection.paper_id.unique())
        chosen, count = [], 0
        for paper in papers:
            if count >= SAMPLE:
                break
            chosen.append(paper)
            count += int((detection.paper_id == paper).sum())
        sample = detection[detection.paper_id.isin(chosen)]
        sample = sample.set_index("paper_id").loc[chosen].reset_index()          # paper by paper, in drawn order
        sample[["figure_id", "paper_id"]].to_csv(QUEUE, index=False)
    order = pd.read_csv(QUEUE)
    detection, _ = load_split("test")
    return order[["figure_id"]].merge(detection, on="figure_id", how="left")


def done(reviewer):
    if not OUT.exists():
        return set()
    labels = pd.read_csv(OUT, dtype=str, keep_default_na=False)
    return set(labels.figure_id[labels.reviewer == reviewer])


def append(row):
    new = not OUT.exists()
    with open(OUT, "a", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS)
        if new:
            writer.writeheader()
        writer.writerow(row)


st.set_page_config(layout="wide", page_title="Blind review")
figures = queue()
reviewer = st.sidebar.text_input("Reviewer (your name)", value=st.session_state.get("reviewer", ""))
st.session_state["reviewer"] = reviewer
st.sidebar.markdown(
    "**Scientific image**: at least one panel was *acquired* by an instrument (microscope, camera, scanner, "
    "telescope...). Plots, diagrams, simulations, renders and photos of equipment alone are not. **Mixed**: an "
    "acquired panel next to plots or diagrams. Tick every technique that produced an acquired panel; none if it is "
    "outside the 16. Full rubric: `datasets/prompts/`.")
if not reviewer:
    st.info("Enter your name in the sidebar to start.")
    st.stop()
todo = figures[~figures.figure_id.isin(done(reviewer))]
st.sidebar.write(f"{len(figures) - len(todo)} of {len(figures)} figures labelled by {reviewer}")
if todo.empty:
    st.success("All figures of the sample are labelled. Thank you!")
    st.stop()
figure = todo.iloc[0]
left, right = st.columns([3, 2])
with left:
    path = ROOT / figure.image_path
    if path.exists():
        st.image(str(path), width="stretch")
    else:
        st.error(f"Missing image {path}")
    st.caption(figure.caption or "(no caption)")
    mentions = figure.in_text_mentions
    if mentions is not None and len(mentions):
        with st.expander("Sentences that cite this figure"):
            for sentence in mentions:
                st.write(sentence)
with right:
    key = f"{reviewer}-{figure.figure_id}"
    scientific = st.checkbox("Scientific image (acquired by an instrument)", value=False, key=f"s{key}")
    mixed = st.checkbox("Mixed (acquired image next to plots or diagrams)", value=False, key=f"m{key}")
    st.write("Techniques of the acquired panels:")
    chosen = [column for column in TECHNIQUE_COLUMNS
              if st.checkbox(column.replace("_", " "), value=False, key=f"{column}{key}")]
    note = st.text_input("Note (optional)", key=f"n{key}")
    if st.button("Save and next", type="primary"):
        append({"figure_id": figure.figure_id, "reviewer": reviewer, "is_scientific": scientific,
                "is_mixed": mixed and scientific, "techniques": ",".join(chosen) if scientific else "", "note": note})
        st.rerun()
