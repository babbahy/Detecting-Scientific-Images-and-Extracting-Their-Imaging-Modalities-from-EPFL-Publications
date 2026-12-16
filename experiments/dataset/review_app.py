"""Minimal human review app.  Run:  uv run streamlit run experiments/dataset/review_app.py
Walks through datasets/review/review_queue.parquet in priority order and appends to
datasets/review/human_labels.csv (resumes at the first figure not yet in that file).
"""
import csv
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
DATASET = ROOT / "datasets"
QUEUE = DATASET / "review" / "review_queue.parquet"
OUT = DATASET / "review" / "human_labels.csv"
TECH = ["fluorescence_imaging", "optical_imaging", "electron_microscopy", "natural_images",
        "xray_imaging", "spectroscopic_imaging", "scanning_probe_microscopy",
        "magnetic_resonance_imaging", "gel_blot_imaging", "histology", "diffraction_patterns",
        "infrared_imaging", "signal_maps", "remote_sensing", "astronomy", "depth_imaging"]
COLS = ["figure_id", "is_scientific", "is_mixed", "techniques", "reviewer", "note"]


def done_ids():
    if not OUT.exists() or OUT.stat().st_size == 0:
        return set()
    return set(pd.read_csv(OUT, dtype=str)["figure_id"])


def append(row):
    new = not OUT.exists() or OUT.stat().st_size == 0
    with open(OUT, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLS)
        if new:
            w.writeheader()
        w.writerow(row)


st.set_page_config(layout="wide", page_title="Review")
q = pd.read_parquet(QUEUE)
done = done_ids()
todo = q[~q.figure_id.isin(done)]
reviewer = st.sidebar.text_input("Reviewer", value=st.session_state.get("reviewer", ""))
st.session_state["reviewer"] = reviewer
st.sidebar.write(f"Reviewed {len(done)} / {len(q)}")
if todo.empty:
    st.success("Queue finished.")
    st.stop()
r = todo.iloc[0]
st.subheader(f"#{int(r['rank'])}  {r['figure_id']}  [{r['split']}, priority {int(r['priority'])}"
             f"{', DISAGREEMENT' if r['disagreement'] else ''}]  lab {r['unit']}")
c1, c2 = st.columns([3, 2])
with c1:
    p = ROOT / r["image_path"]
    if p.exists():
        st.image(str(p), use_container_width=True)
    else:
        st.error(f"missing image {p}")
    st.caption(r["caption"] or "(no caption)")
with c2:
    def show(name, sci, mixed, techs):
        st.markdown(f"**{name}**: scientific={sci}, mixed={mixed}, techniques={techs or '-'}")
    show("Final", r["final_is_scientific"], r["final_is_mixed"], r["final_techniques"])
    show("Haiku", r["haiku_is_scientific"], r["haiku_is_mixed"], r["haiku_techniques"])
    show("Opus", r["opus_is_scientific"], r["opus_is_mixed"], r["opus_techniques"])
    if r["adjudication_rationale"]:
        st.info(r["adjudication_rationale"])
    cur = set(t for t in str(r["final_techniques"]).split(",") if t)
    fid = r["figure_id"]
    sci = st.checkbox("is_scientific", value=bool(r["final_is_scientific"]), key=f"sci{fid}")
    mixed = st.checkbox("is_mixed", value=bool(r["final_is_mixed"]), key=f"mix{fid}")
    sel = [t for t in TECH if st.checkbox(t, value=t in cur, key=f"{t}{fid}")]
    note = st.text_input("note", key=f"note{fid}")
    if st.button("Save and next", type="primary"):
        if not reviewer:
            st.error("Enter a reviewer name in the sidebar.")
        else:
            append({"figure_id": fid, "is_scientific": sci, "is_mixed": mixed and sci,
                    "techniques": ",".join(sel) if sci else "", "reviewer": reviewer, "note": note})
            st.rerun()
