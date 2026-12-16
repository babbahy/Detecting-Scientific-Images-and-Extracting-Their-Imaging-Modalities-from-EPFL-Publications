"""Figure-by-figure browser for the validation and test sets.

Run:  uv run streamlit run experiments/dataset/browse_app.py

Shows each figure with its caption and every label it got (final, Haiku, blind Opus, adjudication,
human). Step with Previous / Next, filter in the sidebar, and record a check. "Label is correct"
saves the final label unchanged; "Save correction" saves your edited label. Both append to
datasets/review/human_labels.csv, the file 04_merge_human.py reads (last row per figure wins).
"""
import csv
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
DATASET = ROOT / "datasets"
OUT = DATASET / "review" / "human_labels.csv"
COLS = ["figure_id", "is_scientific", "is_mixed", "techniques", "reviewer", "note"]
TECH = ["fluorescence_imaging", "optical_imaging", "electron_microscopy", "natural_images",
        "xray_imaging", "spectroscopic_imaging", "scanning_probe_microscopy",
        "magnetic_resonance_imaging", "gel_blot_imaging", "histology", "diffraction_patterns",
        "infrared_imaging", "signal_maps", "remote_sensing", "astronomy", "depth_imaging"]
NICE = {t: t.replace("_", " ").replace("xray", "x-ray").replace("gel blot", "gel / blot") for t in TECH}
SPLITS = {"Validation": "val", "Test": "test"}


@st.cache_data
def load():
    parts = []
    for name, s in SPLITS.items():
        d = pd.read_parquet(DATASET / "detection" / f"{s}.parquet")
        d.insert(0, "split", name)
        parts.append(d)
    df = pd.concat(parts, ignore_index=True)
    for who in ("", "haiku_", "opus_"):
        df[f"{who}techs"] = df.apply(
            lambda r: [t for t in TECH if r.get(f"{who}{t}") is not None
                       and not pd.isna(r.get(f"{who}{t}")) and bool(r.get(f"{who}{t}"))], axis=1)
    df["disagree"] = (df.haiku_is_scientific != df.opus_is_scientific) | (
        df.apply(lambda r: set(r.haiku_techs) != set(r.opus_techs), axis=1))
    return df


def read_checks():
    if not OUT.exists() or OUT.stat().st_size == 0:
        return pd.DataFrame(columns=COLS)
    h = pd.read_csv(OUT, dtype=str, keep_default_na=False)
    return h.drop_duplicates("figure_id", keep="last").set_index("figure_id")


def append(row):
    new = not OUT.exists() or OUT.stat().st_size == 0
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLS)
        if new:
            w.writeheader()
        w.writerow(row)


def yn(v):
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return "–"
    return "yes" if bool(v) else "no"


st.set_page_config(layout="wide", page_title="Figure browser")
df = load()
checks = read_checks()
df["checked"] = df.figure_id.isin(checks.index)

# ---------- sidebar: filters ----------
sb = st.sidebar
sb.header("Filters")
split = sb.radio("Split", ["Validation", "Test", "Both"], horizontal=True)
sci_f = sb.radio("Final label", ["All", "Scientific", "Not scientific"], horizontal=True)
tech_f = sb.multiselect("Has technique (final)", TECH, format_func=NICE.get)
src_f = sb.multiselect("Label source", sorted(df.label_source.dropna().unique()))
lab_f = sb.multiselect("Lab", sorted(df.unit.dropna().unique()))
only_dis = sb.checkbox("Only Haiku/Opus disagreements")
status_f = sb.radio("Check status", ["All", "Unchecked", "Checked"], horizontal=True)
low_conf = sb.slider("Final confidence at most", 0.0, 1.0, 1.0, 0.05)
fid_q = sb.text_input("Find figure id or paper id")

v = df if split == "Both" else df[df.split == split]
if sci_f != "All":
    v = v[v.is_scientific == (sci_f == "Scientific")]
for t in tech_f:
    v = v[v[t] == True]  # noqa: E712
if src_f:
    v = v[v.label_source.isin(src_f)]
if lab_f:
    v = v[v.unit.isin(lab_f)]
if only_dis:
    v = v[v.disagree]
if status_f != "All":
    v = v[v.checked == (status_f == "Checked")]
if low_conf < 1.0:
    v = v[v.final_confidence.fillna(0) <= low_conf]
if fid_q.strip():
    q = fid_q.strip()
    v = v[v.figure_id.str.contains(q, regex=False) | v.paper_id.str.contains(q, regex=False)]
v = v.reset_index(drop=True)

sb.divider()
reviewer = sb.text_input("Reviewer name", value=st.session_state.get("reviewer", ""))
st.session_state["reviewer"] = reviewer
for name in SPLITS:
    part = df[df.split == name]
    sb.progress(part.checked.mean(), text=f"{name}: {int(part.checked.sum())} / {len(part)} checked")

if v.empty:
    st.warning("No figure matches these filters.")
    st.stop()

# ---------- navigation ----------
key = (split, sci_f, tuple(tech_f), tuple(src_f), tuple(lab_f), only_dis, status_f, low_conf, fid_q)
if st.session_state.get("filter_key") != key:
    st.session_state.filter_key = key
    st.session_state.i = 0
i = min(st.session_state.get("i", 0), len(v) - 1)


def go(n):
    st.session_state.i = max(0, min(len(v) - 1, n))


c = st.columns([1, 1, 2, 1.4, 4])
c[0].button("◀ Previous", on_click=go, args=(i - 1,), disabled=i == 0, width="stretch")
c[1].button("Next ▶", on_click=go, args=(i + 1,), disabled=i == len(v) - 1, width="stretch")
jump = c[2].number_input("Figure", 1, len(v), i + 1, label_visibility="collapsed")
if jump - 1 != i:
    go(jump - 1)
    st.rerun()
unchecked = [k for k in range(len(v)) if not v.checked.iloc[k]]
nxt = next((k for k in unchecked if k > i), unchecked[0] if unchecked else None)
c[3].button("Next unchecked", on_click=go, args=(nxt if nxt is not None else i,),
            disabled=nxt is None, width="stretch")
c[4].markdown(f"**{i + 1} / {len(v)}** in this view")

r = v.iloc[i]
fid = r.figure_id

# ---------- header ----------
badge = "✅ checked" if r.checked else "⬜ not checked"
dis = " · ⚠️ Haiku/Opus disagree" if r.disagree else ""
st.subheader(f"{r.split} · {r.unit} · {fid}")
st.caption(f"{badge}{dis} · label source: {r.label_source} · final confidence: "
           f"{r.final_confidence if pd.notna(r.final_confidence) else '–'} · Docling: {r.docling_label} · "
           f"paper {r.paper_id} ({r.year})")

left, right = st.columns([3, 2], gap="large")

with left:
    p = ROOT / r.image_path
    if p.exists():
        st.image(str(p), width="stretch")
    else:
        st.error(f"Image not found: {p}")
    st.markdown("**Caption**")
    st.write(r.caption if isinstance(r.caption, str) and r.caption.strip() else "_(no caption)_")
    m = r.in_text_mentions
    if m is not None and len(m):
        with st.expander(f"In-text mentions ({len(m)})"):
            for s in m:
                st.markdown(f"- {s}")

with right:
    st.markdown("**Labels**")
    h = checks.loc[fid] if fid in checks.index else None
    h_techs = [t for t in str(h["techniques"]).split(",") if t] if h is not None else None
    rows = {
        "Scientific": [yn(r.is_scientific), yn(r.haiku_is_scientific), yn(r.opus_is_scientific),
                       ("yes" if str(h["is_scientific"]).lower() == "true" else "no") if h is not None else "–"],
        "Mixed": [yn(r.is_mixed), yn(r.haiku_is_mixed), yn(r.opus_is_mixed),
                  ("yes" if str(h["is_mixed"]).lower() == "true" else "no") if h is not None else "–"],
    }
    for t in TECH:
        vals = [t in r.techs, t in r.haiku_techs, t in r.opus_techs, (t in h_techs) if h_techs is not None else None]
        if any(x for x in vals if x):
            rows[NICE[t]] = ["✓" if x else ("" if x is not None else "–") for x in vals]
    lt = pd.DataFrame(rows, index=["Final", "Haiku", "Opus (blind)", "Your check"]).T
    st.dataframe(lt, width="stretch")
    if not r.techs and r.is_scientific:
        st.caption("Final label is scientific with none of the 16 techniques.")

    with st.expander("Evidence and confidence", expanded=bool(r.disagree)):
        st.markdown(f"**Final** ({r.final_confidence}): {r.final_evidence_quote or '–'}")
        st.markdown(f"**Haiku** ({r.haiku_confidence}): {r.haiku_evidence_quote or '–'}")
        st.markdown(f"**Opus** ({r.opus_confidence}): {r.opus_evidence_quote or '–'}")
    if isinstance(r.adjudication_rationale, str) and r.adjudication_rationale.strip():
        st.info(f"**Adjudication:** {r.adjudication_rationale}")

    st.divider()
    st.markdown("**Your check**")
    base_sci = bool(h["is_scientific"].lower() == "true") if h is not None else bool(r.is_scientific)
    base_mix = bool(h["is_mixed"].lower() == "true") if h is not None else bool(r.is_mixed)
    base_t = h_techs if h_techs is not None else list(r.techs)
    note = st.text_input("Note (optional)", value=h["note"] if h is not None else "", key=f"note_{fid}")

    def save(sci, mixed, techs):
        if not reviewer.strip():
            st.session_state.err = "Enter your name under Reviewer name in the sidebar first."
            return
        append({"figure_id": fid, "is_scientific": sci, "is_mixed": bool(mixed and sci),
                "techniques": ",".join(techs) if sci else "", "reviewer": reviewer.strip(),
                "note": st.session_state.get(f"note_{fid}", "")})
        st.session_state.err = None
        st.session_state.i = i + 1 if status_f != "Unchecked" else i

    st.button("✓ Final label is correct, next", type="primary", width="stretch",
              on_click=save, args=(bool(r.is_scientific), bool(r.is_mixed), list(r.techs)))
    with st.expander("Correct the label", expanded=False):
        sci = st.checkbox("Scientific", value=base_sci, key=f"sci_{fid}")
        mixed = st.checkbox("Mixed (image plus plots or diagrams)", value=base_mix, key=f"mix_{fid}",
                            disabled=not sci)
        techs = st.multiselect("Techniques", TECH, default=base_t, format_func=NICE.get,
                               key=f"tech_{fid}", disabled=not sci)
        st.button("Save correction, next", width="stretch", on_click=save, args=(sci, mixed, techs))
    if st.session_state.get("err"):
        st.error(st.session_state.err)
    st.caption(f"Saves to {OUT.relative_to(ROOT)}")
