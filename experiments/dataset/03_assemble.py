"""Assemble the detection / modality datasets, review queue and datasheet.

Run from anywhere:  uv run python experiments/dataset/03_assemble.py
Reads datasets/work (never modified), writes datasets/{detection,modality,review},
datasets/datasheet_stats.json and datasets/DATASHEET.md.
"""
import hashlib
import json
import math
import random
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATASET = ROOT / "datasets"
WORK = DATASET / "work"
LAB = WORK / "labels"

TECH = ["fluorescence_imaging", "optical_imaging", "electron_microscopy", "natural_images",
        "xray_imaging", "spectroscopic_imaging", "scanning_probe_microscopy",
        "magnetic_resonance_imaging", "gel_blot_imaging", "histology", "diffraction_patterns",
        "infrared_imaging", "signal_maps", "remote_sensing", "astronomy", "depth_imaging"]
MIN_POS = 40
NOT_ENOUGH = 15
SEED = 42
SPLITS = ["train", "val", "test"]
XDUP_THR = 8  # cross-split near-duplicate threshold (pHash Hamming distance)
DROPPED_CSV = DATASET / "dropped_near_duplicates.csv"
PILOT_PARQUET = WORK / "pilot" / "pilot.parquet"
PILOT_VAL_PAPER = "f9c6812c"  # val paper that is another version of a pilot paper


# ----------------------------------------------------------------------------- label io
def _b(x):
    if isinstance(x, str):
        return x.strip().lower() in ("true", "1", "yes")
    return bool(x)


def norm_label(d):
    """Normalise a raw label json into a flat dict."""
    sci = _b(d.get("is_scientific", False))
    t = d.get("techniques") or {}
    out = {"is_scientific": sci, "is_mixed": _b(d.get("is_mixed", False)) if sci else False}
    for k in TECH:
        out[k] = _b(t.get(k, False)) if sci else False
    try:
        out["confidence"] = float(d.get("confidence"))
    except (TypeError, ValueError):
        out["confidence"] = np.nan
    out["evidence_quote"] = str(d.get("evidence_quote") or "")
    out["rationale"] = str(d.get("rationale") or "")
    return out


def read_label(path):
    return norm_label(json.loads(Path(path).read_text()))


def load_dir(d, ids=None):
    res = {}
    for p in sorted(Path(d).glob("*.json")):
        res[p.stem] = read_label(p)
    return res


def load_mapped(map_path, label_dir):
    """map {seq: id} + label_dir/<seq>.json -> {id: label}."""
    m = json.loads(Path(map_path).read_text())
    res, missing = {}, []
    for seq, i in m.items():
        p = Path(label_dir) / f"{seq}.json"
        if p.exists():
            res[i] = read_label(p)
        else:
            missing.append(seq)
    assert not missing, f"missing label files in {label_dir}: {missing[:5]} ({len(missing)})"
    return res


# ----------------------------------------------------------------------------- near-duplicates
_POP = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
_PH = None


def phash_map():
    global _PH
    if _PH is None:
        m = pd.read_parquet(ROOT / "data" / "corpus_manifest.parquet", columns=["figure_id", "phash"])
        _PH = dict(zip(m.figure_id, m.phash))
    return _PH


def _hv(ids):
    ph = phash_map()
    return np.array([int(ph[i], 16) for i in ids], dtype=np.uint64)


def near_pairs(a_ids, b_ids, thr=XDUP_THR):
    """All (a_id, b_id, distance) with pHash Hamming distance <= thr."""
    a_ids, b_ids = list(a_ids), list(b_ids)
    if not a_ids or not b_ids:
        return []
    x = _hv(a_ids)[:, None] ^ _hv(b_ids)[None, :]
    d = _POP[x.view(np.uint8).reshape(x.shape + (8,))].sum(-1)
    ia, ib = np.nonzero(d <= thr)
    return [(a_ids[i], b_ids[j], int(d[i, j])) for i, j in zip(ia, ib)]


def dup_drop(df, others, own_name, log, thr=XDUP_THR):
    """Drop rows of df within thr of any figure in others ({name: frame}); log the drops."""
    keep = np.ones(len(df), bool)
    pos = {f: i for i, f in enumerate(df.figure_id)}
    for oname, od in others.items():
        meta = od.set_index("figure_id")
        for a, b, dist in near_pairs(df.figure_id, od.figure_id, thr):
            if keep[pos[a]]:
                keep[pos[a]] = False
                r = df.iloc[pos[a]]
                log.append({"figure_id": a, "paper_id": r["paper_id"], "split_it_was_in": own_name,
                            "matched_figure_id": b, "matched_paper_id": meta.at[b, "paper_id"],
                            "matched_split": oname, "hamming_distance": dist})
    return df[keep].reset_index(drop=True)


def pilot_val_overlap(val_df, thr=XDUP_THR):
    """Val figures within thr of a pilot figure (pilot is never dropped from; val is not dropped either)."""
    if not PILOT_PARQUET.exists():
        return []
    pil = pd.read_parquet(PILOT_PARQUET)
    meta = val_df.set_index("figure_id")
    out = []
    for v, pf, dist in near_pairs(val_df.figure_id, pil.figure_id, thr):
        out.append({"val_figure_id": v, "val_paper_id": meta.at[v, "paper_id"], "pilot_figure_id": pf,
                    "pilot_paper_id": pil.set_index("figure_id").at[pf, "paper_id"], "hamming_distance": dist})
    return out


# ----------------------------------------------------------------------------- row building
def pick_final(h, o, a):
    if a is not None:
        return a, "opus_adjudicated"
    if o is not None:
        return o, "haiku_opus_agree"
    return h, "haiku_only"


def build_rows(meta, id_col, haiku, opus, adj, prompt_hash, source):
    rows = []
    for r in meta.to_dict("records"):
        i = r[id_col]
        h, o, a = haiku[i], opus.get(i), adj.get(i)
        f, src = pick_final(h, o, a)
        row = {k: r[k] for k in ["figure_id", "paper_id", "unit", "year", "image_path", "caption",
                                  "in_text_mentions", "docling_label"]}
        row["task_id"] = i
        row["split"] = r.get("split", "train")
        row["is_scientific"] = f["is_scientific"]
        row["is_mixed"] = f["is_mixed"]
        for k in TECH:
            row[k] = f[k]
        row["final_confidence"] = f["confidence"]
        row["final_evidence_quote"] = f["evidence_quote"]
        row["label_source"] = src
        for pre, lab in (("haiku", h), ("opus", o)):
            for k in ["is_scientific", "is_mixed"] + TECH:
                row[f"{pre}_{k}"] = lab[k] if lab is not None else None
            row[f"{pre}_confidence"] = lab["confidence"] if lab is not None else np.nan
            row[f"{pre}_evidence_quote"] = lab["evidence_quote"] if lab is not None else None
        row["adjudication_rationale"] = a["rationale"] if a is not None else None
        for k in ["is_scientific", "is_mixed"] + TECH:
            row[f"human_{k}"] = None
        row["human_reviewer"] = None
        row["human_note"] = None
        row["prompt_hash"] = prompt_hash
        row["source"] = source
        rows.append(row)
    df = pd.DataFrame(rows)
    return df


def fix_dtypes(df):
    for c in df.columns:
        if c.startswith("haiku_") or c.startswith("opus_") or c.startswith("human_"):
            if c.endswith(("confidence",)):
                continue
            if c.endswith(("evidence_quote", "reviewer", "note")):
                continue
            df[c] = df[c].astype("boolean")
    for c in ["is_scientific", "is_mixed"] + TECH:
        df[c] = df[c].astype(bool)
    return df


def tech_list(row, prefix=""):
    return ",".join(k for k in TECH if row[prefix + k] is True or row[prefix + k] == True)  # noqa: E712


# ----------------------------------------------------------------------------- stats
def kappa(a, b):
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    n = len(a)
    po = (a == b).mean()
    pe = a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean())
    return float((po - pe) / (1 - pe)) if pe < 1 else float("nan")


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


def agreement(df):
    df = df[df["opus_is_scientific"].notna()]
    h = df["haiku_is_scientific"].astype(bool).values
    o = df["opus_is_scientific"].astype(bool).values
    out = {"n": int(len(df)),
           "confusion_is_scientific": {"both_pos": int((h & o).sum()), "haiku_only": int((h & ~o).sum()),
                                        "opus_only": int((~h & o).sum()), "both_neg": int((~h & ~o).sum())},
           "kappa_is_scientific": kappa(h, o), "per_technique": {}}
    for k in TECH:
        hb = df[f"haiku_{k}"].astype(bool).values
        ob = df[f"opus_{k}"].astype(bool).values
        both, ho, oo = int((hb & ob).sum()), int((hb & ~ob).sum()), int((~hb & ob).sum())
        f1 = 2 * both / (2 * both + ho + oo) if (2 * both + ho + oo) else float("nan")
        out["per_technique"][k] = {"both": both, "haiku_only": ho, "opus_only": oo, "f1": f1}
    return out


def compute_stats(base=DATASET):
    base = Path(base)
    det = {s: pd.read_parquet(base / "detection" / f"{s}.parquet") for s in SPLITS}
    mod = {s: pd.read_parquet(base / "modality" / f"{s}.parquet") for s in SPLITS}
    rare = pd.read_parquet(base / "modality" / "rare_test.parquet")
    st = {}
    st["prompt_hash"] = (base / "prompts" / "prompt.sha256").read_text().strip()
    st["pilot"] = json.loads((base / "prompts" / "PILOT_RESULTS.json").read_text())
    st["splits_json_counts"] = json.loads((base / "splits.json").read_text())["counts"]
    # per split
    ps = {}
    for s in SPLITS:
        d = det[s]
        ps[s] = {"figures": len(d), "papers": d.paper_id.nunique(), "labs": d.unit.nunique(),
                 "scientific": int(d.is_scientific.sum()), "scientific_pct": float(100 * d.is_scientific.mean()),
                 "mixed": int(d.is_mixed.sum())}
    enr = mod["train"][mod["train"].source == "enrichment"]
    for name, d in (("enrichment (modality train only)", enr), ("rare_test", rare)):
        ps[name] = {"figures": len(d), "papers": d.paper_id.nunique(), "labs": d.unit.nunique(),
                    "scientific": int(d.is_scientific.sum()),
                    "scientific_pct": float(100 * d.is_scientific.mean()) if len(d) else 0.0,
                    "mixed": int(d.is_mixed.sum())}
    st["per_split"] = ps
    # techniques
    sets = {"train_sample": mod["train"][mod["train"].source == "sample"], "train_with_enrichment": mod["train"],
            "val": mod["val"], "test": mod["test"], "rare_test": rare}
    tt = {k: {n: int(d[k].sum()) for n, d in sets.items()} for k in TECH}
    tt["scientific_with_none_of_16"] = {n: int((d[TECH].sum(axis=1) == 0).sum()) for n, d in sets.items()}
    tt["n_figures"] = {n: len(d) for n, d in sets.items()}
    st["technique_positives"] = tt
    # agreement
    st["agreement"] = {s: agreement(det[s]) for s in ["val", "test"]}
    # train noise
    t = det["train"]
    hp = t[t.haiku_is_scientific.astype(bool)]
    hp_checked = hp[hp.opus_is_scientific.notna()]
    rej = hp_checked[~hp_checked.opus_is_scientific.astype(bool)]
    hn = t[~t.haiku_is_scientific.astype(bool)]
    neg_s = hn[hn.opus_is_scientific.notna()]
    k_op = int(neg_s.opus_is_scientific.astype(bool).sum())
    k_fin = int(neg_s.is_scientific.sum())
    n, N = len(neg_s), len(hn)
    unchecked = N - n
    st["train_noise"] = {
        "haiku_positives": len(hp), "haiku_positives_checked_by_opus": len(hp_checked),
        "opus_rejected_haiku_positive": len(rej),
        "haiku_negatives": N, "neg_sample_checked": n,
        "neg_sample_opus_scientific": k_op, "neg_sample_final_scientific": k_fin,
        "unchecked_negatives": unchecked,
        "est_missed_positives_opus": k_op / n * unchecked if n else None,
        "est_missed_positives_final": k_fin / n * unchecked if n else None,
        "est_missed_ci95_final": [wilson(k_fin, n)[0] * unchecked, wilson(k_fin, n)[1] * unchecked] if n else None,
        "adjudicated_train_figures": int((t.label_source == "opus_adjudicated").sum()),
        "changed_is_scientific_vs_haiku": int((t.is_scientific != t.haiku_is_scientific.astype(bool)).sum()),
        "changed_to_scientific": int((t.is_scientific & ~t.haiku_is_scientific.astype(bool)).sum()),
        "changed_to_nonscientific": int((~t.is_scientific & t.haiku_is_scientific.astype(bool)).sum()),
    }
    # label source
    ls = {s: det[s].label_source.value_counts().to_dict() for s in SPLITS}
    ls["rare_test"] = rare.label_source.value_counts().to_dict()
    ls["enrichment"] = enr.label_source.value_counts().to_dict()
    st["label_source"] = ls
    # enrichment
    mt = mod["train"]
    before = {k: int(sets["train_sample"][k].sum()) for k in TECH}
    after = {k: int(mt[k].sum()) for k in TECH}
    en = {"per_technique": {}, "still_below_40": [], "still_below_15": []}
    for k in TECH:
        added = enr[enr.enriched_for == k]
        en["per_technique"][k] = {"before": before[k], "added": int(len(added)), "after": after[k],
                                  "labs_of_added": added.unit.value_counts().to_dict(),
                                  "rare": before[k] < MIN_POS}
        if after[k] < MIN_POS:
            en["still_below_40"].append(k)
        if after[k] < NOT_ENOUGH:
            en["still_below_15"].append(k)
    en["n_added_figures"] = len(enr)
    en["labs_all"] = enr.unit.value_counts().to_dict()
    st["enrichment"] = en
    # cross-split near-duplicate filter
    if DROPPED_CSV.exists() and Path(base) == DATASET:
        dr = pd.read_csv(DROPPED_CSV)
        st["dedup"] = {"threshold": XDUP_THR, "n_dropped": int(len(dr)),
                       "by_split": dr.split_it_was_in.value_counts().to_dict(),
                       "paper_pairs": [{"paper": a, "matched_paper": b, "own_split": c, "matched_split": d, "n": int(n)}
                                       for (a, b, c, d), n in dr.groupby(["paper_id", "matched_paper_id", "split_it_was_in", "matched_split"]).size().items()]}
        st["pilot_val_overlap"] = pilot_val_overlap(det["val"])
    # human review progress
    st["human_reviewed"] = {s: int(det[s].human_is_scientific.notna().sum()) for s in ["val", "test"]}
    st["human_reviewed"]["rare_test"] = int(rare.human_is_scientific.notna().sum())
    return st


# ----------------------------------------------------------------------------- datasheet
def f2(x):
    return "n/a" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.3f}"


def md_table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def render_datasheet(st):
    p = st["pilot"]
    h0 = p["history"][-1]
    L = []
    L.append("# Datasheet: EPFL scientific-figure detection and imaging-modality datasets\n")
    L.append("All numbers in this file are generated by `experiments/dataset/03_assemble.py` "
             "(and regenerated by `04_merge_human.py`). Raw numbers are in `datasets/datasheet_stats.json`.\n")
    L.append("## 1. What the datasets are\n")
    L.append("- **Detection dataset** (`detection/{train,val,test}.parquet`): every sampled figure, with a binary label "
             "`is_scientific` (is it a real scientific image such as a micrograph, photograph of an experiment, map, scan, "
             "and not a plot, diagram or logo) and `is_mixed` (scientific image combined with non-image panels).")
    L.append("- **Modality dataset** (`modality/{train,val,test}.parquet`): the figures whose final label is scientific, "
             "with 16 multi-label technique flags: " + ", ".join(f"`{k}`" for k in TECH) + ".")
    L.append("- **Rare-technique test set** (`modality/rare_test.parquet`): a separate, enriched test set for rare techniques, "
             "from papers outside the sample. It is never mixed into `test.parquet`.")
    L.append("- **Labels**: produced by LLMs only (no label was changed by a person; see section 7 for a 67-figure check). Haiku labelled everything. Opus labelled val/test "
             "blind, plus a train audit. Where Haiku and Opus differed, an Opus adjudication decided. "
             "Final label = adjudicated if present, else Opus if Opus labelled the figure (then it agrees with Haiku), else Haiku. "
             "`label_source` is `opus_adjudicated`, `haiku_opus_agree`, `haiku_only` (or `human` after human review). "
             "Haiku, Opus and human labels are kept in separate columns (`haiku_*`, `opus_*`, `human_*`).\n")
    L.append("## 2. How the data was built\n")
    L.append("- Papers sampled with seed 42, up to 15 papers per lab, 38 labs, with near-duplicate figure removal "
             f"(stage 1 below removed {st['splits_json_counts'].get('dedup_within')} duplicates before splitting; "
             "duplicates across splits are removed by stage 2).")
    L.append("- Split by paper (no paper appears in two splits), 70/15/15 into train/val/test.")
    dd = st.get("dedup")
    if dd:
        L.append("- Two-stage near-duplicate removal. Stage 1 (within the sample, before splitting): perceptual-hash (pHash) "
                 "Hamming distance <= 4. Stage 2 (across splits, after labelling): Hamming distance <= "
                 f"{dd['threshold']} between any two of train (sample and enrichment), val, test and rare_test. Priority: "
                 "val figures near a test or rare_test figure are dropped; then train figures near a val, test or rare_test figure; "
                 "then enrichment candidates near any of val, test, rare_test or train (before selection, so replacements are chosen); "
                 "then rare_test figures near a val or test figure. Evaluation sets are therefore kept as intact as possible.")
        bs = dd["by_split"]
        L.append(f"- Stage 2 dropped {dd['n_dropped']} figures: " + ", ".join(f"{v} from {k}" for k, v in bs.items()) +
                 ". The cause is the same work published twice under different paper ids (thesis and article, or conference and "
                 "journal version), which paper-level splitting cannot see. The full list (with matched figure, paper and split) "
                 "is in `datasets/dropped_near_duplicates.csv`. Dropped sample figures are removed from both detection and modality.")
    L.append(f"- Frozen labelling prompt hash (SHA-256 of `prompt.md`): `{st['prompt_hash']}`. The prompt files are "
             "kept byte for byte as used, so they still name the few-shot images by their old path "
             "`datasets/v3/prompts/fewshot/`, now `datasets/prompts/fewshot/`.")
    L.append(f"- Pilot: {h0['n']} figures, Haiku vs blind Opus kappa = {f2(h0['kappa'])}, "
             f"{h0['n_disagreements']} disagreements, thresholds passed: {p['passed_thresholds']} "
             f"(round {p['frozen_round']}). Pilot papers are excluded from every dataset, as are few-shot example papers.\n")
    L.append("## 3. Figures per split\n")
    rows = [[n, d["figures"], d["papers"], d["labs"], d["scientific"], f"{d['scientific_pct']:.1f}%", d["mixed"]]
            for n, d in st["per_split"].items()]
    L.append(md_table(["split", "figures", "papers", "labs", "scientific", "scientific %", "mixed"], rows) + "\n")
    L.append("## 4. Positives per technique\n")
    tt = st["technique_positives"]
    cols = ["train_sample", "train_with_enrichment", "val", "test", "rare_test"]
    rows = [[k] + [tt[k][c] for c in cols] for k in TECH]
    rows.append(["scientific with none of the 16"] + [tt["scientific_with_none_of_16"][c] for c in cols])
    rows.append(["**total scientific figures**"] + [tt["n_figures"][c] for c in cols])
    L.append(md_table(["technique", "train (sample only)", "train (with enrichment)", "val", "test", "rare_test"], rows) + "\n")
    L.append("## 5. Haiku vs blind Opus agreement\n")
    for s in ["val", "test"]:
        a = st["agreement"][s]
        c = a["confusion_is_scientific"]
        L.append(f"### {s} (n={a['n']})\n")
        L.append(f"is_scientific: both positive {c['both_pos']}, Haiku only {c['haiku_only']}, Opus only {c['opus_only']}, "
                 f"both negative {c['both_neg']}. Cohen's kappa = {f2(a['kappa_is_scientific'])}.\n")
        rows = [[k, v["both"], v["haiku_only"], v["opus_only"], f2(v["f1"])] for k, v in a["per_technique"].items()]
        L.append(md_table(["technique", "both", "Haiku only", "Opus only", "F1 (Haiku vs Opus)"], rows) + "\n")
    L.append("Technique counts here are over all figures of the split (non-scientific figures have all techniques false). "
             "These are raw Haiku-vs-Opus agreement before adjudication; Opus is treated as the reference only for the F1 definition.\n")
    L.append("## 6. Train label-noise estimate\n")
    n = st["train_noise"]
    L.append(f"- Haiku called {n['haiku_positives']} train figures scientific; {n['haiku_positives_checked_by_opus']} were checked by blind Opus, "
             f"which rejected {n['opus_rejected_haiku_positive']}.")
    L.append(f"- Of {n['haiku_negatives']} Haiku negatives, a random sample of {n['neg_sample_checked']} was checked by Opus. "
             f"Opus called {n['neg_sample_opus_scientific']} scientific ({n['neg_sample_final_scientific']} after adjudication).")
    if n["est_missed_positives_final"] is not None:
        lo, hi = n["est_missed_ci95_final"]
        L.append(f"- Extrapolated to the {n['unchecked_negatives']} unchecked negatives: about {n['est_missed_positives_final']:.0f} "
                 f"missed scientific figures using final labels (95% Wilson interval {lo:.0f} to {hi:.0f}); "
                 f"{n['est_missed_positives_opus']:.0f} using Opus-only calls. This is a rough estimate from a small sample.")
    L.append(f"- Adjudication was run on {n['adjudicated_train_figures']} train figures. Final `is_scientific` differs from Haiku for "
             f"{n['changed_is_scientific_vs_haiku']} train figures ({n['changed_to_scientific']} became scientific, "
             f"{n['changed_to_nonscientific']} became non-scientific).\n")
    L.append("## 7. Label source per split\n")
    srcs = ["opus_adjudicated", "haiku_opus_agree", "haiku_only", "human"]
    rows = [[s] + [st["label_source"][s].get(x, 0) for x in srcs] for s in st["label_source"]]
    L.append(md_table(["split"] + srcs, rows) + "\n")
    hr = st["human_reviewed"]
    L.append(f"Human-reviewed figures so far: val {hr['val']}, test {hr['test']}, rare_test {hr['rare_test']}.\n")
    L.append("## 8. Rare-technique enrichment (modality train only)\n")
    L.append(f"Rare technique = fewer than {MIN_POS} positives in the sampled train set (final labels). Rarest were processed first; "
             "eligible figures come from papers outside the sample, were Haiku-positive and Opus-checked with the technique true in "
             "the final label; deterministic order (seed 42 shuffle), and no single lab supplies more than one third (rounded up, minimum 5) "
             "of the figures added for a technique. An added figure keeps all its technique flags, so counts of other techniques can rise too.\n")
    en = st["enrichment"]
    rows = [[k, v["before"], v["added"], v["after"], "yes" if v["rare"] else "no",
             ", ".join(f"{u}:{c}" for u, c in v["labs_of_added"].items())] for k, v in en["per_technique"].items()]
    L.append(md_table(["technique", "before", "added (for this technique)", "after", "rare", "labs of added figures"], rows) + "\n")
    L.append(f"Total figures added: {en['n_added_figures']} from {len(en['labs_all'])} labs.\n")
    L.append(f"- Still below {MIN_POS} after enrichment: {', '.join(en['still_below_40']) or 'none'}.")
    L.append(f"- Below {NOT_ENOUGH} (not enough data to train or evaluate reliably): {', '.join(en['still_below_15']) or 'none'}.\n")
    L.append("## 9. Limitations\n")
    for t in [
        "Val, test and rare_test labels are LLM labels (Haiku, Opus, Opus adjudication). Human review is pending, so reported scores measure agreement with these LLM labels, not with a human gold standard.",
        "The sample is balanced by lab (up to 15 papers per lab), not proportional to the corpus, so class frequencies differ from the real distribution.",
        "Enrichment figures were found by caption keywords, so they favour figures whose caption names the technique. They are in modality train only and are not representative of the rare technique in general.",
        "Because enrichment raises class frequency, logistic-regression intercepts for enriched techniques need a prior correction (or calibration on val) before probabilities are read as confidence.",
        "Train negatives were only spot-checked (a small random sample), so some scientific figures remain mislabelled as negative (see section 6).",
        "The test set must be evaluated once. All tuning and calibration must be done on val.",
        "The labelling pilot was an easy sample (perfect agreement), so it says little about the harder cases.",
        "rare_test is selected on rare techniques and Haiku-positive candidates, so it is not suitable for estimating overall precision or false-positive rates.",
        f"Near-duplicate detection uses perceptual hashes (threshold {XDUP_THR}), so re-drawn or re-cropped versions of the same figure in two publications can still be in different splits.",
    ]:
        L.append(f"- {t}")
    pv = st.get("pilot_val_overlap")
    if pv is not None:
        ids = ", ".join(f"`{r['val_figure_id']}` (pilot `{r['pilot_figure_id']}`, distance {r['hamming_distance']})" for r in pv)
        L.append(f"- One pilot paper used when tuning the prompt (pilot e51d6f3c...) is another version of a val paper (val f9c6812c...), "
                 f"so a few val figures were effectively seen during prompt tuning. {len(pv)} val figures are within Hamming distance "
                 f"<= {XDUP_THR} of a pilot figure and were kept: {ids or 'none'}.")
    L.append("")
    return "\n".join(L)


def write_datasheet(base=DATASET):
    st = compute_stats(base)
    (Path(base) / "datasheet_stats.json").write_text(json.dumps(st, indent=1, default=str))
    (Path(base) / "DATASHEET.md").write_text(render_datasheet(st))
    return st


# ----------------------------------------------------------------------------- main
def main():
    prompt_hash = (DATASET / "prompts" / "prompt.sha256").read_text().strip()
    sample = pd.read_parquet(WORK / "sample.parquet")
    cands = pd.read_parquet(WORK / "topup" / "candidates.parquet")
    splits = json.loads((DATASET / "splits.json").read_text())
    fewshot = set(json.loads((DATASET / "prompts" / "fewshot" / "papers.json").read_text())["paper_ids"])
    pilot = set(splits["pilot_paper_ids"])

    # ---- sample labels
    haiku = load_dir(LAB / "haiku")
    opus = load_dir(LAB / "opus")
    for m, d in (("audit_p1", "opus_train_p1"), ("audit_p2", "opus_train_p2")):
        o = load_mapped(WORK / m / "map.json", LAB / d)
        assert not set(o) & set(opus), "train audit overlaps val/test opus"
        opus.update(o)
    adj = load_mapped(WORK / "adjudicate" / "map.json", WORK / "adjudicate" / "labels")
    adj_tr = load_mapped(WORK / "adjudicate_train" / "map.json", WORK / "adjudicate_train" / "labels")
    assert not set(adj) & set(adj_tr)
    adj.update(adj_tr)
    ids = set(sample.task_id)
    assert set(haiku) >= ids, "missing haiku labels"
    assert set(opus) <= ids and set(adj) <= ids, "opus/adjudication ids outside sample"
    # every val/test figure has an opus label
    vt = set(sample[sample.split != "train"].task_id)
    assert vt <= set(opus), "val/test figure without opus label"
    # train audit lists consistent with the opus labels present
    aud = set()
    for f in ("train_audit_part1.json", "train_audit_part2.json"):
        a = json.loads((WORK / f).read_text())
        aud |= set(a["haiku_pos"]) | set(a["neg_sample"])
    tr_opus = set(opus) & set(sample[sample.split == "train"].task_id)
    assert tr_opus == aud, f"train audit mismatch: {len(tr_opus)} opus vs {len(aud)} listed"
    # adjudication only where haiku and opus disagree? (informational)
    def differs(h, o):
        return any(h[k] != o[k] for k in ["is_scientific", "is_mixed"] + TECH)
    disag = {i for i in opus if differs(haiku[i], opus[i])}
    unadj = disag - set(adj)
    extra_adj = set(adj) - disag
    print(f"sample: opus-labelled {len(opus)}, disagreements {len(disag)}, adjudicated {len(adj)}, "
          f"disagreements without adjudication {len(unadj)}, adjudicated without disagreement {len(extra_adj)}")

    det_all = fix_dtypes(build_rows(sample, "task_id", haiku, opus, adj, prompt_hash, "sample"))

    # ---- topup labels
    th = load_dir(LAB / "haiku_topup")
    to = load_mapped(WORK / "topup_audit" / "map.json", LAB / "opus_topup")
    ta = load_mapped(WORK / "adjudicate_topup" / "map.json", WORK / "adjudicate_topup" / "labels")
    cid = set(cands.topup_id)
    assert set(th) >= cid and set(to) <= cid and set(ta) <= cid
    assert {i for i in cid if th[i]["is_scientific"]} <= set(to), "Haiku-positive candidate without Opus label"
    c = cands.copy()
    c["split"] = np.where(c.pool == "topup_train", "train", "rare_test")
    top_all = build_rows(c, "topup_id", th, to, ta, prompt_hash, "enrichment")
    top_all["pool"] = c["pool"].values
    top_all["target_techniques"] = c["target_techniques"].values
    top_all["opus_labelled"] = top_all["opus_is_scientific"].notna()
    top_all = fix_dtypes(top_all)

    # ---- detection
    det = {s: det_all[det_all.split == s].drop(columns=["split"]).reset_index(drop=True) for s in SPLITS}
    for s in SPLITS:
        det[s]["enriched_for"] = None
    assert sum(len(d) for d in det.values()) == 3770 == len(sample)
    xlog = []

    # ---- rare_test candidates (rare list from pre-filter train counts; must be unchanged after the filter)
    counts0 = {k: int(det["train"][det["train"].is_scientific][k].sum()) for k in TECH}
    rare0 = sorted([k for k in TECH if counts0[k] < MIN_POS], key=lambda k: (counts0[k], TECH.index(k)))
    rt = top_all[(top_all.pool == "rare_test") & top_all.is_scientific & top_all.opus_labelled & top_all[rare0].any(axis=1)].copy()
    rt = rt.drop(columns=["split", "pool", "target_techniques", "opus_labelled"]).reset_index(drop=True)
    rt["source"] = "rare_test"
    rt["enriched_for"] = None

    # ---- cross-split near-duplicate filter (priority a-d)
    n_sample0 = sum(len(d) for d in det.values())
    n_log = 0
    def stage(): 
        nonlocal n_log
        k = len(xlog) - n_log
        n_log = len(xlog)
        return k
    # a. val vs test / rare_test
    det["val"] = dup_drop(det["val"], {"test": det["test"], "rare_test": rt}, "val", xlog)
    na = stage()
    # d. rare_test vs val / test (rare_test must stay separate from test)
    rt = dup_drop(rt, {"val": det["val"], "test": det["test"]}, "rare_test", xlog)
    nd = stage()
    # b. train sample vs val / test / rare_test
    det["train"] = dup_drop(det["train"], {"val": det["val"], "test": det["test"], "rare_test": rt}, "train", xlog)
    nb = stage()
    n_sample1 = sum(len(d) for d in det.values())
    assert n_sample1 == n_sample0 - sum(1 for r in xlog if r["split_it_was_in"] in SPLITS)

    # ---- modality from sample
    mod = {s: det[s][det[s].is_scientific].reset_index(drop=True) for s in SPLITS}

    # ---- enrichment
    counts = {k: int(mod["train"][k].sum()) for k in TECH}
    rare = sorted([k for k in TECH if counts[k] < MIN_POS], key=lambda k: (counts[k], TECH.index(k)))
    assert rare == rare0, f"rare technique list changed after dedup: {rare0} -> {rare}"
    pool = top_all[(top_all.pool == "topup_train") & top_all.is_scientific & top_all.opus_labelled].copy()
    pool = pool.sort_values("task_id").reset_index(drop=True)
    # c. enrichment eligible pool vs val / test / rare_test / train
    pool = dup_drop(pool, {"val": det["val"], "test": det["test"], "rare_test": rt, "train": det["train"]},
                    "enrichment_pool", xlog)
    nc = stage()
    cur = dict(counts)
    added_ids, added_for = [], {}
    print("rare techniques (rarest first):", [(k, counts[k]) for k in rare])
    for k in rare:
        need = MIN_POS - cur[k]
        if need <= 0:
            continue
        el = pool[pool[k] & ~pool.task_id.isin(added_ids)]
        order = list(el.index)
        random.Random(SEED).shuffle(order)

        def select(c, need=need):
            per_lab, sel = {}, []
            for ix in order:
                if len(sel) >= need:
                    break
                u = pool.at[ix, "unit"]
                if per_lab.get(u, 0) >= c:
                    continue
                per_lab[u] = per_lab.get(u, 0) + 1
                sel.append(ix)
            return sel, per_lab

        # largest per-lab cap c whose result satisfies: max lab share <= max(5, ceil(n_added/3))
        sel = []
        for c in range(need, 0, -1):
            sel, per_lab = select(c)
            if sel and max(per_lab.values()) <= max(5, math.ceil(len(sel) / 3)):
                break
        for ix in sel:
            added_ids.append(pool.at[ix, "task_id"])
            added_for[pool.at[ix, "task_id"]] = k
            for t in TECH:
                cur[t] += int(pool.at[ix, t])
        print(f"  {k}: added {len(sel)}, max per lab {max(per_lab.values()) if sel else 0}, now {cur[k]}")
    enr = pool[pool.task_id.isin(added_ids)].copy()
    enr["enriched_for"] = enr.task_id.map(added_for)
    enr = enr.drop(columns=["split", "pool", "target_techniques", "opus_labelled"])
    enr["source"] = "enrichment"
    mod["train"] = pd.concat([mod["train"], enr], ignore_index=True)

    # ---- zero cross-split pairs after filtering
    sets = {"train": det["train"], "val": det["val"], "test": det["test"], "rare_test": rt, "enrichment": enr}
    for x, y in [("train", "val"), ("train", "test"), ("train", "rare_test"), ("val", "test"), ("val", "rare_test"),
                 ("test", "rare_test"), ("enrichment", "val"), ("enrichment", "test"), ("enrichment", "rare_test"),
                 ("enrichment", "train")]:
        bad = near_pairs(sets[x].figure_id, sets[y].figure_id)
        assert not bad, f"cross-split near-duplicates {x} vs {y}: {bad[:3]}"
    assert sum(len(d) for d in det.values()) == 3770 - sum(1 for r in xlog if r["split_it_was_in"] in SPLITS)
    dropped = pd.DataFrame(xlog, columns=["figure_id", "paper_id", "split_it_was_in", "matched_figure_id",
                                          "matched_paper_id", "matched_split", "hamming_distance"])
    dropped.to_csv(DROPPED_CSV, index=False)
    print(f"near-duplicate drops: a(val)={na} d(rare_test)={nd} b(train)={nb} c(enrichment pool)={nc}")
    print(dropped.to_string())

    # ---- assertions
    pap = {s: set(det[s].paper_id) for s in SPLITS}
    assert not (pap["train"] & pap["val"]) and not (pap["train"] & pap["test"]) and not (pap["val"] & pap["test"]), "paper leak between splits"
    enr_p, rt_p = set(enr.paper_id), set(rt.paper_id)
    assert not (enr_p | rt_p) & (pap["train"] | pap["val"] | pap["test"]), "enrichment/rare_test paper in sampled split"
    assert not (enr_p & rt_p), "paper in both enrichment and rare_test"
    allp = pap["train"] | pap["val"] | pap["test"] | enr_p | rt_p
    assert not allp & fewshot, "few-shot paper in dataset"
    assert not allp & pilot, "pilot paper in dataset"
    for s in SPLITS:
        assert mod[s].is_scientific.all()
        m_s = mod[s][mod[s].source == "sample"]
        assert m_s.figure_id.isin(det[s].figure_id).all(), "modality row without detection row"
        assert set(m_s.paper_id) <= pap[s]
    assert (mod["train"].source == "enrichment").sum() == len(enr)
    assert rt.is_scientific.all() and rt.opus_is_scientific.notna().all()
    for d in list(det.values()) + [rt]:
        ns = d[~d.is_scientific]
        assert (ns[TECH].sum().sum() == 0) and not ns.is_mixed.any(), "non-scientific row with technique/mixed"
    for d in list(mod.values()) + [rt]:
        assert d.figure_id.is_unique, "duplicate figure_id"
    for d in list(det.values()) + list(mod.values()) + [rt]:
        miss = [p for p in d.image_path.unique() if not (ROOT / p).exists()]
        assert not miss, f"missing images: {miss[:3]}"

    # ---- write
    for s in SPLITS:
        det[s].to_parquet(DATASET / "detection" / f"{s}.parquet", index=False)
        for d in (mod,):
            d[s]["enriched_for"] = d[s]["enriched_for"] if "enriched_for" in d[s] else None
            d[s].to_parquet(DATASET / "modality" / f"{s}.parquet", index=False)
    rt.to_parquet(DATASET / "modality" / "rare_test.parquet", index=False)

    # ---- review queue
    qs = []
    for name, d in (("val", det["val"]), ("test", det["test"]), ("rare_test", rt)):
        for r in d.to_dict("records"):
            dis = bool(differs({k: r[f"haiku_{k}"] for k in ["is_scientific", "is_mixed"] + TECH},
                               {k: r[f"opus_{k}"] for k in ["is_scientific", "is_mixed"] + TECH})) \
                if r["opus_is_scientific"] is not None and not pd.isna(r["opus_is_scientific"]) else False
            conf = r["final_confidence"]
            prio = 0 if dis else (1 if (not pd.isna(conf) and conf < 0.8) else 2)
            qs.append({"figure_id": r["figure_id"], "split": name, "unit": r["unit"], "image_path": r["image_path"],
                       "caption": r["caption"],
                       "final_is_scientific": bool(r["is_scientific"]), "final_is_mixed": bool(r["is_mixed"]),
                       "final_techniques": tech_list(r), "final_confidence": conf,
                       "haiku_is_scientific": bool(r["haiku_is_scientific"]), "haiku_is_mixed": bool(r["haiku_is_mixed"]),
                       "haiku_techniques": tech_list(r, "haiku_"),
                       "opus_is_scientific": bool(r["opus_is_scientific"]), "opus_is_mixed": bool(r["opus_is_mixed"]),
                       "opus_techniques": tech_list(r, "opus_"),
                       "disagreement": dis, "label_source": r["label_source"],
                       "adjudication_rationale": r["adjudication_rationale"], "priority": prio})
    q = pd.DataFrame(qs).sort_values(["priority", "split", "figure_id"], kind="stable").reset_index(drop=True)
    q.insert(0, "rank", range(len(q)))
    q.to_parquet(DATASET / "review" / "review_queue.parquet", index=False)
    q.to_csv(DATASET / "review" / "review_queue.csv", index=False)
    print("review queue:", len(q), q.groupby(["split", "priority"]).size().to_dict())

    st = write_datasheet(DATASET)
    print(json.dumps({"per_split": st["per_split"], "enrichment_added": {k: v["added"] for k, v in st["enrichment"]["per_technique"].items()}}, indent=1))


if __name__ == "__main__":
    main()
