"""Independent verifier for datasets (does not import any builder code).

Run from repo root:  uv run python experiments/dataset/verify/verify.py
Writes machine-readable results to experiments/dataset/verify/verify_results.json
"""
import hashlib
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
DATASET = ROOT / "datasets"
W = DATASET / "work"
LAB = W / "labels"
OUT = Path(__file__).resolve().parent / "verify_results.json"

TECH = ["fluorescence_imaging", "optical_imaging", "electron_microscopy", "natural_images", "xray_imaging",
        "spectroscopic_imaging", "scanning_probe_microscopy", "magnetic_resonance_imaging", "gel_blot_imaging",
        "histology", "diffraction_patterns", "infrared_imaging", "signal_maps", "remote_sensing", "astronomy",
        "depth_imaging"]
FIELDS = ["is_scientific", "is_mixed"] + TECH
SPLITS = ["train", "val", "test"]

R = {}          # results per check
ISSUES = []     # discrepancies (free text)
RAW_WEIRD = []  # non-bool raw values in label JSON


def issue(check, msg):
    ISSUES.append(f"[{check}] {msg}")


def to_bool(v, where):
    if isinstance(v, bool):
        return v
    RAW_WEIRD.append((where, repr(v)))
    if isinstance(v, str):
        return v.strip().lower() in ("true", "1", "yes")
    return bool(v)


def read_label(p):
    d = json.loads(Path(p).read_text())
    t = d.get("techniques", {})
    out = {"is_scientific": to_bool(d["is_scientific"], str(p)), "is_mixed": to_bool(d["is_mixed"], str(p))}
    missing = [k for k in TECH if k not in t]
    extra = [k for k in t if k not in TECH]
    if missing or extra:
        RAW_WEIRD.append((str(p), f"techniques missing={missing} extra={extra}"))
    for k in TECH:
        out[k] = to_bool(t.get(k, False), str(p))
    out["evidence_quote"] = d.get("evidence_quote")
    out["confidence"] = d.get("confidence")
    out["rationale"] = d.get("rationale")
    out["_raw"] = d
    return out


def load_dir(d):
    return {p.stem: read_label(p) for p in sorted(Path(d).glob("*.json"))}


def load_mapped(mp, d):
    m = json.loads(Path(mp).read_text())
    res, missing = {}, []
    for seq, i in m.items():
        p = Path(d) / f"{seq}.json"
        if p.exists():
            if i in res:
                issue("4", f"{mp}: id {i} mapped twice")
            res[i] = read_label(p)
        else:
            missing.append(seq)
    files = {p.stem for p in Path(d).glob("*.json")}
    unmapped = files - set(m)
    return res, missing, unmapped


def differs(a, b):
    return [k for k in FIELDS if a[k] != b[k]]


def kappa(a, b):
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    po = (a == b).mean()
    pe = a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean())
    return float((po - pe) / (1 - pe)) if pe < 1 else float("nan")


def wilson(k, n, z=1.96):
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return c - h, c + h


# ----------------------------------------------------------------------------- load
det = {s: pd.read_parquet(DATASET / "detection" / f"{s}.parquet") for s in SPLITS}
mod = {s: pd.read_parquet(DATASET / "modality" / f"{s}.parquet") for s in SPLITS}
rare = pd.read_parquet(DATASET / "modality" / "rare_test.parquet")
sample = pd.read_parquet(W / "sample.parquet")
cands = pd.read_parquet(W / "topup" / "candidates.parquet")
pilot = pd.read_parquet(W / "pilot" / "pilot.parquet")
manifest = pd.read_parquet(ROOT / "data" / "corpus_manifest.parquet", columns=["figure_id", "paper_id", "unit", "phash"])
splits_json = json.loads((DATASET / "splits.json").read_text())
fewshot = json.loads((DATASET / "prompts" / "fewshot" / "papers.json").read_text())
enr = mod["train"][mod["train"].source == "enrichment"].copy()
msamp = {s: mod[s][mod[s].source == "sample"].copy() for s in SPLITS}

# ----------------------------------------------------------------------------- 1 leakage
c1 = {}
P = {f"det_{s}": set(det[s].paper_id) for s in SPLITS}
P.update({f"mod_{s}_sample": set(msamp[s].paper_id) for s in SPLITS})
P["enrichment"] = set(enr.paper_id)
P["rare_test"] = set(rare.paper_id)
pairs = {}
for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
    pairs[f"det {a}&{b}"] = len(P[f"det_{a}"] & P[f"det_{b}"])
    pairs[f"mod {a}&{b}"] = len(set(mod[a].paper_id) & set(mod[b].paper_id))
sampled = P["det_train"] | P["det_val"] | P["det_test"]
pairs["enrichment&sampled"] = len(P["enrichment"] & sampled)
pairs["rare_test&sampled"] = len(P["rare_test"] & sampled)
pairs["enrichment&rare_test"] = len(P["enrichment"] & P["rare_test"])
pairs["mod_train_all&val|test"] = len(set(mod["train"].paper_id) & (P["det_val"] | P["det_test"]))
allfiles_papers = sampled | P["enrichment"] | P["rare_test"] | set().union(*[set(mod[s].paper_id) for s in SPLITS])
fs_papers = set(fewshot["paper_ids"]) | {e["paper_id"] for e in fewshot.get("examples", [])}
pilot_papers = set(splits_json["pilot_paper_ids"]) | set(pilot.paper_id)
pairs["fewshot&any"] = len(fs_papers & allfiles_papers)
pairs["pilot&any"] = len(pilot_papers & allfiles_papers)
pairs["pilot_figs&any"] = len(set(pilot.figure_id) & set(pd.concat([*det.values(), *mod.values(), rare]).figure_id))
pairs["fewshot_figs&any"] = len({e["figure_id"] for e in fewshot.get("examples", [])} &
                                set(pd.concat([*det.values(), *mod.values(), rare]).figure_id))
# splits.json paper_split vs detection
ps = splits_json["paper_split"]
bad_ps = [(p, s, ps.get(p)) for s in SPLITS for p in P[f"det_{s}"] if ps.get(p) != s]
pairs["paper_split_json_mismatch"] = len(bad_ps)
pairs["n_fewshot_papers"] = len(fs_papers)
pairs["n_pilot_papers"] = len(pilot_papers)
c1["counts"] = pairs
c1["pass"] = all(v == 0 for k, v in pairs.items() if not k.startswith("n_"))
R["1_leakage"] = c1

# ----------------------------------------------------------------------------- 2 near-duplicates
c2 = {}
ph = dict(zip(manifest.figure_id, manifest.phash))
groups = {"train": det["train"].figure_id, "val": det["val"].figure_id, "test": det["test"].figure_id,
          "enrichment": enr.figure_id, "rare_test": rare.figure_id, "pilot": pilot.figure_id,
          "fewshot": pd.Series([e["figure_id"] for e in fewshot.get("examples", [])])}
missing_ph = {g: int(sum(ph.get(f) in (None, "") or (isinstance(ph.get(f), float)) for f in ids)) for g, ids in groups.items()}
c2["missing_phash"] = missing_ph


def bits(ids):
    ids = [f for f in ids if isinstance(ph.get(f), str) and ph.get(f)]
    arr = np.array([int(ph[f], 16) for f in ids], dtype=np.uint64)
    return ids, arr


POP = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def ham(a, b):
    x = a[:, None] ^ b[None, :]
    v = x.view(np.uint8).reshape(x.shape + (8,))
    return POP[v].sum(-1)


GB = {g: bits(ids) for g, ids in groups.items()}
cmp = [("train", "val"), ("train", "test"), ("val", "test"), ("enrichment", "val"), ("enrichment", "test"),
       ("enrichment", "rare_test"), ("rare_test", "train"), ("enrichment", "train"), ("rare_test", "val"),
       ("rare_test", "test"), ("pilot", "train"), ("pilot", "val"), ("pilot", "test"), ("pilot", "enrichment"),
       ("pilot", "rare_test"), ("fewshot", "train"), ("fewshot", "val"), ("fewshot", "test")]
dup = {}
examples = {}
for a, b in cmp:
    ia, xa = GB[a]
    ib, xb = GB[b]
    if not len(xa) or not len(xb):
        dup[f"{a}-{b}"] = 0
        continue
    d = ham(xa, xb)
    w = np.argwhere(d <= 4)
    dup[f"{a}-{b}"] = int(len(w))
    examples[f"{a}-{b}"] = [(ia[i], ib[j], int(d[i, j]), ph[ia[i]]) for i, j in w[:8]]
c2["pairs_le4"] = dup
c2["examples"] = examples
# exact phash dups within each split (informational)
within = {}
for g in ["train", "val", "test", "enrichment", "rare_test"]:
    ia, xa = GB[g]
    d = ham(xa, xa)
    iu = np.triu_indices(len(xa), 1)
    within[g] = int((d[iu] <= 4).sum())
c2["within_split_pairs_le4_info"] = within
# figure id duplication
fid = {}
for s in SPLITS:
    fid[f"det_{s}_dups"] = int(det[s].figure_id.duplicated().sum())
    fid[f"mod_{s}_dups"] = int(mod[s].figure_id.duplicated().sum())
fid["rare_dups"] = int(rare.figure_id.duplicated().sum())
alld = pd.concat([det[s].figure_id for s in SPLITS])
fid["det_cross_dups"] = int(alld.duplicated().sum())
allm = pd.concat([mod[s].figure_id for s in SPLITS] + [rare.figure_id])
fid["mod+rare_cross_dups"] = int(allm.duplicated().sum())
fid["enr_or_rare_in_det"] = int(pd.concat([enr.figure_id, rare.figure_id]).isin(alld).sum())
fid["mod_sample_not_in_det_same_split"] = int(sum((~msamp[s].figure_id.isin(det[s].figure_id)).sum() for s in SPLITS))
c2["figure_id"] = fid
core = ["train-val", "train-test", "val-test", "enrichment-val", "enrichment-test", "enrichment-rare_test", "rare_test-train"]
c2["pass"] = all(dup[k] == 0 for k in core) and all(v == 0 for v in fid.values())
R["2_near_duplicates"] = c2

# ----------------------------------------------------------------------------- 3 consistency
c3 = {}
detall = pd.concat([det[s].assign(_split=s) for s in SPLITS], ignore_index=True)
c3["det_total"] = len(detall)
sm = sample.merge(detall[["figure_id", "task_id", "_split"]], on="figure_id", how="outer", indicator=True, suffixes=("_s", "_d"))
c3["sample_only"] = int((sm._merge == "left_only").sum())
c3["det_only"] = int((sm._merge == "right_only").sum())
both = sm[sm._merge == "both"]
c3["split_mismatch"] = int((both.split != both._split).sum())
c3["task_id_mismatch"] = int((both.task_id_s != both.task_id_d).sum())
# meta columns equal to sample
metam = sample.merge(detall, on="figure_id", suffixes=("_s", "_d"))
for col in ["paper_id", "unit", "image_path", "caption"]:
    c3[f"meta_{col}_mismatch"] = int((metam[f"{col}_s"].fillna("") != metam[f"{col}_d"].fillna("")).sum())
mods = pd.concat([msamp[s].assign(_split=s) for s in SPLITS], ignore_index=True)
mm = mods.merge(detall[["figure_id", "_split", "is_scientific"] + TECH + ["is_mixed"]], on="figure_id", how="left", suffixes=("", "_d"))
c3["mod_sample_not_in_det"] = int(mm._split_d.isna().sum())
c3["mod_sample_split_mismatch"] = int((mm._split != mm._split_d).sum())
c3["mod_sample_not_scientific"] = int((~mods.is_scientific.astype(bool)).sum())
c3["mod_sample_label_diff_from_det"] = int(sum((mm[k].astype(bool) != mm[f"{k}_d"].astype(bool)).sum() for k in FIELDS))
c3["mod_sample_rows"] = len(mods)
c3["det_scientific_rows"] = int(detall.is_scientific.sum())
c3["det_sci_not_in_mod"] = int((~detall[detall.is_scientific].figure_id.isin(mods.figure_id)).sum())
nons = detall[~detall.is_scientific.astype(bool)]
c3["nonsci_with_technique"] = int(nons[TECH].any(axis=1).sum())
c3["nonsci_mixed"] = int(nons.is_mixed.astype(bool).sum())
c3["source_values"] = {f"{n}_{s}": d.source.value_counts().to_dict() for n, dd in (("det", det), ("mod", mod)) for s, d in dd.items()}
c3["source_values"]["rare"] = rare.source.value_counts().to_dict()
c3["enrichment_outside_mod_train"] = int(sum((d.source == "enrichment").sum() for d in [*det.values(), mod["val"], mod["test"], rare]))
allrows = pd.concat([*det.values(), *mod.values(), rare], ignore_index=True)
paths = set(allrows.image_path)
c3["image_paths"] = len(paths)
missing = [p for p in paths if not (ROOT / p).exists()]
c3["image_missing"] = len(missing)
c3["image_missing_examples"] = missing[:5]
h = hashlib.sha256((DATASET / "prompts" / "prompt.md").read_bytes()).hexdigest()
c3["prompt_sha256"] = h
c3["prompt_hash_values"] = allrows.prompt_hash.value_counts().to_dict()
c3["sha256_file"] = (DATASET / "prompts" / "prompt.sha256").read_text().split()[0]
# sci-with-no-technique and mixed checks
c3["pass"] = (c3["det_total"] == 3770 and len(sample) == 3770 and c3["sample_only"] == 0 and c3["det_only"] == 0
              and c3["split_mismatch"] == 0 and c3["task_id_mismatch"] == 0 and c3["mod_sample_not_in_det"] == 0
              and c3["mod_sample_split_mismatch"] == 0 and c3["mod_sample_not_scientific"] == 0
              and c3["mod_sample_rows"] == c3["det_scientific_rows"] and c3["det_sci_not_in_mod"] == 0
              and c3["nonsci_with_technique"] == 0 and c3["enrichment_outside_mod_train"] == 0
              and c3["image_missing"] == 0 and set(c3["prompt_hash_values"]) == {h} and c3["sha256_file"] == h
              and c3["mod_sample_label_diff_from_det"] == 0
              and all(c3[k] == 0 for k in c3 if k.startswith("meta_")))
R["3_consistency"] = c3

# ----------------------------------------------------------------------------- 4 provenance
c4 = {}
haiku = load_dir(LAB / "haiku")
opus_vt = load_dir(LAB / "opus")
o1, m1, u1 = load_mapped(W / "audit_p1" / "map.json", LAB / "opus_train_p1")
o2, m2, u2 = load_mapped(W / "audit_p2" / "map.json", LAB / "opus_train_p2")
adj_vt, ma, ua = load_mapped(W / "adjudicate" / "map.json", W / "adjudicate" / "labels")
adj_tr, mb, ub = load_mapped(W / "adjudicate_train" / "map.json", W / "adjudicate_train" / "labels")
c4["missing_or_unmapped_files"] = {"audit_p1": [len(m1), len(u1)], "audit_p2": [len(m2), len(u2)],
                                   "adjudicate": [len(ma), len(ua)], "adjudicate_train": [len(mb), len(ub)]}
ov = set(o1) & set(o2)
c4["opus_train_p1_p2_overlap"] = len(ov)
opus = {**opus_vt}
c4["opus_train_overlap_valtest_opus"] = len((set(o1) | set(o2)) & set(opus_vt))
opus.update(o1)
opus.update(o2)
adj = {**adj_vt}
c4["adj_overlap"] = len(set(adj_vt) & set(adj_tr))
adj.update(adj_tr)
tid_split = dict(zip(sample.task_id, sample.split))
# task_id inside json vs filename (haiku, opus val/test)
c4["haiku_taskid_field_mismatch"] = sum(1 for k, v in haiku.items() if v["_raw"].get("task_id") not in (None, k))
c4["opus_vt_taskid_field_mismatch"] = sum(1 for k, v in opus_vt.items() if v["_raw"].get("task_id") not in (None, k))
c4["haiku_files"] = len(haiku)
c4["haiku_missing_for_sample"] = len(set(sample.task_id) - set(haiku))
c4["opus_vt_files"] = len(opus_vt)
vt_ids = {t for t, s in tid_split.items() if s != "train"}
c4["valtest_without_opus"] = len(vt_ids - set(opus_vt))
c4["opus_vt_on_train_ids"] = len(set(opus_vt) - vt_ids)
c4["opus_train_on_nontrain"] = len((set(o1) | set(o2)) - {t for t, s in tid_split.items() if s == "train"})
# audit lists
aud_pos, aud_neg = set(), set()
for f in ("train_audit_part1.json", "train_audit_part2.json"):
    a = json.loads((W / f).read_text())
    aud_pos |= set(a["haiku_pos"])
    aud_neg |= set(a["neg_sample"])
train_ids = {t for t, s in tid_split.items() if s == "train"}
haiku_pos_train = {t for t in train_ids if haiku[t]["is_scientific"]}
c4["haiku_pos_train"] = len(haiku_pos_train)
c4["audit_pos_listed"] = len(aud_pos)
c4["audit_pos_eq_haiku_pos"] = aud_pos == haiku_pos_train
c4["audit_neg_listed"] = len(aud_neg)
c4["audit_neg_are_haiku_neg"] = all(not haiku[t]["is_scientific"] for t in aud_neg)
c4["opus_train_ids_eq_audit_lists"] = (set(o1) | set(o2)) == (aud_pos | aud_neg)
c4["haiku_pos_train_without_opus"] = len(haiku_pos_train - set(opus))
# disagreements
disag = {t for t in opus if differs(haiku[t], opus[t])}
c4["sample_opus_labelled"] = len(opus)
c4["sample_disagreements"] = len(disag)
c4["sample_disag_without_adj"] = sorted(disag - set(adj))
c4["sample_adj_without_disag"] = sorted(set(adj) - disag)
c4["sample_adj_without_opus"] = sorted(set(adj) - set(opus))


def final_for(t, H, O, A):
    if t in A:
        return A[t], "opus_adjudicated"
    if t in O:
        return O[t], "haiku_opus_agree"
    return H[t], "haiku_only"


def compare(df, idcol, H, O, A, tag, idmap=None):
    mism = Counter()
    ex = []
    srcbad = 0
    for r in df.to_dict("records"):
        t = r[idcol] if idmap is None else idmap[r["figure_id"]]
        f, src = final_for(t, H, O, A)
        for k in FIELDS:
            if bool(r[k]) != f[k]:
                mism[k] += 1
                if len(ex) < 10:
                    ex.append((tag, r["figure_id"], t, k, f[k], r[k]))
        if r["label_source"] != src:
            srcbad += 1
            if len(ex) < 10:
                ex.append((tag, r["figure_id"], t, "label_source", src, r["label_source"]))
        # haiku/opus columns faithful?
        for pre, L in (("haiku", H.get(t)), ("opus", O.get(t))):
            for k in FIELDS:
                v = r[f"{pre}_{k}"]
                if L is None:
                    if v is not None and not (isinstance(v, float) and np.isnan(v)):
                        mism[f"{pre}_{k}(should be null)"] += 1
                elif v is None or bool(v) != L[k]:
                    mism[f"{pre}_{k}"] += 1
    return dict(mism), srcbad, ex


tot_mism = {}
src_bad = 0
exs = []
for s in SPLITS:
    mi, sb, ex = compare(det[s], "task_id", haiku, opus, adj, f"det_{s}")
    tot_mism[f"det_{s}"] = mi
    src_bad += sb
    exs += ex
    mi, sb, ex = compare(msamp[s], "task_id", haiku, opus, adj, f"mod_{s}_sample")
    tot_mism[f"mod_{s}_sample"] = mi
    src_bad += sb
    exs += ex
# topup
th = load_dir(LAB / "haiku_topup")
to, m3, u3 = load_mapped(W / "topup_audit" / "map.json", LAB / "opus_topup")
ta, m4, u4 = load_mapped(W / "adjudicate_topup" / "map.json", W / "adjudicate_topup" / "labels")
c4["missing_or_unmapped_files"]["topup_audit"] = [len(m3), len(u3)]
c4["missing_or_unmapped_files"]["adjudicate_topup"] = [len(m4), len(u4)]
cid = set(cands.topup_id)
c4["topup_haiku_missing"] = len(cid - set(th))
c4["topup_haiku_pos"] = sum(th[i]["is_scientific"] for i in cid)
c4["topup_haiku_pos_without_opus"] = len({i for i in cid if th[i]["is_scientific"]} - set(to))
c4["topup_opus_on_haiku_neg"] = len({i for i in to if not th[i]["is_scientific"]})
tdis = {i for i in to if differs(th[i], to[i])}
c4["topup_disagreements"] = len(tdis)
c4["topup_disag_without_adj"] = sorted(tdis - set(ta))
c4["topup_adj_without_disag"] = sorted(set(ta) - tdis)
fid2top = dict(zip(cands.figure_id, cands.topup_id))
c4["enr_rare_task_id_eq_topup_id"] = bool(all(enr.task_id.values == enr.figure_id.map(fid2top).values) and
                                          all(rare.task_id.values == rare.figure_id.map(fid2top).values))
c4["enr_rare_not_in_candidates"] = int((~pd.concat([enr.figure_id, rare.figure_id]).isin(fid2top)).sum())
for name, d in (("enrichment", enr), ("rare_test", rare)):
    mi, sb, ex = compare(d, "task_id", th, to, ta, name, idmap=fid2top)
    tot_mism[name] = mi
    src_bad += sb
    exs += ex
c4["final_label_mismatches"] = tot_mism
c4["label_source_mismatches"] = src_bad
c4["mismatch_examples"] = exs
c4["raw_nonbool_values"] = RAW_WEIRD[:20]
c4["raw_nonbool_count"] = len(RAW_WEIRD)
c4["label_source_values"] = allrows.label_source.value_counts().to_dict()
# a final-label-level mismatch check, only on FIELDS
n_final_mism = sum(v for d in tot_mism.values() for k, v in d.items())
c4["pass"] = (n_final_mism == 0 and src_bad == 0 and not c4["sample_disag_without_adj"] and not c4["topup_disag_without_adj"]
              and c4["valtest_without_opus"] == 0 and c4["haiku_missing_for_sample"] == 0
              and c4["topup_haiku_pos_without_opus"] == 0 and c4["audit_pos_eq_haiku_pos"]
              and c4["opus_train_ids_eq_audit_lists"] and not c4["sample_adj_without_opus"]
              and all(a == 0 and b == 0 for a, b in c4["missing_or_unmapped_files"].values()))
R["4_provenance"] = c4

# ----------------------------------------------------------------------------- 5 sampling
c5 = {}
sp = sample.drop_duplicates("paper_id")
ppl = sp.groupby("unit").paper_id.nunique()
c5["labs"] = int(ppl.size)
c5["max_papers_per_lab"] = int(ppl.max())
c5["labs_over_15"] = ppl[ppl > 15].to_dict()
c5["papers_total"] = int(sp.shape[0])
lab_splits = sample.groupby("unit").apply(lambda g: g.drop_duplicates("paper_id").split.value_counts().to_dict(), include_groups=False)
bad = {u: v for u, v in lab_splits.items() if ppl[u] >= 3 and len(v) < 3}
c5["labs_ge3_papers"] = int((ppl >= 3).sum())
c5["labs_ge3_missing_a_split"] = bad
c5["labs_lt3_papers"] = ppl[ppl < 3].to_dict()
n = len(sample)
c5["fig_share"] = {s: [int((sample.split == s).sum()), round((sample.split == s).mean() * 100, 2)] for s in SPLITS}
c5["paper_share"] = {s: [int((sp.split == s).sum()), round((sp.split == s).mean() * 100, 2)] for s in SPLITS}
# lab sampling: are labs with >15 papers in corpus capped exactly at 15?
corp_ppl = manifest.drop_duplicates("paper_id").groupby("unit").paper_id.nunique()
c5["corpus_labs"] = int(corp_ppl.size)
under = {u: (int(ppl.get(u, 0)), int(corp_ppl[u])) for u in corp_ppl.index if ppl.get(u, 0) < min(15, corp_ppl[u])}
c5["labs_sampled_below_min(15,corpus)_info"] = under
c5["pass"] = c5["max_papers_per_lab"] <= 15 and not bad and c5["labs"] == 38
R["5_sampling"] = c5

# ----------------------------------------------------------------------------- 6 enrichment
c6 = {}
train_s = msamp["train"]
before = {k: int(train_s[k].sum()) for k in TECH}
after = {k: int(mod["train"][k].sum()) for k in TECH}
rare_t = [k for k in TECH if before[k] < 40]
c6["rare_techniques"] = rare_t
c6["enriched_for_values"] = enr.enriched_for.value_counts(dropna=False).to_dict()
c6["enriched_for_null"] = int(enr.enriched_for.isna().sum())
tab = {}
cap_viol = {}
for k in TECH:
    a = enr[enr.enriched_for == k]
    cap = max(5, math.ceil(len(a) / 3)) if len(a) else 0
    labs = a.unit.value_counts().to_dict()
    tab[k] = {"before": before[k], "added_for": len(a), "added_with_flag": int(enr[k].sum()), "after": after[k],
              "labs": labs, "cap": cap, "flag_true_on_its_rows": bool(a[k].all()) if len(a) else None}
    if len(a) and max(labs.values()) > cap:
        cap_viol[k] = (labs, cap)
c6["table"] = tab
c6["cap_violations"] = cap_viol
c6["enriched_for_nonrare"] = sorted(set(enr.enriched_for.dropna()) - set(rare_t))
c6["enriched_flag_false"] = [k for k in tab if tab[k]["flag_true_on_its_rows"] is False]
# opus checked
c6["enr_without_opus"] = int(sum(fid2top[f] not in to for f in enr.figure_id))
c6["enr_opus_col_null"] = int(enr.opus_is_scientific.isna().sum())
c6["rare_without_opus"] = int(sum(fid2top[f] not in to for f in rare.figure_id))
c6["enr_pool_wrong"] = int((enr.figure_id.map(dict(zip(cands.figure_id, cands.pool))) != "topup_train").sum())
c6["rare_pool_wrong"] = int((rare.figure_id.map(dict(zip(cands.figure_id, cands.pool))) != "rare_test").sum())
c6["rare_without_rare_tech"] = int((~rare[rare_t].any(axis=1)).sum())
c6["rare_not_scientific"] = int((~rare.is_scientific.astype(bool)).sum())
# eligible but unused while technique still < 40 (greedy completeness, informational)
elig = {}
used = set(enr.figure_id)
top_final = {}
for i in cid:
    f, _ = final_for(i, th, to, ta)
    top_final[i] = f
pool_tt = cands[cands.pool == "topup_train"]
for k in rare_t:
    e = [r.figure_id for r in pool_tt.itertuples() if r.topup_id in to and top_final[r.topup_id]["is_scientific"]
         and top_final[r.topup_id][k] and r.figure_id not in used]
    elig[k] = len(e)
c6["eligible_unused_topup_train_info"] = elig
# rare_test eligible not included?
rt_elig = [r.figure_id for r in cands[cands.pool == "rare_test"].itertuples() if r.topup_id in to
           and top_final[r.topup_id]["is_scientific"] and any(top_final[r.topup_id][k] for k in rare_t)]
c6["rare_eligible"] = len(rt_elig)
c6["rare_eligible_missing"] = len(set(rt_elig) - set(rare.figure_id))
c6["rare_extra"] = len(set(rare.figure_id) - set(rt_elig))
c6["pass"] = (not cap_viol and c6["enr_without_opus"] == 0 and c6["enriched_for_null"] == 0 and not c6["enriched_for_nonrare"]
              and not c6["enriched_flag_false"] and c6["rare_without_opus"] == 0 and c6["enr_pool_wrong"] == 0
              and c6["rare_pool_wrong"] == 0)
R["6_enrichment"] = c6

# ----------------------------------------------------------------------------- 7 datasheet
c7 = {"mismatches": []}
ds = (DATASET / "DATASHEET.md").read_text()


def tables_after(heading):
    """return list of row lists for first markdown table after heading."""
    i = ds.index(heading)
    lines = ds[i:].splitlines()[1:]
    rows, started = [], False
    for ln in lines:
        if ln.startswith("|"):
            started = True
            cells = [c.strip() for c in ln.strip().strip("|").split("|")]
            if set("".join(cells)) <= set("-: "):
                continue
            rows.append(cells)
        elif started:
            break
    return rows


def chk(where, expected, found):
    if str(expected) != str(found):
        c7["mismatches"].append(f"{where}: expected {expected}, datasheet {found}")


def pct(a, b):
    return f"{100 * a / b:.1f}%"


# section 3
sec3 = {r[0]: r for r in tables_after("## 3. Figures per split")[1:]}
groups3 = {"train": det["train"], "val": det["val"], "test": det["test"],
           "enrichment (modality train only)": enr, "rare_test": rare}
for name, d in groups3.items():
    row = sec3.get(name)
    if row is None:
        c7["mismatches"].append(f"sec3 row {name} missing")
        continue
    exp = [len(d), d.paper_id.nunique(), d.unit.nunique(), int(d.is_scientific.sum()), pct(d.is_scientific.sum(), len(d)),
           int(d.is_mixed.sum())]
    for j, (e, f) in enumerate(zip(exp, row[1:])):
        chk(f"sec3 {name} col{j + 1}", e, f)
# section 4
sec4 = {r[0]: r for r in tables_after("## 4. Positives per technique")[1:]}
sets4 = [msamp["train"], mod["train"], mod["val"], mod["test"], rare]
for k in TECH:
    for j, d in enumerate(sets4):
        chk(f"sec4 {k} col{j + 1}", int(d[k].sum()), sec4[k][j + 1])
for j, d in enumerate(sets4):
    chk(f"sec4 none-of-16 col{j + 1}", int((d.is_scientific & ~d[TECH].any(axis=1)).sum()),
        sec4["scientific with none of the 16"][j + 1])
    chk(f"sec4 total col{j + 1}", int(d.is_scientific.sum()), sec4["**total scientific figures**"][j + 1].strip("*"))
# section 5 from RAW JSON
agree = {}
for s in ["val", "test"]:
    ids = list(det[s].task_id)
    hs = np.array([haiku[t]["is_scientific"] for t in ids])
    os_ = np.array([opus[t]["is_scientific"] for t in ids])
    k = kappa(hs, os_)
    cnt = (int((hs & os_).sum()), int((hs & ~os_).sum()), int((~hs & os_).sum()), int((~hs & ~os_).sum()))
    agree[s] = {"n": len(ids), "kappa": round(k, 3), "conf": cnt, "tech": {}}
    m = re.search(rf"### {s} \(n=(\d+)\)\s+is_scientific: both positive (\d+), Haiku only (\d+), Opus only (\d+), both negative (\d+)\. Cohen's kappa = ([0-9]+\.[0-9]+)", ds)
    if not m:
        c7["mismatches"].append(f"sec5 {s} header not parseable")
    else:
        chk(f"sec5 {s} n", len(ids), m.group(1))
        for nm, e, f in zip(["both+", "haiku only", "opus only", "both-"], cnt, m.groups()[1:5]):
            chk(f"sec5 {s} is_sci {nm}", e, f)
        chk(f"sec5 {s} kappa", f"{k:.3f}", m.group(6))
    tt = {r[0]: r for r in tables_after(f"### {s} (n=")[1:]}
    for t in TECH:
        hv = np.array([haiku[i][t] for i in ids])
        ov_ = np.array([opus[i][t] for i in ids])
        b, ho, oo = int((hv & ov_).sum()), int((hv & ~ov_).sum()), int((~hv & ov_).sum())
        f1 = "n/a" if (2 * b + ho + oo) == 0 else f"{2 * b / (2 * b + ho + oo):.3f}"
        agree[s]["tech"][t] = (b, ho, oo, f1)
        for nm, e, f in zip(["both", "haiku only", "opus only", "F1"], (b, ho, oo, f1), tt[t][1:]):
            chk(f"sec5 {s} {t} {nm}", e, f)
c7["agreement"] = agree
# section 6 train noise (raw json)
tr_ids = list(det["train"].task_id)
fin = {t: final_for(t, haiku, opus, adj)[0] for t in tr_ids}
hp = [t for t in tr_ids if haiku[t]["is_scientific"]]
hp_checked = [t for t in hp if t in opus]
rej = sum(not opus[t]["is_scientific"] for t in hp_checked)
hn = [t for t in tr_ids if not haiku[t]["is_scientific"]]
hn_checked = [t for t in hn if t in opus]
op_pos = sum(opus[t]["is_scientific"] for t in hn_checked)
fin_pos = sum(fin[t]["is_scientific"] for t in hn_checked)
unchecked = len(hn) - len(hn_checked)
lo, hi = wilson(fin_pos, len(hn_checked))
adj_train_n = sum(t in adj for t in tr_ids)
up = sum(fin[t]["is_scientific"] and not haiku[t]["is_scientific"] for t in tr_ids)
down = sum(not fin[t]["is_scientific"] and haiku[t]["is_scientific"] for t in tr_ids)
noise = dict(haiku_pos=len(hp), checked=len(hp_checked), rejected=rej, haiku_neg=len(hn), neg_checked=len(hn_checked),
             opus_pos_in_neg=op_pos, final_pos_in_neg=fin_pos, unchecked=unchecked,
             extrap_final=unchecked * fin_pos / len(hn_checked), extrap_opus=unchecked * op_pos / len(hn_checked),
             wilson=(unchecked * lo, unchecked * hi), adj_train=adj_train_n, final_differs=up + down, up=up, down=down,
             opus_rejected_final_pos=sum(1 for t in hp_checked if not opus[t]["is_scientific"] and fin[t]["is_scientific"]))
c7["train_noise"] = noise
m = re.search(r"Haiku called (\d+) train figures scientific; (\d+) were checked by blind Opus, which rejected (\d+)\.", ds)
for e, f, nm in zip((len(hp), len(hp_checked), rej), m.groups(), ["haiku pos", "checked", "rejected"]):
    chk(f"sec6 {nm}", e, f)
m = re.search(r"Of (\d+) Haiku negatives, a random sample of (\d+) was checked by Opus\. Opus called (\d+) scientific \((\d+) after adjudication\)", ds)
for e, f, nm in zip((len(hn), len(hn_checked), op_pos, fin_pos), m.groups(), ["haiku neg", "neg checked", "opus pos", "final pos"]):
    chk(f"sec6 {nm}", e, f)
m = re.search(r"Extrapolated to the (\d+) unchecked negatives: about (\d+) missed scientific figures using final labels \(95% Wilson interval (\d+) to (\d+)\); (\d+) using Opus-only", ds)
exp = (unchecked, noise["extrap_final"], noise["wilson"][0], noise["wilson"][1], noise["extrap_opus"])
for e, f, nm in zip(exp, m.groups(), ["unchecked", "extrap final", "wilson lo", "wilson hi", "extrap opus"]):
    if nm == "unchecked":
        chk(f"sec6 {nm}", e, f)
    elif abs(e - float(f)) >= 1.0:  # allow rounding/truncation
        c7["mismatches"].append(f"sec6 {nm}: expected {e:.2f}, datasheet {f}")
m = re.search(r"Adjudication was run on (\d+) train figures\. Final `is_scientific` differs from Haiku for (\d+) train figures \((\d+) became scientific, (\d+) became non-scientific\)", ds)
for e, f, nm in zip((adj_train_n, up + down, up, down), m.groups(), ["adj train", "differs", "up", "down"]):
    chk(f"sec6 {nm}", e, f)
# section 7
sec7 = {r[0]: r for r in tables_after("## 7. Label source per split")[1:]}
for name, d in [("train", det["train"]), ("val", det["val"]), ("test", det["test"]), ("rare_test", rare), ("enrichment", enr)]:
    vc = d.label_source.value_counts()
    for j, col in enumerate(["opus_adjudicated", "haiku_opus_agree", "haiku_only", "human"]):
        chk(f"sec7 {name} {col}", int(vc.get(col, 0)), sec7[name][j + 1])
m = re.search(r"Human-reviewed figures so far: val (\d+), test (\d+), rare_test (\d+)", ds)
for e, f, nm in zip([int(det["val"].human_is_scientific.notna().sum()), int(det["test"].human_is_scientific.notna().sum()),
                     int(rare.human_is_scientific.notna().sum())], m.groups(), ["val", "test", "rare"]):
    chk(f"sec7 human {nm}", e, f)
# section 8
sec8 = {r[0]: r for r in tables_after("## 8. Rare-technique enrichment")[1:]}
for k in TECH:
    row = sec8[k]
    t = tab[k]
    chk(f"sec8 {k} before", t["before"], row[1])
    chk(f"sec8 {k} added", t["added_for"], row[2])
    chk(f"sec8 {k} after", t["after"], row[3])
    chk(f"sec8 {k} rare", "yes" if k in rare_t else "no", row[4])
    labs_ds = dict(x.split(":") for x in row[5].split(", ")) if row[5] else {}
    labs_ds = {a: int(b) for a, b in labs_ds.items()}
    if labs_ds != t["labs"]:
        c7["mismatches"].append(f"sec8 {k} labs: expected {t['labs']}, datasheet {labs_ds}")
m = re.search(r"Total figures added: (\d+) from (\d+) labs", ds)
chk("sec8 total added", len(enr), m.group(1))
chk("sec8 labs", enr.unit.nunique(), m.group(2))
below40 = [k for k in TECH if after[k] < 40]
below15 = [k for k in TECH if after[k] < 15]
m = re.search(r"Still below 40 after enrichment: ([^\n]+)\.", ds)
chk("sec8 still below 40", ", ".join(below40), m.group(1))
m = re.search(r"Below 15 \(not enough data to train or evaluate reliably\): ([^\n]+)\.", ds)
chk("sec8 below 15 (train after)", ", ".join(below15), m.group(1))
# section 2
m = re.search(r"Frozen labelling prompt hash \(SHA-256 of `prompt.md`\): `([0-9a-f]+)`", ds)
chk("sec2 prompt hash", h, m.group(1))
m = re.search(r"up to (\d+) papers per lab, (\d+) labs", ds)
chk("sec2 max per lab", c5["max_papers_per_lab"], m.group(1))
chk("sec2 labs", c5["labs"], m.group(2))
m = re.search(r"cross-split: (\d+)\)", ds)
chk("sec2 cross-split dedup (my phash<=4 count train/val/test)", dup["train-val"] + dup["train-test"] + dup["val-test"], m.group(1))
# pilot
ph1 = load_dir(W / "pilot" / "labels" / "haiku_r1")
po1 = load_dir(W / "pilot" / "labels" / "opus_r1")
common = sorted(set(ph1) & set(po1))
hk = [ph1[i]["is_scientific"] for i in common]
ok = [po1[i]["is_scientific"] for i in common]
pd_ = sum(bool(differs(ph1[i], po1[i])) for i in common)
c7["pilot"] = dict(n=len(common), haiku_files=len(ph1), opus_files=len(po1), kappa=kappa(hk, ok), disagreements=pd_,
                   pilot_rows=len(pilot))
m = re.search(r"Pilot: (\d+) figures, Haiku vs blind Opus kappa = ([0-9.]+), (\d+) disagreements", ds)
chk("sec2 pilot n", len(common), m.group(1))
chk("sec2 pilot kappa", f"{kappa(hk, ok):.3f}", m.group(2))
chk("sec2 pilot disagreements", pd_, m.group(3))
# datasheet_stats.json vs DATASHEET (just presence)
c7["pass"] = not c7["mismatches"]
R["7_datasheet"] = c7

# ----------------------------------------------------------------------------- 10 review queue
c10 = {}
rq = pd.read_parquet(DATASET / "review" / "review_queue.parquet")
need = pd.concat([det["val"][["figure_id"]].assign(split="val"), det["test"][["figure_id"]].assign(split="test"),
                  rare[["figure_id"]].assign(split="rare_test")])
c10["rows"] = len(rq)
c10["needed"] = len(need)
c10["dup_figure_ids"] = int(rq.figure_id.duplicated().sum())
mm = need.merge(rq[["figure_id", "split"]], on="figure_id", how="outer", indicator=True, suffixes=("", "_q"))
c10["missing"] = int((mm._merge == "left_only").sum())
c10["extra"] = int((mm._merge == "right_only").sum())
c10["split_mismatch"] = int(((mm._merge == "both") & (mm.split != mm.split_q)).sum())
csvp = DATASET / "review" / "review_queue.csv"
if csvp.exists():
    cq = pd.read_csv(csvp)
    c10["csv_rows"] = len(cq)
    c10["csv_same_ids"] = set(cq.figure_id) == set(rq.figure_id)
c10["pass_queue"] = c10["dup_figure_ids"] == 0 and c10["missing"] == 0 and c10["extra"] == 0 and c10["split_mismatch"] == 0
R["10_review_queue"] = c10

# ----------------------------------------------------------------------------- 8/9 sample draws for manual checks
rng = np.random.default_rng(2026)
vt = pd.concat([det["val"], det["test"]])
pick = vt.iloc[rng.choice(len(vt), 40, replace=False)]
blind = []
for r in pick.itertuples():
    hl, ol = haiku[r.task_id], opus[r.task_id]
    blind.append({"task_id": r.task_id, "figure_id": r.figure_id, "h_q": hl["evidence_quote"], "o_q": ol["evidence_quote"],
                  "h_conf": hl["confidence"], "o_conf": ol["confidence"], "diff": differs(hl, ol),
                  "o_raw_keys": sorted(ol["_raw"].keys()), "h_raw_keys": sorted(hl["_raw"].keys())})
R["8_blind_sample"] = blind
# global blindness stats
same_q = sum(1 for t in vt.task_id if (haiku[t]["evidence_quote"] or "").strip() == (opus[t]["evidence_quote"] or "").strip())
vis_same = sum(1 for t in vt.task_id if (haiku[t]["evidence_quote"] or "").startswith("visual") and
               (haiku[t]["evidence_quote"] or "").strip() == (opus[t]["evidence_quote"] or "").strip())
same_conf = sum(1 for t in vt.task_id if haiku[t]["confidence"] == opus[t]["confidence"])
R["8_blind_stats"] = {"n": len(vt), "identical_quote": same_q, "identical_visual_quote": vis_same, "identical_conf": same_conf,
                      "opus_mentions_haiku": sum(1 for t in vt.task_id if re.search(r"haiku|labeller a|other label|previous label",
                                                                                   json.dumps(opus[t]["_raw"]), re.I))}
adjvt = vt[vt.label_source == "opus_adjudicated"]
p9a = adjvt.iloc[rng.choice(len(adjvt), 5, replace=False)]
rarest = sorted(rare_t, key=lambda k: before[k])
p9b = []
for k in rarest:
    e = enr[enr.enriched_for == k]
    if len(e):
        p9b.append(e.iloc[int(rng.integers(len(e)))])
    if len(p9b) == 5:
        break
p9b = pd.DataFrame(p9b)
hn_tr = det["train"][~det["train"].haiku_is_scientific.astype(bool)]
p9c = hn_tr.iloc[rng.choice(len(hn_tr), 5, replace=False)]
spot = []
for tag, d in (("adjudicated_valtest", p9a), ("enrichment_rarest", p9b), ("train_haiku_neg", p9c)):
    for r in d.to_dict("records"):
        spot.append({"group": tag, "figure_id": r["figure_id"], "image_path": r["image_path"], "caption": (r["caption"] or "")[:400],
                     "final": {k: r[k] for k in FIELDS if r[k]}, "label_source": r["label_source"],
                     "haiku": {k: r[f"haiku_{k}"] for k in FIELDS if r[f"haiku_{k}"]},
                     "opus": {k: r[f"opus_{k}"] for k in FIELDS if r[f"opus_{k}"] is not None and r[f"opus_{k}"]},
                     "enriched_for": r.get("enriched_for"), "rationale": r.get("adjudication_rationale")})
R["9_spot"] = spot

R["issues"] = ISSUES
OUT.write_text(json.dumps(R, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
for k, v in R.items():
    if isinstance(v, dict) and "pass" in v:
        print(k, "PASS" if v["pass"] else "FAIL")
print("issues:", ISSUES)


# ----------------------------------------------------------------------------- 2b extra: same-title papers across groups, looser phash
tm = pd.read_parquet(ROOT / "data" / "corpus_manifest.parquet", columns=["paper_id", "title"]).drop_duplicates("paper_id")
norm = lambda s: re.sub(r"[^a-z0-9]+", "", str(s).lower())
ptitle = dict(zip(tm.paper_id, tm.title.map(norm)))
grp_p = {"train": set(det["train"].paper_id), "val": set(det["val"].paper_id), "test": set(det["test"].paper_id),
         "enrichment": set(enr.paper_id), "rare_test": set(rare.paper_id), "pilot": pilot_papers}
gn = list(grp_p)
same_title = {}
for i in range(len(gn)):
    for j in range(i + 1, len(gn)):
        ta_ = defaultdict(set)
        for p in grp_p[gn[i]]:
            ta_[ptitle.get(p)].add(p)
        hits = [(sorted(ta_[ptitle[p]]), p, ptitle[p][:60]) for p in grp_p[gn[j]] if ptitle.get(p) in ta_ and len(ptitle.get(p, "")) > 15]
        if hits:
            same_title[f"{gn[i]}-{gn[j]}"] = hits
loose = {}
for a, b in [("train", "val"), ("train", "test"), ("val", "test"), ("enrichment", "val"), ("enrichment", "test"),
             ("enrichment", "rare_test"), ("rare_test", "train")]:
    ia, xa = GB[a]
    ib, xb = GB[b]
    d = ham(xa, xb)
    loose[f"{a}-{b}"] = {t: int((d <= t).sum()) for t in (6, 8, 10)}
    loose[f"{a}-{b}"]["ex<=8"] = [(ia[i], ib[j], int(d[i, j])) for i, j in np.argwhere(d <= 8)[:6]]
R["2b_extra"] = {"same_normalized_title": same_title, "phash_loose": loose}
OUT.write_text(json.dumps(R, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
print(json.dumps(R["2b_extra"], indent=0, default=str)[:5000])
print(R["7_datasheet"]["mismatches"])


# ----------------------------------------------------------------------------- 2c extra: near-identical caption body across groups
def cap_key(c):
    c = re.sub(r"^\s*(fig(ure)?\.?|chapter)\s*[\dsa-z.]*\s*[:.|\-]*\s*", "", str(c or "").lower())
    k = re.sub(r"[^a-z]+", "", c)
    return k[:120] if len(k) >= 60 else None


cgroups = {"train": det["train"], "val": det["val"], "test": det["test"], "enrichment": enr, "rare_test": rare}
ck = {g: defaultdict(list) for g in cgroups}
for g, d in cgroups.items():
    for r in d.itertuples():
        k = cap_key(r.caption)
        if k:
            ck[g][k].append((r.figure_id, bool(r.is_scientific)))
cap_dups = {}
for a, b in [("train", "val"), ("train", "test"), ("val", "test"), ("enrichment", "val"), ("enrichment", "test"),
             ("enrichment", "rare_test"), ("rare_test", "train")]:
    hits = [(ck[a][k], ck[b][k]) for k in ck[a] if k in ck[b]]
    cap_dups[f"{a}-{b}"] = {"n": len(hits), "scientific_pairs": sum(any(s for _, s in x + y) for x, y in hits), "ex": hits[:8]}
R["2c_caption_dups"] = cap_dups
OUT.write_text(json.dumps(R, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
print(json.dumps(cap_dups, indent=0, default=str)[:6000])
