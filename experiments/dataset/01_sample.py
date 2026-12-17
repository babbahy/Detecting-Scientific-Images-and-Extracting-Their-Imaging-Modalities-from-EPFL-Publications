"""Sample, dedupe, split, and write task files for datasets. Assigns no labels."""
import json, random
from pathlib import Path
import numpy as np, pandas as pd

SEED = 42
rng = np.random.default_rng(SEED); random.seed(SEED)
OUT = Path("datasets"); W = OUT / "work"
TARGET = {"train": .70, "val": .15, "test": .15}

m = pd.read_parquet("data/corpus_manifest.parquet")
m = m.drop(columns=["split"])
papers = m.drop_duplicates("paper_id")[["paper_id", "unit", "year"]]

# 1. sample
sampled = []
for lab, g in papers.groupby("unit"):
    g = g.sort_values(["year", "paper_id"])
    if len(g) <= 15:
        sampled += g.paper_id.tolist(); continue
    for b in np.array_split(np.arange(len(g)), 15):
        sampled.append(g.paper_id.iloc[rng.choice(b)])
S = m[m.paper_id.isin(sampled)].copy().reset_index(drop=True)
n_papers = S.paper_id.nunique()
n_before = len(S)

# hamming helpers
def hv(s): return int(s, 16) if isinstance(s, str) else None
POP = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
def ham_matrix(a, b):
    x = np.bitwise_xor(a[:, None], b[None, :])
    return POP[x.view(np.uint8).reshape(x.shape + (8,))].sum(-1)
def hashes(df):
    return np.array([hv(s) or 0 for s in df.phash], dtype=np.uint64)

# 2. dedupe within sample (greedy, keep first)
H = hashes(S); valid = S.phash.notna().values
D = ham_matrix(H, H)
drop = np.zeros(len(S), bool)
for i in range(len(S)):
    if drop[i] or not valid[i]: continue
    dup = np.where((D[i] <= 4) & valid)[0]
    drop[dup[dup > i]] = True
n_dedup = int(drop.sum())
S = S[~drop].reset_index(drop=True)

# 3. split by paper
fig_n = S.groupby("paper_id").size()
pl = S.drop_duplicates("paper_id").set_index("paper_id")["unit"]
split = {}
free = []
for lab, g in pl.groupby(pl):
    ids = list(g.index); rng.shuffle(ids)
    if len(ids) < 3:
        for p in ids: split[p] = "train"
        continue
    split[ids[0]] = "val"; split[ids[1]] = "test"; split[ids[2]] = "train"
    free += ids[3:]
locked = set(split)
rng.shuffle(free)
tot = fig_n.sum()
cnt = {k: sum(fig_n[p] for p in split if split[p] == k) for k in TARGET}
for p in sorted(free, key=lambda p: -fig_n[p]):
    k = max(TARGET, key=lambda k: TARGET[k] * tot - cnt[k])
    split[p] = k; cnt[k] += fig_n[p]
# hill-climb: swap/move free papers to reduce deviation
def dev(c): return sum(abs(c[k] / tot - TARGET[k]) for k in TARGET)
improved = True
while improved:
    improved = False
    for p in free:
        for k in TARGET:
            if k == split[p]: continue
            c = dict(cnt); c[split[p]] -= fig_n[p]; c[k] += fig_n[p]
            if dev(c) < dev(cnt) - 1e-12:
                split[p] = k; cnt = c; improved = True
S["split"] = S.paper_id.map(split)

# drop cross-split near-dups from val/test
H = hashes(S); valid = S.phash.notna().values
D = ham_matrix(H, H)
sp = S.split.values
drop = np.zeros(len(S), bool)
for i in np.where(np.isin(sp, ["val", "test"]) & valid)[0]:
    if ((D[i] <= 4) & valid & (sp != sp[i])).any(): drop[i] = True
n_cross = int(drop.sum())
S = S[~drop].copy()

# 5. task ids sorted by split then paper
order = {"train": 0, "val": 1, "test": 2}
S["_o"] = S.split.map(order)
S = S.sort_values(["_o", "paper_id", "figure_id"]).drop(columns="_o").reset_index(drop=True)
S["task_id"] = [f"{i:05d}" for i in range(len(S))]
cols = ["task_id", "figure_id", "paper_id", "unit", "year", "image_path", "caption",
        "in_text_mentions", "docling_label", "split"]
S = S[cols]

# 4. pilot pool
rest = m[~m.paper_id.isin(sampled)]
rp = papers[~papers.paper_id.isin(sampled)].copy()
rp = rp.sample(frac=1, random_state=SEED)
byl = {l: list(g.paper_id) for l, g in rp.groupby("unit")}
labs = sorted(byl); rng.shuffle(labs)
pil_p = []
while len(pil_p) < 50:
    for l in labs:
        if byl[l] and len(pil_p) < 50: pil_p.append(byl[l].pop())
pil = []
for p in pil_p:
    g = rest[rest.paper_id == p]
    pil.append(g.iloc[rng.integers(len(g))])
P = pd.DataFrame(pil).reset_index(drop=True)
P["task_id"] = [f"{i:03d}" for i in range(len(P))]
P = P[["task_id", "figure_id", "paper_id", "unit", "year", "image_path", "caption",
       "in_text_mentions", "docling_label"]]

unused = papers[~papers.paper_id.isin(sampled) & ~papers.paper_id.isin(pil_p)][["paper_id", "unit"]]

# Check the full sample before writing anything. Pilot labels live beside the task files.
missing = [p for p in [*S.image_path, *P.image_path] if not Path(p).is_file()]
if missing:
    raise FileNotFoundError(f"Sampling requires the full corpus. Missing {len(missing)} crops, including {missing[0]}")
for d in [W / "tasks", W / "pilot" / "tasks"]:
    d.mkdir(parents=True, exist_ok=True)
def task(r):
    return {"task_id": r.task_id, "figure_id": r.figure_id, "image_path": r.image_path,
            "caption": r.caption if isinstance(r.caption, str) else "",
            "in_text_mentions": [str(x) for x in r.in_text_mentions]}
for r in S.itertuples(): (W / "tasks" / f"{r.task_id}.json").write_text(json.dumps(task(r), ensure_ascii=False))
for r in P.itertuples(): (W / "pilot" / "tasks" / f"{r.task_id}.json").write_text(json.dumps(task(r), ensure_ascii=False))
S.to_parquet(W / "sample.parquet"); P.to_parquet(W / "pilot" / "pilot.parquet")
unused.to_parquet(W / "unused_papers.parquet")
fig_split = S.split.value_counts().to_dict()
paper_split = S.drop_duplicates("paper_id").set_index("paper_id").split.to_dict()
json.dump({"seed": SEED, "paper_split": paper_split, "pilot_paper_ids": pil_p,
           "counts": {"figures": fig_split, "papers": pd.Series(paper_split).value_counts().to_dict(),
                      "pilot": len(P), "dedup_within": n_dedup, "dedup_cross_split": n_cross}},
          open(OUT / "splits.json", "w"), indent=1)

# 6. verify
assert S.groupby("paper_id").split.nunique().max() == 1
assert not set(pil_p) & set(S.paper_id)
assert len(list((W / "tasks").glob("*.json"))) == len(S)
assert len(list((W / "pilot" / "tasks").glob("*.json"))) == len(P) == 50
assert P.paper_id.nunique() == 50
lp = S.groupby("unit").paper_id.nunique()
for lab in lp[lp >= 3].index:
    assert set(S[S.unit == lab].split) == {"train", "val", "test"}, lab
print("papers", n_papers, "labs", S.unit.nunique(), "figs before dedupe", n_before)
print("dedup within", n_dedup, "cross", n_cross, "final figs", len(S))
print(fig_split, {k: round(v / len(S), 4) for k, v in fig_split.items()})
print("pilot labs", P.unit.nunique(), "unused", len(unused))
