"""Merge human review labels into the dataset parquet files and regenerate the datasheet.

Input: datasets/review/human_labels.csv with columns
    figure_id, is_scientific, is_mixed, techniques (comma-joined), reviewer, note
If a figure_id appears several times, the last row wins.
Usage: uv run python experiments/dataset/04_merge_human.py [--dry-run]
"""
import argparse
import importlib.util
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("assemble03", HERE / "03_assemble.py")
A = importlib.util.module_from_spec(spec)
spec.loader.exec_module(A)
TECH, DATASET = A.TECH, A.DATASET


def truthy(x):
    return str(x).strip().lower() in ("true", "1", "yes", "y")


def read_human(path):
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame(columns=["figure_id", "is_scientific", "is_mixed", "techniques", "reviewer", "note"])
    h = pd.read_csv(path, dtype=str, keep_default_na=False)
    need = {"figure_id", "is_scientific", "is_mixed", "techniques"}
    assert need <= set(h.columns), f"human_labels.csv missing columns {need - set(h.columns)}"
    for c in ("reviewer", "note"):
        if c not in h.columns:
            h[c] = ""
    return h.drop_duplicates("figure_id", keep="last").reset_index(drop=True)


def apply_human(df, human):
    """Write human_* columns and overwrite final columns where a human label exists."""
    df = df.copy()
    hm = human.set_index("figure_id")
    n = 0
    for ix in df.index[df.figure_id.isin(hm.index)]:
        r = hm.loc[df.at[ix, "figure_id"]]
        sci = truthy(r["is_scientific"])
        mixed = truthy(r["is_mixed"]) and sci
        techs = {t.strip() for t in str(r["techniques"]).split(",") if t.strip()} if sci else set()
        bad = techs - set(TECH)
        assert not bad, f"unknown technique(s) {bad} for {df.at[ix, 'figure_id']}"
        df.at[ix, "human_is_scientific"] = sci
        df.at[ix, "human_is_mixed"] = mixed
        df.at[ix, "is_scientific"], df.at[ix, "is_mixed"] = sci, mixed
        for k in TECH:
            df.at[ix, f"human_{k}"] = k in techs
            df.at[ix, k] = k in techs
        df.at[ix, "human_reviewer"] = r["reviewer"]
        df.at[ix, "human_note"] = r["note"]
        df.at[ix, "label_source"] = "human"
        n += 1
    return df, n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true", help="report what would change, write nothing")
    ap.add_argument("--human", default=str(DATASET / "review" / "human_labels.csv"))
    args = ap.parse_args()
    human = read_human(Path(args.human))
    print(f"human labels: {len(human)} figures")

    out = {}
    tot = 0
    for s in ("val", "test"):
        d, n = apply_human(pd.read_parquet(DATASET / "detection" / f"{s}.parquet"), human)
        out[("detection", s)] = d
        # modality val/test = scientific rows of detection (human label may add or drop rows)
        out[("modality", s)] = d[d.is_scientific].reset_index(drop=True)
        print(f"  {s}: {n} figures updated")
        tot += n
    d, n = apply_human(pd.read_parquet(DATASET / "modality" / "rare_test.parquet"), human)
    out[("modality", "rare_test")] = d
    print(f"  rare_test: {n} figures updated")
    tot += n
    unknown = set(human.figure_id) - set().union(*[set(v.figure_id) for v in out.values()])
    if unknown:
        print(f"WARNING: {len(unknown)} human figure_ids not found in val/test/rare_test, e.g. {sorted(unknown)[:3]}")
    if args.dry_run:
        print("dry run: nothing written")
        return
    for (kind, s), d in out.items():
        d = A.fix_dtypes(d)
        d.to_parquet(DATASET / kind / f"{s}.parquet", index=False)
    A.write_datasheet(DATASET)
    print(f"merged {tot} labels; datasheet regenerated")


if __name__ == "__main__":
    main()
