"""Download imaging papers, classify their figures, and open the local dashboard."""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import itertools
import json
import multiprocessing
import os
import re
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from pathlib import Path

import duckdb
import imagehash
import numpy as np
import pandas as pd
from PIL import Image

from categories.head import CATEGORIES, UNKNOWN
from download_papers_infoscience_api import REPORT, download, find_pdfs, paper_directories, write_json

ROOT = Path(__file__).resolve().parents[1]   # the repository root (this file is in src/)
DATA = ROOT / "data"
APP_DIR = DATA / "app"
DB_PATH = APP_DIR / "bioimg.duckdb"
CACHE = DATA / "cache" / "figure_scores.duckdb"
PHASH_CACHE = DATA / "phash_cache.parquet"
CORPUS_MANIFEST = DATA / "corpus_manifest.parquet"
CONVERTER = None

SCORE_COLUMNS = """figure_id VARCHAR, fingerprint VARCHAR, p_sci DOUBLE, pred_sci BOOLEAN,
    provisional BOOLEAN, p_mixed DOUBLE, pred_mixed BOOLEAN, is_junk BOOLEAN,
    categories STRUCT(category VARCHAR, score DOUBLE)[], image_vector FLOAT[], caption_vector FLOAT[]"""

def write_parquet(frame, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".parquet.tmp")
    frame.to_parquet(temporary, index=False)
    temporary.replace(path)


def log_error(stage, error, **details):
    path = DATA / "ingest" / f"{stage}_errors.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as log:
        log.write(json.dumps({**details, "error": str(error)}) + "\n")


def convert_paper(directory):
    from convert_papers_docling import build_converter, convert_pdf

    global CONVERTER
    if CONVERTER is None:
        CONVERTER = build_converter()
    try:
        convert_pdf(find_pdfs(directory)[0], CONVERTER)
    except Exception as error:
        return str(error)
    return None


def convert_papers(directories, workers):
    pending = [path for path in directories if not (path / "docling/figures.json").exists()]
    if not pending:
        return
    print(f"Converting {len(pending):,} PDFs with Docling", flush=True)
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        for number, (path, error) in enumerate(zip(pending, pool.map(convert_paper, pending), strict=True), 1):
            if error:
                log_error("docling", error, paper=path.name)
            if number % 50 == 0 or number == len(pending):
                print(f"Processed {number}/{len(pending)} PDFs", flush=True)


_REF = re.compile(r"\b(?:Figs?|Figures?|FIGS?|FIGURES?)\b\.?\s*((?:\(?S?\d+[A-Za-z]?\)?(?:\s*(?:[-–—,;&/]|and|to|or)\s*)?)+)", re.I)
_CITED_NUM = re.compile(r"(S?)(\d+)", re.I)
_CAPSTART = re.compile(r"^\s*(?:\*\*)?(?:supplementary\s+)?(?:Figs?|Figures?)\.?\s*(S?\d+)", re.I)
_CAPANY = re.compile(r"(?:Figs?|Figures?)\.?\s*(S?\d+)", re.I)


def caption_number(caption: str):
    """'Figure 3: ...' / 'Fig. S2.' / 'FIG. 4' -> '3' / 'S2' / '4'; None if unnumbered."""
    if not caption:
        return None
    m = _CAPSTART.match(caption) or _CAPANY.search(caption[:60])
    return m.group(1).upper() if m else None


def split_sentences(md: str):
    out = []
    for para in re.split(r"\n\s*\n", md):
        para = para.strip()
        if not para or para.startswith("<!--") or para.startswith("#") and len(para) < 120:
            continue
        para = re.sub(r"\s+", " ", para)
        para = re.sub(r"\b(Figs?|Eqs?|Refs?|Tab|et al|vs|approx|ca|cf|No)\.\s", lambda m: m.group(0).replace(". ", "․ "), para)
        for s in re.split(r"(?<=[.!?])\s+(?=[A-Z(\[])", para):
            out.append(s.replace("․", ".").strip())
    return out


def index_mentions(md: str):
    """Return {figure_number: [sentences]} for all figure numbers cited in the markdown body."""
    idx = {}
    for s in split_sentences(md):
        if _CAPSTART.match(s):  # the caption itself
            continue
        nums = set()
        for m in _REF.finditer(s):
            grp = m.group(1)
            toks = [(a.upper(), int(b)) for a, b in _CITED_NUM.findall(grp)]
            nums.update(f"{a}{b}" for a, b in toks)
            if re.search(r"\d[A-Za-z]?\s*[-–—]\s*S?\d", grp) and len(toks) >= 2:  # range 2-4
                (pa, lo), (_, hi) = toks[0], toks[1]
                if 0 < hi - lo < 15:
                    nums.update(f"{pa}{k}" for k in range(lo, hi + 1))
        for n in nums:
            idx.setdefault(n, []).append(s[:600])
    return idx


_NUM = re.compile(r"^(S?)(\d+)$", re.I)


def caption_suspect_flags(numbers: list[str | None]) -> list[bool]:
    run: dict[str, int] = {}
    out = []
    for n in numbers:
        m = _NUM.match(n or "")
        if not m:
            out.append(False)
            continue
        series, k = ("S" if m.group(1) else "main"), int(m.group(2))
        prev = run.get(series)
        out.append(prev is not None and k < prev)
        run[series] = k if prev is None else max(prev, k)
    return out

# Domain labels recovered from the archived evaluation tables.
BIO = frozenset("BIOS GR-PRIESTLEY GR-SCHUHMACHER LBNI LBP LEB LIFMET LSENS LSYM MRISM "
                "UPDALPE UPGON UPHUMMEL UPOATES UPPERSAT UPRAMDYA UPSCHUEDER".split())
NON_BIO = frozenset("AQUA CVLAB CXI EMSI FLEXLAB IMAGING-GE IVRL LBEN LIONS LNS LO LSME LTS2 LTS4 "
                    "LUMES LUXS LWE PV-LAB".split())


def _phash(rel):
    try:
        with Image.open(ROOT / rel) as im:
            return rel, int(str(imagehash.phash(im.convert("RGB"))), 16)
    except Exception:
        return rel, None


def compute_phashes(paths):
    cache = {}
    if PHASH_CACHE.exists():
        records = pd.read_parquet(PHASH_CACHE)
        cache = dict(zip(records.image_path, records.phash_int))
    todo = [p for p in paths if p not in cache]
    if todo:
        with ProcessPoolExecutor(max_workers=4) as executor:
            for path, value in executor.map(_phash, todo, chunksize=64):
                if value is not None:
                    cache[path] = value
        write_parquet(pd.DataFrame({
            "image_path": list(cache), "phash_int": np.asarray(list(cache.values()), dtype=np.uint64),
        }), PHASH_CACHE)
    return cache


def popcount64(x):
    x = x.astype(np.uint64)
    x = x - ((x >> np.uint64(1)) & np.uint64(0x5555555555555555))
    x = (x & np.uint64(0x3333333333333333)) + ((x >> np.uint64(2)) & np.uint64(0x3333333333333333))
    x = (x + (x >> np.uint64(4))) & np.uint64(0x0F0F0F0F0F0F0F0F)
    return ((x * np.uint64(0x0101010101010101)) >> np.uint64(56)).astype(np.int32)


def near_dup_clusters(h, paper, max_dist=4):
    """Union-find over phash hamming<=max_dist; return per-item (cluster size in distinct papers)."""
    n = len(h)
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    hv = h.astype(np.uint64)
    for i in range(n):
        d = popcount64(hv[i + 1:] ^ hv[i])
        for j in np.nonzero(d <= max_dist)[0]:
            a, b = find(i), find(i + 1 + int(j))
            if a != b:
                parent[a] = b
    roots = np.array([find(i) for i in range(n)])
    papers_per = pd.Series(paper).groupby(roots).nunique()
    return papers_per.reindex(roots).to_numpy()


def load_paper(pdir: Path, unit: str):
    fj = pdir / "docling" / "figures.json"
    if not fj.exists():
        return []
    meta = json.loads((pdir / "meta.json").read_text(encoding="utf-8"))
    recs = sorted(json.loads(fj.read_text(encoding="utf-8")), key=lambda r: int(r["id"]))
    mds = sorted((pdir / "docling").glob("*.md"))
    idx = index_mentions(mds[0].read_text(encoding="utf-8", errors="replace")) if mds else {}
    sus = caption_suspect_flags([caption_number(r.get("caption") or "") for r in recs])
    pdfs = find_pdfs(pdir)
    rows = []
    for r, s in zip(recs, sus):
        if not r.get("image") or not (pdir / "docling" / "figures" / r["image"]).exists():
            continue
        cap = r.get("caption") or ""
        num = caption_number(cap)
        ment = (idx.get(num, []) if num else [])[:8]
        date = meta.get("date") or ""
        cls = r.get("classes") or []
        bb = r.get("bbox") or {}
        rows.append({
            "paper_id": pdir.name, "unit": unit, "units": meta.get("units") or [unit],
            "domain": "bio" if unit in BIO else "non-bio" if unit in NON_BIO else "unassigned",
            "year": int(date[:4]) if date[:4].isdigit() else None,
            "journal": meta.get("journal"), "title": meta.get("title"), "abstract": meta.get("abstract"),
            "authors": meta.get("authors") or [],
            "infoscience_url": f"https://infoscience.epfl.ch/entities/publication/{pdir.name}",
            "pdf_path": str(pdfs[0].relative_to(ROOT)) if pdfs else None,
            "figure_id": f"{pdir.name}_fig{int(r['id']):02d}",
            "image_path": str((pdir / "docling" / "figures" / r["image"]).relative_to(ROOT)),
            "caption": cap, "caption_fig_number": num, "in_text_mentions": ment,
            "docling_label": cls[0]["label"] if cls else None,
            "docling_conf": cls[0]["confidence"] if cls else None,
            "width": r.get("width"), "height": r.get("height"),
            "page": r.get("page"), "bbox_l": bb.get("l"), "bbox_t": bb.get("t"), "bbox_r": bb.get("r"), "bbox_b": bb.get("b"),
            "caption_suspect": bool(s),
        })
    return rows


def build_manifest(directories, *, out=CORPUS_MANIFEST, min_side=100):
    converted = [directory for directory in directories if (directory / "docling/figures.json").exists()]
    st = {"papers_with_pdf": len(directories), "papers_converted": len(converted)}
    rows = [row for directory in converted for row in load_paper(directory, directory.parent.name)]
    if not rows:
        raise RuntimeError("Docling produced no usable figures. See data/ingest/ for conversion logs.")
    df = pd.DataFrame(rows)
    dropped = []
    st["figures_raw"] = len(df)
    miss = df.width.isna() | df.height.isna()
    for i in df.index[miss]:
        try:
            with Image.open(ROOT / df.at[i, "image_path"]) as im:
                df.at[i, "width"], df.at[i, "height"] = im.size
        except Exception:
            df.at[i, "width"], df.at[i, "height"] = 0, 0
    small = np.minimum(df.width, df.height) < min_side
    dropped += [(f, p, "min_side") for f, p in zip(df.figure_id[small], df.paper_id[small])]
    df = df[~small].copy()
    st["after_min_side"] = len(df)
    ph = compute_phashes(df.image_path.tolist())
    bad = ~df.image_path.isin(ph)
    dropped += [(f, p, "unreadable") for f, p in zip(df.figure_id[bad], df.paper_id[bad])]
    df = df[~bad].copy()
    df["phash_int"] = np.asarray([ph[p] for p in df.image_path], dtype=np.uint64)
    npapers = near_dup_clusters(df.phash_int.to_numpy(), df.paper_id.to_numpy())
    dup = npapers >= 3
    st["dropped_cross_paper_dups(cluster>=3 papers)"] = int(dup.sum())
    dropped += [(f, p, "dup_cross_paper") for f, p in zip(df.figure_id[dup], df.paper_id[dup])]
    df = df[~dup].copy()
    st["after_dedupe"] = len(df)
    df["phash"] = df.phash_int.map(lambda x: f"{int(x):016x}")
    df = df.drop(columns="phash_int")
    df = df.sort_values("figure_id").reset_index(drop=True)
    if df.empty:
        raise RuntimeError("No figures remained after applying the figure inclusion rules.")
    st["papers_final"] = int(df.paper_id.nunique())
    st["figures_final"] = len(df)
    st["figures_per_unit"] = df.unit.value_counts().to_dict()
    write_parquet(df, out)
    write_parquet(pd.DataFrame(dropped, columns=["figure_id", "paper_id", "reason"]),
                         out.with_name(out.stem + "_dropped.parquet"))
    write_json(out.with_name(out.stem + "_stats.json"), st)
    return df


def fingerprint(row, scorer):
    stat = (ROOT / row.image_path).stat()
    features = (scorer, row.image_path, stat.st_mtime_ns, stat.st_size, row.caption, list(row.in_text_mentions),
                row.page, row.docling_label)
    return hashlib.sha256(repr(features).encode()).hexdigest()


def row_tuple(result, signature):
    return (
        result["figure_id"], signature, result["p_sci"], result["pred_sci"], result["provisional"],
        result["p_mixed"], result["pred_mixed"], result["is_junk"],
        [{"category": name, "score": score} for name, score in result["categories"]],
        result["image_vector"], result["caption_vector"],
    )


def thumbnail(image_path, name, signature):
    from PIL import Image

    destination = APP_DIR / "thumbs" / f"{name}-{signature[:12]}.jpg"
    if not destination.exists():
        destination.parent.mkdir(exist_ok=True)
        with Image.open(ROOT / image_path) as image:
            picture = image.convert("RGB")
            picture.thumbnail((360, 360))
            tmp = destination.with_suffix(".tmp")
            picture.save(tmp, "JPEG", quality=85)
            tmp.replace(destination)
    return str(destination.relative_to(ROOT))


def score_corpus(frame, model_dir, device, offline, batch_size, checkpoints):
    from methods.current import Detector, get_device

    CACHE.parent.mkdir(parents=True, exist_ok=True)
    frame = frame.copy()
    scorer = hashlib.sha256()
    for source in ("src/methods/current.py", "src/categories/head.py"):
        scorer.update((ROOT / source).read_bytes())
    scorer.update(json.dumps(checkpoints, sort_keys=True).encode())
    scorer.update(str(get_device(device)).encode())
    frame["fingerprint"] = [fingerprint(row, scorer.hexdigest()) for row in frame.itertuples(index=False)]
    failed = []
    with duckdb.connect(str(CACHE)) as cache:
        cache.execute(f"CREATE TABLE IF NOT EXISTS scores ({SCORE_COLUMNS}, PRIMARY KEY (figure_id))")
        stored = dict(cache.execute("SELECT figure_id, fingerprint FROM scores").fetchall())
        pending = [row for row in frame.itertuples(index=False) if stored.get(row.figure_id) != row.fingerprint]
        if pending:
            detector = Detector(model_dir, device=device, offline=offline)
            for i in range(0, len(pending), batch_size):
                batch = pending[i:i + batch_size]
                try:
                    predictions = list(zip(batch, detector.predict(batch), strict=True))
                except OSError:
                    predictions = []
                    for row in batch:
                        try:
                            predictions.append((row, detector.predict([row])[0]))
                        except OSError as error:
                            failed.append(row.figure_id)
                            log_error("inference", error, figure_id=row.figure_id)
                values = [row_tuple(result, row.fingerprint) for row, result in predictions]
                if values:
                    cache.execute("BEGIN TRANSACTION")
                    cache.executemany("INSERT OR REPLACE INTO scores VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", values)
                    cache.execute("COMMIT")
                if not i or (i // batch_size) % 20 == 0 or i + len(batch) == len(pending):
                    print(f"Scored {i + len(batch)}/{len(pending)} new or changed figures", flush=True)
    return frame, failed


def publish(frame, failed, scope_inventory):
    APP_DIR.mkdir(parents=True, exist_ok=True)
    frame = frame.loc[~frame.figure_id.isin(failed)].copy()
    if frame.empty:
        raise RuntimeError("No figures were scored.")
    frame["thumb_path"] = [thumbnail(row.image_path, row.figure_id, row.fingerprint)
                           for row in frame.itertuples(index=False)]
    columns = ["figure_id", "paper_id", "unit", "units", "domain", "year", "journal", "title", "abstract", "authors",
               "infoscience_url", "pdf_path", "image_path", "thumb_path", "caption", "caption_suspect", "fingerprint"]
    figures = frame[columns]
    download_report = json.loads(REPORT.read_text()) if scope_inventory and REPORT.exists() else {}
    stats = json.loads((DATA / "corpus_manifest_stats.json").read_text())
    counts = pd.DataFrame([{
        "publication_records": download_report.get("records"),
        "without_accessible_pdf": len(download_report["no_accessible_pdf"]) if download_report else None,
        "papers_with_pdf": stats["papers_with_pdf"], "papers_converted": stats["papers_converted"],
        "papers_not_converted": stats["papers_with_pdf"] - stats["papers_converted"],
        "papers_without_eligible_figures": stats["papers_converted"] - stats["papers_final"],
        "papers_with_scored_figures": frame.paper_id.nunique(),
        "figure_count": len(frame), "figure_errors": len(failed),
    }])
    tmp = DB_PATH.with_suffix(".new.duckdb")
    tmp.unlink(missing_ok=True)
    try:
        with duckdb.connect(str(tmp)) as db:
            db.execute("ATTACH ? AS cache (READ_ONLY)", [str(CACHE)])
            db.register("manifest", figures)
            db.register("coverage_counts", counts)
            db.execute("""CREATE TABLE figures AS
                SELECT m.* EXCLUDE (fingerprint), s.* EXCLUDE (figure_id, fingerprint, categories)
                FROM manifest m JOIN cache.scores s USING (figure_id, fingerprint)""")
            db.execute("""CREATE TABLE assignments AS
                SELECT m.figure_id, item.category, item.score
                FROM manifest m JOIN cache.scores s USING (figure_id, fingerprint),
                    unnest(s.categories) AS a(item)""")
            db.execute("CREATE TABLE coverage AS SELECT * FROM coverage_counts")
            db.execute("CREATE TABLE category_names (category VARCHAR PRIMARY KEY)")
            db.executemany("INSERT INTO category_names VALUES (?)", [(name,) for name in (*CATEGORIES, UNKNOWN)])
            if db.execute("SELECT count(*) FROM figures").fetchone()[0] != len(frame):
                raise RuntimeError("Prediction cache and figure manifest are out of sync.")
        tmp.replace(DB_PATH)
    finally:
        tmp.unlink(missing_ok=True)
    print(f"Dashboard built with {len(frame):,} figures at {DB_PATH}", flush=True)


def launch():
    subprocess.run([sys.executable, "-m", "streamlit", "run", str(ROOT / "src" / "run.py"),
                    "--server.address", "127.0.0.1", "--", "--serve-dashboard"], cwd=ROOT, check=True)


@contextmanager
def workspace_build_lock():
    DATA.mkdir(exist_ok=True)
    with (DATA / "build.lock").open("w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("Another dashboard or data preparation build is already running.") from None
        yield


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh", action="store_true", help="Refresh the Infoscience inventory")
    parser.add_argument("--public-only", action="store_true", help="Download publicly accessible PDFs only")
    parser.add_argument("--skip-download", action="store_true", help="Use PDFs already in downloads/")
    parser.add_argument("--download-only", action="store_true", help="Download PDFs and stop")
    parser.add_argument("--dashboard-only", action="store_true", help="Open a dashboard built earlier")
    parser.add_argument("--no-launch", action="store_true", help="Build the dashboard without opening Streamlit")
    parser.add_argument("--models", type=Path, default=ROOT / "models")
    parser.add_argument("--offline", action="store_true", help="Use cached Hugging Face and Docling assets")
    parser.add_argument("--device", choices=["cpu", "cuda", "mps"])
    parser.add_argument("--workers", type=int, default=3, help="Docling workers")
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args(argv)
    if args.workers < 1 or args.batch_size < 1:
        parser.error("--workers and --batch-size must be positive")
    if args.download_only and (args.skip_download or args.dashboard_only):
        parser.error("--download-only cannot be combined with --skip-download or --dashboard-only")
    if args.dashboard_only:
        launch()
        return
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    Image.MAX_IMAGE_PIXELS = None
    if args.offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
    with workspace_build_lock():
        if not args.download_only:
            from methods.current import verify_artifacts

            try:
                checkpoints = verify_artifacts(args.models)
            except (FileNotFoundError, ValueError) as error:
                raise SystemExit(str(error)) from error
        directories = (sorted(paper_directories(public_only=args.public_only).values()) if args.skip_download
                       else download(public_only=args.public_only, refresh=args.refresh))
        if args.download_only:
            return
        if not directories:
            raise SystemExit("No downloaded PDFs found.")
        convert_papers(directories, args.workers)
        frame = build_manifest(directories)
        scored, failed = score_corpus(frame, args.models, args.device, args.offline, args.batch_size, checkpoints)
        publish(scored, failed, not args.skip_download)
    if not args.no_launch:
        launch()


def serve_dashboard():
    import plotly.express as px
    import streamlit as st

    st.set_page_config(page_title="EPFL scientific figures", layout="wide")
    st.title("Scientific figures in EPFL publications")
    db_path = Path(os.environ.get("BIOIMG_DB", DB_PATH))
    if not db_path.exists():
        st.info("Build the dashboard with `uv run python src/run.py`.")
        st.stop()


    def query(sql, params=()):
        with duckdb.connect(str(db_path), read_only=True) as db:
            return db.execute(sql, list(params)).df()


    def gallery(rows, label=None):
        columns = st.columns(6)
        for i, row in enumerate(rows.itertuples(index=False)):
            with columns[i % len(columns)]:
                path = ROOT / row.thumb_path
                if path.exists():
                    st.image(str(path))
                st.caption(row.title or row.figure_id)
                if label:
                    st.caption(label(row))


    @st.cache_resource
    def caption_encoder():
        from methods.current import TextEncoder

        return TextEncoder(offline=True)


    coverage = query("SELECT * FROM coverage").iloc[0]
    all_figures = query("SELECT * EXCLUDE (image_vector, caption_vector) FROM figures ORDER BY p_sci DESC, figure_id")
    assignments = query("SELECT * FROM assignments ORDER BY score DESC, category")
    names = query("SELECT category FROM category_names ORDER BY category").category.tolist()

    with st.sidebar:
        units = sorted({unit for values in all_figures.units for unit in values})
        unit = st.multiselect("Imaging unit", units)
        domain = st.multiselect("Research domain", sorted(all_figures.domain.unique()))
        journal = st.multiselect("Journal", sorted(all_figures.journal.dropna().unique()))
        years = all_figures.year.dropna()
        year = None
        if not years.empty and years.min() < years.max():
            bounds = (int(years.min()), int(years.max()))
            selected_year = st.slider("Publication year", *bounds, bounds)
            year = selected_year if selected_year != bounds else None
        category = st.multiselect("Imaging category", names)
        mixed = st.selectbox("Mixed figures", ["All", "Mixed only", "Exclude mixed"])
        junk = st.checkbox("Include layout artifacts")
        provisional = st.checkbox("Include provisional predictions", value=True)

    figures = all_figures
    if unit:
        figures = figures[figures.units.map(lambda values: bool(set(values).intersection(unit)))]
    if domain:
        figures = figures[figures.domain.isin(domain)]
    if journal:
        figures = figures[figures.journal.isin(journal)]
    if year:
        figures = figures[figures.year.between(*year)]
    if category:
        figures = figures[figures.figure_id.isin(assignments.loc[assignments.category.isin(category), "figure_id"])]
    if mixed == "Mixed only":
        figures = figures[figures.pred_mixed]
    elif mixed == "Exclude mixed":
        figures = figures[~figures.pred_mixed]
    if not junk:
        figures = figures[~figures.is_junk]
    if not provisional:
        figures = figures[~figures.provisional]

    positives = figures[figures.pred_sci]
    labels = assignments[assignments.figure_id.isin(positives.figure_id)]
    by_figure = labels.groupby("figure_id").category.agg(", ".join)
    explorer, search, analytics, evaluation = st.tabs(["Category explorer", "Search", "Analytics", "Evaluation"])

    with explorer:
        if positives.empty:
            st.info("No scientific figures match these filters.")
        else:
            st.write(f"{len(positives):,} figures across {positives.paper_id.nunique():,} papers")
            page = int(st.number_input("Gallery page", min_value=1, max_value=(len(positives) + 47) // 48, value=1))
            shown = positives.iloc[(page - 1) * 48:page * 48]
            gallery(shown, lambda row: by_figure.get(row.figure_id, ""))
            choice = st.selectbox("Figure details", shown.figure_id, index=None)
            if choice:
                row = shown.set_index("figure_id").loc[choice]
                st.image(str(ROOT / row.image_path))
                st.write(row.caption or "No figure caption")
                st.link_button("View publication on Infoscience", row.infoscience_url)
                st.write(f"Scientific-figure probability {row.p_sci:.3f} · Mixed-figure probability {row.p_mixed:.3f}")
                flags = [name for value, name in ((row.provisional, "Provisional"), (row.caption_suspect, "Caption order flagged"),
                                                   (row.is_junk, "Layout artifact")) if value]
                if flags:
                    st.caption(" · ".join(flags))
                st.dataframe(labels.loc[labels.figure_id == choice, ["category", "score"]], hide_index=True)
                siblings = figures[(figures.paper_id == row.paper_id) & (figures.figure_id != choice)].head(6)
                if not siblings.empty:
                    st.subheader("Other figures from this paper")
                    gallery(siblings)

    with search:
        mode = st.radio("Search by", ["Category", "Caption similarity", "Image similarity"], horizontal=True)
        if positives.empty:
            st.info("No scientific figures match these filters.")
        elif mode == "Category":
            selected = st.selectbox("Category", names, key="search_category")
            matches = labels[labels.category.eq(selected)][["figure_id", "score"]]
            results = matches.merge(positives, on="figure_id").head(48)
            gallery(results, lambda row: "Below category threshold" if selected == UNKNOWN else f"Category score {row.score:.3f}")
        else:
            column = "caption_vector" if mode == "Caption similarity" else "image_vector"
            vector = None
            exclude = ""
            if mode == "Caption similarity":
                phrase = st.text_input("Search captions")
                if phrase.strip():
                    try:
                        vector = caption_encoder().encode([phrase])[0].tolist()
                    except OSError:
                        st.error("The caption encoder needs a local copy of BAAI/bge-small-en-v1.5.")
            else:
                exclude = st.selectbox("Query figure", positives.figure_id.tolist(), index=None, key="image_query") or ""
                if exclude:
                    vector = query("SELECT image_vector FROM figures WHERE figure_id = ?", [exclude]).image_vector[0].tolist()
            if vector is not None:
                ranking = query(f"""SELECT figure_id, list_inner_product({column}, ?::FLOAT[]) AS score
                    FROM figures WHERE figure_id IN (SELECT unnest(?::VARCHAR[])) AND figure_id <> ?
                    ORDER BY score DESC, figure_id LIMIT 48""", [vector, positives.figure_id.tolist(), exclude])
                gallery(ranking.merge(positives, on="figure_id"), lambda row: f"Similarity {row.score:.3f}")

    with analytics:
        st.metric("Scientific figures in selection", f"{len(positives):,}")
        st.metric("Papers with scientific figures in selection", f"{positives.paper_id.nunique():,}")
        if not labels.empty:
            group = st.selectbox("Category counts by", ["unit", "domain", "year", "journal"])
            counts = labels.merge(positives[["figure_id", group]], on="figure_id")
            counts = counts.groupby([group, "category"], as_index=False).size()
            st.plotly_chart(px.bar(counts, x=group, y="size", color="category", labels={"size": "Figures"}))
            pairs = [pair for _, cats in labels.groupby("figure_id").category for pair in itertools.combinations(sorted(cats), 2)]
            if pairs:
                co = pd.DataFrame(pairs, columns=["category", "paired category"]).value_counts().unstack(fill_value=0)
                st.plotly_chart(px.imshow(co, title="Categories assigned to the same figure"))
        if not figures.empty:
            rates = figures.groupby("unit", as_index=False).agg(figures=("figure_id", "size"),
                                                                scientific_rate=("pred_sci", "mean"))
            nonempty = positives.groupby("unit").pred_mixed.mean()
            rates["mixed_share"] = rates.unit.map(nonempty)
            st.plotly_chart(px.scatter(rates, x="scientific_rate", y="mixed_share", size="figures",
                                       hover_name="unit", labels={"scientific_rate": "Scientific-figure rate",
                                                                  "mixed_share": "Mixed share of scientific figures"}))
        st.subheader("Corpus coverage")
        st.dataframe(coverage.dropna().rename(lambda key: key.replace("_", " ")).to_frame("Count"))

    with evaluation:
        results = [
            json.loads((ROOT / "metrics" / method / "results.json").read_text())
            for method in ("siglip2", "siglip2_finetuned", "current")
        ]
        comparison = [(result["method"], result["validation_set_v1"]) for result in results]
        final = results[-1]["testing_set_v2"]
        categories = results[-1]["categories_on_validation_set_v2"]
        st.subheader("Archived model evaluation")
        st.caption(f"Validation Set v1 · {comparison[0][1]['figures']} figures")
        metrics = {"Accuracy": "accuracy", "Macro-F1": "macro_f1", "Micro-F1": "micro_f1",
                   "Precision": "precision", "Recall": "recall", "Scientific F1": "f1", "ROC AUC": "roc_auc"}
        st.dataframe(pd.DataFrame([
            {"Method": name, **{label: round(scores[key], 3) for label, key in metrics.items()}}
            for name, scores in comparison
        ]), hide_index=True)
        st.write(f"**Original Testing Set v2 (before duplicate removal)** · F1 **{final['f1']:.3f}** for detecting scientific images.")
        st.caption(f"The model found {final['correctly_detected']} of {final['scientific_figures']} scientific "
                   f"figures and flagged {final['false_alarms']} other figures among {final['figures']} total.")
        st.write(f"**Original forced-choice categories on Validation Set v2** · Micro-F1 **{categories['category_micro_f1']:.3f}**.")
        st.caption("Micro-F1 counts correct, extra, and missed category assignments across all figures.")



if __name__ == "__main__":
    if sys.argv[1:] == ["--serve-dashboard"]:
        serve_dashboard()
    else:
        main()
