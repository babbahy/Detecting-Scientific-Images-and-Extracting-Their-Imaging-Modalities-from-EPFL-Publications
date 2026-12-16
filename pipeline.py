"""Run the whole system on EPFL papers: Infoscience download -> Docling -> our model -> dashboard.

Needs the repository set up (`uv sync`), our trained model in data/models/ (unzip models.zip), and, to download
papers, an Infoscience API token in .env (copy .env.example). Every step resumes where it stopped.

  python pipeline.py all                  # every paper of the labs in units.txt, then opens the dashboard
  python pipeline.py all --work data/demo --units LBEN --papers 3 --new-only --max-pages 30    # a few-minute check

Or step by step:
  python pipeline.py download             # PDFs and metadata from Infoscience (--units, --papers, --new-only, --max-pages)
  python pipeline.py add paper.pdf --uuid <uuid> --unit LBEN   # instead of download: a PDF saved from a browser
  python pipeline.py convert              # Docling: figure images, captions and text (--workers)
  python pipeline.py manifest             # one row per figure: drops tiny figures and duplicates, links citing sentences
  python pipeline.py score                # our model: P(scientific) and 16 technique scores (--processes, --half)
  python pipeline.py dashboard            # Streamlit dashboard over the scores
  python pipeline.py status               # what each step has produced so far

Files, under --work (default: the repository root):
  downloads/<lab>/<paper uuid>/   the PDF, meta.json and docling/ (figures/, figures.json, markdown)
  data/corpus_manifest.parquet    the figures to score
  data/corpus/                    scores.parquet and thumbs/, read by the dashboard
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATASET = ROOT / "datasets"
MODELS = ROOT / "data" / "models"


class Workspace:
    def __init__(self, work: Path):
        self.root = work
        self.downloads = work / "downloads"
        self.data = work / "data"
        self.manifest = self.data / "corpus_manifest.parquet"
        self.scores = self.data / "corpus"
        self.ingest = self.data / "ingest"

    def papers(self):
        """Paper folders that hold a PDF."""
        return sorted({pdf.parent for pdf in self.downloads.glob("*/*/*.pdf")})


def dataset_papers():
    """Paper ids of the labelled dataset (any split)."""
    import pandas as pd

    return set().union(*(pd.read_parquet(file, columns=["paper_id"]).paper_id
                         for file in [*DATASET.glob("detection/*.parquet"), *DATASET.glob("modality/*.parquet")]))


def page_count(pdf):
    from pypdfium2 import PdfDocument

    with PdfDocument(pdf) as document:
        return len(document)


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.with_suffix(".tmp").write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    path.with_suffix(".tmp").replace(path)


# ---------------------------------------------------------------------------------------------------------------
# 1. Papers
# ---------------------------------------------------------------------------------------------------------------

def infoscience_sessions():
    """(public, active) sessions configured like download_papers_infoscience_api.download()."""
    import requests
    from dotenv import load_dotenv
    from requests.adapters import HTTPAdapter
    from urllib3.util.retry import Retry

    import download_papers_infoscience_api as infoscience

    load_dotenv(ROOT / ".env")
    load_dotenv(ROOT / ".env.infoscience")
    token = os.environ.get("INFOSCIENCE_TOKEN")
    public, authenticated = requests.Session(), requests.Session()
    for session in (public, authenticated):
        session.headers.update({"Accept": "application/json", "User-Agent": "EPFL-ML4Science-Imaging/1.0"})
        session.mount("https://", HTTPAdapter(max_retries=Retry(
            total=4, backoff_factor=1, status_forcelist=[429, 500, 502, 503, 504])))
    if not token:
        print("No INFOSCIENCE_TOKEN in .env: trying public access. If Infoscience answers with a CAPTCHA, copy "
              ".env.example to .env and add a token (the file says how to get one), or save PDFs from a browser and "
              "use `python pipeline.py add`.", flush=True)
        return public, public
    authenticated.headers["Authorization"] = f"Bearer {token}"
    if not infoscience.get_json(authenticated, f"{infoscience.BASE}/authn/status").get("authenticated"):
        raise SystemExit("Infoscience did not accept the token in .env.")
    return public, authenticated


def add_unit(folder, unit):
    """A paper of several labs is stored once, under the first lab; record the others in its meta.json."""
    meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
    if unit not in meta.setdefault("units", []):
        meta["units"].append(unit)
        write_json(folder / "meta.json", meta)


def fetch_paper(item, unit, ws, public, active, max_pages, report):
    """Download one paper's PDF and write its meta.json. Returns the folder, or None."""
    import requests

    import download_papers_infoscience_api as infoscience

    uuid = item["uuid"]
    folder = ws.downloads / unit / uuid
    try:
        access = infoscience.download_files(item, folder, active, public)
        if access is None:
            report["no_accessible_pdf"].append(uuid)
            return None
        pages = page_count(next(folder.glob("*.pdf")))
    except requests.exceptions.RetryError:
        raise
    except requests.HTTPError as error:
        if error.response is not None and error.response.status_code in {401, 403, 404}:
            report["no_accessible_pdf"].append(uuid)
        else:
            report["failed"][uuid] = str(error)
        return None
    except (requests.RequestException, ValueError, OSError) as error:
        report["failed"][uuid] = str(error)
        shutil.rmtree(folder, ignore_errors=True)
        return None
    if max_pages and pages > max_pages:
        report["too_long"].append(uuid)
        shutil.rmtree(folder, ignore_errors=True)
        return None
    write_json(folder / "meta.json", {**infoscience.metadata(item), "unit": unit, "units": [unit], "access": access})
    return folder


def download(args, ws):
    import download_papers_infoscience_api as infoscience

    known = list(dict.fromkeys((ROOT / "units.txt").read_text().split()))
    units = args.units or known
    for unit in set(units) - set(known):
        print(f"Note: {unit} is not in units.txt")
    public, active = infoscience_sessions()
    skip = dataset_papers() if args.new_only else set()
    have = {folder.name: folder for folder in ws.papers() if (folder / "meta.json").exists()}
    report = {"units": {}, "no_accessible_pdf": [], "too_long": [], "failed": {}}
    print(f"{len(have)} papers already downloaded in {ws.downloads}", flush=True)
    for unit in units:
        query = f'entityType:Publication AND dc.description.sponsorship:"{unit}"'
        examined = found = new = 0
        try:
            for item in infoscience.search_all_raw(query, active):      # newest first
                examined += 1
                uuid = item["uuid"]
                if uuid in skip:
                    continue
                if uuid in have:
                    add_unit(have[uuid], unit)
                    found += 1
                else:
                    folder = fetch_paper(item, unit, ws, public, active, args.max_pages, report)
                    if folder is None:
                        continue
                    have[uuid] = folder
                    found += 1
                    new += 1
                    if new % 25 == 0:
                        print(f"  {unit}: {new} PDFs downloaded so far", flush=True)
                if args.papers and found >= args.papers:
                    break
        except ValueError as error:                       # Infoscience changed its result pages while we read them
            report["failed"][f"search:{unit}"] = str(error)
        report["units"][unit] = {"records_examined": examined, "papers": found, "downloaded_now": new}
        print(f"{unit}: {found} papers ({new} downloaded now, {examined} records examined)", flush=True)
        write_json(ws.ingest / "download_report.json", report)
    print(f"{len(have)} papers in {ws.downloads}; {len(report['no_accessible_pdf'])} records without an accessible "
          f"PDF; report in {ws.ingest / 'download_report.json'}")
    if report["failed"]:
        print(f"{len(report['failed'])} downloads failed (network or server errors): run the same command again to "
              f"retry them.")


def add(args, ws):
    """Use a PDF saved by hand. Metadata comes from the options, else from a meta.json next to the PDF."""
    pdf = args.pdf.resolve()
    with pdf.open("rb") as file:
        if b"%PDF-" not in file.read(1024):
            raise SystemExit(f"{pdf} is not a PDF.")
    beside = pdf.parent / "meta.json"
    known = json.loads(beside.read_text(encoding="utf-8")) if beside.is_file() else {}
    unit, uuid = args.unit or known.get("unit"), args.uuid or known.get("uuid")
    if not unit or not uuid:
        raise SystemExit("Give --uuid and --unit (the publication id at the end of its Infoscience link, and the lab).")
    folder = ws.downloads / unit / uuid
    folder.mkdir(parents=True, exist_ok=True)
    shutil.copy2(pdf, folder / pdf.name)
    write_json(folder / "meta.json", {
        "uuid": uuid, "unit": unit, "units": known.get("units") or [unit],
        "title": args.title or known.get("title"), "date": str(args.year) if args.year else known.get("date"),
        "journal": known.get("journal"), "abstract": known.get("abstract"), "authors": known.get("authors") or [],
        "access": "manual",
    })
    print(f"{pdf.name} ({page_count(folder / pdf.name)} pages) -> {folder}")


# ---------------------------------------------------------------------------------------------------------------
# 2. Docling
# ---------------------------------------------------------------------------------------------------------------

_CONVERTER = None


def convert_one(folder):
    """Convert one paper with Docling (one converter per process). Returns (folder, figures or None, error)."""
    global _CONVERTER
    from convert_papers_docling import build_converter, convert_pdf

    if _CONVERTER is None:
        _CONVERTER = build_converter()
    try:
        out = convert_pdf(next(folder.glob("*.pdf")), _CONVERTER)
        return folder, len(json.loads((out / "figures.json").read_text())), None
    except Exception as error:                      # one bad PDF must not stop the others
        return folder, None, f"{type(error).__name__}: {error}"


def convert(args, ws):
    folders = ws.papers()
    if not folders:
        raise SystemExit(f"No PDF in {ws.downloads}. Run `download` or `add` first.")
    pending = [folder for folder in folders if not (folder / "docling" / "figures.json").exists()]
    print(f"{len(pending)} PDFs to convert, {len(folders) - len(pending)} already converted", flush=True)
    if not pending:
        return
    started, failed = time.time(), 0
    if args.workers == 1:
        results = map(convert_one, pending)
    else:
        import multiprocessing
        from concurrent.futures import ProcessPoolExecutor

        pool = ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context("spawn"))
        results = pool.map(convert_one, pending)
    for number, (folder, figures, error) in enumerate(results, 1):
        if error:
            failed += 1
            ws.ingest.mkdir(parents=True, exist_ok=True)
            with (ws.ingest / "docling_errors.jsonl").open("a", encoding="utf-8") as log:
                log.write(json.dumps({"paper": folder.name, "error": error}) + "\n")
        if len(pending) <= 20 or number % 25 == 0 or number == len(pending):
            rate = number / (time.time() - started)
            print(f"  [{number}/{len(pending)}] {folder.name}: "
                  f"{'failed: ' + error if error else f'{figures} figures'}; "
                  f"about {(len(pending) - number) / rate / 60:.0f} min left", flush=True)
    if args.workers != 1:
        pool.shutdown()
    if failed:
        print(f"{failed} PDFs failed in Docling (see {ws.ingest / 'docling_errors.jsonl'}); they are skipped.")


# ---------------------------------------------------------------------------------------------------------------
# 3. Figure table
# ---------------------------------------------------------------------------------------------------------------

def manifest(args, ws):
    import pandas as pd

    import run      # the corpus indexing used to build the delivered corpus manifest

    run.PHASH_CACHE = ws.data / "phash_cache.parquet"
    folders = [folder for folder in ws.papers()
               if (folder / "docling" / "figures.json").exists() and (folder / "meta.json").exists()]
    if not folders:
        raise SystemExit("No converted paper. Run `convert` first.")
    frame = run.build_manifest(folders, out=ws.manifest)
    split = {}
    for name in ("train", "val", "test", "rare_test"):
        for kind in ("detection", "modality"):
            file = DATASET / kind / f"{name}.parquet"
            if file.exists():
                split.update(dict.fromkeys(pd.read_parquet(file, columns=["figure_id"]).figure_id, name))
    frame["split"] = frame.figure_id.map(split).fillna("unlabeled")     # dataset figures the model may have seen
    run.write_parquet(frame, ws.manifest)
    stats = json.loads(ws.manifest.with_name("corpus_manifest_stats.json").read_text())
    print(f"{stats['papers_converted']} papers, {stats['figures_raw']} Docling figures, {len(frame)} kept (figures "
          f"under 100 pixels and near-duplicates in 3+ papers are dropped) -> {ws.manifest}")
    labelled = frame.split != "unlabeled"
    if labelled.any():
        print(f"  {labelled.sum()} of them are in the labelled dataset: {frame.split[labelled].value_counts().to_dict()}")


# ---------------------------------------------------------------------------------------------------------------
# 4. Our model
# ---------------------------------------------------------------------------------------------------------------

def check_models():
    from finetune import FOLDS, TASKS

    needed = [MODELS / "fitted.joblib", *(MODELS / f"{task}_fold{fold}.pt" for task in TASKS for fold in range(FOLDS))]
    missing = [path.name for path in needed if not path.exists()]
    if missing:
        raise SystemExit(f"Our model is missing from {MODELS} ({len(missing)} of {len(needed)} files): unzip "
                         f"models.zip in the repository root (README, Setup).")


def score(args, ws):
    import pandas as pd

    from common import INPUT_COLUMNS, frozen_features
    from methods.current import get_device

    check_models()
    if not ws.manifest.exists():
        raise SystemExit("No figure table. Run `manifest` first.")
    figures = pd.read_parquet(ws.manifest)
    print(f"Scoring {len(figures):,} figures with {args.processes} process(es)", flush=True)
    # Caption features once here, so that parallel scoring processes find them cached instead of all writing them.
    frozen_features("bge", figures[INPUT_COLUMNS], ROOT, get_device(args.device), 64, cache=ws.scores,
                    offline=args.offline)
    options = ["--manifest", str(ws.manifest), "--out", str(ws.scores), "--batch-size", str(args.batch_size)]
    options += ["--offline"] * args.offline + ["--half"] * args.half + (["--device", args.device] if args.device else [])
    final, started = ws.scores / "scores.parquet", time.time()
    for _ in range(2):        # a second pass picks up chunks left by a process that stopped early
        processes = [subprocess.Popen([sys.executable, str(ROOT / "score_corpus.py"), *options], cwd=ROOT)
                     for _ in range(args.processes)]
        for process in processes:
            process.wait()
        if final.exists() and final.stat().st_mtime >= started:
            break
    else:
        raise SystemExit("Scoring did not finish; see the messages above and run `score` again to resume.")
    validation_scores(args, ws)


def validation_scores(args, ws):
    """Scores of the validation split, for the dashboard's precision and recall at the chosen thresholds."""
    import pandas as pd

    if (ws.scores / "val_scores.parquet").exists() or (ROOT / "data" / "corpus" / "val_scores.parquet").exists():
        return
    paths = pd.read_parquet(DATASET / "detection" / "val.parquet", columns=["image_path"]).image_path
    images = next((folder for folder in (ROOT, ws.root) if all((folder / path).exists() for path in paths)), None)
    if images is None:
        print("The dashboard shows precision and recall on the validation split once its figures are available: "
              "unzip figures.zip, then run `python score_corpus.py --check val`.")
        return
    options = ["--check", "val", "--images", str(images), "--out", str(ws.scores)]
    options += ["--offline"] * args.offline + (["--device", args.device] if args.device else [])
    subprocess.run([sys.executable, str(ROOT / "score_corpus.py"), *options], cwd=ROOT, check=True)


# ---------------------------------------------------------------------------------------------------------------
# 5. Dashboard and status
# ---------------------------------------------------------------------------------------------------------------

def dashboard(args, ws):
    if not (ws.scores / "scores.parquet").exists():
        raise SystemExit(f"No scores in {ws.scores}. Run `score` first.")
    print(f"Dashboard on http://localhost:{args.port} (Ctrl-C to stop)", flush=True)
    try:
        subprocess.run([sys.executable, "-m", "streamlit", "run", str(ROOT / "dashboard.py"), "--server.port",
                        str(args.port), "--server.headless", "true", "--", "--data", str(ws.scores)], cwd=ROOT)
    except KeyboardInterrupt:
        pass


def status(args, ws):
    import pandas as pd

    papers = ws.papers()
    converted = [folder for folder in papers if (folder / "docling" / "figures.json").exists()]
    print(f"workspace            {ws.root}")
    print(f"1 papers (PDFs)      {len(papers):,}")
    print(f"2 converted          {len(converted):,}")
    print(f"3 figure table       {len(pd.read_parquet(ws.manifest, columns=['figure_id'])):,} figures"
          if ws.manifest.exists() else "3 figure table       not built")
    chunks = len(list((ws.scores / "chunks").glob("chunk_*.parquet")))
    final = ws.scores / "scores.parquet"
    print(f"4 scores             {len(pd.read_parquet(final, columns=['figure_id'])):,} figures"
          if final.exists() else f"4 scores             {chunks} chunks of 512 figures so far")
    print(f"  model              {'present' if (MODELS / 'fitted.joblib').exists() else 'missing: unzip models.zip'}")


def run_all(args, ws):
    if not args.skip_download:
        download(args, ws)
    convert(args, ws)
    manifest(args, ws)
    score(args, ws)
    if not args.no_dashboard:
        dashboard(args, ws)


# ---------------------------------------------------------------------------------------------------------------

def main(argv=None):
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--work", type=Path, default=ROOT,
                        help="Folder for papers and outputs, inside the repository (default: the repository root)")
    fetching = argparse.ArgumentParser(add_help=False)
    fetching.add_argument("--units", nargs="+", help="Labs to download (default: all of units.txt)")
    fetching.add_argument("--papers", type=int, help="At most this many papers per lab, newest first (default: all)")
    fetching.add_argument("--new-only", action="store_true", help="Skip papers of the labelled dataset")
    fetching.add_argument("--max-pages", type=int, help="Skip longer PDFs (theses can take minutes in Docling)")
    converting = argparse.ArgumentParser(add_help=False)
    converting.add_argument("--workers", type=int, default=2, help="Docling processes (about 3 GB of memory each)")
    scoring = argparse.ArgumentParser(add_help=False)
    scoring.add_argument("--processes", type=int, default=1, help="Scoring processes sharing the work (4 GB each)")
    scoring.add_argument("--half", action="store_true", help="Half precision for the fine-tuned blocks (faster)")
    scoring.add_argument("--batch-size", type=int, default=16)
    scoring.add_argument("--device", choices=["cpu", "cuda", "mps"])
    scoring.add_argument("--offline", action="store_true", help="Use only cached encoder weights")
    showing = argparse.ArgumentParser(add_help=False)
    showing.add_argument("--port", type=int, default=8501)

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    steps = parser.add_subparsers(dest="step", required=True)
    every = steps.add_parser("all", parents=[common, fetching, converting, scoring, showing],
                             help="download, convert, manifest, score, then open the dashboard")
    every.add_argument("--skip-download", action="store_true", help="Use the PDFs already in downloads/")
    every.add_argument("--no-dashboard", action="store_true")
    steps.add_parser("download", parents=[common, fetching], help="PDFs and metadata from Infoscience")
    hand = steps.add_parser("add", parents=[common], help="Use a PDF saved from a browser")
    hand.add_argument("pdf", type=Path)
    hand.add_argument("--uuid", help="Publication id, the last part of its Infoscience link")
    hand.add_argument("--unit", help="Lab, as in units.txt")
    hand.add_argument("--title")
    hand.add_argument("--year", type=int)
    steps.add_parser("convert", parents=[common, converting], help="Docling: figures, captions and text")
    steps.add_parser("manifest", parents=[common], help="Figure table read by the scoring step")
    steps.add_parser("score", parents=[common, scoring], help="Our model on every figure")
    steps.add_parser("dashboard", parents=[common, showing], help="Open the dashboard")
    steps.add_parser("status", parents=[common], help="What each step has produced")
    args = parser.parse_args(argv)
    work = args.work.resolve()
    if not work.is_relative_to(ROOT):
        parser.error("--work must be inside the repository (figure paths are stored relative to it)")
    {"all": run_all, "download": download, "add": add, "convert": convert, "manifest": manifest, "score": score,
     "dashboard": dashboard, "status": status}[args.step](args, Workspace(work))


if __name__ == "__main__":
    main()
