"""The course Infoscience downloader, adapted from the starter on main."""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from urllib.parse import urljoin, urlsplit
from uuid import UUID

import requests
from dotenv import load_dotenv
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

ROOT = Path(__file__).resolve().parents[1]   # the repository root (this file is in src/)
DOWNLOADS = ROOT / "downloads"
INGEST = ROOT / "data" / "ingest"
INVENTORY = INGEST / "infoscience_inventory.json"
REPORT = INGEST / "infoscience_download.json"
BASE = "https://infoscience.epfl.ch/server/api"


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def get(session, url, **kwargs):
    url = urljoin(BASE + "/", url)
    if (urlsplit(url).scheme, urlsplit(url).netloc) != ("https", "infoscience.epfl.ch"):
        raise ValueError(f"Unexpected Infoscience link: {url}")
    time.sleep(0.12)
    response = session.get(url, timeout=(15, 90), **kwargs)
    if "text/html" in response.headers.get("Content-Type", "") and "Human Verification" in response.text:
        response.close()
        raise SystemExit("Infoscience requires human verification. Downloaded PDFs are preserved. "
                         "Resume once API access is restored or use the original manifest and crops.")
    return response


def get_json(session, url, **kwargs):
    with get(session, url, **kwargs) as response:
        response.raise_for_status()
        return response.json()


def pages(session, url, key, params=None):
    visited = set()
    seen = 0
    total = None
    while url:
        uri = (urljoin(BASE + "/", url), tuple(sorted((params or {}).items())))
        if uri in visited:
            raise ValueError(f"Infoscience repeated a page for {key}: {url}")
        visited.add(uri)
        page = get_json(session, url, params=params)
        if key == "objects":
            page = page["_embedded"]["searchResult"]
        total = page.get("page", {}).get("totalElements")
        entries = page.get("_embedded", {}).get(key, [])
        seen += len(entries)
        yield from entries
        url = page.get("_links", {}).get("next", {}).get("href")
        params = None
    if total is not None and seen != total:
        raise ValueError(f"Infoscience returned {seen} of {total} entries for {key}. Please retry.")


def search_all_raw(query, session):
    """Iterate all pages using the starter's search endpoint and HAL links."""
    url = f"{BASE}/discover/search/objects"
    params = {"configuration": "researchoutputs", "query": query, "sort": "dc.date.issued,DESC", "size": 100}
    for obj in pages(session, url, "objects", params):
        item = obj.get("_embedded", {}).get("indexableObject")
        if item:
            yield item


def get_meta_all(item, field):
    return [entry["value"] for entry in item.get("metadata", {}).get(field, [])
            if entry.get("value") and entry["value"] != "#PLACEHOLDER_PARENT_METADATA_VALUE#"]


def metadata(item):
    fields = {"title": "dc.title", "journal": "dc.relation.journal", "abstract": "dc.description.abstract",
              "date": "dc.date.issued", "license": "oaire.licenseCondition"}
    return {"uuid": str(UUID(item["uuid"])),
            **{name: next(iter(get_meta_all(item, key)), None) for name, key in fields.items()},
            "authors": get_meta_all(item, "dc.contributor.author")}


def get_bundles(item, session):
    return pages(session, f"{BASE}/core/items/{item['uuid']}/bundles", "bundles")


def download_files(item, directory, session, public):
    """Save one accessible PDF from the starter's ORIGINAL bundle."""
    for bundle in get_bundles(item, session):
        if bundle.get("name") != "ORIGINAL":
            continue
        for file in pages(session, bundle["_links"]["bitstreams"]["href"], "bitstreams"):
            if not file.get("name", "").lower().endswith(".pdf"):
                continue
            url = file["_links"]["content"]["href"]
            access = "public"
            response = get(public, url, stream=True)
            if response.status_code in {401, 403, 404} and session is not public:
                response.close()
                response = get(session, url, stream=True)
                access = "restricted"
            with response:
                if response.status_code in {401, 403, 404}:
                    continue
                response.raise_for_status()
                chunks = response.iter_content(chunk_size=1 << 17)
                first = next(chunks, b"")
                if b"%PDF-" not in first[:1024]:
                    raise ValueError("Invalid PDF content")
                directory.mkdir(parents=True, exist_ok=True)
                path = directory / Path(file["name"]).name
                partial = path.with_suffix(".pdf.part")
                try:
                    with partial.open("wb") as output:
                        output.write(first)
                        for chunk in chunks:
                            output.write(chunk)
                    if file.get("sizeBytes") and partial.stat().st_size != file["sizeBytes"]:
                        raise ValueError("Incomplete PDF")
                    partial.replace(path)
                finally:
                    partial.unlink(missing_ok=True)
                return access
    return None


def find_pdfs(directory):
    return sorted(path for path in directory.iterdir() if path.is_file() and path.suffix.lower() == ".pdf")


def _has_pdf(directory):
    for path in find_pdfs(directory):
        with path.open("rb") as pdf:
            if b"%PDF-" in pdf.read(1024):
                return True
    return False


def paper_directories(papers=None, public_only=False):
    """Index complete downloads by UUID, preferring PDFs already converted."""
    directories = {}
    for marker in sorted(DOWNLOADS.glob("*/*/meta.json")):
        directory = marker.parent
        if papers is not None and directory.name not in papers:
            continue
        if public_only and json.loads(marker.read_text()).get("access") == "restricted":
            continue
        if _has_pdf(directory):
            current = directories.get(directory.name)
            if current is None or (directory / "docling/figures.json").is_file():
                directories[directory.name] = directory
    return directories


def discover(session, public_only, refresh):
    units = list(dict.fromkeys((ROOT / "config" / "units.txt").read_text().split()))
    scope = {"units": units, "public_only": public_only, "selection": "all_publications"}
    saved = json.loads(INVENTORY.read_text()) if INVENTORY.exists() and not refresh else {}
    per_unit = saved["publications"] if saved.get("scope") == scope else {}
    for unit in units:
        if unit not in per_unit:
            query = f'entityType:Publication AND dc.description.sponsorship:"{unit}"'
            records = [metadata(item) for item in search_all_raw(query, session)]
            if len({item["uuid"] for item in records}) != len(records):
                raise ValueError(f"Infoscience repeated publication records for {unit}. Please retry.")
            per_unit[unit] = records
            write_json(INVENTORY, {"scope": scope, "publications": per_unit})
        print(f"{unit}: {len(per_unit[unit])} records", flush=True)
    papers = {}
    for unit, items in per_unit.items():
        for item in items:
            paper = papers.setdefault(item["uuid"], {**item, "units": []})
            if unit not in paper["units"]:
                paper["units"].append(unit)
    return papers


def download(public_only=False, refresh=False, *, paper_units=None):
    """Fetch accessible papers for the course units or for the supplied paper IDs."""
    load_dotenv(ROOT / ".env")
    load_dotenv(ROOT / ".env.infoscience")
    token = os.environ.get("INFOSCIENCE_TOKEN")
    if not public_only and not token:
        raise SystemExit("Set INFOSCIENCE_TOKEN in .env or use --public-only.")
    with requests.Session() as public, requests.Session() as authenticated:
        for session in (public, authenticated):
            session.headers.update({
                "Accept": "application/json",
                "User-Agent": "EPFL-ML4Science-Imaging/1.0 (+https://gitlab.epfl.ch/center-for-imaging/ml4science-2026)",
            })
            session.mount("https://", HTTPAdapter(max_retries=Retry(
                total=4, backoff_factor=1, status_forcelist=[429, 500, 502, 503, 504],
            )))
        active = public
        if not public_only:
            authenticated.headers["Authorization"] = f"Bearer {token}"
            try:
                status = get_json(authenticated, f"{BASE}/authn/status")
            except requests.RequestException as error:
                raise SystemExit(f"Could not check Infoscience authentication: {error}") from None
            if not status.get("authenticated"):
                raise SystemExit("Infoscience did not authenticate the token in .env.")
            active = authenticated
        targeted = paper_units is not None
        if targeted:
            papers = {uid: {"uuid": uid, "units": [unit]} for uid, unit in paper_units.items()}
        else:
            papers = discover(active, public_only, refresh)
        report_path = REPORT.with_name("split_download.json") if targeted else REPORT
        ready = paper_directories(papers, public_only)
        report = {"records": len(papers), "existing": len(ready), "downloaded": 0,
                  "no_accessible_pdf": [], "failed": {}}
        print(f"{len(papers)} unique records, {len(ready)} PDFs already downloaded", flush=True)
        try:
            for index, (uid, paper) in enumerate(papers.items(), start=1):
                try:
                    directory = ready.get(uid)
                    if directory is None:
                        directory = DOWNLOADS / paper["units"][0] / uid
                        access = download_files(paper, directory, active, public)
                        if access is None:
                            report["no_accessible_pdf"].append(uid)
                            continue
                        report["downloaded"] += 1
                    else:
                        if targeted:
                            continue
                        access = json.loads((directory / "meta.json").read_text()).get("access", "existing")
                    record = {**paper, "unit": directory.parent.name, "access": access}
                    marker = directory / "meta.json"
                    if not marker.exists() or json.loads(marker.read_text()) != record:
                        write_json(marker, record)
                    ready[uid] = directory
                except requests.HTTPError as error:
                    if error.response.status_code in {401, 403, 404}:
                        report["no_accessible_pdf"].append(uid)
                    else:
                        report["failed"][uid] = str(error)
                except (requests.RequestException, ValueError) as error:
                    report["failed"][uid] = str(error)
                    if isinstance(error, requests.exceptions.RetryError):
                        raise
                finally:
                    if index % 100 == 0:
                        write_json(report_path, report)
                        print(f"{index}/{len(papers)} examined, {report['downloaded']} PDFs downloaded", flush=True)
        finally:
            write_json(report_path, report)
        if report["failed"]:
            raise SystemExit(f"Download incomplete. See {report_path} and rerun.")
        return sorted(ready.values())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--public-only", action="store_true")
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args()
    download(args.public_only, args.refresh)
