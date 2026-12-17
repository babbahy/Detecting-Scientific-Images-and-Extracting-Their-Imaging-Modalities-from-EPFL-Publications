"""Checks on pipeline.py that need no network, model or Docling: the download step against a fake Infoscience."""
import contextlib
import io
import json
import sys
import tempfile
import unittest
import uuid
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import download_papers_infoscience_api as infoscience  # noqa: E402
import pipeline  # noqa: E402


def item(pages=2, accessible=True, title="A paper"):
    return {"uuid": str(uuid.uuid4()), "pages": pages, "accessible": accessible,
            "metadata": {"dc.title": [{"value": title}], "dc.date.issued": [{"value": "2024-02-20"}]}}


def fake_download_files(item, directory, session, public):
    if not item["accessible"]:
        return None
    from pypdfium2 import PdfDocument

    directory.mkdir(parents=True, exist_ok=True)
    pdf = PdfDocument.new()
    for _ in range(item["pages"]):
        pdf.new_page(200, 200)
    pdf.save(directory / "paper.pdf")
    return "public"


class DownloadTest(unittest.TestCase):
    def run_download(self, records, work, **options):
        args = SimpleArgs(**{"units": list(records), "papers": None, "new_only": False, "max_pages": None, **options})
        calls = []

        def counting(item, directory, session, public):
            calls.append(item["uuid"])
            return fake_download_files(item, directory, session, public)

        def search(query, session):
            unit = query.split('"')[1]
            yield from records[unit]

        with mock.patch.object(pipeline, "infoscience_sessions", return_value=(None, None)), \
                mock.patch.object(infoscience, "search_all_raw", search), \
                mock.patch.object(infoscience, "download_files", counting), \
                contextlib.redirect_stdout(io.StringIO()):
            pipeline.download(args, pipeline.Workspace(work))
        return calls

    def test_limits_shared_papers_and_resume(self):
        shared = item(title="Shared")
        records = {
            "LBEN": [shared, item(accessible=False), item(pages=40), item(), item()],
            "LSENS": [shared, item(), item()],
        }
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            self.run_download(records, work, papers=2, max_pages=30)
            ws = pipeline.Workspace(work)
            folders = {folder.name: folder for folder in ws.papers()}
            # LBEN: the shared paper, then the inaccessible and the 40-page one are skipped, then one more.
            self.assertEqual(sorted(f.parent.name for f in folders.values()), ["LBEN", "LBEN", "LSENS"])
            meta = json.loads((folders[shared["uuid"]] / "meta.json").read_text())
            self.assertEqual(meta["units"], ["LBEN", "LSENS"])      # stored once, under the first lab
            self.assertEqual(meta["title"], "Shared")
            self.assertNotIn(records["LBEN"][2]["uuid"], folders)    # longer than --max-pages, removed
            report = json.loads((ws.ingest / "download_report.json").read_text())
            self.assertEqual(report["units"]["LBEN"]["papers"], 2)
            self.assertEqual(report["too_long"], [records["LBEN"][2]["uuid"]])
            # A second run downloads nothing again.
            calls = self.run_download(records, work, papers=2, max_pages=30)
            self.assertEqual(calls, [records["LBEN"][1]["uuid"], records["LBEN"][2]["uuid"]])
            self.assertEqual(len(ws.papers()), 3)

    def test_new_only_skips_dataset_papers(self):
        known, fresh = item(), item()
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(pipeline, "dataset_papers", return_value={known["uuid"]}):
            self.run_download({"LBEN": [known, fresh]}, Path(tmp), new_only=True)
            self.assertEqual([f.name for f in pipeline.Workspace(Path(tmp)).papers()], [fresh["uuid"]])


class SimpleArgs:
    def __init__(self, **values):
        self.__dict__.update(values)


class CommandLineTest(unittest.TestCase):
    def test_work_must_be_inside_repository(self):
        with self.assertRaises(SystemExit):
            pipeline.main(["status", "--work", "/"])


if __name__ == "__main__":
    unittest.main()
