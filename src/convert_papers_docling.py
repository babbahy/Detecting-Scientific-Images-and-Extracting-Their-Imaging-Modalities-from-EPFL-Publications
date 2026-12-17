"""The course Docling converter from main."""

import json
import logging
from pathlib import Path

from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling.document_converter import DocumentConverter, PdfFormatOption
from pypdfium2 import PdfDocument


logger = logging.getLogger(__name__)

DOWNLOADS_DIR = Path(__file__).resolve().parents[1] / "downloads"
PAGE_BATCH_SIZE = 32
MAX_PAGES = 500


def build_converter(document_timeout: float = 600) -> DocumentConverter:
    pipeline_options = PdfPipelineOptions()
    pipeline_options.generate_picture_images = True
    pipeline_options.images_scale = 2.0
    pipeline_options.do_picture_classification = True
    pipeline_options.do_ocr = False
    pipeline_options.do_table_structure = False
    pipeline_options.document_timeout = document_timeout

    return DocumentConverter(
        format_options={
            InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options)
        }
    )


def convert_pdf(
    source: str | Path, converter: DocumentConverter | None = None
) -> Path:
    """Convert a PDF with docling; save markdown, figures and figures.json
    in a `docling/` folder next to the PDF. Returns that folder.

    Pass an existing `converter` to avoid reloading the models on every call."""
    source = Path(source)
    out_dir = source.parent / "docling"
    out_dir.mkdir(parents=True, exist_ok=True)

    converter = converter or build_converter()

    with PdfDocument(source) as pdf:
        page_count = len(pdf)
    if not 1 <= page_count <= MAX_PAGES:
        raise ValueError(f"Expected 1–{MAX_PAGES} pages in {source.name}, got {page_count}.")

    fig_dir = out_dir / "figures"
    fig_dir.mkdir(exist_ok=True)

    markdown = []
    records = []
    # Docling retains rendered pages until it has cropped the pictures.
    for first in range(1, page_count + 1, PAGE_BATCH_SIZE):
        last = min(first + PAGE_BATCH_SIZE - 1, page_count)
        result = converter.convert(
            source, max_file_size=200 * 1024 * 1024, max_num_pages=MAX_PAGES, page_range=(first, last)
        )
        if result.status.value not in {"success", "partial_success"}:
            raise ValueError(f"Docling returned {result.status.value} for {source.name} on pages {first}–{last}.")
        doc = result.document
        markdown.append(doc.export_to_markdown())
        for pic in doc.pictures:
            number = len(records) + 1
            cls = pic.meta.classification if pic.meta else None
            preds = sorted(cls.predictions, key=lambda p: -p.confidence) if cls else []
            img = pic.get_image(doc)
            img_path = fig_dir / f"fig{number:02d}.png"
            if img is not None:
                img.save(img_path)

            records.append({
                "id": number,
                "image": img_path.name if img is not None else None,
                "width": img.width if img is not None else None,
                "height": img.height if img is not None else None,
                "page": pic.prov[0].page_no if pic.prov else None,
                "caption": pic.caption_text(doc),
                "classes": [
                    {"label": p.class_name, "confidence": round(float(p.confidence), 4)}
                    for p in preds
                ],
            })
        del doc, result

    (out_dir / f"{source.stem}.md").write_text("\n\n".join(markdown), encoding="utf-8")
    temporary = out_dir / "figures.json.tmp"
    temporary.write_text(json.dumps(records, indent=2), encoding="utf-8")
    temporary.replace(out_dir / "figures.json")
    return out_dir


def convert_unit(unit: str, downloads_dir: str | Path = DOWNLOADS_DIR):
    """Run convert_pdf on all PDFs of downloads_dir / unit / <uuid> / *.pdf.

    Yields (idx, n_pdfs, pdf_path) after each PDF. Already converted PDFs
    (figures.json exists, it is written last) are skipped; failures are
    logged and the next PDF is processed.
    """
    pdfs = sorted((Path(downloads_dir) / unit).glob("*/*.pdf"))
    converter = build_converter()  # load the models once for the whole unit

    for idx, pdf in enumerate(pdfs):
        if (pdf.parent / "docling" / "figures.json").exists():
            logger.info("Skipping %s: already converted", pdf)
        else:
            try:
                convert_pdf(pdf, converter)
            except Exception as e:
                logger.error("Conversion failed for %s: %s", pdf, e)
        yield idx, len(pdfs), pdf


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(Path(__file__).resolve().parents[1] / "docling_errors.log"),
        ],
    )

    # Each folder in downloads/ is a unit
    units = sorted(p.name for p in DOWNLOADS_DIR.iterdir() if p.is_dir())

    for unit in units:
        print(f"=== Unit: {unit} ===")
        for idx, n_pdfs, pdf in convert_unit(unit):
            print(f"Converting PDF: {idx+1} / {n_pdfs} [{pdf.name}]")
