from __future__ import annotations

from pathlib import Path

from PIL import Image

from translator_app.models.database import connect
from translator_app.services.excel_service import EXCEL_EXTENSIONS, ExcelServiceError, render_workbook_pages
from translator_app.services.ingest_service import IngestServiceError, get_document
from translator_app.settings import AppSettings

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}
PDF_EXTENSION = ".pdf"


class RenderServiceError(ValueError):
    pass


def render_document_pages(settings: AppSettings, document_id: int) -> list[int]:
    project_dir = Path(settings.project_dir)
    with connect(settings.db_path) as conn:
        try:
            document = get_document(conn, document_id)
        except IngestServiceError as exc:
            raise RenderServiceError(str(exc)) from exc

        source_path = Path(document["source_path"])
        if not source_path.exists():
            raise RenderServiceError(f"Source file not found: {source_path}")

        conn.execute("DELETE FROM pages WHERE document_id = ?", (document_id,))
        conn.commit()

    pages_dir = project_dir / str(document_id) / "pages"
    pages_dir.mkdir(parents=True, exist_ok=True)

    extension = source_path.suffix.lower()
    if extension == PDF_EXTENSION:
        rendered = _render_pdf(source_path, pages_dir, settings.pdf_render_dpi)
    elif extension in EXCEL_EXTENSIONS:
        rendered = _render_excel(source_path, pages_dir)
    elif extension in IMAGE_EXTENSIONS:
        rendered = [_normalize_image(source_path, pages_dir / "page_0001.png", settings.pdf_render_dpi)]
    else:
        raise RenderServiceError(f"Unsupported render input: {extension}")

    page_ids: list[int] = []
    with connect(settings.db_path) as conn:
        for page_index, (image_path, width, height) in enumerate(rendered):
            cursor = conn.execute(
                """
                INSERT INTO pages (document_id, page_index, image_path, width, height, status)
                VALUES (?, ?, ?, ?, ?, 'rendered')
                """,
                (document_id, page_index, str(image_path), width, height),
            )
            page_ids.append(cursor.lastrowid)
        conn.commit()

    return page_ids


def _render_pdf(source_path: Path, pages_dir: Path, render_dpi: int) -> list[tuple[Path, int, int]]:
    try:
        import pypdfium2 as pdfium
    except ImportError as exc:
        raise RenderServiceError("PDF rendering requires pypdfium2. Please install pypdfium2.") from exc

    rendered: list[tuple[Path, int, int]] = []
    try:
        pdf = pdfium.PdfDocument(source_path)
    except Exception as exc:
        raise RenderServiceError(f"Failed to open PDF: {exc}") from exc

    try:
        for page_index in range(len(pdf)):
            page = pdf[page_index]
            output_path = pages_dir / f"page_{page_index + 1:04d}.png"
            scale = render_dpi / 72.0
            bitmap = page.render(scale=scale).to_pil()
            image = bitmap.convert("RGB")
            image.save(output_path, format="PNG", dpi=(render_dpi, render_dpi))
            rendered.append((output_path, image.width, image.height))
            image.close()
            page.close()
    finally:
        pdf.close()

    if not rendered:
        raise RenderServiceError("PDF has no pages")
    return rendered


def _render_excel(source_path: Path, pages_dir: Path) -> list[tuple[Path, int, int]]:
    try:
        return render_workbook_pages(source_path, pages_dir)
    except ExcelServiceError as exc:
        raise RenderServiceError(str(exc)) from exc


def _normalize_image(source_path: Path, output_path: Path, render_dpi: int) -> tuple[Path, int, int]:
    try:
        with Image.open(source_path) as image:
            normalized = image.convert("RGB")
            normalized.save(output_path, format="PNG", dpi=(render_dpi, render_dpi))
            return output_path, normalized.width, normalized.height
    except Exception as exc:
        raise RenderServiceError(f"Failed to open image: {exc}") from exc
