from __future__ import annotations

import json
import logging
import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from statistics import median

from translator_app.models.database import connect
from translator_app.models.schemas import BoundingBox, OCRBlock
from translator_app.services.excel_service import EXCEL_EXTENSIONS, ExcelServiceError, extract_workbook_page_blocks
from translator_app.services.render_service import IMAGE_EXTENSIONS, PDF_EXTENSION
from translator_app.settings import AppSettings

logger = logging.getLogger(__name__)

DEFAULT_IGNORED_OCR_TEXTS = frozenset({"#REF!", "，", ","})


class OCRServiceError(ValueError):
    pass


@dataclass(frozen=True)
class PdfGlyph:
    index: int
    line_index: int
    char: str
    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def cx(self) -> float:
        return (self.x1 + self.x2) / 2

    @property
    def cy(self) -> float:
        return (self.y1 + self.y2) / 2

    @property
    def width(self) -> float:
        return max(0.1, self.x2 - self.x1)

    @property
    def height(self) -> float:
        return max(0.1, self.y2 - self.y1)


@dataclass(frozen=True)
class TextRun:
    text: str
    bbox: BoundingBox
    confidence: float = 1.0


@dataclass(frozen=True)
class _RunWithId:
    id: int
    run: TextRun


class PdfTextLayerService:
    def recognize_page(
        self,
        pdf_path: str | Path,
        page_index: int,
        rendered_width: int,
        rendered_height: int,
    ) -> list[OCRBlock]:
        try:
            import pypdfium2 as pdfium
        except ImportError as exc:
            raise OCRServiceError("PDF 文字层提取需要安装 pypdfium2。") from exc

        try:
            pdf = pdfium.PdfDocument(pdf_path)
        except Exception as exc:
            raise OCRServiceError(f"无法打开 PDF：{exc}") from exc

        try:
            if page_index < 0 or page_index >= len(pdf):
                raise OCRServiceError(f"PDF 页码不存在：{page_index + 1}")
            page = pdf[page_index]
            try:
                text_page = page.get_textpage()
                try:
                    blocks = _extract_text_lines(text_page, page, rendered_width, rendered_height)
                finally:
                    text_page.close()
            finally:
                page.close()
        finally:
            pdf.close()

        return blocks


def is_ignored_ocr_text(text: str) -> bool:
    return _normalize_ignored_ocr_text(text) in DEFAULT_IGNORED_OCR_TEXTS


def _normalize_ignored_ocr_text(text: str) -> str:
    compact = " ".join((text or "").split())
    return compact.replace("！", "!").upper()


class ExcelTextService:
    def recognize_page(self, source_path: str | Path, page_index: int) -> list[OCRBlock]:
        try:
            blocks = extract_workbook_page_blocks(source_path, page_index)
        except ExcelServiceError as exc:
            raise OCRServiceError(str(exc)) from exc
        if not blocks:
            raise OCRServiceError("Excel 工作表没有可提取文本。")
        return blocks


class PaddleOCRService:
    def __init__(self, lang: str = "en", engine=None) -> None:
        self.lang = lang or "en"
        if engine is not None:
            self._engine = engine
            return
        try:
            from paddleocr import PaddleOCR
        except ImportError as exc:
            raise OCRServiceError("PaddleOCR 需要先安装 OCR 依赖：pip install -e .[ocr]") from exc
        try:
            self._engine = PaddleOCR(
                lang=self.lang,
                use_doc_orientation_classify=False,
                use_doc_unwarping=False,
                use_textline_orientation=False,
            )
        except TypeError:
            self._engine = PaddleOCR(lang=self.lang)

    def recognize_page(self, image_path: str | Path, rendered_width: int, rendered_height: int) -> list[OCRBlock]:
        try:
            result = self._engine.ocr(str(image_path))
        except Exception as exc:
            raise OCRServiceError(f"PaddleOCR 识别失败：{exc}") from exc
        return _paddle_ocr_result_to_blocks(result, rendered_width, rendered_height, self.lang)


def _normalize_ocr_provider(provider: str) -> str:
    normalized = (provider or "pdf_text").strip().lower().replace("-", "_")
    if normalized in {"pdf_text", "pdftext"}:
        return "pdf_text"
    if normalized in {"paddle", "paddle_ocr", "paddleocr"}:
        return "paddleocr"
    if normalized in {"auto", "hybrid"}:
        return "hybrid"
    raise OCRServiceError(f"不支持的 OCR_PROVIDER：{provider}")


def _paddle_ocr_result_to_blocks(result, rendered_width: int, rendered_height: int, lang: str) -> list[OCRBlock]:
    blocks: list[OCRBlock] = []
    results = result if isinstance(result, list) else [result]
    for item in results:
        if _is_paddle_result_mapping(item):
            blocks.extend(_paddle_result_mapping_to_blocks(item, rendered_width, rendered_height, lang))
            continue
        for line in _iter_paddle_lines(item):
            block = _paddle_line_to_block(line, rendered_width, rendered_height, lang)
            if block is not None:
                blocks.append(block)
    return blocks


def _is_paddle_result_mapping(value) -> bool:
    return hasattr(value, "get") and value.get("rec_texts") is not None


def _paddle_result_mapping_to_blocks(result, rendered_width: int, rendered_height: int, lang: str) -> list[OCRBlock]:
    texts = list(result.get("rec_texts") or [])
    scores = list(result.get("rec_scores") or [])
    polygons = list(result.get("rec_polys") or result.get("dt_polys") or [])
    boxes = result.get("rec_boxes")
    blocks: list[OCRBlock] = []
    for index, text in enumerate(texts):
        polygon = _paddle_polygon_from_result(index, polygons, boxes)
        confidence = scores[index] if index < len(scores) else 1.0
        block = _paddle_values_to_block(text, polygon, confidence, rendered_width, rendered_height, lang)
        if block is not None:
            blocks.append(block)
    return blocks


def _paddle_polygon_from_result(index: int, polygons: list, boxes) -> list[list[float]]:
    if index < len(polygons):
        return [[float(point[0]), float(point[1])] for point in polygons[index]]
    if boxes is not None and index < len(boxes):
        box = boxes[index]
        x1, y1, x2, y2 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
        return [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]
    return []


def _iter_paddle_lines(result):
    if not result or isinstance(result, (str, bytes)) or _is_paddle_result_mapping(result):
        return
    if _is_paddle_line(result):
        yield result
        return
    if not isinstance(result, (list, tuple)):
        return
    for item in result:
        if not item or isinstance(item, (str, bytes)):
            continue
        if _is_paddle_line(item):
            yield item
        else:
            yield from _iter_paddle_lines(item)


def _is_paddle_line(value) -> bool:
    if not isinstance(value, (list, tuple)) or len(value) < 2:
        return False
    return _looks_like_polygon(value[0]) and isinstance(value[1], (list, tuple)) and len(value[1]) >= 2


def _looks_like_polygon(value) -> bool:
    return isinstance(value, (list, tuple)) and bool(value) and all(
        isinstance(point, (list, tuple)) and len(point) >= 2 for point in value
    )


def _paddle_line_to_block(line, rendered_width: int, rendered_height: int, lang: str) -> OCRBlock | None:
    polygon = [[float(point[0]), float(point[1])] for point in line[0]]
    return _paddle_values_to_block(line[1][0], polygon, line[1][1], rendered_width, rendered_height, lang)


def _paddle_values_to_block(
    text_value,
    polygon: list[list[float]],
    confidence_value,
    rendered_width: int,
    rendered_height: int,
    lang: str,
) -> OCRBlock | None:
    text = str(text_value).strip()
    if not text or not polygon:
        return None
    try:
        confidence = float(confidence_value)
    except (TypeError, ValueError):
        confidence = 1.0
    x_values = [point[0] for point in polygon]
    y_values = [point[1] for point in polygon]
    bbox = BoundingBox(
        _clamp_float(min(x_values), 0.0, float(rendered_width)),
        _clamp_float(min(y_values), 0.0, float(rendered_height)),
        _clamp_float(max(x_values), 0.0, float(rendered_width)),
        _clamp_float(max(y_values), 0.0, float(rendered_height)),
    )
    return OCRBlock(
        text=text,
        bbox=bbox,
        confidence=max(0.0, min(1.0, confidence)),
        layout_kind="line",
        layout_confidence=max(0.0, min(1.0, confidence)),
        layout_metadata={
            "source": "paddleocr",
            "provider_lang": lang,
            "polygon": polygon,
            "rec_confidence": confidence,
        },
    )


def _clamp_float(value: float, minimum: float, maximum: float) -> float:
    return max(minimum, min(maximum, value))


def recognize_pages_to_segments(
    db_path: str | Path,
    settings: AppSettings,
    document_id: int,
    page_ids: list[int] | None = None,
    replace_existing: bool = True,
    cancel_check: Callable[[], None] | None = None,
) -> int:
    inserted = 0
    with connect(db_path) as conn:
        filters = ["p.document_id = ?", "p.status != 'skipped'"]
        params: list[int] = [document_id]
        if page_ids is not None:
            if not page_ids:
                return 0
            placeholders = ", ".join("?" for _ in page_ids)
            filters.append(f"p.id IN ({placeholders})")
            params.extend(page_ids)

        pages = conn.execute(
            f"""
            SELECT p.id, p.page_index, p.image_path, p.width, p.height, d.source_path
            FROM pages p
            JOIN documents d ON d.id = p.document_id
            WHERE {' AND '.join(filters)}
            ORDER BY p.page_index
            """,
            params,
        ).fetchall()
        if not pages:
            raise OCRServiceError("文档还没有可处理的渲染页面。")

        if not replace_existing:
            candidate_ids = [page["id"] for page in pages]
            placeholders = ", ".join("?" for _ in candidate_ids)
            existing_rows = conn.execute(
                f"""
                SELECT page_id
                FROM segments
                WHERE page_id IN ({placeholders})
                GROUP BY page_id
                """,
                candidate_ids,
            ).fetchall()
            existing_page_ids = {row["page_id"] for row in existing_rows}
            pages = [page for page in pages if page["id"] not in existing_page_ids]
            if not pages:
                return 0

        source_path = Path(pages[0]["source_path"])
        extension = source_path.suffix.lower()
        provider = _normalize_ocr_provider(settings.ocr_provider)
        if extension in EXCEL_EXTENSIONS:
            service = ExcelTextService()
        elif extension == PDF_EXTENSION:
            service = PaddleOCRService(settings.ocr_lang) if provider == "paddleocr" else PdfTextLayerService()
        elif extension in IMAGE_EXTENSIONS:
            if provider == "pdf_text":
                raise OCRServiceError(
                    "图片 OCR 需要启用 PaddleOCR：请设置 OCR_PROVIDER=paddleocr，并安装 OCR 依赖。"
                )
            service = PaddleOCRService(settings.ocr_lang)
        else:
            raise OCRServiceError(f"不支持的 OCR 输入格式：{extension or 'unknown'}")

        page_blocks: list[tuple[int, list[OCRBlock]]] = []
        for page in pages:
            if cancel_check:
                cancel_check()
            if isinstance(service, PdfTextLayerService):
                blocks = service.recognize_page(
                    source_path,
                    page["page_index"],
                    page["width"],
                    page["height"],
                )
            elif isinstance(service, PaddleOCRService):
                blocks = service.recognize_page(page["image_path"], page["width"], page["height"])
            else:
                blocks = service.recognize_page(source_path, page["page_index"])
            if cancel_check:
                cancel_check()
            page_blocks.append((page["id"], blocks))

        if not any(blocks for _, blocks in page_blocks) and provider == "hybrid" and extension == PDF_EXTENSION:
            paddle_service = PaddleOCRService(settings.ocr_lang)
            page_blocks = []
            for page in pages:
                if cancel_check:
                    cancel_check()
                blocks = paddle_service.recognize_page(page["image_path"], page["width"], page["height"])
                if cancel_check:
                    cancel_check()
                page_blocks.append((page["id"], blocks))

        if not any(blocks for _, blocks in page_blocks):
            if extension == PDF_EXTENSION and provider == "pdf_text":
                raise OCRServiceError(
                    "PDF 没有可提取的文字层。请上传可复制文字的 PDF，或设置 OCR_PROVIDER=paddleocr/hybrid 后使用视觉 OCR。"
                )
            raise OCRServiceError("没有提取到可翻译文本。")

        if cancel_check:
            cancel_check()
        target_page_ids = [page_id for page_id, _ in page_blocks]
        if replace_existing:
            placeholders = ", ".join("?" for _ in target_page_ids)
            conn.execute(f"DELETE FROM segments WHERE page_id IN ({placeholders})", target_page_ids)
        for page_id, blocks in page_blocks:
            visible_blocks = [block for block in blocks if not is_ignored_ocr_text(block.text)]
            for segment_index, block in enumerate(visible_blocks):
                conn.execute(
                    """
                    INSERT INTO segments (
                        document_id, page_id, segment_index, source_text,
                        x1, y1, x2, y2, ocr_confidence,
                        layout_kind, layout_group_key, layout_row, layout_column,
                        layout_rowspan, layout_colspan, layout_confidence, layout_metadata, layout_source,
                        translation_status, review_status, layout_status
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'pending', 'unreviewed', 'pending')
                    """,
                    (
                        document_id,
                        page_id,
                        segment_index,
                        block.text,
                        block.bbox.x1,
                        block.bbox.y1,
                        block.bbox.x2,
                        block.bbox.y2,
                        block.confidence,
                        block.layout_kind,
                        block.layout_group_key,
                        block.layout_row,
                        block.layout_column,
                        block.layout_rowspan,
                        block.layout_colspan,
                        block.layout_confidence,
                        json.dumps(block.layout_metadata, ensure_ascii=False) if block.layout_metadata else None,
                        _ocr_block_layout_source(block),
                    ),
                )
                inserted += 1
        conn.commit()
    return inserted


def _ocr_block_layout_source(block: OCRBlock) -> str:
    metadata = block.layout_metadata or {}
    source = metadata.get("source")
    if isinstance(source, str) and source.startswith("paddleocr"):
        return "paddleocr"
    if isinstance(source, str) and source.startswith("excel_"):
        return "excel"
    if block.layout_kind.startswith("excel_"):
        return "excel"
    return "ocr"


def _extract_text_lines(text_page, page, rendered_width: int, rendered_height: int) -> list[OCRBlock]:
    page_width, page_height = page.get_size()
    scale_x = rendered_width / page_width if page_width else 1.0
    scale_y = rendered_height / page_height if page_height else 1.0
    glyphs = _extract_pdf_glyphs(text_page, page_height, scale_x, scale_y, rendered_width, rendered_height)
    glyphs = _filter_duplicate_pdf_glyphs(glyphs)
    if not glyphs:
        return []

    median_width = median(g.width for g in glyphs)
    median_height = median(g.height for g in glyphs)
    horizontal, vertical = _split_orientation(glyphs, median_width, median_height)
    if _should_force_horizontal(glyphs, horizontal, vertical, median_height):
        logger.warning(
            "PDF OCR detected suspicious vertical Latin text; falling back to horizontal grouping. "
            "glyphs=%s horizontal=%s vertical=%s",
            len(glyphs),
            len(horizontal),
            len(vertical),
        )
        horizontal = glyphs
        vertical = []
    logger.debug(
        "PDF OCR glyph split: glyphs=%s horizontal=%s vertical=%s median_width=%.2f median_height=%.2f",
        len(glyphs),
        len(horizontal),
        len(vertical),
        median_width,
        median_height,
    )

    runs: list[TextRun] = []
    runs.extend(_group_horizontal_glyphs(horizontal, median_width, median_height, rendered_width, text_page))
    runs.extend(_group_vertical_glyphs(vertical, median_width, median_height))
    runs = _merge_neighboring_horizontal_runs(runs, median_height)
    runs = _filter_contained_duplicate_runs(runs, median_height)
    runs.sort(key=lambda run: (run.bbox.y1, run.bbox.x1))

    blocks = _structure_pdf_runs(runs, median_width, median_height, rendered_width, rendered_height)
    return _filter_duplicate_ocr_blocks(blocks, median_height)


def _extract_pdf_glyphs(
    text_page,
    page_height: float,
    scale_x: float,
    scale_y: float,
    rendered_width: int,
    rendered_height: int,
) -> list[PdfGlyph]:
    glyphs: list[PdfGlyph] = []
    line_index = 0
    for index in range(text_page.count_chars()):
        char = text_page.get_text_range(index, 1)
        if char in {"\r", "\n"}:
            line_index += 1
            continue
        if not char or char.isspace():
            continue
        try:
            left, bottom, right, top = text_page.get_charbox(index)
        except Exception:
            continue
        x1, y1, x2, y2 = _pdf_box_to_image_box(
            left,
            bottom,
            right,
            top,
            page_height,
            scale_x,
            scale_y,
            rendered_width,
            rendered_height,
        )
        if x2 <= x1 or y2 <= y1:
            continue
        glyphs.append(PdfGlyph(index=index, line_index=line_index, char=char, x1=x1, y1=y1, x2=x2, y2=y2))
    return glyphs


def _filter_duplicate_pdf_glyphs(glyphs: list[PdfGlyph]) -> list[PdfGlyph]:
    kept: list[PdfGlyph] = []
    for glyph in sorted(glyphs, key=lambda item: (item.index, item.y1, item.x1)):
        duplicate_index = next(
            (
                index
                for index, kept_glyph in enumerate(kept)
                if _is_duplicate_pdf_glyph(glyph, kept_glyph)
            ),
            None,
        )
        if duplicate_index is None:
            kept.append(glyph)
    kept.sort(key=lambda item: item.index)
    return kept


def _is_duplicate_pdf_glyph(candidate: PdfGlyph, existing: PdfGlyph) -> bool:
    if candidate.char.casefold() != existing.char.casefold():
        return False
    candidate_box = _glyph_box(candidate)
    existing_box = _glyph_box(existing)
    overlap = _bbox_overlap_area(candidate_box, existing_box)
    if overlap <= 0:
        return False
    min_area = min(_bbox_area(candidate_box), _bbox_area(existing_box))
    if min_area <= 0 or overlap < min_area * 0.78:
        return False
    center_tolerance = max(0.9, min(candidate.width, existing.width, candidate.height, existing.height) * 0.35)
    return abs(candidate.cx - existing.cx) <= center_tolerance and abs(candidate.cy - existing.cy) <= center_tolerance


def _split_orientation(
    glyphs: list[PdfGlyph], median_width: float, median_height: float) -> tuple[list[PdfGlyph], list[PdfGlyph]]:
    protected_horizontal = _protected_horizontal_glyphs(glyphs, median_width, median_height)
    horizontal: list[PdfGlyph] = []
    vertical: list[PdfGlyph] = []
    for glyph in glyphs:
        if glyph in protected_horizontal:
            horizontal.append(glyph)
            continue
        if _has_strong_vertical_column_support(glyph, glyphs, median_width, median_height):
            vertical.append(glyph)
        else:
            horizontal.append(glyph)
    return horizontal, vertical


def _protected_horizontal_glyphs(
    glyphs: list[PdfGlyph], median_width: float, median_height: float
) -> set[PdfGlyph]:
    protected: set[PdfGlyph] = set()
    for row in _split_horizontal_visual_rows(glyphs, median_height):
        if _is_plausible_horizontal_row(row, median_width, median_height):
            protected.update(row)
    return protected


def _is_plausible_horizontal_row(row: list[PdfGlyph], median_width: float, median_height: float) -> bool:
    if len(row) < 2:
        return False
    bbox = _glyphs_bbox(row)
    row_width = bbox.width
    row_height = max(0.1, bbox.height)
    latin_count = sum(1 for glyph in row if _is_latin_text_char(glyph.char))
    min_width = max(median_width * 1.8, median_height * 0.9, 6.0)
    if row_width < min_width:
        return False
    if row_width <= row_height * 1.2 and latin_count:
        return False
    if latin_count >= 2:
        return True
    return row_width > max(row_height * 1.8, median_width * 2.5)


def _has_strong_vertical_column_support(
    glyph: PdfGlyph, glyphs: list[PdfGlyph], median_width: float, median_height: float
) -> bool:
    horizontal_neighbors = _count_horizontal_neighbors(glyph, glyphs, median_width, median_height)
    if horizontal_neighbors:
        return False

    x_tolerance = max(1.5, min(glyph.width, median_width) * 0.55)
    max_gap = max(median_height * 2.0, glyph.height * 2.0, 12.0)
    column = _vertical_column_for_glyph(glyph, glyphs, x_tolerance, max_gap)
    if len(column) < 3:
        return False

    column_bbox = _glyphs_bbox(column)
    if column_bbox.height <= column_bbox.width * 2.8:
        return False

    x_spread = max(candidate.cx for candidate in column) - min(candidate.cx for candidate in column)
    if x_spread > max(2.0, median_width * 0.75):
        return False

    if _is_latin_text_char(glyph.char):
        latin_count = sum(1 for candidate in column if _is_latin_text_char(candidate.char))
        if latin_count >= len(column) * 0.75:
            return False
        return len(column) >= 4 and column_bbox.height > column_bbox.width * 4.0

    return True


def _vertical_column_for_glyph(
    glyph: PdfGlyph, glyphs: list[PdfGlyph], x_tolerance: float, max_gap: float
) -> list[PdfGlyph]:
    column = [candidate for candidate in glyphs if abs(candidate.cx - glyph.cx) <= x_tolerance]
    if len(column) <= 1:
        return column
    column.sort(key=lambda candidate: candidate.cy)
    glyph_position = column.index(glyph)

    connected = [glyph]
    previous = glyph
    for candidate in reversed(column[:glyph_position]):
        if previous.y1 - candidate.y2 > max_gap:
            break
        connected.append(candidate)
        previous = candidate

    previous = glyph
    for candidate in column[glyph_position + 1 :]:
        if candidate.y1 - previous.y2 > max_gap:
            break
        connected.append(candidate)
        previous = candidate

    connected.sort(key=lambda candidate: candidate.cy)
    return connected


def _count_horizontal_neighbors(
    glyph: PdfGlyph, glyphs: list[PdfGlyph], median_width: float, median_height: float
) -> int:
    count = 0
    y_tolerance = max(2.0, min(glyph.height, median_height) * 0.55)
    max_gap = max(median_width * 4.0, glyph.width * 4.0, 18.0)
    for candidate in glyphs:
        if candidate is glyph:
            continue
        if abs(candidate.cy - glyph.cy) > y_tolerance and _vertical_overlap_ratio(glyph, candidate) < 0.45:
            continue
        gap = max(candidate.x1 - glyph.x2, glyph.x1 - candidate.x2, 0.0)
        if gap <= max_gap:
            count += 1
    return count


def _count_vertical_neighbors(
    glyph: PdfGlyph, glyphs: list[PdfGlyph], median_width: float, median_height: float
) -> int:
    count = 0
    x_tolerance = max(2.0, min(glyph.width, median_width) * 0.9)
    max_gap = max(median_height * 3.2, glyph.height * 3.2, 18.0)
    for candidate in glyphs:
        if candidate is glyph:
            continue
        if abs(candidate.cx - glyph.cx) > x_tolerance:
            continue
        gap = max(candidate.y1 - glyph.y2, glyph.y1 - candidate.y2, 0.0)
        if gap <= max_gap:
            count += 1
    return count


def _should_force_horizontal(
    glyphs: list[PdfGlyph], horizontal: list[PdfGlyph], vertical: list[PdfGlyph], median_height: float
) -> bool:
    if not vertical:
        return False
    latin_total = sum(1 for glyph in glyphs if _is_latin_text_char(glyph.char))
    if latin_total < 4:
        return False
    vertical_latin = sum(1 for glyph in vertical if _is_latin_text_char(glyph.char))
    if vertical_latin >= 3 and vertical_latin / latin_total >= 0.12:
        return True
    plausible_rows = [
        row
        for row in _split_horizontal_visual_rows(glyphs, median_height)
        if len(row) >= 2 and sum(1 for glyph in row if _is_latin_text_char(glyph.char)) >= 2
    ]
    return len(plausible_rows) >= 2 and vertical_latin >= 2


def _is_latin_text_char(char: str) -> bool:
    return char.isascii() and (char.isalnum() or char in "&%#@+-=/\\.,:;!?()[]{}<>_'\"*")


def _split_horizontal_visual_rows(glyphs: list[PdfGlyph], median_height: float) -> list[list[PdfGlyph]]:
    if not glyphs:
        return []

    rows: list[list[PdfGlyph]] = []
    for glyph in sorted(glyphs, key=lambda item: (item.cy, item.x1, item.index)):
        best_row_index: int | None = None
        best_score = 0.0
        for row_index, row in enumerate(rows):
            score = _visual_row_match_score(glyph, row, median_height)
            if score > best_score:
                best_row_index = row_index
                best_score = score

        if best_row_index is None or best_score < 1.0:
            rows.append([glyph])
        else:
            rows[best_row_index].append(glyph)

    for row in rows:
        row.sort(key=lambda item: (item.x1, item.cx, item.index))
    rows.sort(key=lambda row: (median(item.cy for item in row), min(item.x1 for item in row)))
    return rows


def _visual_row_match_score(glyph: PdfGlyph, row: list[PdfGlyph], median_height: float) -> float:
    row_y1 = median(item.y1 for item in row)
    row_y2 = median(item.y2 for item in row)
    row_cy = median(item.cy for item in row)
    row_height = max(0.1, row_y2 - row_y1)
    overlap = max(0.0, min(glyph.y2, row_y2) - max(glyph.y1, row_y1))
    overlap_ratio = overlap / max(0.1, min(glyph.height, row_height))
    center_distance = abs(glyph.cy - row_cy)
    center_tolerance = max(2.0, min(glyph.height, row_height, median_height) * 0.55)
    same_pdf_line = any(item.line_index == glyph.line_index for item in row)
    same_line_tolerance = max(center_tolerance, median_height * 0.95)
    if overlap_ratio >= 0.45:
        return 2.0 + overlap_ratio
    if same_pdf_line and center_distance <= same_line_tolerance:
        return 1.6 + (same_line_tolerance - center_distance) / same_line_tolerance
    latin_tolerance = max(center_tolerance, median_height * 0.85)
    if _is_latin_row_continuation(glyph, row) and center_distance <= latin_tolerance:
        return 1.05 + (latin_tolerance - center_distance) / latin_tolerance
    if center_distance <= center_tolerance:
        return 1.0 + (center_tolerance - center_distance) / center_tolerance
    return 0.0


def _is_latin_row_continuation(glyph: PdfGlyph, row: list[PdfGlyph]) -> bool:
    if not _is_latin_text_char(glyph.char):
        return False
    latin_row = [item for item in row if _is_latin_text_char(item.char)]
    if not latin_row:
        return False
    row_left = min(item.x1 for item in latin_row)
    row_right = max(item.x2 for item in latin_row)
    median_width = median(item.width for item in latin_row)
    gap = max(row_left - glyph.x2, glyph.x1 - row_right, 0.0)
    if gap > max(median_width * 3.0, glyph.width * 3.0, 18.0):
        return False
    row_center = median(item.cy for item in latin_row)
    y_slack = max(glyph.height, median(item.height for item in latin_row)) * 0.7
    return abs(glyph.cy - row_center) <= y_slack


def _vertical_overlap_ratio(first: PdfGlyph, second: PdfGlyph) -> float:
    overlap = max(0.0, min(first.y2, second.y2) - max(first.y1, second.y1))
    return overlap / max(0.1, min(first.height, second.height))


def _group_horizontal_glyphs(
    glyphs: list[PdfGlyph],
    median_width: float,
    median_height: float,
    rendered_width: int,
    text_page=None,
) -> list[TextRun]:
    if not glyphs:
        return []
    rows = _split_horizontal_visual_rows(glyphs, median_height)
    runs: list[TextRun] = []
    for row in rows:
        row.sort(key=lambda item: (item.x1, item.cx, item.index))
        current: list[PdfGlyph] = []
        previous: PdfGlyph | None = None
        row_width = median(glyph.width for glyph in row)
        row_height = median(glyph.height for glyph in row)
        positive_gaps = [
            row[index].x1 - row[index - 1].x2
            for index in range(1, len(row))
            if row[index].x1 - row[index - 1].x2 > 0
        ]
        gap_median = median(positive_gaps) if len(positive_gaps) >= 3 else 0.0
        split_gap = max(row_width * 5.0, row_height * 1.6, median_width * 4.2, 18.0)
        word_gap = max(row_width * 0.55, median_width * 0.5, gap_median * 2.2, 5.0)
        for glyph in row:
            if previous is not None:
                gap = glyph.x1 - previous.x2
                union_width = max(g.x2 for g in current + [glyph]) - min(g.x1 for g in current + [glyph])
                should_split = (
                    gap > split_gap
                    or (gap > row_width * 3.5 and union_width > rendered_width * 0.35)
                    or _should_split_table_column_gap(current, glyph, gap, row_width, row_height, rendered_width)
                )
                if should_split:
                    _append_run_from_glyphs(runs, current, median_height, text_page=text_page)
                    current = []
                elif _should_split_on_pdf_line_change(current, previous, glyph):
                    _append_run_from_glyphs(runs, current, median_height, text_page=text_page)
                    current = []
                elif gap > word_gap and current:
                    current.append(
                        PdfGlyph(
                            index=glyph.index - 1,
                            line_index=glyph.line_index,
                            char=" ",
                            x1=previous.x2,
                            y1=glyph.y1,
                            x2=glyph.x1,
                            y2=glyph.y2,
                        )
                    )
            current.append(glyph)
            previous = glyph
        _append_run_from_glyphs(runs, current, median_height, text_page=text_page)
    return runs


def _should_split_table_column_gap(
    current: list[PdfGlyph],
    glyph: PdfGlyph,
    gap: float,
    row_width: float,
    row_height: float,
    rendered_width: int,
) -> bool:
    real_current = [item for item in current if item.char != " "]
    if len(real_current) < 3:
        return False
    current_text = "".join(item.char for item in real_current)
    current_width = max(item.x2 for item in real_current) - min(item.x1 for item in real_current)
    union_width = max(item.x2 for item in real_current + [glyph]) - min(item.x1 for item in real_current + [glyph])
    column_gap = max(row_width * 3.0, row_height * 1.15, 16.0)
    if gap <= column_gap:
        return False
    if _looks_like_table_cell_text(current_text) or _looks_like_table_cell_text(glyph.char):
        return True
    return current_width >= row_height * 4.0 and union_width > rendered_width * 0.28


def _should_split_on_pdf_line_change(current: list[PdfGlyph], previous: PdfGlyph, glyph: PdfGlyph) -> bool:
    if glyph.line_index == previous.line_index or not current:
        return False
    real_current = [item for item in current if item.char != " "]
    if len(real_current) < 3:
        return False
    current_line_indexes = {item.line_index for item in real_current}
    if len(current_line_indexes) > 1:
        return False
    current_text = "".join(item.char for item in real_current)
    if not current_text.isupper() or not glyph.char.isupper():
        return False
    return current_text.isalpha() and glyph.char.isalpha()


def _group_vertical_glyphs(glyphs: list[PdfGlyph], median_width: float, median_height: float) -> list[TextRun]:
    if not glyphs:
        return []
    columns: list[list[PdfGlyph]] = []
    x_tolerance = max(5.0, median_width * 1.8)
    for glyph in sorted(glyphs, key=lambda item: (item.cx, item.y1)):
        best_column: list[PdfGlyph] | None = None
        best_distance = x_tolerance
        for column in columns:
            column_x = median(item.cx for item in column)
            distance = abs(glyph.cx - column_x)
            if distance <= best_distance:
                best_column = column
                best_distance = distance
        if best_column is None:
            columns.append([glyph])
        else:
            best_column.append(glyph)

    runs: list[TextRun] = []
    for column in columns:
        column.sort(key=lambda item: item.y1)
        current: list[PdfGlyph] = []
        previous: PdfGlyph | None = None
        split_gap = max(median_height * 2.2, 18.0)
        for glyph in column:
            if previous is not None and glyph.y1 - previous.y2 > split_gap:
                _append_run_from_glyphs(runs, current, median_height, confidence=0.9)
                current = []
            current.append(glyph)
            previous = glyph
        _append_run_from_glyphs(runs, current, median_height, confidence=0.9)
    return runs


def _merge_neighboring_horizontal_runs(runs: list[TextRun], median_height: float) -> list[TextRun]:
    merged: list[TextRun] = []
    for run in sorted(runs, key=lambda item: (item.bbox.y1, item.bbox.x1)):
        if not merged:
            merged.append(run)
            continue
        previous = merged[-1]
        vertical_gap = run.bbox.y1 - previous.bbox.y2
        left_delta = abs(run.bbox.x1 - previous.bbox.x1)
        width_delta = abs(run.bbox.width - previous.bbox.width)
        overlap = min(previous.bbox.x2, run.bbox.x2) - max(previous.bbox.x1, run.bbox.x1)
        can_merge = (
            0 <= vertical_gap <= median_height * 0.85
            and left_delta <= median_height * 0.45
            and previous.bbox.width >= median_height * 6
            and run.bbox.width >= median_height * 6
            and ":" not in previous.text
            and ":" not in run.text
            and not _ends_sentence(previous.text)
            and not _looks_like_list_item(previous.text)
            and not _looks_like_list_item(run.text)
            and not _looks_like_callout_text(previous.text)
            and not _looks_like_callout_text(run.text)
            and not _looks_like_table_cell_text(previous.text)
            and not _looks_like_table_cell_text(run.text)
            and overlap > min(previous.bbox.width, run.bbox.width) * 0.78
            and width_delta <= max(previous.bbox.width, run.bbox.width) * 0.35
            and previous.bbox.width < median_height * 34
            and run.bbox.width < median_height * 34
        )
        if can_merge:
            merged[-1] = TextRun(
                text=f"{previous.text} {run.text}",
                bbox=_union_bbox([previous.bbox, run.bbox]),
                confidence=min(previous.confidence, run.confidence),
            )
        else:
            merged.append(run)
    return merged


def _filter_contained_duplicate_runs(runs: list[TextRun], median_height: float) -> list[TextRun]:
    filtered: list[TextRun] = []
    for run in sorted(runs, key=lambda item: (item.bbox.y1, item.bbox.x1, -len(item.text))):
        duplicate_index = next(
            (
                index
                for index, existing in enumerate(filtered)
                if _are_duplicate_runs(run, existing, median_height)
            ),
            None,
        )
        if duplicate_index is None:
            filtered.append(run)
            continue
        if _prefer_replacement_run(run, filtered[duplicate_index], median_height):
            filtered[duplicate_index] = run
    return filtered


def _are_duplicate_runs(candidate: TextRun, existing: TextRun, median_height: float) -> bool:
    candidate_text = _normalized_duplicate_text(candidate.text)
    existing_text = _normalized_duplicate_text(existing.text)
    if len(candidate_text) < 3 or len(existing_text) < 3:
        return False
    if candidate_text == existing_text:
        return _same_text_duplicate_geometry(candidate.bbox, existing.bbox, median_height)
    if candidate_text in existing_text:
        return _substring_duplicate_geometry(candidate, existing, median_height)
    if existing_text in candidate_text:
        return _substring_duplicate_geometry(existing, candidate, median_height)
    return False


def _same_text_duplicate_geometry(first: BoundingBox, second: BoundingBox, median_height: float) -> bool:
    first_area = _bbox_area(first)
    second_area = _bbox_area(second)
    min_area = min(first_area, second_area)
    if min_area <= 0:
        return False
    overlap = _bbox_overlap_area(first, second)
    if overlap >= min_area * 0.72:
        return True
    return _bbox_center_distance(first, second) <= max(1.0, median_height * 0.35)


def _substring_duplicate_geometry(candidate: TextRun, container: TextRun, median_height: float) -> bool:
    if not _same_visual_band(candidate.bbox, container.bbox, median_height):
        return False
    margin = max(1.0, median_height * 0.35)
    contained = (
        candidate.bbox.x1 >= container.bbox.x1 - margin
        and candidate.bbox.y1 >= container.bbox.y1 - margin
        and candidate.bbox.x2 <= container.bbox.x2 + margin
        and candidate.bbox.y2 <= container.bbox.y2 + margin
    )
    if contained:
        return True
    candidate_area = _bbox_area(candidate.bbox)
    if candidate_area > 0 and _bbox_overlap_area(candidate.bbox, container.bbox) >= candidate_area * 0.58:
        return True
    expected = _expected_substring_box(candidate, container)
    return expected is not None and _same_text_duplicate_geometry(candidate.bbox, expected, median_height)


def _expected_substring_box(candidate: TextRun, container: TextRun) -> BoundingBox | None:
    candidate_text = _normalized_duplicate_text(candidate.text)
    container_text = _normalized_duplicate_text(container.text)
    start = container_text.find(candidate_text)
    if start < 0 or not container_text:
        return None
    char_width = container.bbox.width / max(1, len(container_text))
    x1 = container.bbox.x1 + char_width * start
    x2 = x1 + char_width * len(candidate_text)
    return BoundingBox(x1, container.bbox.y1, x2, container.bbox.y2)


def _prefer_replacement_run(candidate: TextRun, existing: TextRun, median_height: float) -> bool:
    candidate_text = _normalized_duplicate_text(candidate.text)
    existing_text = _normalized_duplicate_text(existing.text)
    if len(candidate_text) != len(existing_text):
        return len(candidate_text) > len(existing_text)
    candidate_area = _bbox_area(candidate.bbox)
    existing_area = _bbox_area(existing.bbox)
    if abs(candidate_area - existing_area) > max(1.0, median_height):
        return candidate_area > existing_area
    return False


def _filter_duplicate_ocr_blocks(blocks: list[OCRBlock], median_height: float) -> list[OCRBlock]:
    filtered: list[OCRBlock] = []
    for block in sorted(blocks, key=lambda item: (item.bbox.y1, item.bbox.x1, -len(item.text))):
        duplicate_index = next(
            (
                index
                for index, existing in enumerate(filtered)
                if _are_duplicate_runs(
                    TextRun(block.text, block.bbox, block.confidence),
                    TextRun(existing.text, existing.bbox, existing.confidence),
                    median_height,
                )
            ),
            None,
        )
        if duplicate_index is None:
            filtered.append(block)
            continue
        existing = filtered[duplicate_index]
        if _prefer_replacement_run(
            TextRun(block.text, block.bbox, block.confidence),
            TextRun(existing.text, existing.bbox, existing.confidence),
            median_height,
        ):
            filtered[duplicate_index] = block
    return filtered


def _merge_same_line_fragment_runs(runs: list[TextRun], median_height: float, rendered_width: int) -> list[TextRun]:
    if not runs:
        return []
    merged: list[TextRun] = []
    for run in sorted(runs, key=lambda item: (item.bbox.y1, item.bbox.x1)):
        if not merged:
            merged.append(run)
            continue
        previous = merged[-1]
        if _should_merge_same_line_fragment_runs(previous, run, median_height, rendered_width):
            merged[-1] = TextRun(
                text=_join_same_line_fragment_text(previous, run, median_height),
                bbox=_union_bbox([previous.bbox, run.bbox]),
                confidence=min(previous.confidence, run.confidence, 0.92),
            )
        else:
            merged.append(run)
    return merged


def _should_merge_same_line_fragment_runs(
    previous: TextRun, current: TextRun, median_height: float, rendered_width: int
) -> bool:
    if current.bbox.x1 < previous.bbox.x1 or not _same_visual_band(previous.bbox, current.bbox, median_height):
        return False
    gap = current.bbox.x1 - previous.bbox.x2
    if gap < -max(1.0, median_height * 0.25):
        return False
    union = _union_bbox([previous.bbox, current.bbox])
    if union.width > rendered_width * 0.78:
        return False
    if _looks_like_cross_column_fragment_pair(previous, current, median_height):
        return False
    word_gap = gap <= max(12.0, median_height * 1.35)
    if not word_gap:
        return False
    return _is_fragment_run(previous.text) or _is_fragment_run(current.text) or _has_joining_punctuation(previous.text, current.text)


def _looks_like_cross_column_fragment_pair(previous: TextRun, current: TextRun, median_height: float) -> bool:
    gap = current.bbox.x1 - previous.bbox.x2
    if gap <= max(12.0, median_height * 1.35):
        return False
    previous_text = previous.text.strip()
    current_text = current.text.strip()
    if len(previous_text) <= 3 or len(current_text) <= 3:
        return False
    return _looks_like_table_cell_text(previous_text) or _looks_like_table_cell_text(current_text)


def _is_fragment_run(text: str) -> bool:
    stripped = (text or "").strip()
    if not stripped:
        return False
    compact = re.sub(r"\s+", "", stripped)
    return len(compact) <= 3 or bool(re.fullmatch(r"[/\\:;,.()\[\]{}&+-]+", compact))


def _has_joining_punctuation(previous: str, current: str) -> bool:
    previous = (previous or "").strip()
    current = (current or "").strip()
    if not previous or not current:
        return False
    return previous[-1] in "/\\-&(" or current[0] in "/\\-&):,.;"


def _join_same_line_fragment_text(previous: TextRun, current: TextRun, median_height: float) -> str:
    left = previous.text.strip()
    right = current.text.strip()
    gap = current.bbox.x1 - previous.bbox.x2
    if _should_join_fragments_without_space(left, right) or gap <= max(1.5, median_height * 0.2):
        return f"{left}{right}"
    return f"{left} {right}"


def _should_join_fragments_without_space(left: str, right: str) -> bool:
    if _has_joining_punctuation(left, right):
        return True
    left_compact = re.sub(r"\s+", "", left or "")
    right_compact = re.sub(r"\s+", "", right or "")
    if not left_compact or not right_compact:
        return False
    if len(left_compact) <= 2 and len(right_compact) <= 2:
        return True
    return bool(re.fullmatch(r"[/\\:;,.()\[\]{}&+-]+", left_compact + right_compact))


def _structure_pdf_runs(
    runs: list[TextRun],
    median_width: float,
    median_height: float,
    rendered_width: int,
    rendered_height: int,
) -> list[OCRBlock]:
    runs = _merge_same_line_fragment_runs(runs, median_height, rendered_width)
    indexed = [_RunWithId(index, run) for index, run in enumerate(runs) if run.text.strip()]
    if not indexed:
        return []
    table_blocks, consumed = _detect_pdf_table_cells(indexed, median_width, median_height, rendered_width, rendered_height)
    text_box_blocks, text_consumed = _group_remaining_text_boxes(indexed, consumed, median_height, rendered_width)
    consumed = consumed | text_consumed
    line_blocks = [
        OCRBlock(text=item.run.text, bbox=item.run.bbox, confidence=item.run.confidence)
        for item in indexed
        if item.id not in consumed
    ]
    blocks = table_blocks + text_box_blocks + line_blocks
    return sorted(blocks, key=_structured_block_sort_key)


def _structured_block_sort_key(block: OCRBlock) -> tuple[float, float, str, int, int]:
    row = block.layout_row if block.layout_row is not None else -1
    column = block.layout_column if block.layout_column is not None else -1
    return (block.bbox.y1, block.bbox.x1, block.layout_group_key or "", row, column)


def _detect_pdf_table_cells(
    runs: list[_RunWithId],
    median_width: float,
    median_height: float,
    rendered_width: int,
    rendered_height: int,
) -> tuple[list[OCRBlock], set[int]]:
    rows = _group_runs_into_visual_rows(runs, median_height)
    table_rows = [row for row in rows if len(row) >= 2]
    if len(table_rows) < 2:
        return [], set()

    separators = _cluster_column_separators(table_rows, median_height)
    if not separators:
        return [], set()
    protected_label_value_ids = _same_band_label_value_run_ids(rows, median_height)
    protected_callout_ids = {item.id for row in rows for item in row if _should_keep_run_out_of_pdf_table(item.run.text)}
    protected_ids = protected_label_value_ids | protected_callout_ids

    participating_rows: list[list[_RunWithId]] = []
    for row in table_rows:
        row_separators = _row_separator_positions(row, median_height)
        if any(abs(position - separator) <= max(8.0, median_height * 0.9) for position in row_separators for separator in separators):
            table_row = [item for item in row if item.id not in protected_ids]
            if len(table_row) >= 2:
                participating_rows.append(table_row)
    if len(participating_rows) < 2:
        return [], set()

    table_bbox = _union_bbox([item.run.bbox for row in participating_rows for item in row])
    if table_bbox.width > rendered_width * 0.94 and table_bbox.height < median_height * 2.2:
        return [], set()

    left = min(item.run.bbox.x1 for row in participating_rows for item in row)
    right = max(item.run.bbox.x2 for row in participating_rows for item in row)
    boundaries = [left] + separators + [right]
    if len(boundaries) < 3:
        return [], set()

    blocks: list[OCRBlock] = []
    consumed: set[int] = set()
    group_key = "pdf_table_000"
    for row_index, row in enumerate(participating_rows):
        cells: dict[int, list[_RunWithId]] = {}
        for item in row:
            column_index = _column_index_for_run(item.run, boundaries)
            if column_index is None:
                continue
            cells.setdefault(column_index, []).append(item)
        if len(cells) < 2:
            continue
        for column_index, cell_runs in cells.items():
            if not cell_runs:
                continue
            for item in cell_runs:
                consumed.add(item.id)
            blocks.append(
                _merge_runs_as_block(
                    cell_runs,
                    layout_kind="table_cell",
                    layout_group_key=group_key,
                    layout_row=row_index,
                    layout_column=column_index,
                    layout_confidence=0.9,
                    metadata={
                        "source": "pdf_table_structure",
                        "table_bbox": [table_bbox.x1, table_bbox.y1, table_bbox.x2, table_bbox.y2],
                        "source_run_count": len(cell_runs),
                    },
                )
            )
    if len({block.layout_row for block in blocks}) < 2 or len({block.layout_column for block in blocks}) < 2:
        return [], set()
    return blocks, consumed


def _group_runs_into_visual_rows(runs: list[_RunWithId], median_height: float) -> list[list[_RunWithId]]:
    rows: list[list[_RunWithId]] = []
    for item in sorted(runs, key=lambda candidate: (candidate.run.bbox.y1 + candidate.run.bbox.y2, candidate.run.bbox.x1)):
        best_row: list[_RunWithId] | None = None
        best_distance = max(3.0, median_height * 0.7)
        item_cy = _box_cy(item.run.bbox)
        for row in rows:
            row_cy = median(_box_cy(existing.run.bbox) for existing in row)
            distance = abs(item_cy - row_cy)
            if distance <= best_distance or any(_same_visual_band(item.run.bbox, existing.run.bbox, median_height) for existing in row):
                best_row = row
                best_distance = distance
        if best_row is None:
            rows.append([item])
        else:
            best_row.append(item)
    for row in rows:
        row.sort(key=lambda item: (item.run.bbox.x1, item.run.bbox.x2))
    rows.sort(key=lambda row: (median(_box_cy(item.run.bbox) for item in row), min(item.run.bbox.x1 for item in row)))
    return rows


def _cluster_column_separators(rows: list[list[_RunWithId]], median_height: float) -> list[float]:
    positions: list[float] = []
    for row in rows:
        positions.extend(_row_separator_positions(row, median_height))
    if not positions:
        return []
    tolerance = max(8.0, median_height * 0.9)
    clusters: list[list[float]] = []
    for position in sorted(positions):
        cluster = next((items for items in clusters if abs(median(items) - position) <= tolerance), None)
        if cluster is None:
            clusters.append([position])
        else:
            cluster.append(position)
    return [median(cluster) for cluster in clusters if len(cluster) >= 2]


def _same_band_label_value_run_ids(rows: list[list[_RunWithId]], median_height: float) -> set[int]:
    protected: set[int] = set()
    for row in rows:
        labels = [item for item in row if _is_standalone_field_label(item.run.text)]
        if not labels:
            continue
        for label in labels:
            for candidate in row:
                if candidate.id == label.id:
                    continue
                if candidate.run.bbox.x1 < label.run.bbox.x2:
                    continue
                gap = candidate.run.bbox.x1 - label.run.bbox.x2
                if gap > max(median_height * 2.8, 90.0):
                    continue
                if candidate.run.bbox.width <= median_height * 2.0:
                    continue
                if _is_standalone_field_label(candidate.run.text) or _looks_like_table_cell_text(candidate.run.text):
                    continue
                protected.update({label.id, candidate.id})
    return protected


def _should_keep_run_out_of_pdf_table(text: str) -> bool:
    normalized = re.sub(r"\s+", " ", (text or "").strip())
    if not normalized:
        return False
    if normalized.startswith(('@', '&', '+')):
        return True
    upper = normalized.upper()
    if upper.startswith(("W/", "W ")):
        return True
    return _looks_like_callout_text(normalized)


def _row_separator_positions(row: list[_RunWithId], median_height: float) -> list[float]:
    positions: list[float] = []
    ordered = sorted(row, key=lambda item: item.run.bbox.x1)
    widths = [item.run.bbox.width for item in ordered if item.run.bbox.width > 0]
    median_run_width = median(widths) if widths else median_height
    threshold = max(median_height * 1.4, median_run_width * 0.35, 14.0)
    for previous, current in zip(ordered, ordered[1:]):
        gap = current.run.bbox.x1 - previous.run.bbox.x2
        if gap <= threshold:
            continue
        if previous.run.bbox.width > median_height * 45 or current.run.bbox.width > median_height * 45:
            continue
        positions.append((previous.run.bbox.x2 + current.run.bbox.x1) / 2)
    return positions


def _column_index_for_run(run: TextRun, boundaries: list[float]) -> int | None:
    cx = _box_cx(run.bbox)
    for index in range(len(boundaries) - 1):
        if boundaries[index] - 1 <= cx <= boundaries[index + 1] + 1:
            return index
    return None


def _group_remaining_text_boxes(
    runs: list[_RunWithId], consumed: set[int], median_height: float, rendered_width: int
) -> tuple[list[OCRBlock], set[int]]:
    rows = [item for item in sorted(runs, key=lambda item: (item.run.bbox.y1, item.run.bbox.x1)) if item.id not in consumed]
    groups: list[tuple[list[_RunWithId], list[str]]] = []
    used: set[int] = set()
    for item in rows:
        if item.id in used:
            continue
        group = [item]
        merge_reasons: list[str] = []
        used.add(item.id)
        while True:
            candidates = [
                (other, reason)
                for other in rows
                if other.id not in used
                if (reason := _remaining_text_merge_reason(group, other, rows, median_height, rendered_width)) is not None
            ]
            if not candidates:
                break
            candidate, reason = max(
                candidates,
                key=lambda pair: _remaining_text_merge_score(group, pair[0], pair[1], median_height),
            )
            group.append(candidate)
            merge_reasons.append(reason)
            used.add(candidate.id)
        groups.append((group, merge_reasons))

    blocks: list[OCRBlock] = []
    block_index = 0
    consumed_ids: set[int] = set()
    for group, merge_reasons in groups:
        if len(group) < 2:
            continue
        consumed_ids.update(item.id for item in group)
        blocks.append(
            _merge_runs_as_block(
                group,
                layout_kind="text_box",
                layout_group_key=f"pdf_textbox_{block_index:03d}",
                layout_confidence=0.88,
                metadata={
                    "source": "pdf_text_box_structure",
                    "source_run_count": len(group),
                    "merge_reasons": merge_reasons,
                    "merge_policy": merge_reasons[0] if merge_reasons else "text_box_continuation",
                },
            )
        )
        block_index += 1
    return blocks, consumed_ids


def _should_merge_remaining_text_run(
    group: list[_RunWithId],
    candidate: _RunWithId,
    rows: list[_RunWithId],
    median_height: float,
    rendered_width: int,
) -> bool:
    return _remaining_text_merge_reason(group, candidate, rows, median_height, rendered_width) is not None


def _remaining_text_merge_reason(
    group: list[_RunWithId],
    candidate: _RunWithId,
    rows: list[_RunWithId],
    median_height: float,
    rendered_width: int,
) -> str | None:
    if not group:
        return None
    if _has_intervening_same_corridor_run(group, candidate, rows, median_height):
        return None
    previous = group[-1].run
    if _should_merge_text_box_runs(previous, candidate.run, median_height, rendered_width):
        return "text_box_continuation"
    if _should_merge_field_label_value(group, candidate, median_height, rendered_width):
        return "field_label_value"
    if _should_merge_loose_paragraph(group, candidate, median_height, rendered_width):
        group_has_callout = any(_looks_like_callout_text(item.run.text) for item in group)
        if group_has_callout or _looks_like_callout_text(candidate.run.text):
            return "callout_paragraph"
        return "loose_paragraph"
    return None


def _remaining_text_merge_score(
    group: list[_RunWithId], candidate: _RunWithId, reason: str, median_height: float) -> float:
    group_bbox = _union_bbox([item.run.bbox for item in group])
    previous = group[-1].run
    vertical_gap = max(0.0, candidate.run.bbox.y1 - previous.bbox.y2)
    overlap = _horizontal_overlap(group_bbox, candidate.run.bbox)
    overlap_ratio = overlap / max(1.0, min(group_bbox.width, candidate.run.bbox.width))
    center_delta = abs(_box_cx(group_bbox) - _box_cx(candidate.run.bbox))
    reason_bonus = {
        "text_box_continuation": 40.0,
        "field_label_value": 34.0,
        "callout_paragraph": 28.0,
        "loose_paragraph": 20.0,
    }.get(reason, 0.0)
    return reason_bonus + overlap_ratio * 12.0 - vertical_gap / max(1.0, median_height) - center_delta / 120.0


def _should_merge_text_box_runs(previous: TextRun, current: TextRun, median_height: float, rendered_width: int) -> bool:
    if current.bbox.y1 < previous.bbox.y1:
        return False
    vertical_gap = current.bbox.y1 - previous.bbox.y2
    if vertical_gap < 0 or vertical_gap > median_height * 1.2:
        return False
    if _same_visual_band(previous.bbox, current.bbox, median_height):
        return False
    if _looks_like_table_cell_text(previous.text) or _looks_like_table_cell_text(current.text):
        return False
    if _looks_like_list_item(previous.text) or _looks_like_list_item(current.text):
        return False
    if _ends_sentence(previous.text):
        return False
    left_delta = abs(previous.bbox.x1 - current.bbox.x1)
    width_delta = abs(previous.bbox.width - current.bbox.width)
    overlap = _horizontal_overlap(previous.bbox, current.bbox)
    return (
        left_delta <= max(median_height * 1.2, 16.0)
        and overlap > min(previous.bbox.width, current.bbox.width) * 0.55
        and width_delta <= max(previous.bbox.width, current.bbox.width) * 0.55
        and max(previous.bbox.width, current.bbox.width) < rendered_width * 0.75
    )


def _should_merge_field_label_value(
    group: list[_RunWithId], candidate: _RunWithId, median_height: float, rendered_width: int
) -> bool:
    label = group[-1].run
    if not _is_standalone_field_label(label.text) or _is_standalone_field_label(candidate.run.text):
        return False
    if _looks_like_table_cell_text(candidate.run.text):
        return False
    same_band = _same_visual_band(label.bbox, candidate.run.bbox, median_height)
    if candidate.run.bbox.y1 < label.bbox.y1 and not same_band:
        return False
    vertical_gap = candidate.run.bbox.y1 - label.bbox.y2
    if same_band:
        horizontal_gap = candidate.run.bbox.x1 - label.bbox.x2
        if horizontal_gap < 0 or horizontal_gap > max(median_height * 2.8, 90.0):
            return False
    elif vertical_gap < 0 or vertical_gap > median_height * 2.8:
        return False
    union = _union_bbox([item.run.bbox for item in group] + [candidate.run.bbox])
    if union.width > rendered_width * 0.72:
        return False
    left_delta = abs(candidate.run.bbox.x1 - label.bbox.x1)
    overlap = _horizontal_overlap(label.bbox, candidate.run.bbox)
    center_delta = abs(_box_cx(candidate.run.bbox) - _box_cx(label.bbox))
    return same_band or left_delta <= max(median_height * 2.0, 28.0) or overlap > 0 or center_delta <= max(union.width * 0.45, 48.0)


def _should_merge_loose_paragraph(
    group: list[_RunWithId], candidate: _RunWithId, median_height: float, rendered_width: int
) -> bool:
    previous = group[-1].run
    if candidate.run.bbox.y1 < previous.bbox.y1 or _same_visual_band(previous.bbox, candidate.run.bbox, median_height):
        return False
    if _is_standalone_field_label(previous.text) or _is_standalone_field_label(candidate.run.text):
        return False
    if _looks_like_section_heading_text(previous.text) or _looks_like_section_heading_text(candidate.run.text):
        return False
    if _looks_like_table_cell_text(previous.text) or _looks_like_table_cell_text(candidate.run.text):
        return False
    if _looks_like_list_item(previous.text) or _looks_like_list_item(candidate.run.text):
        return False
    if _ends_sentence(previous.text):
        return False
    vertical_gap = candidate.run.bbox.y1 - previous.bbox.y2
    if vertical_gap < 0 or vertical_gap > median_height * 2.8:
        return False
    group_bbox = _union_bbox([item.run.bbox for item in group])
    union = _union_bbox([group_bbox, candidate.run.bbox])
    if union.width > rendered_width * 0.48:
        return False
    overlap = _horizontal_overlap(group_bbox, candidate.run.bbox)
    center_delta = abs(_box_cx(group_bbox) - _box_cx(candidate.run.bbox))
    left_slack = max(median_height * 4.0, 42.0)
    center_slack = max(union.width * 0.42, median_height * 5.0)
    return (
        overlap > min(group_bbox.width, candidate.run.bbox.width) * 0.22
        or abs(group_bbox.x1 - candidate.run.bbox.x1) <= left_slack
        or center_delta <= center_slack
    )


def _has_intervening_same_corridor_run(
    group: list[_RunWithId], candidate: _RunWithId, rows: list[_RunWithId], median_height: float
) -> bool:
    group_ids = {item.id for item in group}
    group_bbox = _union_bbox([item.run.bbox for item in group])
    corridor = _union_bbox([group_bbox, candidate.run.bbox])
    top = group[-1].run.bbox.y2
    bottom = candidate.run.bbox.y1
    if bottom <= top:
        return False
    for item in rows:
        if item.id in group_ids or item.id == candidate.id:
            continue
        if item.run.bbox.y1 < top - median_height * 0.2 or item.run.bbox.y2 > bottom + median_height * 0.2:
            continue
        if _horizontal_overlap(corridor, item.run.bbox) > min(corridor.width, item.run.bbox.width) * 0.2:
            return True
    return False


def _is_standalone_field_label(text: str) -> bool:
    normalized = re.sub(r"\s+", " ", (text or "").strip()).strip(":：# ").casefold()
    return normalized in {"description", "style", "style no", "style number", "season"}


def _horizontal_overlap(first: BoundingBox, second: BoundingBox) -> float:
    return max(0.0, min(first.x2, second.x2) - max(first.x1, second.x1))


def _merge_runs_as_block(
    runs: list[_RunWithId],
    layout_kind: str,
    layout_group_key: str,
    layout_confidence: float,
    metadata: dict[str, object],
    layout_row: int | None = None,
    layout_column: int | None = None,
) -> OCRBlock:
    ordered = sorted(runs, key=lambda item: (item.run.bbox.y1, item.run.bbox.x1))
    text = "\n".join(item.run.text.strip() for item in ordered if item.run.text.strip())
    bbox = _union_bbox([item.run.bbox for item in ordered])
    confidence = min([item.run.confidence for item in ordered] + [layout_confidence])
    block_metadata = dict(metadata)
    block_metadata.setdefault("source_run_ids", [item.id for item in ordered])
    return OCRBlock(
        text=text,
        bbox=bbox,
        confidence=confidence,
        layout_kind=layout_kind,
        layout_group_key=layout_group_key,
        layout_row=layout_row,
        layout_column=layout_column,
        layout_confidence=layout_confidence,
        layout_metadata=block_metadata,
    )


def _box_cx(box: BoundingBox) -> float:
    return (box.x1 + box.x2) / 2


def _box_cy(box: BoundingBox) -> float:
    return (box.y1 + box.y2) / 2


def _normalized_duplicate_text(text: str) -> str:
    return "".join(text.split()).casefold()


def _bbox_area(box: BoundingBox) -> float:
    return max(0.0, box.width) * max(0.0, box.height)


def _bbox_overlap_area(first: BoundingBox, second: BoundingBox) -> float:
    width = max(0.0, min(first.x2, second.x2) - max(first.x1, second.x1))
    height = max(0.0, min(first.y2, second.y2) - max(first.y1, second.y1))
    return width * height


def _bbox_center_distance(first: BoundingBox, second: BoundingBox) -> float:
    first_cx = (first.x1 + first.x2) / 2
    first_cy = (first.y1 + first.y2) / 2
    second_cx = (second.x1 + second.x2) / 2
    second_cy = (second.y1 + second.y2) / 2
    return max(abs(first_cx - second_cx), abs(first_cy - second_cy))


def _same_visual_band(first: BoundingBox, second: BoundingBox, median_height: float) -> bool:
    overlap = max(0.0, min(first.y2, second.y2) - max(first.y1, second.y1))
    overlap_ratio = overlap / max(0.1, min(first.height, second.height))
    first_cy = (first.y1 + first.y2) / 2
    second_cy = (second.y1 + second.y2) / 2
    return overlap_ratio >= 0.35 or abs(first_cy - second_cy) <= max(1.0, median_height * 0.45)


def _ends_sentence(text: str) -> bool:
    return text.rstrip().endswith((".", "?", "!", ";", "。", "？", "！", "；"))


def _looks_like_list_item(text: str) -> bool:
    stripped = text.strip()
    if not stripped:
        return False
    if stripped[0] in {"-", "•", "*", "·"}:
        return True
    prefix = stripped.split(maxsplit=1)[0].rstrip(")．.")
    return prefix.isdigit()


def _looks_like_callout_text(text: str) -> bool:
    normalized = (text or "").upper()
    if "@" in normalized:
        return True
    if re.search(r"\b\d+\s*/\s*\d+\s*[”\"']", normalized):
        return True
    return any(
        token in normalized
        for token in ("COVERSTITCH", "COVERSTICH", "OVERLOCK", "MARROW", "NECKLINE", "BRA CUP", "ARMHOLE", "BUST BAND")
    )


def _looks_like_table_cell_text(text: str) -> bool:
    normalized = re.sub(r"\s+", " ", (text or "").upper()).strip()
    if not normalized:
        return False
    return any(
        token in normalized
        for token in (
            "DESCRIPTION",
            "SUPPLIER",
            "CODE",
            "CONTENT",
            "CARE",
            "FABRICATION",
            "COLOR",
            "LABEL",
            "STICKER",
            "YIELD",
            "TCX",
        )
    )


def _looks_like_section_heading_text(text: str) -> bool:
    normalized = re.sub(r"\s+", " ", (text or "").strip()).strip(":：")
    if not normalized or len(normalized) > 40:
        return False
    return normalized.casefold() in {"fabric & trim details", "design details", "front view", "back view"}


def _looks_like_cross_column_run(text: str, bbox: BoundingBox, median_height: float) -> bool:
    normalized = re.sub(r"\s+", " ", (text or "").upper()).strip()
    if bbox.width <= median_height * 30:
        return False
    field_hits = sum(1 for token in ("DESCRIPTION", "SUPPLIER", "CODE", "LABEL", "TCX") if token in normalized)
    return field_hits >= 2


def _append_run_from_glyphs(
    runs: list[TextRun],
    glyphs: list[PdfGlyph],
    median_height: float,
    confidence: float = 1.0,
    text_page=None,
) -> None:
    text = _text_from_glyphs(glyphs, text_page)
    text = " ".join(text.split())
    if not text:
        return
    bbox = _glyphs_bbox(glyphs)
    if len(text) <= 2 or bbox.width > median_height * 38 or bbox.height > median_height * 12:
        confidence = min(confidence, 0.8)
    if _looks_like_cross_column_run(text, bbox, median_height):
        confidence = min(confidence, 0.75)
    runs.append(TextRun(text=text, bbox=bbox, confidence=confidence))


def _text_from_glyphs(glyphs: list[PdfGlyph], text_page=None) -> str:
    if not glyphs:
        return ""
    return "".join(glyph.char for glyph in glyphs)


def _glyphs_bbox(glyphs: list[PdfGlyph]) -> BoundingBox:
    return BoundingBox(
        min(glyph.x1 for glyph in glyphs),
        min(glyph.y1 for glyph in glyphs),
        max(glyph.x2 for glyph in glyphs),
        max(glyph.y2 for glyph in glyphs),
    )


def _glyph_box(glyph: PdfGlyph) -> BoundingBox:
    return BoundingBox(glyph.x1, glyph.y1, glyph.x2, glyph.y2)


def _union_bbox(boxes: list[BoundingBox]) -> BoundingBox:
    return BoundingBox(
        min(box.x1 for box in boxes),
        min(box.y1 for box in boxes),
        max(box.x2 for box in boxes),
        max(box.y2 for box in boxes),
    )


def _pdf_box_to_image_box(
    left: float,
    bottom: float,
    right: float,
    top: float,
    page_height: float,
    scale_x: float,
    scale_y: float,
    rendered_width: int,
    rendered_height: int,
) -> tuple[float, float, float, float]:
    x1 = left * scale_x
    x2 = right * scale_x
    y1 = (page_height - top) * scale_y
    y2 = (page_height - bottom) * scale_y
    return (
        _clamp(min(x1, x2), 0, rendered_width),
        _clamp(min(y1, y2), 0, rendered_height),
        _clamp(max(x1, x2), 0, rendered_width),
        _clamp(max(y1, y2), 0, rendered_height),
    )


def _clamp(value: float, minimum: float, maximum: float) -> float:
    return max(minimum, min(maximum, value))
