from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import date, datetime, time
import logging
import math
from pathlib import Path, PurePosixPath
from typing import Any
from xml.etree import ElementTree as ET
from zipfile import BadZipFile, ZipFile

from PIL import Image, ImageDraw, ImageFont

from translator_app.models.schemas import BoundingBox, OCRBlock

EXCEL_EXTENSIONS = {".xlsx", ".xlsm"}

_MARGIN_X = 24
_MARGIN_Y = 40
_CELL_PADDING = 4
_DEFAULT_COLUMN_WIDTH = 10.0
_DEFAULT_ROW_HEIGHT = 18.0
_GRID_COLOR = (209, 213, 219)
_TEXT_COLOR = (17, 24, 39)
_HEADER_COLOR = (75, 85, 99)
_DRAWING_BORDER_COLOR = (96, 165, 250)
_DRAWING_FILL_COLOR = (239, 246, 255)
_EMUS_PER_PIXEL = 9525
_REL_NS = "http://schemas.openxmlformats.org/package/2006/relationships"
_OFFICE_REL_NS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
_DRAWING_REL_TYPE = f"{_OFFICE_REL_NS}/drawing"

logger = logging.getLogger(__name__)


class ExcelServiceError(ValueError):
    pass


@dataclass(frozen=True)
class SheetLayout:
    rows: list[int]
    columns: list[int]
    row_tops: dict[int, int]
    row_heights: dict[int, int]
    column_lefts: dict[int, int]
    column_widths: dict[int, int]
    merged_ranges: dict[tuple[int, int], tuple[int, int, int, int]]
    covered_merged_cells: set[tuple[int, int]]
    width: int
    height: int


@dataclass(frozen=True)
class TextCell:
    row: int
    column: int
    text: str
    merged_range: tuple[int, int, int, int] | None = None
    layout_metadata: dict[str, Any] | None = None


@dataclass(frozen=True)
class DrawingTextRun:
    text: str
    start: int
    end: int
    bold: bool = False
    underline: bool = False
    font_size: float | None = None
    font_family: str | None = None


@dataclass(frozen=True)
class DrawingTextParagraph:
    text: str
    runs: tuple[DrawingTextRun, ...] = ()


@dataclass(frozen=True)
class DrawingTextBox:
    text: str
    anchor_type: str
    paragraphs: tuple[DrawingTextParagraph, ...] = ()
    from_row: int | None = None
    from_column: int | None = None
    to_row: int | None = None
    to_column: int | None = None
    from_row_offset: int = 0
    from_column_offset: int = 0
    to_row_offset: int = 0
    to_column_offset: int = 0
    width_emu: int | None = None
    height_emu: int | None = None
    absolute_x_emu: int | None = None
    absolute_y_emu: int | None = None
    drawing_path: str | None = None


@dataclass(frozen=True)
class DrawingScan:
    text_boxes: list[DrawingTextBox]
    image_count: int = 0
    graphic_frame_count: int = 0
    shape_count: int = 0
    shape_without_text_count: int = 0

    @property
    def unsupported_count(self) -> int:
        return self.image_count + self.graphic_frame_count + self.shape_without_text_count


@dataclass(frozen=True)
class Relationship:
    id: str
    type: str
    target: str


def render_workbook_pages(source_path: str | Path, pages_dir: str | Path) -> list[tuple[Path, int, int]]:
    workbook = _load_workbook(source_path)
    pages_dir = Path(pages_dir)
    rendered: list[tuple[Path, int, int]] = []
    try:
        worksheets = _visible_text_worksheets(workbook, source_path)
        if not worksheets:
            raise ExcelServiceError("Excel 文件没有可见的文本工作表。")

        font = _load_font(13)
        bold_font = _load_font(13, bold=True)
        title_font = _load_font(14, bold=True)
        for page_index, worksheet in enumerate(worksheets):
            sheet_index = workbook.worksheets.index(worksheet)
            drawing_scan = _scan_worksheet_drawings(source_path, sheet_index)
            _log_drawing_warnings(source_path, worksheet.title, drawing_scan)
            layout = _build_sheet_layout(worksheet, _drawing_layout_bounds(drawing_scan))
            drawing_boxes = [(item, _drawing_text_box(layout, item)) for item in drawing_scan.text_boxes]
            layout = _expand_layout_to_boxes(layout, [box for _, box in drawing_boxes])

            output_path = pages_dir / f"page_{page_index + 1:04d}.png"
            image = Image.new("RGB", (layout.width, layout.height), "white")
            draw = ImageDraw.Draw(image)
            draw.text((_MARGIN_X, 10), worksheet.title, fill=_HEADER_COLOR, font=title_font)

            for row in layout.rows:
                for column in layout.columns:
                    box = _cell_box(layout, row, column)
                    draw.rectangle(box, outline=_GRID_COLOR, fill="white")

            for cell in _iter_text_cells(worksheet, layout):
                box = _text_cell_box(layout, cell)
                _draw_text_in_cell(draw, cell.text, box, font)

            for item, box in drawing_boxes:
                _draw_drawing_text_box(draw, item, box, font, bold_font)

            image.save(output_path, format="PNG")
            rendered.append((output_path, layout.width, layout.height))
            image.close()
    finally:
        workbook.close()

    if not rendered:
        raise ExcelServiceError("Excel 文件没有可渲染的工作表。")
    return rendered


def extract_workbook_page_blocks(source_path: str | Path, page_index: int) -> list[OCRBlock]:
    workbook = _load_workbook(source_path)
    try:
        worksheets = _visible_text_worksheets(workbook, source_path)
        if page_index < 0 or page_index >= len(worksheets):
            raise ExcelServiceError(f"Excel 工作表索引不存在：{page_index}")
        worksheet = worksheets[page_index]
        sheet_index = workbook.worksheets.index(worksheet)
        drawing_scan = _scan_worksheet_drawings(source_path, sheet_index)
        _log_drawing_warnings(source_path, worksheet.title, drawing_scan)
        layout = _build_sheet_layout(worksheet, _drawing_layout_bounds(drawing_scan))
        drawing_boxes = [(item, _drawing_text_box(layout, item)) for item in drawing_scan.text_boxes]
        layout = _expand_layout_to_boxes(layout, [box for _, box in drawing_boxes])

        blocks: list[OCRBlock] = []
        for cell in _iter_text_cells(worksheet, layout):
            x1, y1, x2, y2 = _text_cell_box(layout, cell)
            rowspan = 1
            colspan = 1
            metadata = dict(cell.layout_metadata or {})
            if cell.merged_range:
                min_row, min_column, max_row, max_column = cell.merged_range
                rowspan = max_row - min_row + 1
                colspan = max_column - min_column + 1
                metadata["merged_range"] = cell.merged_range
            blocks.append(
                OCRBlock(
                    text=cell.text,
                    bbox=BoundingBox(float(x1), float(y1), float(x2), float(y2)),
                    confidence=1.0,
                    layout_kind="excel_cell",
                    layout_group_key=f"excel_sheet_{page_index:03d}",
                    layout_row=cell.row,
                    layout_column=cell.column,
                    layout_rowspan=rowspan,
                    layout_colspan=colspan,
                    layout_metadata=metadata or None,
                )
            )

        for item, box in drawing_boxes:
            blocks.append(_drawing_text_to_block(item, box, page_index))
        blocks.sort(key=lambda block: (block.bbox.y1, block.bbox.x1, block.text))
        return blocks
    finally:
        workbook.close()


def _load_workbook(source_path: str | Path):
    try:
        from openpyxl import load_workbook
    except ImportError as exc:
        raise ExcelServiceError("Excel 支持需要安装 openpyxl，请先安装项目依赖。") from exc

    try:
        return load_workbook(source_path, data_only=True, read_only=False)
    except Exception as exc:
        raise ExcelServiceError(f"无法打开 Excel 文件：{exc}") from exc


def _visible_text_worksheets(workbook, source_path: str | Path | None = None) -> list[Any]:
    worksheets = []
    for sheet_index, worksheet in enumerate(workbook.worksheets):
        if worksheet.sheet_state != "visible":
            continue
        bounds = _used_bounds(worksheet)
        if bounds is not None:
            worksheets.append(worksheet)
            continue
        if source_path is None:
            continue
        drawing_scan = _scan_worksheet_drawings(source_path, sheet_index)
        if drawing_scan.text_boxes:
            worksheets.append(worksheet)
        elif drawing_scan.unsupported_count:
            _log_drawing_warnings(source_path, worksheet.title, drawing_scan)
    return worksheets


def _used_bounds(worksheet, extra_bounds: tuple[int, int] | None = None) -> tuple[int, int] | None:
    max_row = 0
    max_column = 0
    for row in worksheet.iter_rows():
        for cell in row:
            if _format_cell_value(cell.value):
                max_row = max(max_row, cell.row)
                max_column = max(max_column, cell.column)

    for merged_range in worksheet.merged_cells.ranges:
        value = worksheet.cell(merged_range.min_row, merged_range.min_col).value
        if _format_cell_value(value):
            max_row = max(max_row, merged_range.max_row)
            max_column = max(max_column, merged_range.max_col)

    if extra_bounds is not None:
        max_row = max(max_row, extra_bounds[0])
        max_column = max(max_column, extra_bounds[1])

    if not max_row or not max_column:
        return None
    return max_row, max_column


def _build_sheet_layout(worksheet, extra_bounds: tuple[int, int] | None = None) -> SheetLayout:
    bounds = _used_bounds(worksheet, extra_bounds)
    if bounds is None:
        raise ExcelServiceError(f"工作表没有可提取文本：{worksheet.title}")
    max_row, max_column = bounds

    rows = [row for row in range(1, max_row + 1) if not worksheet.row_dimensions[row].hidden]
    columns = [
        column
        for column in range(1, max_column + 1)
        if not worksheet.column_dimensions[_column_letter(column)].hidden
    ]
    if not rows or not columns:
        raise ExcelServiceError(f"工作表可见区域为空：{worksheet.title}")

    row_heights = {row: _row_height_px(worksheet, row) for row in rows}
    column_widths = {column: _column_width_px(worksheet, column) for column in columns}

    row_tops: dict[int, int] = {}
    y = _MARGIN_Y
    for row in rows:
        row_tops[row] = y
        y += row_heights[row]

    column_lefts: dict[int, int] = {}
    x = _MARGIN_X
    for column in columns:
        column_lefts[column] = x
        x += column_widths[column]

    merged_ranges, covered_merged_cells = _merged_ranges(worksheet)
    width = max(240, x + _MARGIN_X)
    height = max(160, y + _MARGIN_X)
    return SheetLayout(
        rows=rows,
        columns=columns,
        row_tops=row_tops,
        row_heights=row_heights,
        column_lefts=column_lefts,
        column_widths=column_widths,
        merged_ranges=merged_ranges,
        covered_merged_cells=covered_merged_cells,
        width=width,
        height=height,
    )


def _merged_ranges(worksheet) -> tuple[dict[tuple[int, int], tuple[int, int, int, int]], set[tuple[int, int]]]:
    ranges: dict[tuple[int, int], tuple[int, int, int, int]] = {}
    covered: set[tuple[int, int]] = set()
    for merged_range in worksheet.merged_cells.ranges:
        top_left = (merged_range.min_row, merged_range.min_col)
        ranges[top_left] = (
            merged_range.min_row,
            merged_range.min_col,
            merged_range.max_row,
            merged_range.max_col,
        )
        for row in range(merged_range.min_row, merged_range.max_row + 1):
            for column in range(merged_range.min_col, merged_range.max_col + 1):
                if (row, column) != top_left:
                    covered.add((row, column))
    return ranges, covered


def _iter_text_cells(worksheet, layout: SheetLayout) -> list[TextCell]:
    cells: list[TextCell] = []
    visible_rows = set(layout.rows)
    visible_columns = set(layout.columns)
    for row in layout.rows:
        for column in layout.columns:
            if (row, column) in layout.covered_merged_cells:
                continue
            cell = worksheet.cell(row, column)
            text = _format_cell_value(cell.value, preserve_line_breaks=True)
            if not text:
                continue
            merged_range = layout.merged_ranges.get((row, column))
            if merged_range:
                min_row, min_column, max_row, max_column = merged_range
                if not any(r in visible_rows for r in range(min_row, max_row + 1)):
                    continue
                if not any(c in visible_columns for c in range(min_column, max_column + 1)):
                    continue
            cells.append(
                TextCell(
                    row=row,
                    column=column,
                    text=text,
                    merged_range=merged_range,
                    layout_metadata=_cell_layout_metadata(cell),
                )
            )
    return cells


def _text_cell_box(layout: SheetLayout, cell: TextCell) -> tuple[int, int, int, int]:
    if cell.merged_range:
        min_row, min_column, max_row, max_column = cell.merged_range
        rows = [row for row in range(min_row, max_row + 1) if row in layout.row_tops]
        columns = [column for column in range(min_column, max_column + 1) if column in layout.column_lefts]
        if rows and columns:
            return _range_box(layout, min(rows), min(columns), max(rows), max(columns))
    return _cell_box(layout, cell.row, cell.column)


def _range_box(layout: SheetLayout, min_row: int, min_column: int, max_row: int, max_column: int) -> tuple[int, int, int, int]:
    x1 = layout.column_lefts[min_column]
    y1 = layout.row_tops[min_row]
    x2 = layout.column_lefts[max_column] + layout.column_widths[max_column]
    y2 = layout.row_tops[max_row] + layout.row_heights[max_row]
    return x1, y1, x2, y2


def _cell_box(layout: SheetLayout, row: int, column: int) -> tuple[int, int, int, int]:
    return _range_box(layout, row, column, row, column)


def _draw_text_in_cell(draw: ImageDraw.ImageDraw, text: str, box: tuple[int, int, int, int], font) -> None:
    x1, y1, x2, y2 = box
    max_width = max(1, x2 - x1 - _CELL_PADDING * 2)
    max_height = max(1, y2 - y1 - _CELL_PADDING * 2)
    lines = _wrap_text(draw, text, font, max_width)
    line_height = _line_height(draw, font)
    y = y1 + _CELL_PADDING
    for line in lines[: max(1, max_height // line_height)]:
        draw.text((x1 + _CELL_PADDING, y), line, fill=_TEXT_COLOR, font=font)
        y += line_height


def _draw_drawing_text_box(
    draw: ImageDraw.ImageDraw,
    item: DrawingTextBox,
    box: tuple[int, int, int, int],
    font,
    bold_font,
) -> None:
    draw.rectangle(box, outline=_DRAWING_BORDER_COLOR, fill=_DRAWING_FILL_COLOR)
    if not item.paragraphs or _has_mixed_run_text(item):
        _draw_text_in_cell(draw, item.text, box, font)
        return

    x1, y1, x2, y2 = box
    max_width = max(1, x2 - x1 - _CELL_PADDING * 2)
    max_height = max(1, y2 - y1 - _CELL_PADDING * 2)
    line_height = _line_height(draw, font)
    y = y1 + _CELL_PADDING
    for paragraph in item.paragraphs[: max(1, max_height // line_height)]:
        paragraph_font = bold_font if any(run.bold for run in paragraph.runs) else font
        for line in _wrap_text(draw, paragraph.text, paragraph_font, max_width, preserve_paragraphs=False):
            if y + line_height > y1 + _CELL_PADDING + max_height:
                return
            draw.text((x1 + _CELL_PADDING, y), line, fill=_TEXT_COLOR, font=paragraph_font)
            if any(run.underline for run in paragraph.runs):
                underline_y = y + line_height - 2
                draw.line((x1 + _CELL_PADDING, underline_y, x1 + _CELL_PADDING + _text_width(draw, line, paragraph_font), underline_y), fill=_TEXT_COLOR)
            y += line_height


def _has_mixed_run_text(item: DrawingTextBox) -> bool:
    return any(len(paragraph.runs) > 1 for paragraph in item.paragraphs)


def _wrap_text(draw: ImageDraw.ImageDraw, text: str, font, max_width: int, *, preserve_paragraphs: bool = True) -> list[str]:
    if preserve_paragraphs:
        lines: list[str] = []
        for paragraph in (text or "").splitlines() or [""]:
            lines.extend(_wrap_text(draw, paragraph, font, max_width, preserve_paragraphs=False))
        return lines
    words = (text or "").split()
    if not words:
        return [text]
    lines: list[str] = []
    current = ""
    for word in words:
        candidate = word if not current else f"{current} {word}"
        if _text_width(draw, candidate, font) <= max_width or not current:
            current = candidate
        else:
            lines.append(current)
            current = word
    if current:
        lines.append(current)
    return lines or [""]


def _text_width(draw: ImageDraw.ImageDraw, text: str, font) -> int:
    bbox = draw.textbbox((0, 0), text, font=font)
    return bbox[2] - bbox[0]


def _line_height(draw: ImageDraw.ImageDraw, font) -> int:
    bbox = draw.textbbox((0, 0), "测试Ay", font=font)
    return max(12, bbox[3] - bbox[1] + 4)


def _load_font(size: int, *, bold: bool = False):
    candidates = (
        [Path(r"C:\Windows\Fonts\msyhbd.ttc"), Path(r"C:\Windows\Fonts\simhei.ttf")]
        if bold
        else [Path(r"C:\Windows\Fonts\msyh.ttc"), Path(r"C:\Windows\Fonts\simhei.ttf")]
    )
    for candidate in candidates:
        if candidate.exists():
            try:
                return ImageFont.truetype(str(candidate), size=size)
            except OSError:
                pass
    return ImageFont.load_default()


def _row_height_px(worksheet, row: int) -> int:
    points = worksheet.row_dimensions[row].height or worksheet.sheet_format.defaultRowHeight or _DEFAULT_ROW_HEIGHT
    return max(18, min(120, int(float(points) * 96 / 72)))


def _column_width_px(worksheet, column: int) -> int:
    width = worksheet.column_dimensions[_column_letter(column)].width or _DEFAULT_COLUMN_WIDTH
    return max(40, min(260, int(float(width) * 7 + 12)))


def _format_cell_value(value: Any, *, preserve_line_breaks: bool = False) -> str:
    if value is None:
        return ""
    if isinstance(value, datetime):
        return value.strftime("%Y-%m-%d %H:%M:%S")
    if isinstance(value, date):
        return value.strftime("%Y-%m-%d")
    if isinstance(value, time):
        return value.strftime("%H:%M:%S")
    return _normalize_text(str(value), preserve_line_breaks=preserve_line_breaks)


def _normalize_text(text: str, *, preserve_line_breaks: bool = False) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    if not preserve_line_breaks:
        return " ".join(text.strip().split())
    lines = [" ".join(line.strip().split()) for line in text.split("\n")]
    return "\n".join(line for line in lines if line)


def _cell_layout_metadata(cell) -> dict[str, object] | None:
    metadata: dict[str, object] = {"source": "excel_cell"}
    alignment = getattr(cell, "alignment", None)
    if alignment is not None:
        alignment_metadata = {
            "wrap_text": bool(alignment.wrap_text),
            "horizontal": alignment.horizontal,
            "vertical": alignment.vertical,
            "indent": alignment.indent,
            "text_rotation": alignment.textRotation,
            "shrink_to_fit": bool(alignment.shrink_to_fit),
        }
        metadata["alignment"] = {key: value for key, value in alignment_metadata.items() if value not in (None, False)}
    font = getattr(cell, "font", None)
    if font is not None:
        font_metadata = {
            "bold": bool(font.bold),
            "underline": bool(font.underline),
            "name": font.name,
            "size": float(font.sz) if font.sz is not None else None,
        }
        metadata["font"] = {key: value for key, value in font_metadata.items() if value not in (None, False)}
    return metadata if len(metadata) > 1 else None


def _column_letter(index: int) -> str:
    result = ""
    while index:
        index, remainder = divmod(index - 1, 26)
        result = chr(65 + remainder) + result
    return result


def _scan_worksheet_drawings(source_path: str | Path, sheet_index: int) -> DrawingScan:
    try:
        with ZipFile(source_path) as archive:
            sheet_parts = _worksheet_part_names(archive)
            if sheet_index < 0 or sheet_index >= len(sheet_parts):
                return DrawingScan([])
            drawing_path = _sheet_drawing_path(archive, sheet_parts[sheet_index])
            if drawing_path is None:
                return DrawingScan([])
            if drawing_path not in archive.namelist():
                logger.warning("Excel drawing part is missing: workbook=%s drawing=%s", source_path, drawing_path)
                return DrawingScan([])
            return _parse_drawing_part(archive.read(drawing_path), drawing_path)
    except (BadZipFile, KeyError, ET.ParseError, OSError) as exc:
        logger.warning("Failed to inspect Excel drawings: workbook=%s error=%s", source_path, exc)
        return DrawingScan([])


def _worksheet_part_names(archive: ZipFile) -> list[str]:
    workbook_root = ET.fromstring(archive.read("xl/workbook.xml"))
    relationships = _relationship_map(archive.read("xl/_rels/workbook.xml.rels"))
    parts: list[str] = []
    for element in workbook_root.iter():
        if _local_name(element.tag) != "sheet":
            continue
        rel_id = element.get(f"{{{_OFFICE_REL_NS}}}id")
        if not rel_id or rel_id not in relationships:
            continue
        parts.append(_resolve_part_path("xl/workbook.xml", relationships[rel_id].target))
    return parts


def _sheet_drawing_path(archive: ZipFile, sheet_part: str) -> str | None:
    rels_path = f"{PurePosixPath(sheet_part).parent}/_rels/{PurePosixPath(sheet_part).name}.rels"
    if rels_path not in archive.namelist():
        return None
    relationships = _relationship_map(archive.read(rels_path))
    for relationship in relationships.values():
        if relationship.type == _DRAWING_REL_TYPE or relationship.type.endswith("/drawing"):
            return _resolve_part_path(sheet_part, relationship.target)
    return None


def _relationship_map(xml_bytes: bytes) -> dict[str, Relationship]:
    root = ET.fromstring(xml_bytes)
    relationships: dict[str, Relationship] = {}
    for element in root:
        if _local_name(element.tag) != "Relationship":
            continue
        rel_id = element.get("Id")
        rel_type = element.get("Type") or ""
        target = element.get("Target") or ""
        if rel_id and target:
            relationships[rel_id] = Relationship(rel_id, rel_type, target)
    return relationships


def _resolve_part_path(base_part: str, target: str) -> str:
    if target.startswith("/"):
        path = PurePosixPath(target.lstrip("/"))
    else:
        path = PurePosixPath(PurePosixPath(base_part).parent, target)
    parts: list[str] = []
    for part in path.parts:
        if part in {"", "."}:
            continue
        if part == "..":
            if parts:
                parts.pop()
            continue
        parts.append(part)
    return "/".join(parts)


def _parse_drawing_part(xml_bytes: bytes, drawing_path: str) -> DrawingScan:
    root = ET.fromstring(xml_bytes)
    text_boxes: list[DrawingTextBox] = []
    image_count = 0
    graphic_frame_count = 0
    shape_count = 0
    shape_without_text_count = 0

    for anchor in root:
        anchor_name = _local_name(anchor.tag)
        if anchor_name not in {"twoCellAnchor", "oneCellAnchor", "absoluteAnchor"}:
            continue
        anchor_shapes = [element for element in anchor.iter() if _local_name(element.tag) == "sp"]
        shape_count += len(anchor_shapes)
        image_count += sum(1 for element in anchor.iter() if _local_name(element.tag) == "pic")
        graphic_frame_count += sum(1 for element in anchor.iter() if _local_name(element.tag) == "graphicFrame")
        paragraphs = _drawing_text_paragraphs(anchor)
        text = _drawing_text_from_paragraphs(paragraphs)
        if not text:
            shape_without_text_count += len(anchor_shapes)
            continue
        text_boxes.append(_drawing_text_box_from_anchor(anchor, anchor_name, text, drawing_path, paragraphs))

    return DrawingScan(
        text_boxes=text_boxes,
        image_count=image_count,
        graphic_frame_count=graphic_frame_count,
        shape_count=shape_count,
        shape_without_text_count=shape_without_text_count,
    )


def _drawing_text_paragraphs(anchor: ET.Element) -> tuple[DrawingTextParagraph, ...]:
    paragraphs: list[DrawingTextParagraph] = []
    for paragraph in [element for element in anchor.iter() if _local_name(element.tag) == "p"]:
        runs: list[DrawingTextRun] = []
        paragraph_text_parts: list[str] = []
        cursor = 0
        for run in [child for child in paragraph if _local_name(child.tag) == "r"]:
            text = _normalize_text(_run_text(run), preserve_line_breaks=False)
            if not text:
                continue
            if paragraph_text_parts:
                paragraph_text_parts.append(" ")
                cursor += 1
            start = cursor
            paragraph_text_parts.append(text)
            cursor += len(text)
            runs.append(_drawing_text_run(run, text, start, cursor))
        paragraph_text = "".join(paragraph_text_parts).strip()
        if paragraph_text:
            paragraphs.append(DrawingTextParagraph(paragraph_text, tuple(runs)))
    return tuple(paragraphs)


def _drawing_text_from_paragraphs(paragraphs: tuple[DrawingTextParagraph, ...]) -> str:
    return "\n".join(paragraph.text for paragraph in paragraphs if paragraph.text.strip())


def _run_text(run: ET.Element) -> str:
    return "".join(element.text or "" for element in run.iter() if _local_name(element.tag) == "t")


def _drawing_text_run(run: ET.Element, text: str, start: int, end: int) -> DrawingTextRun:
    run_properties = _direct_child(run, "rPr")
    return DrawingTextRun(
        text=text,
        start=start,
        end=end,
        bold=_bool_attr(run_properties, "b"),
        underline=_underline_attr(run_properties),
        font_size=_font_size_attr(run_properties),
        font_family=_font_family(run_properties),
    )


def _drawing_text_box_from_anchor(
    anchor: ET.Element,
    anchor_type: str,
    text: str,
    drawing_path: str,
    paragraphs: tuple[DrawingTextParagraph, ...],
) -> DrawingTextBox:
    from_marker = _anchor_marker(_direct_child(anchor, "from"))
    to_marker = _anchor_marker(_direct_child(anchor, "to"))
    ext = _anchor_ext(_direct_child(anchor, "ext"))
    pos = _anchor_pos(_direct_child(anchor, "pos"))

    return DrawingTextBox(
        text=text,
        anchor_type=anchor_type,
        paragraphs=paragraphs,
        from_row=from_marker.get("row"),
        from_column=from_marker.get("column"),
        to_row=to_marker.get("row"),
        to_column=to_marker.get("column"),
        from_row_offset=from_marker.get("row_offset", 0) or 0,
        from_column_offset=from_marker.get("column_offset", 0) or 0,
        to_row_offset=to_marker.get("row_offset", 0) or 0,
        to_column_offset=to_marker.get("column_offset", 0) or 0,
        width_emu=ext.get("width"),
        height_emu=ext.get("height"),
        absolute_x_emu=pos.get("x"),
        absolute_y_emu=pos.get("y"),
        drawing_path=drawing_path,
    )


def _anchor_marker(element: ET.Element | None) -> dict[str, int | None]:
    if element is None:
        return {}
    column = _int_child_text(element, "col")
    row = _int_child_text(element, "row")
    return {
        "column": column + 1 if column is not None else None,
        "row": row + 1 if row is not None else None,
        "column_offset": _int_child_text(element, "colOff") or 0,
        "row_offset": _int_child_text(element, "rowOff") or 0,
    }


def _anchor_ext(element: ET.Element | None) -> dict[str, int | None]:
    if element is None:
        return {}
    return {"width": _int_attr(element, "cx"), "height": _int_attr(element, "cy")}


def _anchor_pos(element: ET.Element | None) -> dict[str, int | None]:
    if element is None:
        return {}
    return {"x": _int_attr(element, "x"), "y": _int_attr(element, "y")}


def _direct_child(element: ET.Element, name: str) -> ET.Element | None:
    for child in element:
        if _local_name(child.tag) == name:
            return child
    return None


def _int_child_text(element: ET.Element, name: str) -> int | None:
    child = _direct_child(element, name)
    if child is None or child.text is None:
        return None
    try:
        return int(child.text)
    except ValueError:
        return None


def _int_attr(element: ET.Element | None, name: str) -> int | None:
    if element is None:
        return None
    value = element.get(name)
    if value is None:
        return None
    try:
        return int(value)
    except ValueError:
        return None


def _bool_attr(element: ET.Element | None, name: str) -> bool:
    if element is None:
        return False
    return str(element.get(name, "")).lower() in {"1", "true", "on"}


def _underline_attr(element: ET.Element | None) -> bool:
    if element is None:
        return False
    value = element.get("u")
    return bool(value and value.lower() not in {"none", "0", "false"})


def _font_size_attr(element: ET.Element | None) -> float | None:
    size = _int_attr(element, "sz")
    if size is None:
        return None
    return size / 100


def _font_family(element: ET.Element | None) -> str | None:
    if element is None:
        return None
    for child in element:
        if _local_name(child.tag) in {"latin", "ea", "cs"}:
            return child.get("typeface")
    return None


def _local_name(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _drawing_layout_bounds(scan: DrawingScan) -> tuple[int, int] | None:
    max_row = 0
    max_column = 0
    default_row_px = int(_DEFAULT_ROW_HEIGHT * 96 / 72)
    default_column_px = int(_DEFAULT_COLUMN_WIDTH * 7 + 12)
    for item in scan.text_boxes:
        if item.from_row:
            max_row = max(max_row, item.from_row)
        if item.from_column:
            max_column = max(max_column, item.from_column)
        if item.to_row:
            max_row = max(max_row, item.to_row)
        elif item.from_row and item.height_emu:
            max_row = max(max_row, item.from_row + max(1, math.ceil(_emu_to_px(item.height_emu) / default_row_px)))
        if item.to_column:
            max_column = max(max_column, item.to_column)
        elif item.from_column and item.width_emu:
            max_column = max(
                max_column,
                item.from_column + max(1, math.ceil(_emu_to_px(item.width_emu) / default_column_px)),
            )
    if not max_row or not max_column:
        return None
    return max_row, max_column


def _drawing_text_box(layout: SheetLayout, item: DrawingTextBox) -> tuple[int, int, int, int]:
    if item.anchor_type == "absoluteAnchor":
        x1 = _emu_to_px(item.absolute_x_emu or 0) + _MARGIN_X
        y1 = _emu_to_px(item.absolute_y_emu or 0) + _MARGIN_Y
        x2 = x1 + max(80, _emu_to_px(item.width_emu or 0))
        y2 = y1 + max(32, _emu_to_px(item.height_emu or 0))
        return _normalize_box(x1, y1, x2, y2)

    if item.from_column is not None and item.from_row is not None:
        x1 = _column_anchor_position(layout, item.from_column) + _emu_to_px(item.from_column_offset)
        y1 = _row_anchor_position(layout, item.from_row) + _emu_to_px(item.from_row_offset)
    else:
        x1 = _MARGIN_X
        y1 = _MARGIN_Y

    if item.anchor_type == "twoCellAnchor" and item.to_column is not None and item.to_row is not None:
        x2 = _column_anchor_position(layout, item.to_column) + _emu_to_px(item.to_column_offset)
        y2 = _row_anchor_position(layout, item.to_row) + _emu_to_px(item.to_row_offset)
    else:
        x2 = x1 + max(80, _emu_to_px(item.width_emu or 0))
        y2 = y1 + max(32, _emu_to_px(item.height_emu or 0))
    return _normalize_box(x1, y1, x2, y2)


def _normalize_box(x1: int, y1: int, x2: int, y2: int) -> tuple[int, int, int, int]:
    if x2 <= x1:
        x2 = x1 + 80
    if y2 <= y1:
        y2 = y1 + 32
    return x1, y1, x2, y2


def _column_anchor_position(layout: SheetLayout, column: int) -> int:
    if column in layout.column_lefts:
        return layout.column_lefts[column]
    columns = sorted(layout.columns)
    default_width = int(_DEFAULT_COLUMN_WIDTH * 7 + 12)
    if not columns:
        return _MARGIN_X + (column - 1) * default_width
    first = columns[0]
    last = columns[-1]
    if column < first:
        return max(_MARGIN_X, layout.column_lefts[first] - (first - column) * default_width)
    return layout.column_lefts[last] + layout.column_widths[last] * (column - last)


def _row_anchor_position(layout: SheetLayout, row: int) -> int:
    if row in layout.row_tops:
        return layout.row_tops[row]
    rows = sorted(layout.rows)
    default_height = int(_DEFAULT_ROW_HEIGHT * 96 / 72)
    if not rows:
        return _MARGIN_Y + (row - 1) * default_height
    first = rows[0]
    last = rows[-1]
    if row < first:
        return max(_MARGIN_Y, layout.row_tops[first] - (first - row) * default_height)
    return layout.row_tops[last] + layout.row_heights[last] * (row - last)


def _emu_to_px(value: int | None) -> int:
    return int(round((value or 0) / _EMUS_PER_PIXEL))


def _expand_layout_to_boxes(layout: SheetLayout, boxes: list[tuple[int, int, int, int]]) -> SheetLayout:
    if not boxes:
        return layout
    width = max(layout.width, max(box[2] for box in boxes) + _MARGIN_X)
    height = max(layout.height, max(box[3] for box in boxes) + _MARGIN_Y)
    if width == layout.width and height == layout.height:
        return layout
    return replace(layout, width=width, height=height)


def _drawing_text_to_block(item: DrawingTextBox, box: tuple[int, int, int, int], page_index: int) -> OCRBlock:
    x1, y1, x2, y2 = box
    rowspan = 1
    colspan = 1
    if item.from_row is not None and item.to_row is not None:
        rowspan = max(1, item.to_row - item.from_row + 1)
    if item.from_column is not None and item.to_column is not None:
        colspan = max(1, item.to_column - item.from_column + 1)
    return OCRBlock(
        text=item.text,
        bbox=BoundingBox(float(x1), float(y1), float(x2), float(y2)),
        confidence=1.0,
        layout_kind="excel_text_box",
        layout_group_key=f"excel_sheet_{page_index:03d}",
        layout_row=item.from_row,
        layout_column=item.from_column,
        layout_rowspan=rowspan,
        layout_colspan=colspan,
        layout_metadata={
            "source": "excel_drawing_text",
            "anchor_type": item.anchor_type,
            "drawing_path": item.drawing_path,
            "from": {"row": item.from_row, "column": item.from_column},
            "to": {"row": item.to_row, "column": item.to_column},
            "paragraphs": _paragraph_metadata(item.paragraphs),
        },
    )


def _paragraph_metadata(paragraphs: tuple[DrawingTextParagraph, ...]) -> list[dict[str, object]]:
    return [
        {
            "text": paragraph.text,
            "runs": [
                {
                    key: value
                    for key, value in {
                        "text": run.text,
                        "start": run.start,
                        "end": run.end,
                        "bold": run.bold,
                        "underline": run.underline,
                        "font_size": run.font_size,
                        "font_family": run.font_family,
                    }.items()
                    if value not in (None, False)
                }
                for run in paragraph.runs
            ],
        }
        for paragraph in paragraphs
    ]


def _log_drawing_warnings(source_path: str | Path, sheet_title: str, scan: DrawingScan) -> None:
    if not scan.unsupported_count:
        return
    logger.warning(
        "Excel sheet contains unsupported drawing content that may need visual OCR: "
        "workbook=%s sheet=%s text_boxes=%s images=%s graphic_frames=%s textless_shapes=%s",
        source_path,
        sheet_title,
        len(scan.text_boxes),
        scan.image_count,
        scan.graphic_frame_count,
        scan.shape_without_text_count,
    )
