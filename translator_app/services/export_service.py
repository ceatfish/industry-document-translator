from __future__ import annotations

import math
import re
from dataclasses import dataclass, replace
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from translator_app.models.database import connect
from translator_app.services.ingest_service import IngestServiceError, get_document
from translator_app.settings import AppSettings


class ExportServiceError(ValueError):
    pass


_EMPTY_TRANSLATION_PLACEHOLDERS = {
    "[空译文，请人工补充]",
    "空译文，请人工补充",
}

_REFERENCE_ERROR_VALUES = {"#REF!"}


@dataclass(frozen=True)
class AnnotationSegment:
    segment_id: int
    segment_index: int
    annotation_number: int
    source_text: str
    target_text: str
    box: tuple[int, int, int, int]
    side: str
    layout_kind: str = "line"
    layout_group_key: str | None = None
    layout_row: int | None = None
    layout_column: int | None = None


@dataclass(frozen=True)
class AnnotationCard:
    segment: AnnotationSegment
    x1: int
    y1: int
    x2: int
    y2: int


@dataclass
class AnnotationRowLayout:
    segments: list[AnnotationSegment]
    card_widths: list[int]
    height: int
    y: int


@dataclass(frozen=True)
class AnnotationMetrics:
    panel_width: int
    gutter: int
    margin: int
    card_gap: int
    column_gap: int
    card_padding: int
    heading_height: int
    min_card_height: int


@dataclass(frozen=True)
class AnnotationFonts:
    heading: object
    number: object
    marker: object
    label: object
    body: object


def export_document_pdf(settings: AppSettings, document_id: int, export_mode: str = "annotation") -> Path:
    page_images = export_document_images(settings, document_id, export_mode=export_mode)
    if not page_images:
        raise ExportServiceError("No annotated page images were created")

    output_path = get_export_pdf_path(settings, document_id, export_mode=export_mode)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    rgb_images: list[Image.Image] = []
    try:
        for image_path in page_images:
            image = Image.open(image_path).convert("RGB")
            rgb_images.append(image)
        first, rest = rgb_images[0], rgb_images[1:]
        first.save(
            output_path,
            save_all=True,
            append_images=rest,
            format="PDF",
            resolution=settings.pdf_export_dpi,
        )
    finally:
        for image in rgb_images:
            image.close()

    return output_path


def export_document_images(settings: AppSettings, document_id: int, export_mode: str = "annotation") -> list[Path]:
    if export_mode not in {"annotation", "layout"}:
        raise ExportServiceError("Unsupported export mode")

    export_dir = settings.export_dir / str(document_id)
    export_dir.mkdir(parents=True, exist_ok=True)
    base_font = _load_font(settings.font_path, 18)

    with connect(settings.db_path) as conn:
        pages = conn.execute(
            """
            SELECT id, page_index, image_path, width, height, status
            FROM pages
            WHERE document_id = ?
            ORDER BY page_index
            """,
            (document_id,),
        ).fetchall()
        if not pages:
            raise ExportServiceError("Document has no rendered pages")

    annotated_paths: list[Path] = []
    for page in pages:
        source_path = _resolve_path(page["image_path"])
        if not source_path.exists():
            raise ExportServiceError(f"Page image not found: {source_path}")

        suffix = "layout" if export_mode == "layout" else "annotated"
        output_path = export_dir / f"page_{page['page_index'] + 1:04d}_{suffix}.png"
        with Image.open(source_path) as image:
            original = image.convert("RGB")
            if page["status"] == "skipped":
                canvas = original.copy()
                layout_updates = []
            elif export_mode == "layout":
                canvas, layout_updates = _render_page_with_layout_text(settings, original, base_font, page["id"])
            else:
                canvas, layout_updates = _render_page_with_annotations(settings, original, base_font, page["id"])
            canvas.save(output_path, format="PNG", dpi=(settings.pdf_export_dpi, settings.pdf_export_dpi))
            canvas.close()

        with connect(settings.db_path) as conn:
            next_status = "skipped" if page["status"] == "skipped" else "translated"
            image_column = "layout_image_path" if export_mode == "layout" else "translated_image_path"
            conn.execute(
                f"""
                UPDATE pages
                SET {image_column} = ?, status = ?
                WHERE id = ?
                """,
                (str(output_path), next_status, page["id"]),
            )
            for segment_id, layout_status in layout_updates:
                conn.execute(
                    """
                    UPDATE segments
                    SET layout_status = ?, updated_at = CURRENT_TIMESTAMP
                    WHERE id = ?
                    """,
                    (layout_status, segment_id),
                )
            conn.commit()

        annotated_paths.append(output_path)

    return annotated_paths


def update_document_layout_statuses(settings: AppSettings, document_id: int) -> int:
    updated = 0
    with connect(settings.db_path) as conn:
        rows = conn.execute(
            """
            SELECT id, source_text, COALESCE(NULLIF(TRIM(edited_text), ''), translated_text) AS target_text
            FROM segments
            WHERE document_id = ? AND COALESCE(export_enabled, 1) = 1 AND COALESCE(is_active, 1) = 1
            """,
            (document_id,),
        ).fetchall()
        for row in rows:
            layout_status = "layout_ok" if _is_exportable_annotation_text(row["source_text"] or "", row["target_text"] or "") else "manual_adjust"
            cursor = conn.execute(
                """
                UPDATE segments
                SET layout_status = ?, updated_at = CURRENT_TIMESTAMP
                WHERE id = ? AND layout_status != ?
                """,
                (layout_status, row["id"], layout_status),
            )
            updated += cursor.rowcount
        conn.commit()
    return updated


def get_export_pdf_path(settings: AppSettings, document_id: int, export_mode: str = "annotation") -> Path:
    with connect(settings.db_path) as conn:
        try:
            document = get_document(conn, document_id)
        except IngestServiceError as exc:
            raise ExportServiceError(str(exc)) from exc
    if export_mode not in {"annotation", "layout"}:
        raise ExportServiceError("Unsupported export mode")
    stem = _safe_stem(document["filename"])
    suffix = "layout" if export_mode == "layout" else "annotated"
    return settings.export_dir / str(document_id) / f"{stem}_{suffix}.pdf"


def get_translated_page_image(settings: AppSettings, page_id: int) -> Path:
    return _get_page_export_image(settings, page_id, "translated_image_path", "Annotated image has not been generated yet")



def get_layout_page_image(settings: AppSettings, page_id: int) -> Path:
    return _get_page_export_image(settings, page_id, "layout_image_path", "Layout image has not been generated yet")



def _get_page_export_image(settings: AppSettings, page_id: int, column: str, missing_message: str) -> Path:
    with connect(settings.db_path) as conn:
        page = conn.execute(
            f"""
            SELECT {column}
            FROM pages
            WHERE id = ?
            """,
            (page_id,),
        ).fetchone()
    if page is None or not page[column]:
        raise ExportServiceError(missing_message)
    path = _resolve_path(page[column])
    if not path.exists():
        raise ExportServiceError("Exported image file not found")
    return path


def _render_page_with_annotations(
    settings: AppSettings,
    original: Image.Image,
    base_font,
    page_id: int,
) -> tuple[Image.Image, list[tuple[int, str]]]:
    segments = _load_annotation_segments(settings, page_id, original.size, box_mode="source")
    layout_updates = [
        (segment.segment_id, "layout_ok" if _is_exportable_annotation_text(segment.source_text, segment.target_text) else "manual_adjust")
        for segment in segments
    ]
    annotation_segments = _number_annotation_segments(
        _sort_annotation_segments(
            [segment for segment in segments if _is_exportable_annotation_text(segment.source_text, segment.target_text)]
        )
    )
    if not annotation_segments:
        return original.copy(), layout_updates

    metrics = _annotation_metrics(settings, original.width)
    fonts = _annotation_fonts(settings, base_font)
    scratch = Image.new("RGB", (1, 1), "white")
    scratch_draw = ImageDraw.Draw(scratch)
    panel_x = original.width + metrics.gutter
    cards, cards_height = _layout_annotation_cards(
        scratch_draw,
        annotation_segments,
        fonts,
        metrics,
        panel_x,
        target_height=original.height,
    )

    canvas_width = original.width + metrics.gutter + metrics.panel_width
    canvas_height = max(original.height, cards_height)
    canvas = Image.new("RGB", (canvas_width, canvas_height), "white")
    page_x = 0
    canvas.paste(original, (page_x, 0))

    draw = ImageDraw.Draw(canvas)
    _draw_annotation_panel(draw, "译文批注", panel_x, canvas_height, metrics, fonts)
    _draw_page_markers(draw, cards, page_x, original.size, fonts, metrics)
    for card in cards:
        _draw_annotation_card(draw, card, fonts, metrics)

    return canvas, layout_updates


def _render_page_with_layout_text(
    settings: AppSettings,
    original: Image.Image,
    base_font,
    page_id: int,
) -> tuple[Image.Image, list[tuple[int, str]]]:
    segments = _load_annotation_segments(settings, page_id, original.size, box_mode="layout")
    canvas = original.copy()
    draw = ImageDraw.Draw(canvas)
    layout_updates: list[tuple[int, str]] = []
    for segment in segments:
        if not _is_exportable_annotation_text(segment.source_text, segment.target_text):
            layout_updates.append((segment.segment_id, "manual_adjust"))
            continue
        layout_status = _draw_layout_text_box(draw, segment, settings, base_font)
        layout_updates.append((segment.segment_id, layout_status))
    return canvas, layout_updates



def _draw_layout_text_box(
    draw: ImageDraw.ImageDraw,
    segment: AnnotationSegment,
    settings: AppSettings,
    base_font,
) -> str:
    x1, y1, x2, y2 = segment.box
    padding = 6
    available_width = max(1, x2 - x1 - padding * 2)
    available_height = max(1, y2 - y1 - padding * 2)
    max_size = max(10, min(42, int((y2 - y1) * 0.55)))
    min_size = 8
    chosen_font = base_font
    chosen_lines = [segment.target_text]
    chosen_line_height = 10
    fits = False

    scratch = Image.new("RGB", (1, 1), "white")
    scratch_draw = ImageDraw.Draw(scratch)
    for size in range(max_size, min_size - 1, -1):
        font = _load_font(settings.font_path, size) if settings.font_path else base_font
        lines = _wrap_text(scratch_draw, segment.target_text, font, available_width)
        line_height = _line_height(scratch_draw, font)
        if line_height * len(lines) <= available_height:
            chosen_font = font
            chosen_lines = lines
            chosen_line_height = line_height
            fits = True
            break
        chosen_font = font
        chosen_lines = lines
        chosen_line_height = line_height

    draw.rectangle((x1, y1, x2, y2), fill=(255, 255, 255), outline=(203, 213, 225), width=1)
    text_y = y1 + padding
    max_lines = max(1, available_height // max(1, chosen_line_height))
    visible_lines = chosen_lines[:max_lines]
    if not fits and visible_lines:
        visible_lines[-1] = _ellipsize(draw, visible_lines[-1], chosen_font, available_width)
    for line in visible_lines:
        draw.text((x1 + padding, text_y), line, fill=(17, 24, 39), font=chosen_font)
        text_y += chosen_line_height
    return "layout_ok" if fits else "overflow"



def _load_annotation_segments(
    settings: AppSettings,
    page_id: int,
    image_size: tuple[int, int],
    *,
    box_mode: str = "source",
) -> list[AnnotationSegment]:
    with connect(settings.db_path) as conn:
        rows = conn.execute(
            """
            SELECT id, segment_index, source_text,
                   COALESCE(NULLIF(TRIM(edited_text), ''), translated_text) AS target_text,
                   x1, y1, x2, y2,
                   layout_x1, layout_y1, layout_x2, layout_y2,
                   layout_kind, layout_group_key, layout_row, layout_column
            FROM segments
            WHERE page_id = ? AND COALESCE(export_enabled, 1) = 1 AND COALESCE(is_active, 1) = 1
            ORDER BY segment_index
            """,
            (page_id,),
        ).fetchall()

    segments: list[AnnotationSegment] = []
    page_midpoint = image_size[0] / 2
    for row in rows:
        raw_box = (row["x1"], row["y1"], row["x2"], row["y2"])
        if box_mode == "layout" and all(row[key] is not None for key in ["layout_x1", "layout_y1", "layout_x2", "layout_y2"]):
            raw_box = (row["layout_x1"], row["layout_y1"], row["layout_x2"], row["layout_y2"])
        box = _normalize_box(raw_box, image_size)
        center_x = (box[0] + box[2]) / 2
        side = "left" if center_x < page_midpoint else "right"
        segments.append(
            AnnotationSegment(
                segment_id=row["id"],
                segment_index=row["segment_index"],
                annotation_number=0,
                source_text=(row["source_text"] or "").strip(),
                target_text=(row["target_text"] or "").strip(),
                box=box,
                side=side,
                layout_kind=row["layout_kind"] or "line",
                layout_group_key=row["layout_group_key"],
                layout_row=row["layout_row"],
                layout_column=row["layout_column"],
            )
        )
    return segments


def _annotation_metrics(settings: AppSettings, page_width: int) -> AnnotationMetrics:
    dpi = settings.pdf_export_dpi
    panel_width = max(1090, min(max(1248, round(dpi * 8.06)), max(1170, round(page_width * 1.24))))
    gutter = max(28, round(dpi * 0.09))
    margin = max(26, round(dpi * 0.11))
    card_gap = max(21, round(dpi * 0.085))
    column_gap = max(23, round(dpi * 0.09))
    card_padding = max(23, round(dpi * 0.10))
    heading_height = max(130, round(dpi * 0.59))
    min_card_height = max(125, round(dpi * 0.55))
    return AnnotationMetrics(
        panel_width=panel_width,
        gutter=gutter,
        margin=margin,
        card_gap=card_gap,
        column_gap=column_gap,
        card_padding=card_padding,
        heading_height=heading_height,
        min_card_height=min_card_height,
    )


def _annotation_fonts(settings: AppSettings, base_font) -> AnnotationFonts:
    body_size = max(39, min(57, round(settings.pdf_export_dpi * 0.31)))
    label_size = max(31, body_size - 2)
    number_size = max(42, body_size + 3)
    marker_size = max(44, min(64, round(settings.pdf_export_dpi * 0.34)))
    heading_size = max(49, body_size + 8)
    return AnnotationFonts(
        heading=_load_font(settings.font_path, heading_size) if settings.font_path else base_font,
        number=_load_font(settings.font_path, number_size) if settings.font_path else base_font,
        marker=_load_font(settings.font_path, marker_size) if settings.font_path else base_font,
        label=_load_font(settings.font_path, label_size) if settings.font_path else base_font,
        body=_load_font(settings.font_path, body_size) if settings.font_path else base_font,
    )


def _sort_annotation_segments(segments: list[AnnotationSegment]) -> list[AnnotationSegment]:
    return sorted(segments, key=_annotation_sort_key)


def _annotation_sort_key(segment: AnnotationSegment):
    if segment.layout_kind in {"table_cell", "excel_cell"} and segment.layout_row is not None and segment.layout_column is not None:
        return (segment.box[1], segment.box[0], segment.layout_group_key or "", segment.layout_row, segment.layout_column, segment.segment_index)
    return (segment.box[1], segment.box[0], "", -1, -1, segment.segment_index)


def _number_annotation_segments(segments: list[AnnotationSegment]) -> list[AnnotationSegment]:
    return [replace(segment, annotation_number=index) for index, segment in enumerate(segments, start=1)]


def _layout_annotation_cards(
    draw: ImageDraw.ImageDraw,
    segments: list[AnnotationSegment],
    fonts: AnnotationFonts,
    metrics: AnnotationMetrics,
    panel_x: int,
    target_height: int | None = None,
) -> tuple[list[AnnotationCard], int]:
    if not segments:
        return [], metrics.heading_height + metrics.margin

    x1 = panel_x + metrics.margin
    x2 = panel_x + metrics.panel_width - metrics.margin
    available_width = max(1, x2 - x1)
    grouped_rows = _group_annotation_rows(draw, segments, fonts, metrics, available_width)
    next_y = metrics.heading_height
    row_layouts: list[AnnotationRowLayout] = []

    for row in grouped_rows:
        row_center_y = _row_anchor_y(row)
        item_count = len(row)
        row_units = [
            _annotation_card_units(draw, segment, fonts, metrics, available_width, max_units=9)
            for segment in row
        ]
        total_units = max(1, sum(row_units))
        row_card_width = max(item_count, available_width - metrics.column_gap * (item_count - 1))
        card_widths: list[int] = []
        used_width = 0
        used_units = 0
        for index, units in enumerate(row_units):
            if index == item_count - 1:
                width = max(1, row_card_width - used_width)
            else:
                used_units += units
                next_width = round(row_card_width * used_units / total_units)
                width = max(1, next_width - used_width)
            card_widths.append(width)
            used_width += width

        heights = [
            _annotation_card_height(draw, segment, fonts, metrics, max(1, width - metrics.card_padding * 2))
            for segment, width in zip(row, card_widths)
        ]
        row_height = max(heights)
        desired_y = max(metrics.heading_height, row_center_y - row_height // 2)
        y = max(desired_y, next_y)
        row_layouts.append(AnnotationRowLayout(segments=row, card_widths=card_widths, height=row_height, y=y))
        next_y = y + row_height + metrics.card_gap

    _fit_annotation_rows_to_target_height(row_layouts, metrics, target_height)

    cards: list[AnnotationCard] = []
    for row_layout in row_layouts:
        card_x1 = x1
        for segment, width in zip(row_layout.segments, row_layout.card_widths):
            card_x2 = card_x1 + width
            cards.append(
                AnnotationCard(
                    segment=segment,
                    x1=card_x1,
                    y1=row_layout.y,
                    x2=card_x2,
                    y2=row_layout.y + row_layout.height,
                )
            )
            card_x1 = card_x2 + metrics.column_gap

    cards_height = max((row.y + row.height for row in row_layouts), default=metrics.heading_height) + metrics.margin
    return cards, cards_height


def _fit_annotation_rows_to_target_height(
    rows: list[AnnotationRowLayout],
    metrics: AnnotationMetrics,
    target_height: int | None,
) -> None:
    if not rows or target_height is None:
        return
    current_bottom = rows[-1].y + rows[-1].height + metrics.margin
    if current_bottom <= target_height:
        return

    min_y = metrics.heading_height
    minimum_stacked_bottom = (
        min_y
        + sum(row.height for row in rows)
        + metrics.card_gap * max(0, len(rows) - 1)
        + metrics.margin
    )
    target_bottom = max(target_height, minimum_stacked_bottom) - metrics.margin

    next_row_y: int | None = None
    for row in reversed(rows):
        if next_row_y is None:
            row.y = max(min_y, min(row.y, target_bottom - row.height))
        else:
            row.y = max(min_y, min(row.y, next_row_y - metrics.card_gap - row.height))
        next_row_y = row.y


def _group_annotation_rows(
    draw: ImageDraw.ImageDraw,
    segments: list[AnnotationSegment],
    fonts: AnnotationFonts,
    metrics: AnnotationMetrics,
    available_width: int,
) -> list[list[AnnotationSegment]]:
    rows: list[list[AnnotationSegment]] = []
    row: list[AnnotationSegment] = []
    row_units = 0
    max_units = 9

    for segment in segments:
        units = _annotation_card_units(draw, segment, fonts, metrics, available_width, max_units)
        if row and row_units + units > max_units:
            rows.append(row)
            row = []
            row_units = 0
        row.append(segment)
        row_units += units

    if row:
        rows.append(row)
    return rows


def _annotation_card_units(
    draw: ImageDraw.ImageDraw,
    segment: AnnotationSegment,
    fonts: AnnotationFonts,
    metrics: AnnotationMetrics,
    available_width: int,
    max_units: int,
) -> int:
    target = _excerpt(segment.target_text, 220)
    prefix_width = _text_width(draw, f"#{segment.annotation_number} ", fonts.number)
    text_width = _text_width(draw, target, fonts.body)
    unit_width = max(1, available_width // max_units)
    desired_width = prefix_width + text_width + metrics.card_padding * 2 + 10
    return max(1, min(max_units, math.ceil(desired_width / unit_width)))


def _row_anchor_y(row: list[AnnotationSegment]) -> int:
    return sum(_source_center_y(segment) for segment in row) // max(1, len(row))


def _source_center_y(segment: AnnotationSegment) -> int:
    return segment.box[1] + (segment.box[3] - segment.box[1]) // 2


def _annotation_card_height(
    draw: ImageDraw.ImageDraw,
    segment: AnnotationSegment,
    fonts: AnnotationFonts,
    metrics: AnnotationMetrics,
    max_width: int,
) -> int:
    lines = _wrap_annotation_card_lines(draw, segment, fonts, max_width)
    line_height = max(_line_height(draw, fonts.number), _line_height(draw, fonts.body))
    content_height = line_height * len(lines) + metrics.card_padding * 2
    return max(metrics.min_card_height, content_height)


def _wrap_annotation_card_lines(
    draw: ImageDraw.ImageDraw,
    segment: AnnotationSegment,
    fonts: AnnotationFonts,
    max_width: int,
) -> list[str]:
    target = _excerpt(segment.target_text, 220)
    prefix_width = _text_width(draw, f"#{segment.annotation_number} ", fonts.number)
    first_line_width = max(1, max_width - prefix_width)
    first_line, rest = _take_text_for_width(draw, target, fonts.body, first_line_width)
    lines = [first_line]
    if rest:
        lines.extend(_wrap_text(draw, rest, fonts.body, max_width))
    return lines


def _take_text_for_width(draw: ImageDraw.ImageDraw, text: str, font, max_width: int) -> tuple[str, str]:
    if _text_width(draw, text, font) <= max_width:
        return text, ""

    current = ""
    consumed = 0
    for token in _text_tokens(text):
        candidate = current + token
        if _text_width(draw, candidate, font) <= max_width or not current:
            if _text_width(draw, candidate, font) <= max_width:
                current = candidate
                consumed += len(token)
                continue
            for char in token:
                candidate = current + char
                if _text_width(draw, candidate, font) <= max_width or not current:
                    current = candidate
                    consumed += 1
                else:
                    break
            break
        break

    return current.rstrip(), text[consumed:].lstrip()


def _draw_annotation_panel(
    draw: ImageDraw.ImageDraw,
    title: str,
    panel_x: int,
    canvas_height: int,
    metrics: AnnotationMetrics,
    fonts: AnnotationFonts,
) -> None:
    left = panel_x
    right = panel_x + metrics.panel_width
    draw.rectangle((left, 0, right, metrics.heading_height), fill=(248, 250, 252))
    draw.line((right, 0, right, canvas_height), fill=(226, 232, 240), width=1)
    draw.line((left, metrics.heading_height, right, metrics.heading_height), fill=(226, 232, 240), width=1)
    draw.text((left + metrics.margin, metrics.margin), title, fill=(15, 23, 42), font=fonts.heading)


def _draw_annotation_card(
    draw: ImageDraw.ImageDraw,
    card: AnnotationCard,
    fonts: AnnotationFonts,
    metrics: AnnotationMetrics,
) -> None:
    radius_color = (203, 213, 225)
    draw.rounded_rectangle((card.x1, card.y1, card.x2, card.y2), radius=10, fill=(255, 255, 255), outline=radius_color, width=1)
    x = card.x1 + metrics.card_padding
    y = card.y1 + metrics.card_padding
    number_text = f"#{card.segment.annotation_number} "
    max_width = max(1, card.x2 - card.x1 - metrics.card_padding * 2)
    lines = _wrap_annotation_card_lines(draw, card.segment, fonts, max_width)
    line_height = max(_line_height(draw, fonts.number), _line_height(draw, fonts.body))

    draw.text((x, y), number_text, fill=(37, 99, 235), font=fonts.number)
    draw.text((x + _text_width(draw, number_text, fonts.number), y), lines[0], fill=(17, 24, 39), font=fonts.body)
    y += line_height

    for line in lines[1:]:
        draw.text((x, y), line, fill=(17, 24, 39), font=fonts.body)
        y += line_height


def _draw_page_markers(
    draw: ImageDraw.ImageDraw,
    cards: list[AnnotationCard],
    page_x: int,
    page_size: tuple[int, int],
    fonts: AnnotationFonts,
    metrics: AnnotationMetrics,
) -> None:
    occupied_boxes: list[tuple[int, int, int, int]] = []
    for card in sorted(cards, key=lambda item: item.segment.annotation_number):
        marker_box = _draw_page_marker(draw, card, page_x, page_size, fonts, metrics, occupied_boxes)
        occupied_boxes.append(marker_box)


def _draw_page_marker(
    draw: ImageDraw.ImageDraw,
    card: AnnotationCard,
    page_x: int,
    page_size: tuple[int, int],
    fonts: AnnotationFonts,
    metrics: AnnotationMetrics,
    occupied_boxes: list[tuple[int, int, int, int]] | None = None,
) -> tuple[int, int, int, int]:
    number = f"#{card.segment.annotation_number}"
    text_box = draw.textbbox((0, 0), number, font=fonts.marker)
    text_width = text_box[2] - text_box[0]
    text_height = text_box[3] - text_box[1]
    padding_x = max(18, metrics.card_padding)
    padding_y = max(12, metrics.card_padding // 2)
    marker_width = max(76, text_width + padding_x * 2)
    marker_height = max(54, text_height + padding_y * 2)
    x1, y1, x2, y2 = _marker_box(card.segment.box, page_x, page_size, marker_width, marker_height, occupied_boxes or [])
    marker_color = (37, 99, 235)
    connector_color = (96, 165, 250)
    source_x1, source_y1, source_x2, source_y2 = card.segment.box
    source_anchor_x = page_x + max(source_x1, min(source_x2, (x1 + x2) // 2))
    source_anchor_y = max(source_y1, min(source_y2, (y1 + y2) // 2))
    marker_anchor_x = x1 if x1 > page_x + source_x2 else x2 if x2 < page_x + source_x1 else (x1 + x2) // 2
    marker_anchor_y = max(y1, min(y2, source_anchor_y))
    draw.line((marker_anchor_x, marker_anchor_y, source_anchor_x, source_anchor_y), fill=connector_color, width=3)
    draw.rounded_rectangle((x1, y1, x2, y2), radius=marker_height // 2, fill=marker_color, outline=(29, 78, 216), width=2)
    text_x = x1 + max(0, (marker_width - text_width) // 2) - text_box[0]
    text_y = y1 + max(0, (marker_height - text_height) // 2) - text_box[1]
    draw.text((text_x, text_y), number, fill=(255, 255, 255), font=fonts.marker)
    return x1, y1, x2, y2


def _marker_box(
    source_box: tuple[int, int, int, int],
    page_x: int,
    page_size: tuple[int, int],
    marker_width: int,
    marker_height: int,
    occupied_boxes: list[tuple[int, int, int, int]] | None = None,
) -> tuple[int, int, int, int]:
    page_width, page_height = page_size
    source_x1, source_y1, source_x2, source_y2 = source_box
    occupied_boxes = occupied_boxes or []
    gap = max(4, marker_height // 8)
    source_center_x = source_x1 + (source_x2 - source_x1) // 2
    source_center_y = source_y1 + (source_y2 - source_y1) // 2
    centered_y = max(0, min(page_height - marker_height, source_center_y - marker_height // 2))
    centered_x = max(0, min(page_width - marker_width, source_center_x - marker_width // 2))

    candidates = [
        (source_x1 - gap - marker_width, centered_y),
        (source_x2 + gap, centered_y),
        (source_x1, source_y1 - gap - marker_height),
        (source_x1, source_y2 + gap),
        (centered_x, source_y1 - gap - marker_height),
        (centered_x, source_y2 + gap),
    ]
    vertical_steps = [0]
    for step in range(1, 10):
        delta = step * max(8, marker_height // 2)
        vertical_steps.extend([-delta, delta])
    expanded_candidates = []
    for x, y in candidates:
        for delta_y in vertical_steps:
            expanded_candidates.append((x, y + delta_y))
    for x, y in expanded_candidates:
        if _marker_fits_page(x, y, page_width, page_height, marker_width, marker_height):
            candidate = (page_x + x, y, page_x + x + marker_width, y + marker_height)
            if not any(_boxes_overlap(candidate, box, padding=4) for box in occupied_boxes):
                return candidate

    for x, y in expanded_candidates:
        if _marker_fits_page(x, y, page_width, page_height, marker_width, marker_height):
            return page_x + x, y, page_x + x + marker_width, y + marker_height

    x = max(0, min(page_width - marker_width, source_center_x - marker_width // 2))
    y = max(0, min(page_height - marker_height, source_y1 - gap - marker_height))
    return page_x + x, y, page_x + x + marker_width, y + marker_height


def _marker_fits_page(
    x: int,
    y: int,
    page_width: int,
    page_height: int,
    marker_width: int,
    marker_height: int,
) -> bool:
    return x >= 0 and y >= 0 and x + marker_width <= page_width and y + marker_height <= page_height


def _boxes_overlap(first: tuple[int, int, int, int], second: tuple[int, int, int, int], padding: int = 0) -> bool:
    return not (
        first[2] + padding <= second[0]
        or first[0] - padding >= second[2]
        or first[3] + padding <= second[1]
        or first[1] - padding >= second[3]
    )


def _is_exportable_annotation_text(source_text: str, target_text: str) -> bool:
    if _is_reference_error_text(source_text):
        return False
    return _is_meaningful_annotation_text(target_text)


def _is_meaningful_annotation_text(text: str) -> bool:
    compact = " ".join((text or "").split())
    if not compact or compact in _EMPTY_TRANSLATION_PLACEHOLDERS or _is_reference_error_text(compact):
        return False
    return any(char.isalnum() or _is_cjk(char) for char in compact)


def _is_reference_error_text(text: str) -> bool:
    compact = " ".join((text or "").split())
    normalized = compact.replace("！", "!").upper()
    return normalized in _REFERENCE_ERROR_VALUES


def _excerpt(text: str, max_chars: int) -> str:
    compact = " ".join((text or "").split())
    if len(compact) <= max_chars:
        return compact
    return compact[: max_chars - 1].rstrip() + "…"


def _wrap_text(draw: ImageDraw.ImageDraw, text: str, font, max_width: int) -> list[str]:
    wrapped: list[str] = []
    paragraphs = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    for paragraph in paragraphs:
        lines = _wrap_paragraph(draw, paragraph.strip(), font, max_width)
        wrapped.extend(lines or [""])
    return wrapped or [""]


def _wrap_paragraph(draw: ImageDraw.ImageDraw, text: str, font, max_width: int) -> list[str]:
    if not text:
        return [""]

    lines: list[str] = []
    current = ""
    for token in _text_tokens(text):
        if token.isspace() and not current:
            continue
        candidate = current + token
        if _text_width(draw, candidate, font) <= max_width or not current:
            if _text_width(draw, candidate, font) <= max_width:
                current = candidate
                continue
            pieces = _split_oversized_token(draw, token, font, max_width)
            lines.extend(pieces[:-1])
            current = pieces[-1]
            continue

        lines.append(current.rstrip())
        current = token.lstrip()
        if _text_width(draw, current, font) > max_width:
            pieces = _split_oversized_token(draw, current, font, max_width)
            lines.extend(pieces[:-1])
            current = pieces[-1]

    if current:
        lines.append(current.rstrip())
    return lines


def _text_tokens(text: str) -> list[str]:
    tokens: list[str] = []
    buffer = ""
    for char in text:
        if _is_cjk(char):
            if buffer:
                tokens.append(buffer)
                buffer = ""
            tokens.append(char)
        elif char.isspace():
            if buffer:
                tokens.append(buffer)
                buffer = ""
            tokens.append(char)
        else:
            buffer += char
    if buffer:
        tokens.append(buffer)
    return tokens


def _split_oversized_token(draw: ImageDraw.ImageDraw, token: str, font, max_width: int) -> list[str]:
    pieces: list[str] = []
    current = ""
    for char in token:
        candidate = current + char
        if _text_width(draw, candidate, font) <= max_width or not current:
            current = candidate
        else:
            pieces.append(current)
            current = char
    if current:
        pieces.append(current)
    return pieces or [token]


def _ellipsize(draw: ImageDraw.ImageDraw, text: str, font, max_width: int) -> str:
    marker = "…"
    if _text_width(draw, marker, font) > max_width:
        return ""
    candidate = text.rstrip()
    while candidate and _text_width(draw, candidate + marker, font) > max_width:
        candidate = candidate[:-1].rstrip()
    return candidate + marker if candidate else marker


def _line_height(draw: ImageDraw.ImageDraw, font) -> int:
    bbox = draw.textbbox((0, 0), "测试Ay", font=font)
    return max(9, math.ceil((bbox[3] - bbox[1]) * 1.1))


def _text_width(draw: ImageDraw.ImageDraw, text: str, font) -> int:
    if not text:
        return 0
    bbox = draw.textbbox((0, 0), text, font=font)
    return bbox[2] - bbox[0]


def _normalize_box(raw_box: tuple[float, float, float, float], image_size: tuple[int, int]) -> tuple[int, int, int, int]:
    width, height = image_size
    left, top, right, bottom = raw_box
    x1 = max(0, min(width - 1, math.floor(min(left, right))))
    y1 = max(0, min(height - 1, math.floor(min(top, bottom))))
    x2 = max(x1 + 1, min(width, math.ceil(max(left, right))))
    y2 = max(y1 + 1, min(height, math.ceil(max(top, bottom))))
    return x1, y1, x2, y2


def _is_cjk(char: str) -> bool:
    return "㐀" <= char <= "鿿" or "豈" <= char <= "﫿"


def _load_font(font_path: Path | None, size: int):
    if font_path and font_path.exists():
        try:
            return ImageFont.truetype(str(font_path), size=size)
        except OSError:
            pass
    return ImageFont.load_default()


def _resolve_path(path_value: str) -> Path:
    path = Path(path_value)
    if path.is_absolute():
        return path
    return Path.cwd() / path


def _safe_stem(filename: str) -> str:
    stem = Path(filename).stem.strip() or "document"
    stem = re.sub(r"[^0-9A-Za-z._\-一-鿿]+", "_", stem).strip("._-") or "document"
    return stem[:80]
