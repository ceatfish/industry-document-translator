from pathlib import Path

from PIL import Image, ImageChops, ImageDraw

from translator_app.models.database import connect, init_db
from translator_app.services.export_service import (
    AnnotationSegment,
    ExportServiceError,
    _annotation_card_height,
    _annotation_card_units,
    _annotation_fonts,
    _annotation_metrics,
    _is_exportable_annotation_text,
    _layout_annotation_cards,
    _is_meaningful_annotation_text,
    _marker_box,
    _load_annotation_segments,
    _load_font,
    _number_annotation_segments,
    _sort_annotation_segments,
    export_document_images,
    export_document_pdf,
    update_document_layout_statuses,
)
from translator_app.settings import AppSettings


def _settings(tmp_path: Path) -> AppSettings:
    data_dir = tmp_path / "data"
    return AppSettings(
        host="127.0.0.1",
        port=8123,
        data_dir=data_dir,
        db_path=data_dir / "app.db",
        log_level="INFO",
        upload_dir=data_dir / "uploads",
        project_dir=data_dir / "projects",
        export_dir=data_dir / "exports",
        font_path=None,
        ocr_provider="pdf_text",
        ocr_lang="en",
        translation_api_base_url="https://example.com",
        translation_api_key="",
        translation_model="mock",
        translation_temperature=0.2,
        deep_translation_api_base_url="https://example.com",
        deep_translation_api_key="",
        deep_translation_model="mock",
        deep_translation_temperature=0.1,
        deep_translation_timeout_seconds=240,
        pdf_render_dpi=144,
        pdf_export_dpi=144,
        pdf_adaptive_background_fill=False,
    )


def _insert_document(settings: AppSettings, image_path: Path) -> tuple[int, int, int, int]:
    init_db(settings.db_path)
    with connect(settings.db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO documents (filename, source_path, status)
            VALUES ('sample.pdf', ?, 'ready_for_review')
            """,
            (str(image_path),),
        )
        document_id = cursor.lastrowid
        cursor = conn.execute(
            """
            INSERT INTO pages (document_id, page_index, image_path, width, height, status)
            VALUES (?, 0, ?, 160, 120, 'rendered')
            """,
            (document_id, str(image_path)),
        )
        page_id = cursor.lastrowid
        cursor = conn.execute(
            """
            INSERT INTO segments (
                document_id, page_id, segment_index, source_text, translated_text,
                x1, y1, x2, y2, translation_status, review_status
            )
            VALUES (?, ?, 0, 'Left source text', '左侧译文', 10, 20, 70, 38, 'translated', 'unreviewed')
            """,
            (document_id, page_id),
        )
        left_segment_id = cursor.lastrowid
        cursor = conn.execute(
            """
            INSERT INTO segments (
                document_id, page_id, segment_index, source_text, translated_text,
                x1, y1, x2, y2, translation_status, review_status
            )
            VALUES (?, ?, 1, 'Right source text', '右侧译文内容较长，用于测试自动换行', 95, 70, 150, 90, 'translated', 'unreviewed')
            """,
            (document_id, page_id),
        )
        right_segment_id = cursor.lastrowid
        conn.commit()
    return document_id, page_id, left_segment_id, right_segment_id


def test_export_marks_source_positions_and_uses_single_right_annotation_area(tmp_path) -> None:
    settings = _settings(tmp_path)
    settings.ensure_directories()
    image_path = tmp_path / "source.png"
    source = Image.new("RGB", (160, 120), "white")
    for x in range(10, 70):
        for y in range(20, 38):
            source.putpixel((x, y), (30, 80, 160))
    for x in range(95, 150):
        for y in range(70, 90):
            source.putpixel((x, y), (160, 80, 30))
    source.save(image_path)
    document_id, _, _, _ = _insert_document(settings, image_path)

    [annotated_path] = export_document_images(settings, document_id)

    with Image.open(image_path).convert("RGB") as original, Image.open(annotated_path).convert("RGB") as annotated:
        assert annotated.width > original.width
        assert annotated.height >= original.height
        page_crop = annotated.crop((0, 0, original.width, original.height))
        untouched_area = page_crop.crop((0, 0, 30, 15))
        assert ImageChops.difference(original.crop((0, 0, 30, 15)), untouched_area).getbbox() is None
        source_area = page_crop.crop((10, 20, 70, 38))
        assert ImageChops.difference(original.crop((10, 20, 70, 38)), source_area).getbbox() is None
        source_marker_area = page_crop.crop((74, 10, 126, 48))
        assert ImageChops.difference(original.crop((74, 10, 126, 48)), source_marker_area).getbbox() is not None
        marker_pixels = list(source_marker_area.getdata())
        assert sum(1 for pixel in marker_pixels if pixel == (37, 99, 235)) > 20
        assert sum(1 for pixel in marker_pixels if pixel == (255, 255, 255)) > 5
        annotation_area = annotated.crop((original.width, 0, annotated.width, annotated.height))
        assert ImageChops.difference(annotation_area, Image.new("RGB", annotation_area.size, "white")).getbbox() is not None


def test_annotation_and_layout_exports_write_separate_files_and_page_paths(tmp_path) -> None:
    settings = _settings(tmp_path)
    settings.ensure_directories()
    image_path = tmp_path / "source.png"
    Image.new("RGB", (160, 120), "white").save(image_path)
    document_id, page_id, _, _ = _insert_document(settings, image_path)

    [annotated_path] = export_document_images(settings, document_id)
    [layout_path] = export_document_images(settings, document_id, export_mode="layout")
    annotated_pdf = export_document_pdf(settings, document_id)
    layout_pdf = export_document_pdf(settings, document_id, export_mode="layout")

    with connect(settings.db_path) as conn:
        page = conn.execute("SELECT translated_image_path, layout_image_path FROM pages WHERE id = ?", (page_id,)).fetchone()

    assert annotated_path.name == "page_0001_annotated.png"
    assert layout_path.name == "page_0001_layout.png"
    assert page["translated_image_path"].endswith("page_0001_annotated.png")
    assert page["layout_image_path"].endswith("page_0001_layout.png")
    assert annotated_pdf.name == "sample_annotated.pdf"
    assert layout_pdf.name == "sample_layout.pdf"
    assert annotated_pdf.exists()
    assert layout_pdf.exists()



def test_layout_export_draws_translations_on_original_page(tmp_path) -> None:
    settings = _settings(tmp_path)
    settings.ensure_directories()
    image_path = tmp_path / "source.png"
    source = Image.new("RGB", (160, 120), "white")
    for x in range(10, 70):
        for y in range(20, 38):
            source.putpixel((x, y), (30, 80, 160))
    source.save(image_path)
    document_id, _, _, _ = _insert_document(settings, image_path)

    [layout_path] = export_document_images(settings, document_id, export_mode="layout")

    with Image.open(image_path).convert("RGB") as original, Image.open(layout_path).convert("RGB") as rendered:
        assert rendered.size == original.size
        changed_area = rendered.crop((10, 20, 70, 38))
        assert ImageChops.difference(original.crop((10, 20, 70, 38)), changed_area).getbbox() is not None
        untouched_area = rendered.crop((0, 0, 8, 8))
        assert ImageChops.difference(original.crop((0, 0, 8, 8)), untouched_area).getbbox() is None



def test_layout_export_uses_layout_bbox_without_changing_annotation_bbox(tmp_path) -> None:
    settings = _settings(tmp_path)
    settings.ensure_directories()
    image_path = tmp_path / "source.png"
    source = Image.new("RGB", (160, 120), "white")
    for x in range(10, 70):
        for y in range(20, 38):
            source.putpixel((x, y), (30, 80, 160))
    source.save(image_path)
    document_id, _page_id, left_segment_id, _ = _insert_document(settings, image_path)
    with connect(settings.db_path) as conn:
        conn.execute(
            """
            UPDATE segments
            SET layout_x1 = 80, layout_y1 = 10, layout_x2 = 145, layout_y2 = 45
            WHERE id = ?
            """,
            (left_segment_id,),
        )
        conn.commit()

    [layout_path] = export_document_images(settings, document_id, export_mode="layout")
    [annotated_path] = export_document_images(settings, document_id)

    with Image.open(image_path).convert("RGB") as original, Image.open(layout_path).convert("RGB") as layout_image, Image.open(annotated_path).convert("RGB") as annotated:
        original_box = layout_image.crop((10, 20, 70, 38))
        layout_box = layout_image.crop((80, 10, 145, 45))
        assert ImageChops.difference(original.crop((10, 20, 70, 38)), original_box).getbbox() is None
        assert ImageChops.difference(original.crop((80, 10, 145, 45)), layout_box).getbbox() is not None
        page_crop = annotated.crop((0, 0, original.width, original.height))
        source_marker_area = page_crop.crop((74, 10, 126, 48))
        assert ImageChops.difference(original.crop((74, 10, 126, 48)), source_marker_area).getbbox() is not None



def test_layout_export_skips_disabled_segments(tmp_path) -> None:
    settings = _settings(tmp_path)
    settings.ensure_directories()
    image_path = tmp_path / "source.png"
    source = Image.new("RGB", (160, 120), "white")
    for x in range(10, 70):
        for y in range(20, 38):
            source.putpixel((x, y), (30, 80, 160))
    source.save(image_path)
    document_id, _, left_segment_id, _ = _insert_document(settings, image_path)
    with connect(settings.db_path) as conn:
        conn.execute("UPDATE segments SET export_enabled = 0 WHERE id = ?", (left_segment_id,))
        conn.commit()

    [layout_path] = export_document_images(settings, document_id, export_mode="layout")

    with Image.open(image_path).convert("RGB") as original, Image.open(layout_path).convert("RGB") as rendered:
        disabled_area = rendered.crop((10, 20, 70, 38))
        assert ImageChops.difference(original.crop((10, 20, 70, 38)), disabled_area).getbbox() is None



def test_unknown_export_mode_raises(tmp_path) -> None:
    settings = _settings(tmp_path)
    settings.ensure_directories()
    image_path = tmp_path / "source.png"
    Image.new("RGB", (160, 120), "white").save(image_path)
    document_id, _, _, _ = _insert_document(settings, image_path)

    try:
        export_document_images(settings, document_id, export_mode="unknown")
    except ExportServiceError as exc:
        assert "Unsupported export mode" in str(exc)
    else:
        raise AssertionError("Expected ExportServiceError")



def test_source_marker_prefers_outside_source_box() -> None:
    assert _marker_box((40, 20, 70, 38), 0, (160, 120), 24, 18) == (12, 20, 36, 38)
    assert _marker_box((2, 30, 35, 48), 0, (160, 120), 24, 18) == (39, 30, 63, 48)
    assert _marker_box((2, 30, 156, 48), 0, (160, 120), 24, 18) == (2, 8, 26, 26)
    assert _marker_box((40, 20, 70, 38), 0, (160, 120), 24, 18, occupied_boxes=[(12, 20, 36, 38)]) != (12, 20, 36, 38)


def test_meaningless_annotation_text_is_filtered() -> None:
    assert not _is_meaningful_annotation_text("")
    assert not _is_meaningful_annotation_text("  ")
    assert not _is_meaningful_annotation_text(".")
    assert not _is_meaningful_annotation_text("，。—（）")
    assert not _is_meaningful_annotation_text("[空译文，请人工补充]")
    assert not _is_meaningful_annotation_text("#REF!")
    assert not _is_meaningful_annotation_text("#REF！")
    assert not _is_exportable_annotation_text("#REF!", "有效译文")
    assert not _is_exportable_annotation_text("#REF！", "有效译文")
    assert _is_meaningful_annotation_text("有效译文")
    assert _is_meaningful_annotation_text("10mm")
    assert _is_meaningful_annotation_text("N/A")


def test_export_skips_meaningless_annotation_cards(tmp_path) -> None:
    settings = _settings(tmp_path)
    settings.ensure_directories()
    image_path = tmp_path / "source.png"
    Image.new("RGB", (160, 120), "white").save(image_path)
    document_id, page_id, _, _ = _insert_document(settings, image_path)
    with connect(settings.db_path) as conn:
        conn.execute("UPDATE segments SET translated_text = '[空译文，请人工补充]' WHERE page_id = ?", (page_id,))
        conn.commit()

    [annotated_path] = export_document_images(settings, document_id)

    with Image.open(image_path).convert("RGB") as original, Image.open(annotated_path).convert("RGB") as annotated:
        assert annotated.size == original.size
        assert ImageChops.difference(original, annotated).getbbox() is None


def test_load_annotation_segments_skips_export_disabled_items(tmp_path) -> None:
    settings = _settings(tmp_path)
    settings.ensure_directories()
    image_path = tmp_path / "source.png"
    Image.new("RGB", (160, 120), "white").save(image_path)
    _, page_id, left_segment_id, right_segment_id = _insert_document(settings, image_path)
    with connect(settings.db_path) as conn:
        conn.execute("UPDATE segments SET export_enabled = 0 WHERE id = ?", (left_segment_id,))
        conn.commit()

    segments = _load_annotation_segments(settings, page_id, (160, 120))

    assert [segment.segment_id for segment in segments] == [right_segment_id]


def test_annotation_numbers_follow_visual_order_and_are_contiguous() -> None:
    segments = [
        AnnotationSegment(1, 20, 0, "", "第三", (90, 80, 120, 100), "right"),
        AnnotationSegment(2, 2, 0, "", "第一", (90, 10, 120, 30), "right"),
        AnnotationSegment(3, 8, 0, "", "第二", (10, 10, 40, 30), "left"),
    ]

    numbered = _number_annotation_segments(_sort_annotation_segments(segments))

    assert [segment.target_text for segment in numbered] == ["第二", "第一", "第三"]
    assert [segment.annotation_number for segment in numbered] == [1, 2, 3]


def test_annotation_cards_use_group_anchor_height(tmp_path) -> None:
    settings = _settings(tmp_path)
    metrics = _annotation_metrics(settings, 160)
    base_font = _load_font(None, 18)
    fonts = _annotation_fonts(settings, base_font)
    image = Image.new("RGB", (1, 1), "white")
    draw = ImageDraw.Draw(image)
    segments = _number_annotation_segments(
        _sort_annotation_segments(
            [
                AnnotationSegment(1, 0, 0, "", "顶部译文", (10, 20, 60, 40), "left"),
                AnnotationSegment(2, 1, 0, "", "底部译文", (10, 95, 60, 115), "left"),
            ]
        )
    )

    cards, _ = _layout_annotation_cards(draw, segments, fonts, metrics, panel_x=200)

    assert cards[0].y1 == cards[1].y1
    assert cards[0].y1 >= metrics.heading_height


def test_annotation_rows_use_weighted_normalized_width_layout(tmp_path) -> None:
    settings = _settings(tmp_path)
    metrics = _annotation_metrics(settings, 160)
    base_font = _load_font(None, 18)
    fonts = _annotation_fonts(settings, base_font)
    image = Image.new("RGB", (1, 1), "white")
    draw = ImageDraw.Draw(image)
    segments = _number_annotation_segments(
        [
            AnnotationSegment(1, 0, 0, "", "A", (10, 20, 20, 40), "left"),
            AnnotationSegment(2, 1, 0, "", "Medium text", (25, 20, 35, 40), "left"),
            AnnotationSegment(3, 2, 0, "", "A moderately long note", (40, 20, 50, 40), "left"),
            AnnotationSegment(4, 3, 0, "", "This is a much longer annotation used to confirm it gets its own full row", (55, 20, 65, 40), "left"),
        ]
    )

    cards, _ = _layout_annotation_cards(draw, segments, fonts, metrics, panel_x=200)
    row_cards = cards[:3]
    row_widths = [card.x2 - card.x1 for card in row_cards]
    row_units = [
        _annotation_card_units(draw, segment, fonts, metrics, metrics.panel_width - metrics.margin * 2, 9)
        for segment in segments[:3]
    ]
    natural_heights = [
        _annotation_card_height(
            draw,
            card.segment,
            fonts,
            metrics,
            max(1, card.x2 - card.x1 - metrics.card_padding * 2),
        )
        for card in row_cards
    ]

    assert len({card.y1 for card in row_cards}) == 1
    assert len({card.y2 for card in row_cards}) == 1
    assert all(card.y2 - card.y1 == max(natural_heights) for card in row_cards)
    assert row_units[0] <= row_units[1] <= row_units[2]
    assert row_units[0] < row_units[2]
    assert row_widths[0] <= row_widths[1] <= row_widths[2]
    assert row_widths[0] < row_widths[2]
    assert row_cards[0].x1 == 200 + metrics.margin
    assert row_cards[-1].x2 <= 200 + metrics.panel_width - metrics.margin
    assert all(left.x2 + metrics.column_gap == right.x1 for left, right in zip(row_cards, row_cards[1:]))
    assert cards[3].x2 - cards[3].x1 > row_widths[0] * 2


def test_annotation_layout_recovers_blank_space_before_growing_page(tmp_path) -> None:
    settings = _settings(tmp_path)
    metrics = _annotation_metrics(settings, 160)
    base_font = _load_font(None, 18)
    fonts = _annotation_fonts(settings, base_font)
    image = Image.new("RGB", (1, 1), "white")
    draw = ImageDraw.Draw(image)
    long_text = "这是一条较长的译文内容，用于确保每个批注独占一行。" * 3
    segments = _number_annotation_segments(
        [
            AnnotationSegment(1, 0, 0, "", long_text, (10, 90, 40, 110), "left"),
            AnnotationSegment(2, 1, 0, "", long_text, (10, 140, 40, 160), "left"),
        ]
    )

    natural_cards, natural_height = _layout_annotation_cards(draw, segments, fonts, metrics, panel_x=200)
    target_height = metrics.heading_height + metrics.min_card_height * 2 + metrics.card_gap + metrics.margin
    fitted_cards, fitted_height = _layout_annotation_cards(draw, segments, fonts, metrics, panel_x=200, target_height=target_height)

    assert natural_height <= target_height
    assert fitted_height <= target_height
    assert fitted_cards == natural_cards
    assert fitted_cards[0].y1 >= metrics.heading_height
    assert fitted_cards[1].x1 - fitted_cards[0].x2 >= metrics.column_gap


def test_annotation_layout_keeps_non_overflow_positions(tmp_path) -> None:
    settings = _settings(tmp_path)
    metrics = _annotation_metrics(settings, 160)
    base_font = _load_font(None, 18)
    fonts = _annotation_fonts(settings, base_font)
    image = Image.new("RGB", (1, 1), "white")
    draw = ImageDraw.Draw(image)
    segments = _number_annotation_segments(
        [
            AnnotationSegment(1, 0, 0, "", "第一条", (10, 20, 40, 40), "left"),
            AnnotationSegment(2, 1, 0, "", "第二条", (10, 70, 40, 90), "left"),
        ]
    )

    natural_cards, natural_height = _layout_annotation_cards(draw, segments, fonts, metrics, panel_x=200)
    fitted_cards, fitted_height = _layout_annotation_cards(draw, segments, fonts, metrics, panel_x=200, target_height=300)

    assert fitted_height == natural_height
    assert [card.y1 for card in fitted_cards] == [card.y1 for card in natural_cards]


def test_annotation_layout_allows_true_overflow_without_overlap(tmp_path) -> None:
    settings = _settings(tmp_path)
    metrics = _annotation_metrics(settings, 160)
    base_font = _load_font(None, 18)
    fonts = _annotation_fonts(settings, base_font)
    image = Image.new("RGB", (1, 1), "white")
    draw = ImageDraw.Draw(image)
    segments = _number_annotation_segments(
        [
            AnnotationSegment(index, index, 0, "", f"第 {index} 条长译文用于制造无法放入原页面的批注", (10, 30 + index * 10, 40, 45 + index * 10), "left")
            for index in range(1, 7)
        ]
    )

    cards, height = _layout_annotation_cards(draw, segments, fonts, metrics, panel_x=200, target_height=120)

    assert height > 120
    assert cards[0].y1 >= metrics.heading_height
    rows = sorted({(card.y1, card.y2) for card in cards})
    assert all(next_row[0] - row[1] >= metrics.card_gap for row, next_row in zip(rows, rows[1:]))


def test_short_annotation_card_uses_single_line_height(tmp_path) -> None:
    settings = _settings(tmp_path)
    metrics = _annotation_metrics(settings, 160)
    base_font = _load_font(None, 18)
    fonts = _annotation_fonts(settings, base_font)
    image = Image.new("RGB", (1, 1), "white")
    draw = ImageDraw.Draw(image)
    segment = AnnotationSegment(1, 0, 1, "", "短译文", (10, 20, 60, 40), "left")

    height = _annotation_card_height(draw, segment, fonts, metrics, max_width=260)

    assert height == metrics.min_card_height


def test_annotation_metrics_keep_panel_close_to_page(tmp_path) -> None:
    settings = _settings(tmp_path)
    metrics = _annotation_metrics(settings, 160)

    assert metrics.gutter <= 28
    assert metrics.margin <= 26
    assert metrics.panel_width >= 1090


def test_layout_statuses_are_annotation_aware(tmp_path) -> None:
    settings = _settings(tmp_path)
    settings.ensure_directories()
    image_path = tmp_path / "source.png"
    Image.new("RGB", (160, 120), "white").save(image_path)
    document_id, page_id, left_segment_id, _ = _insert_document(settings, image_path)
    with connect(settings.db_path) as conn:
        conn.execute(
            """
            INSERT INTO segments (
                document_id, page_id, segment_index, source_text, translated_text,
                x1, y1, x2, y2, translation_status, review_status
            )
            VALUES (?, ?, 2, 'Missing translation', '', 10, 95, 80, 110, 'translated', 'unreviewed')
            """,
            (document_id, page_id),
        )
        missing_segment_id = conn.execute("SELECT last_insert_rowid()").fetchone()[0]
        conn.execute(
            """
            INSERT INTO segments (
                document_id, page_id, segment_index, source_text, translated_text,
                x1, y1, x2, y2, translation_status, review_status
            )
            VALUES (?, ?, 3, 'Placeholder translation', '[空译文，请人工补充]', 10, 112, 80, 119, 'failed', 'needs_review')
            """,
            (document_id, page_id),
        )
        placeholder_segment_id = conn.execute("SELECT last_insert_rowid()").fetchone()[0]
        conn.execute(
            """
            INSERT INTO segments (
                document_id, page_id, segment_index, source_text, translated_text,
                x1, y1, x2, y2, translation_status, review_status
            )
            VALUES (?, ?, 4, 'Punctuation translation', '，。', 90, 112, 150, 119, 'translated', 'needs_review')
            """,
            (document_id, page_id),
        )
        punctuation_segment_id = conn.execute("SELECT last_insert_rowid()").fetchone()[0]
        conn.execute(
            """
            INSERT INTO segments (
                document_id, page_id, segment_index, source_text, translated_text,
                x1, y1, x2, y2, translation_status, review_status
            )
            VALUES (?, ?, 5, 'Reference error', '#REF!', 90, 95, 150, 110, 'translated', 'needs_review')
            """,
            (document_id, page_id),
        )
        ref_segment_id = conn.execute("SELECT last_insert_rowid()").fetchone()[0]
        conn.commit()

    update_document_layout_statuses(settings, document_id)

    with connect(settings.db_path) as conn:
        rows = {
            row["id"]: row["layout_status"]
            for row in conn.execute("SELECT id, layout_status FROM segments WHERE document_id = ?", (document_id,))
        }
    assert rows[left_segment_id] == "layout_ok"
    assert rows[missing_segment_id] == "manual_adjust"
    assert rows[placeholder_segment_id] == "manual_adjust"
    assert rows[punctuation_segment_id] == "manual_adjust"
    assert rows[ref_segment_id] == "manual_adjust"
    assert "text_too_long" not in rows.values()
    assert "overflow" not in rows.values()


def test_export_document_pdf_creates_file(tmp_path) -> None:
    settings = _settings(tmp_path)
    settings.ensure_directories()
    image_path = tmp_path / "source.png"
    Image.new("RGB", (160, 120), "white").save(image_path)
    document_id, _, _, _ = _insert_document(settings, image_path)

    pdf_path = export_document_pdf(settings, document_id)

    assert pdf_path.exists()
    assert pdf_path.stat().st_size > 0
    assert pdf_path.name.endswith("_annotated.pdf")
