import json
from pathlib import Path
from zipfile import ZipFile

from openpyxl import Workbook

from translator_app.models.database import connect, init_db
from translator_app.models.schemas import BoundingBox, OCRBlock
from translator_app.settings import AppSettings
from translator_app.services.ocr_service import (
    PaddleOCRService,
    PdfGlyph,
    TextRun,
    _filter_contained_duplicate_runs,
    _filter_duplicate_pdf_glyphs,
    _group_horizontal_glyphs,
    _group_vertical_glyphs,
    _merge_neighboring_horizontal_runs,
    _should_force_horizontal,
    _structure_pdf_runs,
    _split_orientation,
    is_ignored_ocr_text,
    recognize_pages_to_segments,
)


def glyph(
    index: int,
    char: str,
    x: float,
    y: float,
    width: float = 8.0,
    height: float = 10.0,
    line_index: int = 0,
) -> PdfGlyph:
    return PdfGlyph(index=index, line_index=line_index, char=char, x1=x, y1=y, x2=x + width, y2=y + height)


def word_glyphs(text: str, start_x: float, y: float, start_index: int = 0) -> list[PdfGlyph]:
    glyphs = []
    x = start_x
    index = start_index
    for char in text:
        if char == " ":
            x += 8.0
            continue
        glyphs.append(glyph(index, char, x, y, width=7.0, height=10.0))
        x += 10.0
        index += 1
    return glyphs


def text_from_horizontal(glyphs: list[PdfGlyph]) -> list[str]:
    return [run.text for run in _group_horizontal_glyphs(glyphs, 8.0, 10.0, 300)]


def table_cell_glyphs(text: str, start_x: float, y: float, start_index: int, line_index: int) -> list[PdfGlyph]:
    glyphs = []
    x = start_x
    index = start_index
    for char in text:
        if char == " ":
            x += 8.0
            continue
        glyphs.append(glyph(index, char, x, y, width=7.0, height=10.0, line_index=line_index))
        x += 10.0
        index += 1
    return glyphs


def test_ignored_ocr_text_matches_reference_error_variants() -> None:
    assert is_ignored_ocr_text("#REF!")
    assert is_ignored_ocr_text("#REF！")
    assert is_ignored_ocr_text("  #ref!  ")
    assert is_ignored_ocr_text("，")
    assert is_ignored_ocr_text(",")
    assert not is_ignored_ocr_text("#REF")
    assert not is_ignored_ocr_text("Size #REF!")
    assert not is_ignored_ocr_text("N/A")


def test_recognize_pages_skips_ignored_ocr_blocks(monkeypatch, tmp_path) -> None:
    settings = _settings(tmp_path)
    init_db(settings.db_path)
    source_path = tmp_path / "sample.xlsx"
    source_path.write_bytes(b"placeholder")
    with connect(settings.db_path) as conn:
        cursor = conn.execute(
            "INSERT INTO documents (filename, source_path, status) VALUES ('sample.xlsx', ?, 'processing')",
            (str(source_path),),
        )
        document_id = cursor.lastrowid
        conn.execute(
            """
            INSERT INTO pages (document_id, page_index, image_path, width, height, status)
            VALUES (?, 0, 'page.png', 100, 100, 'rendered')
            """,
            (document_id,),
        )
        conn.commit()

    def fake_recognize_page(self, path, page_index):
        return [
            OCRBlock("#REF!", BoundingBox(0, 0, 10, 10)),
            OCRBlock("Pocket lining 100%.", BoundingBox(10, 0, 40, 10)),
            OCRBlock("#REF！", BoundingBox(40, 0, 50, 10)),
        ]

    monkeypatch.setattr("translator_app.services.ocr_service.ExcelTextService.recognize_page", fake_recognize_page)

    inserted = recognize_pages_to_segments(settings.db_path, settings, document_id)

    with connect(settings.db_path) as conn:
        rows = conn.execute("SELECT segment_index, source_text FROM segments ORDER BY segment_index").fetchall()
    assert inserted == 1
    assert [(row["segment_index"], row["source_text"]) for row in rows] == [(0, "Pocket lining 100%.")]


def test_recognize_pages_inserts_excel_drawing_text_blocks(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    init_db(settings.db_path)
    source_path = tmp_path / "construction.xlsx"
    workbook = Workbook()
    worksheet = workbook.active
    worksheet["A1"] = "TABLE INFORMATION"
    workbook.save(source_path)
    _inject_excel_drawing(source_path)

    with connect(settings.db_path) as conn:
        cursor = conn.execute(
            "INSERT INTO documents (filename, source_path, status) VALUES ('construction.xlsx', ?, 'processing')",
            (str(source_path),),
        )
        document_id = cursor.lastrowid
        conn.execute(
            """
            INSERT INTO pages (document_id, page_index, image_path, width, height, status)
            VALUES (?, 0, 'page.png', 800, 600, 'rendered')
            """,
            (document_id,),
        )
        conn.commit()

    inserted = recognize_pages_to_segments(settings.db_path, settings, document_id)

    with connect(settings.db_path) as conn:
        rows = conn.execute(
            """
            SELECT source_text, layout_kind, layout_source, layout_metadata
            FROM segments
            ORDER BY segment_index
            """
        ).fetchall()
    assert inserted == 2
    assert rows[0]["source_text"] == "TABLE INFORMATION"
    assert rows[0]["layout_source"] == "excel"
    assert rows[1]["source_text"] == "CONSTRUCTION\nBAR TACK @ SIDE SEAM"
    assert rows[1]["layout_kind"] == "excel_text_box"
    assert rows[1]["layout_source"] == "excel"
    metadata = json.loads(rows[1]["layout_metadata"])
    assert metadata["source"] == "excel_drawing_text"
    assert [paragraph["text"] for paragraph in metadata["paragraphs"]] == ["CONSTRUCTION", "BAR TACK @ SIDE SEAM"]



def test_paddle_ocr_service_converts_lines_to_blocks() -> None:
    class FakeEngine:
        def ocr(self, image_path, cls=True):
            assert image_path == "page.png"
            return [[[[10, 20], [60, 20], [60, 35], [10, 35]], ("Pocket lining", 0.92)]]

    service = PaddleOCRService(lang="en", engine=FakeEngine())

    blocks = service.recognize_page("page.png", 100, 80)

    assert len(blocks) == 1
    assert blocks[0].text == "Pocket lining"
    assert blocks[0].bbox == BoundingBox(10, 20, 60, 35)
    assert blocks[0].confidence == 0.92
    assert blocks[0].layout_kind == "line"
    assert blocks[0].layout_metadata["source"] == "paddleocr"
    assert blocks[0].layout_metadata["polygon"] == [[10.0, 20.0], [60.0, 20.0], [60.0, 35.0], [10.0, 35.0]]



def test_recognize_pages_uses_paddle_provider_for_pdf(monkeypatch, tmp_path) -> None:
    settings = _settings(tmp_path, ocr_provider="paddleocr")
    init_db(settings.db_path)
    source_path = tmp_path / "sample.pdf"
    image_path = tmp_path / "page.png"
    source_path.write_bytes(b"placeholder")
    image_path.write_bytes(b"placeholder")
    with connect(settings.db_path) as conn:
        cursor = conn.execute(
            "INSERT INTO documents (filename, source_path, status) VALUES ('sample.pdf', ?, 'processing')",
            (str(source_path),),
        )
        document_id = cursor.lastrowid
        conn.execute(
            """
            INSERT INTO pages (document_id, page_index, image_path, width, height, status)
            VALUES (?, 0, ?, 100, 80, 'rendered')
            """,
            (document_id, str(image_path)),
        )
        conn.commit()

    def fake_recognize_page(self, path, width, height):
        assert path == str(image_path)
        assert width == 100
        assert height == 80
        return [
            OCRBlock(
                "Pocket lining",
                BoundingBox(10, 20, 60, 35),
                confidence=0.92,
                layout_metadata={"source": "paddleocr"},
            )
        ]

    monkeypatch.setattr("translator_app.services.ocr_service.PaddleOCRService.__init__", lambda self, lang="en", engine=None: None)
    monkeypatch.setattr("translator_app.services.ocr_service.PaddleOCRService.recognize_page", fake_recognize_page)

    inserted = recognize_pages_to_segments(settings.db_path, settings, document_id)

    with connect(settings.db_path) as conn:
        row = conn.execute("SELECT source_text, ocr_confidence, layout_source FROM segments").fetchone()
    assert inserted == 1
    assert row["source_text"] == "Pocket lining"
    assert row["ocr_confidence"] == 0.92
    assert row["layout_source"] == "paddleocr"



def test_hybrid_provider_falls_back_to_paddle_when_pdf_text_is_empty(monkeypatch, tmp_path) -> None:
    settings = _settings(tmp_path, ocr_provider="hybrid")
    init_db(settings.db_path)
    source_path = tmp_path / "sample.pdf"
    image_path = tmp_path / "page.png"
    source_path.write_bytes(b"placeholder")
    image_path.write_bytes(b"placeholder")
    with connect(settings.db_path) as conn:
        cursor = conn.execute(
            "INSERT INTO documents (filename, source_path, status) VALUES ('sample.pdf', ?, 'processing')",
            (str(source_path),),
        )
        document_id = cursor.lastrowid
        conn.execute(
            """
            INSERT INTO pages (document_id, page_index, image_path, width, height, status)
            VALUES (?, 0, ?, 100, 80, 'rendered')
            """,
            (document_id, str(image_path)),
        )
        conn.commit()

    monkeypatch.setattr("translator_app.services.ocr_service.PdfTextLayerService.recognize_page", lambda *args: [])
    monkeypatch.setattr("translator_app.services.ocr_service.PaddleOCRService.__init__", lambda self, lang="en", engine=None: None)
    monkeypatch.setattr(
        "translator_app.services.ocr_service.PaddleOCRService.recognize_page",
        lambda self, path, width, height: [OCRBlock("Fallback text", BoundingBox(1, 2, 30, 12), layout_metadata={"source": "paddleocr"})],
    )

    inserted = recognize_pages_to_segments(settings.db_path, settings, document_id)

    with connect(settings.db_path) as conn:
        row = conn.execute("SELECT source_text, layout_source FROM segments").fetchone()
    assert inserted == 1
    assert row["source_text"] == "Fallback text"
    assert row["layout_source"] == "paddleocr"



def test_single_line_latin_stays_left_to_right() -> None:
    glyphs = [glyph(index, char, index * 9, 10) for index, char in enumerate("ABCD")]

    horizontal, vertical = _split_orientation(glyphs, 8.0, 10.0)

    assert vertical == []
    assert text_from_horizontal(horizontal) == ["ABCD"]


def test_multiline_latin_with_aligned_columns_stays_horizontal() -> None:
    glyphs = []
    index = 0
    for x, top_char, bottom_char in [(0, "A", "E"), (9, "B", "F"), (18, "C", "G"), (27, "D", "H")]:
        glyphs.append(glyph(index, top_char, x, 10))
        index += 1
        glyphs.append(glyph(index, bottom_char, x, 24))
        index += 1

    horizontal, vertical = _split_orientation(glyphs, 8.0, 10.0)

    assert vertical == []
    assert text_from_horizontal(horizontal) == ["ABCD", "EFGH"]


def test_three_line_latin_table_like_text_does_not_become_columns() -> None:
    rows = ["SIZE", "QTY1", "DATE"]
    glyphs = []
    index = 0
    for column in range(4):
        for row_index, row in enumerate(rows):
            glyphs.append(glyph(index, row[column], column * 9, 10 + row_index * 14))
            index += 1

    horizontal, vertical = _split_orientation(glyphs, 8.0, 10.0)

    assert vertical == []
    assert text_from_horizontal(horizontal) == rows


def test_sparse_multiline_latin_still_prefers_rows() -> None:
    glyphs = [
        glyph(0, "A", 0, 10),
        glyph(1, "1", 42, 10),
        glyph(2, "B", 0, 24),
        glyph(3, "2", 42, 24),
    ]

    horizontal, vertical = _split_orientation(glyphs, 8.0, 10.0)

    assert vertical == []
    assert text_from_horizontal(horizontal) == ["A 1", "B 2"]


def test_word_spacing_is_preserved_from_visual_gaps() -> None:
    glyphs = word_glyphs("DEVELOPMENT TECH PACK", 0, 10)

    horizontal, vertical = _split_orientation(glyphs, 7.0, 10.0)

    assert vertical == []
    assert text_from_horizontal(horizontal) == ["DEVELOPMENT TECH PACK"]



def test_fragmented_pdf_line_indexes_keep_word_together() -> None:
    glyphs = [glyph(index, char, index * 9, 10, line_index=index) for index, char in enumerate("CARE")]

    assert text_from_horizontal(glyphs) == ["CARE"]



def test_fragmented_pdf_line_indexes_keep_phrase_together() -> None:
    glyphs = []
    x = 0.0
    index = 0
    for char in "Interior of garment":
        if char == " ":
            x += 8.0
            continue
        glyphs.append(glyph(index, char, x, 10, width=7, height=10, line_index=index % 4))
        x += 10.0
        index += 1

    assert text_from_horizontal(glyphs) == ["Interior of garment"]



def test_mixed_baseline_fragmented_color_phrase_stays_together() -> None:
    glyphs = []
    x = 0.0
    index = 0
    for char in "Rose Gold":
        if char == " ":
            x += 8.0
            continue
        y = 10 if char.isupper() else 17
        glyphs.append(glyph(index, char, x, y, width=7, height=10, line_index=index % 5))
        x += 10.0
        index += 1

    assert text_from_horizontal(glyphs) == ["Rose Gold"]



def test_stacked_callout_lines_do_not_interleave_by_x_position() -> None:
    glyphs = []
    index = 0
    for text, y in [("@NECKLINE,", 10), ("ARMHOLE,", 24)]:
        x = 0.0 if text.startswith("@") else 42.0
        for char in text:
            glyphs.append(glyph(index, char, x, y, width=7, height=10, line_index=index))
            x += 10.0
            index += 1

    assert text_from_horizontal(glyphs) == ["@NECKLINE,", "ARMHOLE,"]



def test_same_pdf_line_keeps_mixed_baseline_word_together() -> None:
    glyphs = []
    for index, char in enumerate("4 Way Stretch"):
        if char == " ":
            continue
        y = 10 if char.isupper() or char.isdigit() else 17
        glyphs.append(glyph(index, char, index * 9, y, width=7, height=10, line_index=5))

    assert text_from_horizontal(glyphs) == ["4 Way Stretch"]


def test_same_pdf_line_keeps_sports_bra_together() -> None:
    glyphs = []
    for index, char in enumerate("Sports Bra"):
        if char == " ":
            continue
        y = 10 if char.isupper() else 17
        glyphs.append(glyph(index, char, index * 9, y, width=7, height=10, line_index=8))

    assert text_from_horizontal(glyphs) == ["Sports Bra"]


def test_duplicate_pdf_glyph_layer_is_filtered_before_grouping() -> None:
    glyphs = []
    for index, char in enumerate("Nylon"):
        glyphs.append(glyph(index, char, index * 8, 10, width=7, line_index=0))
    for offset, char in enumerate("NYLON"):
        glyphs.append(glyph(20 + offset, char, offset * 8 + 0.2, 10.2, width=7, line_index=1))

    filtered_glyphs = _filter_duplicate_pdf_glyphs(glyphs)
    runs = _group_horizontal_glyphs(filtered_glyphs, 7.0, 10.0, 300)

    assert [run.text for run in runs] == ["Nylon"]


def test_exact_duplicate_run_is_filtered() -> None:
    runs = [
        TextRun("Top", BoundingBox(10, 10, 40, 22)),
        TextRun("Top", BoundingBox(10, 10, 40, 22)),
    ]

    filtered = _filter_contained_duplicate_runs(runs, 12.0)

    assert [run.text for run in filtered] == ["Top"]


def test_same_word_different_case_duplicate_run_is_filtered() -> None:
    runs = [
        TextRun("Top", BoundingBox(10, 10, 40, 22)),
        TextRun("TOP", BoundingBox(10.5, 10.2, 40.5, 22.2)),
    ]

    filtered = _filter_contained_duplicate_runs(runs, 12.0)

    assert [run.text for run in filtered] == ["Top"]


def test_contained_duplicate_partial_run_is_filtered() -> None:
    runs = [
        TextRun("Nylon", BoundingBox(10, 10, 50, 22)),
        TextRun("ylon", BoundingBox(18, 10, 50, 22)),
    ]

    filtered = _filter_contained_duplicate_runs(runs, 12.0)

    assert [run.text for run in filtered] == ["Nylon"]


def test_shifted_duplicate_partial_run_is_filtered() -> None:
    runs = [
        TextRun("Nylon", BoundingBox(10, 10, 50, 22)),
        TextRun("ylon", BoundingBox(20, 11, 52, 23)),
    ]

    filtered = _filter_contained_duplicate_runs(runs, 12.0)

    assert [run.text for run in filtered] == ["Nylon"]


def test_separate_substring_run_is_not_filtered() -> None:
    runs = [
        TextRun("Nylon", BoundingBox(10, 10, 50, 22)),
        TextRun("ylon", BoundingBox(80, 10, 112, 22)),
    ]

    filtered = _filter_contained_duplicate_runs(runs, 12.0)

    assert [run.text for run in filtered] == ["Nylon", "ylon"]


def test_distant_same_word_runs_are_not_filtered() -> None:
    runs = [
        TextRun("Top", BoundingBox(10, 10, 40, 22)),
        TextRun("TOP", BoundingBox(100, 10, 130, 22)),
    ]

    filtered = _filter_contained_duplicate_runs(runs, 12.0)

    assert [run.text for run in filtered] == ["Top", "TOP"]


def test_horizontal_group_splits_different_pdf_line_indexes() -> None:
    glyphs = []
    for index, char in enumerate("BINGLANG"):
        glyphs.append(glyph(index, char, index * 8, 10, width=7, line_index=0))
    for offset, char in enumerate("Top"):
        glyphs.append(glyph(20 + offset, char, 64 + offset * 8, 10, width=7, line_index=1))

    runs = _group_horizontal_glyphs(glyphs, 7.0, 10.0, 300)

    assert [run.text for run in runs] == ["BINGLANG", "Top"]



def test_table_row_keeps_field_columns_separate() -> None:
    glyphs = []
    glyphs.extend(table_cell_glyphs("DESCRIPTION:", 0, 10, 0, 0))
    glyphs.extend(table_cell_glyphs("SUPPLIER:", 140, 10, 50, 1))
    glyphs.extend(table_cell_glyphs("CODE:", 260, 10, 100, 2))

    runs = _group_horizontal_glyphs(glyphs, 7.0, 10.0, 600)

    assert [run.text for run in runs] == ["DESCRIPTION:", "SUPPLIER:", "CODE:"]



def test_colorway_table_cells_do_not_merge_across_columns() -> None:
    glyphs = []
    glyphs.extend(table_cell_glyphs("HOT FUDGE", 0, 10, 0, 0))
    glyphs.extend(table_cell_glyphs("BLUE GRANITE", 120, 10, 50, 1))
    glyphs.extend(table_cell_glyphs("19-1016 TCX", 280, 10, 100, 2))

    runs = _group_horizontal_glyphs(glyphs, 7.0, 10.0, 700)
    texts = [run.text for run in runs]

    assert "HOT FUDGE" in texts
    assert "BLUE GRANITE" in texts
    assert "19-1016 TCX" in texts
    assert not any("HOT FUDGE BLUE GRANITE" in text for text in texts)



def test_neighboring_callout_runs_are_not_paragraph_merged() -> None:
    runs = [
        TextRun("1/8” DN COVERSTITCH @BRA CUP SEPARATION", BoundingBox(10, 10, 310, 20)),
        TextRun("@FRONT NECKLINE", BoundingBox(10, 24, 310, 34)),
    ]

    merged = _merge_neighboring_horizontal_runs(runs, 10.0)

    assert [run.text for run in merged] == [
        "1/8” DN COVERSTITCH @BRA CUP SEPARATION",
        "@FRONT NECKLINE",
    ]


def test_pdf_structure_detects_repeated_table_cells() -> None:
    runs = [
        TextRun("DESCRIPTION", BoundingBox(0, 10, 80, 20)),
        TextRun("SUPPLIER", BoundingBox(140, 10, 200, 20)),
        TextRun("CODE", BoundingBox(260, 10, 310, 20)),
        TextRun("Elastic", BoundingBox(0, 30, 80, 40)),
        TextRun("Shu Lin", BoundingBox(140, 30, 200, 40)),
        TextRun("E123", BoundingBox(260, 30, 310, 40)),
    ]

    blocks = _structure_pdf_runs(runs, 8.0, 10.0, 500, 200)
    table_blocks = [block for block in blocks if block.layout_kind == "table_cell"]

    assert len(table_blocks) == 6
    assert [(block.layout_row, block.layout_column, block.text) for block in table_blocks[:3]] == [
        (0, 0, "DESCRIPTION"),
        (0, 1, "SUPPLIER"),
        (0, 2, "CODE"),
    ]


def test_pdf_structure_merges_multiline_text_box() -> None:
    runs = [
        TextRun("DON'T WANT LINING TO ROLL TO FRONT", BoundingBox(20, 10, 260, 20)),
        TextRun("WHEN ON BODY @ARMHOLE & BACK NECKLINE", BoundingBox(22, 24, 280, 34)),
    ]

    blocks = _structure_pdf_runs(runs, 8.0, 10.0, 500, 200)

    assert len(blocks) == 1
    assert blocks[0].layout_kind == "text_box"
    assert "DON'T WANT LINING" in blocks[0].text
    assert "WHEN ON BODY" in blocks[0].text
    assert blocks[0].layout_metadata["merge_policy"] == "text_box_continuation"



def test_pdf_structure_merges_same_line_fragments_before_layout() -> None:
    runs = [
        TextRun("CARE", BoundingBox(20, 10, 52, 20)),
        TextRun("/", BoundingBox(53, 10, 58, 20)),
        TextRun("CONTENT", BoundingBox(59, 10, 120, 20)),
        TextRun(":", BoundingBox(121, 10, 126, 20)),
    ]

    blocks = _structure_pdf_runs(runs, 8.0, 10.0, 500, 200)

    assert [block.text for block in blocks] == ["CARE/CONTENT:"]



def test_pdf_structure_keeps_same_line_table_cells_separate() -> None:
    runs = [
        TextRun("DESCRIPTION:", BoundingBox(0, 10, 90, 20)),
        TextRun("SUPPLIER:", BoundingBox(150, 10, 220, 20)),
        TextRun("CODE:", BoundingBox(280, 10, 330, 20)),
    ]

    blocks = _structure_pdf_runs(runs, 8.0, 10.0, 600, 200)

    assert [block.text for block in blocks] == ["DESCRIPTION:", "SUPPLIER:", "CODE:"]



def test_pdf_structure_attaches_description_label_to_value() -> None:
    runs = [
        TextRun("Description", BoundingBox(20, 10, 105, 20)),
        TextRun("Women's WRAP TIE TANK", BoundingBox(22, 36, 260, 46)),
    ]

    blocks = _structure_pdf_runs(runs, 8.0, 10.0, 500, 300)

    assert len(blocks) == 1
    assert blocks[0].layout_kind == "text_box"
    assert "Description" in blocks[0].text
    assert "Women's WRAP TIE TANK" in blocks[0].text
    assert blocks[0].layout_metadata["merge_policy"] == "field_label_value"



def test_pdf_structure_attaches_same_line_description_label_to_value() -> None:
    runs = [
        TextRun("Season: FALL WINTER 2027", BoundingBox(181, 240, 589, 288)),
        TextRun("Description:", BoundingBox(789, 240, 896, 259)),
        TextRun("Women's WRAP TIE TANK", BoundingBox(937, 241, 1326, 271)),
        TextRun("Block/Spec:", BoundingBox(1970, 240, 2077, 259)),
    ]

    blocks = _structure_pdf_runs(runs, 8.0, 33.0, 3301, 2550)

    assert [block.text for block in blocks] == [
        "Season: FALL WINTER 2027",
        "Description:\nWomen's WRAP TIE TANK",
        "Block/Spec:",
    ]
    assert blocks[1].layout_metadata["merge_policy"] == "field_label_value"



def test_pdf_structure_merges_unboxed_callout_paragraph() -> None:
    runs = [
        TextRun("Heat Transfer TAVI Logo", BoundingBox(220, 20, 390, 30)),
        TextRun("@Exterior garment,", BoundingBox(250, 46, 390, 56)),
        TextRun("center back,", BoundingBox(258, 72, 350, 82)),
        TextRun("3/4” down from top edge", BoundingBox(238, 98, 420, 108)),
    ]

    blocks = _structure_pdf_runs(runs, 8.0, 10.0, 600, 300)

    assert len(blocks) == 1
    assert blocks[0].layout_kind == "text_box"
    assert "Heat Transfer TAVI Logo" in blocks[0].text
    assert "@Exterior garment" in blocks[0].text
    assert "center back" in blocks[0].text
    assert "3/4” down" in blocks[0].text
    assert "callout_paragraph" in blocks[0].layout_metadata["merge_reasons"]



def test_pdf_structure_keeps_unrelated_callouts_separate() -> None:
    runs = [
        TextRun("1/8” DN COVERSTITCH @FRONT NECKLINE", BoundingBox(20, 10, 300, 20)),
        TextRun("BAR TACK @SIDE SEAM", BoundingBox(360, 34, 500, 44)),
    ]

    blocks = _structure_pdf_runs(runs, 8.0, 10.0, 620, 300)

    assert [block.text for block in blocks] == [
        "1/8” DN COVERSTITCH @FRONT NECKLINE",
        "BAR TACK @SIDE SEAM",
    ]


def test_visual_group_uses_selected_glyphs_not_pdf_range() -> None:
    glyphs = [
        PdfGlyph(index=10, line_index=0, char="C", x1=0, y1=10, x2=7, y2=20),
        PdfGlyph(index=50, line_index=0, char="O", x1=9, y1=10, x2=16, y2=20),
        PdfGlyph(index=90, line_index=0, char="D", x1=18, y1=10, x2=25, y2=20),
        PdfGlyph(index=130, line_index=0, char="E", x1=27, y1=10, x2=34, y2=20),
    ]

    class FakeTextPage:
        def get_text_range(self, start, count):
            return "CODE: unrelated text from PDF storage order"

    runs = _group_horizontal_glyphs(glyphs, 7.0, 10.0, 300, text_page=FakeTextPage())

    assert [run.text for run in runs] == ["CODE"]


def test_true_non_latin_vertical_column_can_stay_vertical() -> None:
    glyphs = [glyph(0, "甲", 20, 0), glyph(1, "乙", 20, 14), glyph(2, "丙", 20, 28)]

    horizontal, vertical = _split_orientation(glyphs, 8.0, 10.0)

    assert horizontal == []
    assert [run.text for run in _group_vertical_glyphs(vertical, 8.0, 10.0)] == ["甲乙丙"]


def test_suspicious_vertical_latin_triggers_horizontal_fallback() -> None:
    all_glyphs = [glyph(index, char, index * 9, 10) for index, char in enumerate("ABCDEFGHIJ")]
    horizontal = all_glyphs[:6]
    vertical = all_glyphs[6:]

    assert _should_force_horizontal(all_glyphs, horizontal, vertical, 10.0) is True


EXCEL_DRAWING_XML = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<xdr:wsDr xmlns:xdr="http://schemas.openxmlformats.org/drawingml/2006/spreadsheetDrawing"
          xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">
  <xdr:twoCellAnchor>
    <xdr:from>
      <xdr:col>2</xdr:col><xdr:colOff>0</xdr:colOff>
      <xdr:row>4</xdr:row><xdr:rowOff>0</xdr:rowOff>
    </xdr:from>
    <xdr:to>
      <xdr:col>6</xdr:col><xdr:colOff>0</xdr:colOff>
      <xdr:row>7</xdr:row><xdr:rowOff>0</xdr:rowOff>
    </xdr:to>
    <xdr:sp>
      <xdr:nvSpPr><xdr:cNvPr id="2" name="Construction"/><xdr:cNvSpPr/></xdr:nvSpPr>
      <xdr:spPr/>
      <xdr:txBody>
        <a:bodyPr/><a:lstStyle/>
        <a:p><a:r><a:t>CONSTRUCTION</a:t></a:r></a:p>
        <a:p><a:r><a:t>BAR TACK @ SIDE SEAM</a:t></a:r></a:p>
      </xdr:txBody>
    </xdr:sp>
    <xdr:clientData/>
  </xdr:twoCellAnchor>
</xdr:wsDr>
"""

EXCEL_DRAWING_RELS_XML = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1"
                Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/drawing"
                Target="../drawings/drawing1.xml"/>
</Relationships>
"""


def _inject_excel_drawing(workbook_path: Path) -> None:
    temp_path = workbook_path.with_suffix(".tmp.xlsx")
    with ZipFile(workbook_path) as source, ZipFile(temp_path, "w") as target:
        for item in source.infolist():
            target.writestr(item, source.read(item.filename))
        target.writestr("xl/worksheets/_rels/sheet1.xml.rels", EXCEL_DRAWING_RELS_XML)
        target.writestr("xl/drawings/drawing1.xml", EXCEL_DRAWING_XML)
    temp_path.replace(workbook_path)



def _settings(tmp_path, ocr_provider: str = "pdf_text") -> AppSettings:
    return AppSettings(
        host="127.0.0.1",
        port=8123,
        data_dir=tmp_path,
        db_path=tmp_path / "app.db",
        log_level="INFO",
        upload_dir=tmp_path / "uploads",
        project_dir=tmp_path / "projects",
        export_dir=tmp_path / "exports",
        font_path=None,
        ocr_provider=ocr_provider,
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
        pdf_render_dpi=300,
        pdf_export_dpi=300,
        pdf_adaptive_background_fill=False,
    )
