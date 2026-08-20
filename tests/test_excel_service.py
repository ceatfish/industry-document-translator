from __future__ import annotations

import json
from copy import copy
from pathlib import Path
from zipfile import ZipFile

from PIL import Image
from openpyxl import Workbook

from translator_app.services.excel_service import extract_workbook_page_blocks, render_workbook_pages


DRAWING_XML = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<xdr:wsDr xmlns:xdr="http://schemas.openxmlformats.org/drawingml/2006/spreadsheetDrawing"
          xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">
  <xdr:twoCellAnchor>
    <xdr:from>
      <xdr:col>3</xdr:col><xdr:colOff>0</xdr:colOff>
      <xdr:row>7</xdr:row><xdr:rowOff>0</xdr:rowOff>
    </xdr:from>
    <xdr:to>
      <xdr:col>8</xdr:col><xdr:colOff>0</xdr:colOff>
      <xdr:row>10</xdr:row><xdr:rowOff>0</xdr:rowOff>
    </xdr:to>
    <xdr:sp>
      <xdr:nvSpPr>
        <xdr:cNvPr id="2" name="Construction callout"/>
        <xdr:cNvSpPr/>
      </xdr:nvSpPr>
      <xdr:spPr/>
      <xdr:txBody>
        <a:bodyPr/>
        <a:lstStyle/>
        <a:p><a:r><a:rPr b="1"/><a:t>CONSTRUCTION</a:t></a:r></a:p>
        <a:p><a:r><a:t>1/4&quot; SERGE @ NECKLINE W/ CLEAR ELASTIC</a:t></a:r></a:p>
        <a:p><a:r><a:rPr u="sng"/><a:t>UNDERLINE NOTE</a:t></a:r></a:p>
      </xdr:txBody>
    </xdr:sp>
    <xdr:clientData/>
  </xdr:twoCellAnchor>
</xdr:wsDr>
"""

DRAWING_RELS_XML = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1"
                Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/drawing"
                Target="../drawings/drawing1.xml"/>
</Relationships>
"""


def test_excel_service_extracts_regular_cell_blocks(tmp_path: Path) -> None:
    workbook_path = tmp_path / "sample.xlsx"
    workbook = Workbook()
    worksheet = workbook.active
    worksheet.title = "Construction"
    worksheet["A1"] = "STYLE #"
    worksheet["B1"] = "FA27-TN-BRA50"
    workbook.save(workbook_path)

    blocks = extract_workbook_page_blocks(workbook_path, 0)

    assert [block.text for block in blocks] == ["STYLE #", "FA27-TN-BRA50"]
    assert {block.layout_kind for block in blocks} == {"excel_cell"}


def test_excel_service_preserves_cell_line_breaks_and_style_metadata(tmp_path: Path) -> None:
    workbook_path = tmp_path / "sample.xlsx"
    workbook = Workbook()
    worksheet = workbook.active
    worksheet["A1"] = "FIRST LINE\nSECOND LINE"
    alignment = copy(worksheet["A1"].alignment)
    alignment.wrap_text = True
    worksheet["A1"].alignment = alignment
    font = copy(worksheet["A1"].font)
    font.bold = True
    font.underline = "single"
    worksheet["A1"].font = font
    workbook.save(workbook_path)

    blocks = extract_workbook_page_blocks(workbook_path, 0)

    assert blocks[0].text == "FIRST LINE\nSECOND LINE"
    assert blocks[0].layout_metadata["alignment"]["wrap_text"] is True
    assert blocks[0].layout_metadata["font"]["bold"] is True
    assert blocks[0].layout_metadata["font"]["underline"] is True


def test_excel_service_extracts_drawing_text_boxes(tmp_path: Path) -> None:
    workbook_path = tmp_path / "construction.xlsx"
    workbook = Workbook()
    worksheet = workbook.active
    worksheet.title = "CONSTRUCTION PAGE"
    worksheet["A1"] = "TABLE INFORMATION"
    workbook.save(workbook_path)
    _inject_drawing(workbook_path)

    blocks = extract_workbook_page_blocks(workbook_path, 0)
    drawing_block = next(block for block in blocks if block.layout_kind == "excel_text_box")

    assert drawing_block.text == 'CONSTRUCTION\n1/4" SERGE @ NECKLINE W/ CLEAR ELASTIC\nUNDERLINE NOTE'
    assert drawing_block.layout_row == 8
    assert drawing_block.layout_column == 4
    assert drawing_block.layout_metadata["source"] == "excel_drawing_text"
    assert drawing_block.layout_metadata["anchor_type"] == "twoCellAnchor"
    paragraphs = drawing_block.layout_metadata["paragraphs"]
    assert [paragraph["text"] for paragraph in paragraphs] == [
        "CONSTRUCTION",
        '1/4" SERGE @ NECKLINE W/ CLEAR ELASTIC',
        "UNDERLINE NOTE",
    ]
    assert paragraphs[0]["runs"][0]["bold"] is True
    assert paragraphs[2]["runs"][0]["underline"] is True
    assert drawing_block.bbox.x2 > drawing_block.bbox.x1
    assert drawing_block.bbox.y2 > drawing_block.bbox.y1
    assert "TABLE INFORMATION" in [block.text for block in blocks]


def test_excel_renderer_includes_drawing_text_area(tmp_path: Path) -> None:
    workbook_path = tmp_path / "construction.xlsx"
    pages_dir = tmp_path / "pages"
    pages_dir.mkdir()
    workbook = Workbook()
    worksheet = workbook.active
    worksheet.title = "CONSTRUCTION PAGE"
    worksheet["A1"] = "TABLE INFORMATION"
    workbook.save(workbook_path)
    _inject_drawing(workbook_path)

    rendered = render_workbook_pages(workbook_path, pages_dir)

    assert len(rendered) == 1
    output_path, width, height = rendered[0]
    assert output_path.exists()
    assert width > 240
    assert height > 160
    with Image.open(output_path) as image:
        colors = image.getcolors(maxcolors=1_000_000)
    assert colors is not None
    assert any(color == (239, 246, 255) for _, color in colors)


def _inject_drawing(workbook_path: Path) -> None:
    original = workbook_path.read_bytes()
    temp_path = workbook_path.with_suffix(".tmp.xlsx")
    with ZipFile(workbook_path) as source, ZipFile(temp_path, "w") as target:
        for item in source.infolist():
            target.writestr(item, source.read(item.filename))
        target.writestr("xl/worksheets/_rels/sheet1.xml.rels", DRAWING_RELS_XML)
        target.writestr("xl/drawings/drawing1.xml", DRAWING_XML)
    temp_path.replace(workbook_path)
    assert workbook_path.read_bytes() != original
