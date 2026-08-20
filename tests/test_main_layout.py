from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image

from translator_app.main import create_app
from translator_app.models.database import connect, init_db
from translator_app.settings import AppSettings


def test_document_layout_redirects_to_first_page(tmp_path) -> None:
    settings = _settings(tmp_path)
    settings.ensure_directories()
    document_id, page_id, _segment_id = _create_document_page_segment(settings)

    response = TestClient(create_app(settings)).get(f"/documents/{document_id}/layout", follow_redirects=False)

    assert response.status_code == 303
    assert response.headers["location"] == f"/pages/{page_id}/layout"


def test_page_layout_renders_adjustment_page(tmp_path) -> None:
    settings = _settings(tmp_path)
    settings.ensure_directories()
    _document_id, page_id, _segment_id = _create_document_page_segment(settings)

    response = TestClient(create_app(settings)).get(f"/pages/{page_id}/layout")

    assert response.status_code == 200
    assert "排版调整" in response.text
    assert "保存排版" in response.text
    assert "当前框重置" in response.text
    assert "本页全部重置" in response.text


def test_layout_positions_route_updates_layout_bbox(tmp_path) -> None:
    settings = _settings(tmp_path)
    settings.ensure_directories()
    _document_id, page_id, segment_id = _create_document_page_segment(settings)

    response = TestClient(create_app(settings)).post(
        f"/pages/{page_id}/segments/layout/positions",
        json={"segments": [{"segment_id": segment_id, "x1": 12, "y1": 14, "x2": 80, "y2": 44}]},
    )

    assert response.status_code == 200
    assert response.json()["updated"] == 1
    with connect(settings.db_path) as conn:
        segment = conn.execute(
            """
            SELECT x1, y1, x2, y2, layout_x1, layout_y1, layout_x2, layout_y2, layout_source
            FROM segments
            WHERE id = ?
            """,
            (segment_id,),
        ).fetchone()
    assert (segment["x1"], segment["y1"], segment["x2"], segment["y2"]) == (10, 20, 70, 42)
    assert (segment["layout_x1"], segment["layout_y1"], segment["layout_x2"], segment["layout_y2"]) == (12, 14, 80, 44)
    assert segment["layout_source"] == "manual"


def test_layout_page_uses_saved_layout_bbox(tmp_path) -> None:
    settings = _settings(tmp_path)
    settings.ensure_directories()
    _document_id, page_id, segment_id = _create_document_page_segment(settings)
    with connect(settings.db_path) as conn:
        conn.execute(
            """
            UPDATE segments
            SET layout_x1 = 30, layout_y1 = 35, layout_x2 = 120, layout_y2 = 70
            WHERE id = ?
            """,
            (segment_id,),
        )
        conn.commit()

    response = TestClient(create_app(settings)).get(f"/pages/{page_id}/layout")

    assert response.status_code == 200
    assert 'data-x1="30.0"' in response.text or 'data-x1="30"' in response.text
    assert 'data-source-x1="10.0"' in response.text or 'data-source-x1="10"' in response.text



def test_layout_reset_routes_clear_layout_bbox(tmp_path) -> None:
    settings = _settings(tmp_path)
    settings.ensure_directories()
    _document_id, page_id, segment_id = _create_document_page_segment(settings)
    client = TestClient(create_app(settings))
    client.post(
        f"/pages/{page_id}/segments/layout/positions",
        json={"segments": [{"segment_id": segment_id, "x1": 12, "y1": 14, "x2": 80, "y2": 44}]},
    )

    response = client.post(f"/segments/{segment_id}/layout/reset", json={})

    assert response.status_code == 200
    with connect(settings.db_path) as conn:
        segment = conn.execute("SELECT layout_x1, layout_y1, layout_x2, layout_y2 FROM segments WHERE id = ?", (segment_id,)).fetchone()
    assert [segment["layout_x1"], segment["layout_y1"], segment["layout_x2"], segment["layout_y2"]] == [None, None, None, None]


def test_export_route_accepts_layout_mode(tmp_path) -> None:
    settings = _settings(tmp_path)
    settings.ensure_directories()
    document_id, _page_id, _segment_id = _create_document_page_segment(settings)

    response = TestClient(create_app(settings)).post(
        f"/documents/{document_id}/export",
        data={"return_to": "/", "export_mode": "layout"},
        follow_redirects=False,
    )

    assert response.status_code == 303
    assert response.headers["location"] == "/"
    assert (settings.export_dir / str(document_id) / "sample_layout.pdf").exists()
    assert not (settings.export_dir / str(document_id) / "sample_annotated.pdf").exists()

    download = TestClient(create_app(settings)).get(f"/documents/{document_id}/layout-export.pdf")

    assert download.status_code == 200
    assert "application/pdf" in download.headers["content-type"]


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


def _create_document_page_segment(settings: AppSettings) -> tuple[int, int, int]:
    init_db(settings.db_path)
    image_path = settings.project_dir / "page.png"
    image_path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (160, 120), "white").save(image_path)
    with connect(settings.db_path) as conn:
        cursor = conn.execute(
            "INSERT INTO documents (filename, source_path, status) VALUES ('sample.pdf', ?, 'ready_for_review')",
            (str(image_path),),
        )
        document_id = cursor.lastrowid
        cursor = conn.execute(
            "INSERT INTO pages (document_id, page_index, image_path, width, height, status) VALUES (?, 0, ?, 160, 120, 'rendered')",
            (document_id, str(image_path)),
        )
        page_id = cursor.lastrowid
        cursor = conn.execute(
            """
            INSERT INTO segments (
                document_id, page_id, segment_index, source_text, translated_text,
                x1, y1, x2, y2, translation_status, review_status
            )
            VALUES (?, ?, 0, 'Pocket lining 100%.', '口袋里布 100%。', 10, 20, 70, 42, 'translated', 'approved')
            """,
            (document_id, page_id),
        )
        segment_id = cursor.lastrowid
        conn.commit()
    return document_id, page_id, segment_id
