from translator_app.models.database import connect, init_db
from translator_app.settings import AppSettings
from translator_app.services.pipeline_service import _mark_problem_segments, process_document, translate_document_after_ocr_review


def test_process_document_stops_at_ocr_review_before_translation(monkeypatch, tmp_path) -> None:
    settings = _settings(tmp_path)
    document_id = _create_document(settings.db_path, status="uploaded")

    monkeypatch.setattr("translator_app.services.pipeline_service.render_document_pages", lambda settings, document_id: [1])
    monkeypatch.setattr("translator_app.services.pipeline_service._apply_page_range", lambda db_path, document_id, page_range: None)

    def fake_recognize(db_path, app_settings, requested_document_id, **_kwargs):
        with connect(db_path) as conn:
            conn.execute(
                "INSERT INTO pages (id, document_id, page_index, image_path, width, height) VALUES (1, ?, 0, 'page.png', 100, 100)",
                (requested_document_id,),
            )
            conn.execute(
                """
                INSERT INTO segments (document_id, page_id, segment_index, source_text, x1, y1, x2, y2)
                VALUES (?, 1, 0, 'Nylon fabric', 0, 0, 10, 10)
                """,
                (requested_document_id,),
            )
            conn.commit()
        return 1

    monkeypatch.setattr("translator_app.services.pipeline_service.recognize_pages_to_segments", fake_recognize)
    monkeypatch.setattr(
        "translator_app.services.pipeline_service._finish_translation_pipeline",
        lambda settings, document_id: (_ for _ in ()).throw(AssertionError("translation should not run after OCR")),
    )

    process_document(settings, document_id)

    with connect(settings.db_path) as conn:
        document = conn.execute("SELECT status FROM documents WHERE id = ?", (document_id,)).fetchone()
        segment = conn.execute("SELECT translation_status, translated_text FROM segments WHERE document_id = ?", (document_id,)).fetchone()
    assert document["status"] == "ocr_review"
    assert segment["translation_status"] == "pending"
    assert segment["translated_text"] is None



def test_translate_document_after_ocr_review_runs_translation_pipeline(monkeypatch, tmp_path) -> None:
    settings = _settings(tmp_path)
    document_id = _create_document(settings.db_path, status="ocr_review")
    called = {}

    def fake_finish(app_settings, requested_document_id):
        called["document_id"] = requested_document_id
        with connect(app_settings.db_path) as conn:
            conn.execute("UPDATE documents SET status = 'ready_for_review' WHERE id = ?", (requested_document_id,))
            conn.commit()

    monkeypatch.setattr("translator_app.services.pipeline_service._finish_translation_pipeline", fake_finish)

    translate_document_after_ocr_review(settings, document_id)

    with connect(settings.db_path) as conn:
        document = conn.execute("SELECT status FROM documents WHERE id = ?", (document_id,)).fetchone()
    assert called["document_id"] == document_id
    assert document["status"] == "ready_for_review"



def test_mark_problem_segments_flags_inconsistent_numbered_templates(tmp_path) -> None:
    db_path = tmp_path / "translator.db"
    document_id = _create_document_with_translated_segments(
        db_path,
        [
            ("= Self Fabric 1", "= 本布 1", "unreviewed"),
            ("= Self Fabric 2", "= 自面料 2", "unreviewed"),
        ],
    )

    _mark_problem_segments(db_path, document_id)

    with connect(db_path) as conn:
        rows = conn.execute("SELECT review_status, notes FROM segments ORDER BY segment_index").fetchall()

    assert [row["review_status"] for row in rows] == ["needs_review", "needs_review"]
    assert all("同模板原文存在不一致译法" in row["notes"] for row in rows)


def test_mark_problem_segments_allows_consistent_numbered_templates(tmp_path) -> None:
    db_path = tmp_path / "translator.db"
    document_id = _create_document_with_translated_segments(
        db_path,
        [
            ("= Self Fabric 1", "= 本布 1", "unreviewed"),
            ("= Self Fabric 2", "= 本布 2", "unreviewed"),
        ],
    )

    _mark_problem_segments(db_path, document_id)

    with connect(db_path) as conn:
        rows = conn.execute("SELECT review_status, notes FROM segments ORDER BY segment_index").fetchall()

    assert [row["review_status"] for row in rows] == ["unreviewed", "unreviewed"]
    assert [row["notes"] for row in rows] == [None, None]


def test_mark_problem_segments_does_not_downgrade_approved_template_segment(tmp_path) -> None:
    db_path = tmp_path / "translator.db"
    document_id = _create_document_with_translated_segments(
        db_path,
        [
            ("= Self Fabric 1", "= 本布 1", "approved"),
            ("= Self Fabric 2", "= 自面料 2", "unreviewed"),
        ],
    )

    _mark_problem_segments(db_path, document_id)

    with connect(db_path) as conn:
        rows = conn.execute("SELECT review_status, notes FROM segments ORDER BY segment_index").fetchall()

    assert rows[0]["review_status"] == "approved"
    assert rows[0]["notes"] is None
    assert rows[1]["review_status"] == "needs_review"
    assert "同模板原文存在不一致译法" in rows[1]["notes"]


def _settings(tmp_path) -> AppSettings:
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
        pdf_render_dpi=300,
        pdf_export_dpi=300,
        pdf_adaptive_background_fill=False,
    )


def _create_document(db_path, status: str) -> int:
    init_db(db_path)
    with connect(db_path) as conn:
        conn.execute("INSERT INTO documents (filename, source_path, status) VALUES ('sample.pdf', 'sample.pdf', ?)", (status,))
        document_id = conn.execute("SELECT id FROM documents").fetchone()["id"]
        conn.commit()
    return document_id


def _create_document_with_translated_segments(db_path, segments: list[tuple[str, str, str]]) -> int:
    init_db(db_path)
    with connect(db_path) as conn:
        conn.execute("INSERT INTO documents (filename, source_path, status) VALUES ('sample.pdf', 'sample.pdf', 'processing')")
        document_id = conn.execute("SELECT id FROM documents").fetchone()["id"]
        conn.execute(
            "INSERT INTO pages (document_id, page_index, image_path, width, height) VALUES (?, 0, 'page.png', 100, 100)",
            (document_id,),
        )
        page_id = conn.execute("SELECT id FROM pages").fetchone()["id"]
        for index, (source_text, translated_text, review_status) in enumerate(segments):
            conn.execute(
                """
                INSERT INTO segments (
                    document_id, page_id, segment_index, source_text, translated_text,
                    x1, y1, x2, y2, translation_status, review_status
                )
                VALUES (?, ?, ?, ?, ?, 0, 0, 10, 10, 'translated', ?)
                """,
                (document_id, page_id, index, source_text, translated_text, review_status),
            )
        conn.commit()
    return document_id
