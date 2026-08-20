from translator_app.main import _list_documents
from translator_app.models.database import connect, init_db
from translator_app.settings import AppSettings


def test_document_progress_counts_only_active_reviewable_segments(tmp_path) -> None:
    settings = _settings(tmp_path)
    document_id = _create_document(settings.db_path, status="failed")
    page_id = _create_page(settings.db_path, document_id)
    _insert_segment(settings.db_path, document_id, page_id, 0, "Translated one", "translated")
    _insert_segment(settings.db_path, document_id, page_id, 1, "Translated two", "api_reused")
    _insert_segment(settings.db_path, document_id, page_id, 2, "Timed out", "api_failed")
    _insert_segment(settings.db_path, document_id, page_id, 3, "Hidden source", "pending", is_active=0, export_enabled=0)
    _insert_segment(settings.db_path, document_id, page_id, 4, ",", "pending")

    document = _list_documents(settings)[0]

    assert document["segment_count"] == 3
    assert document["translated_count"] == 2
    assert document["processed_count"] == 3
    assert document["api_failed_count"] == 1
    assert document["pending_translation_count"] == 0
    assert document["segment_summary"] == "2/3（失败 1）"
    assert document["status_label"] == "待校对"
    assert document["progress_label"] == "处理完成但有 1 段翻译失败，请进入校对"
    assert document["progress_percent"] == 100


def test_no_translate_segments_do_not_count_as_translation_failures(tmp_path) -> None:
    settings = _settings(tmp_path)
    document_id = _create_document(settings.db_path, status="failed")
    page_id = _create_page(settings.db_path, document_id)
    _insert_segment(settings.db_path, document_id, page_id, 0, "Real content", "translated")
    _insert_segment(settings.db_path, document_id, page_id, 1, "No translation needed", "pending", export_enabled=0)

    document = _list_documents(settings)[0]

    assert document["segment_count"] == 1
    assert document["translated_count"] == 1
    assert document["processed_count"] == 1
    assert document["pending_translation_count"] == 0
    assert document["api_failed_count"] == 0
    assert document["segment_summary"] == "1/1"
    assert document["status_label"] == "待校对"
    assert document["progress_label"] == "待校对，已确认 0/1 段"
    assert document["progress_percent"] == 100



def test_ocr_review_progress_treats_pending_as_structure_review(tmp_path) -> None:
    settings = _settings(tmp_path)
    document_id = _create_document(settings.db_path, status="ocr_review")
    page_id = _create_page(settings.db_path, document_id)
    _insert_segment(settings.db_path, document_id, page_id, 0, "Nylon fabric", "pending")
    _insert_segment(settings.db_path, document_id, page_id, 1, "Pocket lining", "pending")

    document = _list_documents(settings)[0]

    assert document["status_label"] == "待检查原文结构"
    assert document["segment_count"] == 2
    assert document["pending_translation_count"] == 2
    assert document["progress_label"] == "待检查原文结构，待翻译 2/2 段"
    assert document["progress_percent"] == 100



def test_failed_document_progress_reports_real_pending_segments(tmp_path) -> None:
    settings = _settings(tmp_path)
    document_id = _create_document(settings.db_path, status="failed")
    page_id = _create_page(settings.db_path, document_id)
    _insert_segment(settings.db_path, document_id, page_id, 0, "Done", "translated")
    _insert_segment(settings.db_path, document_id, page_id, 1, "Still pending", "pending")

    document = _list_documents(settings)[0]

    assert document["segment_count"] == 2
    assert document["processed_count"] == 1
    assert document["pending_translation_count"] == 1
    assert document["progress_label"] == "处理失败，已处理 1/2 段，待翻译 1 段"
    assert document["progress_percent"] == 50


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
        translation_api_base_url="https://api.deepseek.com",
        translation_api_key="primary-key",
        translation_model="deepseek-chat",
        translation_temperature=0.2,
        deep_translation_api_base_url="https://ark.example.com",
        deep_translation_api_key="deep-key",
        deep_translation_model="doubao-test",
        deep_translation_temperature=0.1,
        deep_translation_timeout_seconds=240,
        pdf_render_dpi=300,
        pdf_export_dpi=300,
        pdf_adaptive_background_fill=False,
    )


def _create_document(db_path, status: str) -> int:
    init_db(db_path)
    with connect(db_path) as conn:
        conn.execute(
            "INSERT INTO documents (filename, source_path, status) VALUES ('sample.pdf', 'sample.pdf', ?)",
            (status,),
        )
        document_id = conn.execute("SELECT id FROM documents").fetchone()["id"]
        conn.commit()
        return document_id


def _create_page(db_path, document_id: int) -> int:
    with connect(db_path) as conn:
        conn.execute(
            """
            INSERT INTO pages (document_id, page_index, image_path, width, height)
            VALUES (?, 0, 'page.png', 100, 100)
            """,
            (document_id,),
        )
        page_id = conn.execute("SELECT id FROM pages WHERE document_id = ?", (document_id,)).fetchone()["id"]
        conn.commit()
        return page_id


def _insert_segment(
    db_path,
    document_id: int,
    page_id: int,
    index: int,
    source_text: str,
    translation_status: str,
    *,
    is_active: int = 1,
    export_enabled: int = 1,
) -> None:
    translated_text = "译文" if translation_status not in {"pending", "api_failed", "failed"} else None
    review_status = "needs_review" if translation_status in {"api_failed", "failed"} else "unreviewed"
    with connect(db_path) as conn:
        conn.execute(
            """
            INSERT INTO segments (
                document_id, page_id, segment_index, source_text, translated_text,
                x1, y1, x2, y2, translation_status, review_status, is_active, export_enabled
            )
            VALUES (?, ?, ?, ?, ?, 0, 0, 10, 10, ?, ?, ?, ?)
            """,
            (
                document_id,
                page_id,
                index,
                source_text,
                translated_text,
                translation_status,
                review_status,
                is_active,
                export_enabled,
            ),
        )
        conn.commit()
