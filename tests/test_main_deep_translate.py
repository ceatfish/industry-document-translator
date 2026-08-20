from fastapi.testclient import TestClient

from translator_app.main import create_app
from translator_app.models.database import connect, init_db
from translator_app.settings import AppSettings
from translator_app.services.translation_service import TranslationServiceError


def test_deep_translate_json_success_stages_candidate(monkeypatch, tmp_path) -> None:
    settings = _settings(tmp_path)
    segment_id = _create_review_segment(settings.db_path)

    def fake_deep_translate(db_path, app_settings, requested_segment_id):
        assert requested_segment_id == segment_id
        return "口袋内衬 100%。"

    monkeypatch.setattr("translator_app.main.deep_translate_segment_candidate", fake_deep_translate)
    app = create_app(settings)

    response = TestClient(app).post(
        f"/segments/{segment_id}/deep-translate",
        data={"return_to": "/pages/1/review"},
        headers={"Accept": "application/json"},
    )

    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "success"
    assert "deep_status=success" in data["redirect_url"]
    assert f"selected_segment={segment_id}" in data["redirect_url"]
    with connect(settings.db_path) as conn:
        candidate = conn.execute(
            "SELECT candidate_text, status FROM deep_translation_candidates WHERE segment_id = ?",
            (segment_id,),
        ).fetchone()
    assert candidate["candidate_text"] == "口袋内衬 100%。"
    assert candidate["status"] == "pending"


def test_deep_translate_json_success_keeps_approved_status(monkeypatch, tmp_path) -> None:
    settings = _settings(tmp_path)
    segment_id = _create_review_segment(settings.db_path, review_status="approved")

    monkeypatch.setattr(
        "translator_app.main.deep_translate_segment_candidate",
        lambda db_path, app_settings, requested_segment_id: "口袋内衬 100%。",
    )
    app = create_app(settings)

    response = TestClient(app).post(
        f"/segments/{segment_id}/deep-translate",
        data={"return_to": "/pages/1/review"},
        headers={"Accept": "application/json"},
    )

    assert response.status_code == 200
    with connect(settings.db_path) as conn:
        segment = conn.execute("SELECT review_status FROM segments WHERE id = ?", (segment_id,)).fetchone()
        candidate = conn.execute(
            "SELECT candidate_text, status FROM deep_translation_candidates WHERE segment_id = ?",
            (segment_id,),
        ).fetchone()
    assert segment["review_status"] == "approved"
    assert candidate["candidate_text"] == "口袋内衬 100%。"
    assert candidate["status"] == "pending"



def test_deep_translate_json_failure_does_not_stage_candidate(monkeypatch, tmp_path) -> None:
    settings = _settings(tmp_path)
    segment_id = _create_review_segment(settings.db_path)

    def fake_deep_translate(db_path, app_settings, requested_segment_id):
        raise TranslationServiceError("读取超时：240 秒内未收到接口响应。")

    monkeypatch.setattr("translator_app.main.deep_translate_segment_candidate", fake_deep_translate)
    app = create_app(settings)

    response = TestClient(app).post(
        f"/segments/{segment_id}/deep-translate",
        data={"return_to": "/pages/1/review"},
        headers={"Accept": "application/json"},
    )

    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "failed"
    assert "读取超时" in data["message"]
    assert "deep_status=failed" in data["redirect_url"]
    with connect(settings.db_path) as conn:
        count = conn.execute(
            "SELECT COUNT(*) AS count FROM deep_translation_candidates WHERE segment_id = ?",
            (segment_id,),
        ).fetchone()["count"]
    assert count == 0


def test_deep_translate_plain_form_keeps_redirect_fallback(monkeypatch, tmp_path) -> None:
    settings = _settings(tmp_path)
    segment_id = _create_review_segment(settings.db_path)
    monkeypatch.setattr(
        "translator_app.main.deep_translate_segment_candidate",
        lambda db_path, app_settings, requested_segment_id: "口袋内衬 100%。",
    )
    app = create_app(settings)

    response = TestClient(app).post(
        f"/segments/{segment_id}/deep-translate",
        data={"return_to": "/pages/1/review"},
        follow_redirects=False,
    )

    assert response.status_code == 303
    assert "deep_status=success" in response.headers["location"]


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


def _create_review_segment(db_path, review_status: str = "needs_review") -> int:
    init_db(db_path)
    with connect(db_path) as conn:
        conn.execute(
            """
            INSERT INTO documents (filename, source_path, status)
            VALUES ('sample.pdf', 'sample.pdf', 'ready_for_review')
            """
        )
        document_id = conn.execute("SELECT id FROM documents").fetchone()["id"]
        conn.execute(
            """
            INSERT INTO pages (document_id, page_index, image_path, width, height)
            VALUES (?, 0, 'page.png', 100, 100)
            """,
            (document_id,),
        )
        page_id = conn.execute("SELECT id FROM pages").fetchone()["id"]
        conn.execute(
            """
            INSERT INTO segments (
                document_id, page_id, segment_index, source_text, translated_text,
                x1, y1, x2, y2, translation_status, review_status
            )
            VALUES (?, ?, 0, 'Pocket lining 100%.', '口袋里布 100%。', 0, 0, 50, 20, 'translated', ?)
            """,
            (document_id, page_id, review_status),
        )
        segment_id = conn.execute("SELECT id FROM segments").fetchone()["id"]
        conn.commit()
    return segment_id
