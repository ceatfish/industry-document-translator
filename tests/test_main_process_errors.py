from fastapi.testclient import TestClient

from translator_app.main import create_app
from translator_app.models.database import init_db
from translator_app.services.pipeline_service import PipelineServiceError
from translator_app.settings import AppSettings


def test_process_error_redirects_to_home_with_message(monkeypatch, tmp_path) -> None:
    settings = _settings(tmp_path)
    init_db(settings.db_path)

    def raise_pipeline_error(settings_arg, document_id, page_range):
        raise PipelineServiceError("PDF 没有可提取的文字层。")

    monkeypatch.setattr("translator_app.main.process_document", raise_pipeline_error)

    response = TestClient(create_app(settings)).post("/documents/1/process", follow_redirects=False)

    assert response.status_code == 303
    assert response.headers["location"] == "/?error=PDF+%E6%B2%A1%E6%9C%89%E5%8F%AF%E6%8F%90%E5%8F%96%E7%9A%84%E6%96%87%E5%AD%97%E5%B1%82%E3%80%82"


def test_home_displays_process_error(tmp_path) -> None:
    settings = _settings(tmp_path)

    response = TestClient(create_app(settings)).get("/?error=PDF+%E6%B2%A1%E6%9C%89%E5%8F%AF%E6%8F%90%E5%8F%96%E7%9A%84%E6%96%87%E5%AD%97%E5%B1%82%E3%80%82")

    assert response.status_code == 200
    assert "PDF 没有可提取的文字层。" in response.text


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
