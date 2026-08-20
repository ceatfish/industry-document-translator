from fastapi.testclient import TestClient

from translator_app.main import create_app
from translator_app.settings import AppSettings
from translator_app.services.translation_service import TranslationServiceError


def test_deep_api_settings_reports_elapsed_time_and_slow_hint(monkeypatch, tmp_path) -> None:
    settings = _settings(tmp_path)
    monkeypatch.setattr("translator_app.main.get_settings", lambda: settings)
    app = create_app(settings)
    times = iter([100.0, 106.0])

    monkeypatch.setattr("translator_app.main.test_deep_translation_api", lambda candidate: "OK")
    monkeypatch.setattr("translator_app.main.perf_counter", lambda: next(times))

    response = TestClient(app).post("/settings/test-deep-api", data=_form_data())

    assert response.status_code == 200
    assert "深度校对 API 连接成功" in response.text
    assert "轻量测试返回：OK" in response.text
    assert "耗时 6.0 秒" in response.text
    assert "响应偏慢，正式生成候选可能等待更久" in response.text


def test_deep_api_settings_reports_failure_elapsed_time(monkeypatch, tmp_path) -> None:
    settings = _settings(tmp_path)
    monkeypatch.setattr("translator_app.main.get_settings", lambda: settings)
    app = create_app(settings)
    times = iter([200.0, 210.0])

    def fake_test(candidate):
        raise TranslationServiceError("读取超时：10 秒内未收到接口响应。")

    monkeypatch.setattr("translator_app.main.test_deep_translation_api", fake_test)
    monkeypatch.setattr("translator_app.main.perf_counter", lambda: next(times))

    response = TestClient(app).post("/settings/test-deep-api", data=_form_data())

    assert response.status_code == 200
    assert "API 测试失败" in response.text
    assert "读取超时：10 秒内未收到接口响应。" in response.text
    assert "耗时 10.0 秒" in response.text


def _form_data() -> dict[str, str]:
    return {
        "translation_api_base_url": "https://api.deepseek.com",
        "translation_api_key": "primary-key",
        "translation_model": "deepseek-chat",
        "translation_temperature": "0.2",
        "deep_translation_api_base_url": "https://ark.example.com",
        "deep_translation_api_key": "deep-key",
        "deep_translation_model": "doubao-test",
        "deep_translation_temperature": "0.1",
    }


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
