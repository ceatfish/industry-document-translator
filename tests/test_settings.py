from translator_app import settings as settings_module
from translator_app.settings import get_settings


def test_get_settings_loads_project_env_before_runtime_env(monkeypatch, tmp_path) -> None:
    project_dir = tmp_path / "project"
    app_dir = project_dir / "translator_app"
    app_dir.mkdir(parents=True)
    (project_dir / ".env").write_text(
        "OCR_PROVIDER=paddleocr\n"
        "TRANSLATION_MODEL=project-model\n",
        encoding="utf-8",
    )
    runtime_dir = tmp_path / "runtime"
    runtime_dir.mkdir()
    (runtime_dir / ".env").write_text("TRANSLATION_MODEL=runtime-model\n", encoding="utf-8")

    monkeypatch.chdir(runtime_dir)
    monkeypatch.setattr(settings_module, "__file__", str(app_dir / "settings.py"))
    monkeypatch.setenv("TRANSLATOR_APP_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.delenv("OCR_PROVIDER", raising=False)
    monkeypatch.delenv("TRANSLATION_MODEL", raising=False)

    settings = get_settings()

    assert settings.ocr_provider == "paddleocr"
    assert settings.translation_model == "runtime-model"
