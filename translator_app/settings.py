from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class AppSettings:
    host: str
    port: int
    data_dir: Path
    db_path: Path
    log_level: str
    upload_dir: Path
    project_dir: Path
    export_dir: Path
    font_path: Path | None
    ocr_provider: str
    ocr_lang: str
    translation_api_base_url: str
    translation_api_key: str
    translation_model: str
    translation_temperature: float
    deep_translation_api_base_url: str
    deep_translation_api_key: str
    deep_translation_model: str
    deep_translation_temperature: float
    deep_translation_timeout_seconds: int
    pdf_render_dpi: int
    pdf_export_dpi: int
    pdf_adaptive_background_fill: bool

    def ensure_directories(self) -> None:
        for path in [self.data_dir, self.upload_dir, self.project_dir, self.export_dir]:
            path.mkdir(parents=True, exist_ok=True)


def _env_path(name: str, default: str) -> Path:
    return Path(os.getenv(name, default)).expanduser()


def _env_int(name: str, default: int, minimum: int, maximum: int) -> int:
    try:
        value = int(os.getenv(name, str(default)))
    except ValueError:
        value = default
    return max(minimum, min(maximum, value))


def _env_bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    return default


def _load_dotenv(path: str | Path = ".env") -> None:
    env_path = Path(path)
    if not env_path.exists():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        os.environ.setdefault(key, value)


def get_settings() -> AppSettings:
    _load_dotenv()
    _load_dotenv(Path(__file__).resolve().parents[1] / ".env")
    data_dir = _env_path("TRANSLATOR_APP_DATA_DIR", "data")
    db_path = _env_path("TRANSLATOR_APP_DB_PATH", str(data_dir / "app.db"))
    font_value = os.getenv("TRANSLATOR_FONT_PATH", r"C:\Windows\Fonts\msyh.ttc")
    font_path = Path(font_value) if font_value else None
    return AppSettings(
        host=os.getenv("TRANSLATOR_APP_HOST", "127.0.0.1"),
        port=int(os.getenv("TRANSLATOR_APP_PORT", "8123")),
        data_dir=data_dir,
        db_path=db_path,
        log_level=os.getenv("TRANSLATOR_APP_LOG_LEVEL", "INFO"),
        upload_dir=data_dir / "uploads",
        project_dir=data_dir / "projects",
        export_dir=data_dir / "exports",
        font_path=font_path,
        ocr_provider=os.getenv("OCR_PROVIDER", "pdf_text").lower(),
        ocr_lang=os.getenv("OCR_LANG", "en"),
        translation_api_base_url=os.getenv("TRANSLATION_API_BASE_URL", "https://api.deepseek.com"),
        translation_api_key=os.getenv("TRANSLATION_API_KEY", ""),
        translation_model=os.getenv("TRANSLATION_MODEL", "deepseek-chat"),
        translation_temperature=float(os.getenv("TRANSLATION_TEMPERATURE", "0.2")),
        deep_translation_api_base_url=os.getenv("DEEP_TRANSLATION_API_BASE_URL", "https://ark.cn-beijing.volces.com/api/plan"),
        deep_translation_api_key=os.getenv("DEEP_TRANSLATION_API_KEY", ""),
        deep_translation_model=os.getenv("DEEP_TRANSLATION_MODEL", "Doubao-Seed-2.1-turbo"),
        deep_translation_temperature=float(os.getenv("DEEP_TRANSLATION_TEMPERATURE", "0.1")),
        deep_translation_timeout_seconds=_env_int("DEEP_TRANSLATION_TIMEOUT_SECONDS", 240, 30, 600),
        pdf_render_dpi=_env_int("TRANSLATOR_PDF_RENDER_DPI", 300, 144, 400),
        pdf_export_dpi=_env_int("TRANSLATOR_PDF_EXPORT_DPI", 300, 144, 400),
        pdf_adaptive_background_fill=_env_bool("TRANSLATOR_PDF_ADAPTIVE_BACKGROUND_FILL", False),
    )
