from __future__ import annotations

import os
from pathlib import Path

TRANSLATION_KEYS = {
    "TRANSLATION_API_BASE_URL",
    "TRANSLATION_API_KEY",
    "TRANSLATION_MODEL",
    "TRANSLATION_TEMPERATURE",
}

DEEP_TRANSLATION_KEYS = {
    "DEEP_TRANSLATION_API_BASE_URL",
    "DEEP_TRANSLATION_API_KEY",
    "DEEP_TRANSLATION_MODEL",
    "DEEP_TRANSLATION_TEMPERATURE",
}


class ConfigServiceError(ValueError):
    pass


def save_translation_config(
    *,
    base_url: str,
    api_key: str,
    model: str,
    temperature: str,
    clear_api_key: bool = False,
    pdf_adaptive_background_fill: bool = False,
    env_path: str | Path = ".env",
) -> None:
    env_path = Path(env_path)
    base_url = base_url.strip().rstrip("/")
    api_key = api_key.strip()
    model = model.strip()
    temperature = temperature.strip()

    if not base_url:
        raise ConfigServiceError("API 地址不能为空")
    if not model:
        raise ConfigServiceError("模型名称不能为空")
    try:
        temperature_value = float(temperature)
    except ValueError as exc:
        raise ConfigServiceError("Temperature 必须是数字") from exc
    if not 0 <= temperature_value <= 2:
        raise ConfigServiceError("Temperature 建议设置在 0 到 2 之间")

    values = {
        "TRANSLATION_API_BASE_URL": base_url,
        "TRANSLATION_MODEL": model,
        "TRANSLATION_TEMPERATURE": str(temperature_value),
        "TRANSLATOR_PDF_ADAPTIVE_BACKGROUND_FILL": "true" if pdf_adaptive_background_fill else "false",
    }
    if clear_api_key:
        values["TRANSLATION_API_KEY"] = ""
    elif api_key:
        values["TRANSLATION_API_KEY"] = api_key

    _write_env_values(env_path, values)
    os.environ.update(values)


def save_deep_translation_config(
    *,
    base_url: str,
    api_key: str,
    model: str,
    temperature: str,
    clear_api_key: bool = False,
    env_path: str | Path = ".env",
) -> None:
    env_path = Path(env_path)
    base_url = base_url.strip().rstrip("/")
    api_key = api_key.strip()
    model = model.strip()
    temperature = temperature.strip()

    if not base_url:
        raise ConfigServiceError("深度校对 API 地址不能为空")
    if not model:
        raise ConfigServiceError("深度校对模型名称不能为空")
    try:
        temperature_value = float(temperature)
    except ValueError as exc:
        raise ConfigServiceError("深度校对 Temperature 必须是数字") from exc
    if not 0 <= temperature_value <= 2:
        raise ConfigServiceError("深度校对 Temperature 建议设置在 0 到 2 之间")

    values = {
        "DEEP_TRANSLATION_API_BASE_URL": base_url,
        "DEEP_TRANSLATION_MODEL": model,
        "DEEP_TRANSLATION_TEMPERATURE": str(temperature_value),
    }
    if clear_api_key:
        values["DEEP_TRANSLATION_API_KEY"] = ""
    elif api_key:
        values["DEEP_TRANSLATION_API_KEY"] = api_key

    _write_env_values(env_path, values)
    os.environ.update(values)


def mask_secret(secret: str) -> str:
    secret = secret.strip()
    if not secret:
        return "未配置"
    if len(secret) <= 8:
        return "已配置（已隐藏）"
    return f"{secret[:4]}...{secret[-4:]}"


def _write_env_values(env_path: Path, values: dict[str, str]) -> None:
    lines: list[str] = []
    seen: set[str] = set()

    if env_path.exists():
        for raw_line in env_path.read_text(encoding="utf-8").splitlines():
            stripped = raw_line.strip()
            if not stripped or stripped.startswith("#") or "=" not in raw_line:
                lines.append(raw_line)
                continue
            key = raw_line.split("=", 1)[0].strip()
            if key in values:
                lines.append(f"{key}={values[key]}")
                seen.add(key)
            else:
                lines.append(raw_line)

    if lines and lines[-1].strip():
        lines.append("")
    for key, value in values.items():
        if key not in seen:
            lines.append(f"{key}={value}")

    env_path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
