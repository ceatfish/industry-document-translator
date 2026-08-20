from translator_app.services.config_service import save_deep_translation_config


def test_save_deep_translation_config_preserves_existing_key(tmp_path) -> None:
    env_path = tmp_path / ".env"
    env_path.write_text("DEEP_TRANSLATION_API_KEY=existing-key\nTRANSLATION_API_KEY=primary-key\n", encoding="utf-8")

    save_deep_translation_config(
        base_url="https://ark.cn-beijing.volces.com/api/plan/",
        api_key="",
        model="Doubao-Seed-2.1-turbo",
        temperature="0.1",
        env_path=env_path,
    )

    content = env_path.read_text(encoding="utf-8")
    assert "DEEP_TRANSLATION_API_KEY=existing-key" in content
    assert "TRANSLATION_API_KEY=primary-key" in content
    assert "DEEP_TRANSLATION_API_BASE_URL=https://ark.cn-beijing.volces.com/api/plan" in content
    assert "DEEP_TRANSLATION_MODEL=Doubao-Seed-2.1-turbo" in content


def test_save_deep_translation_config_can_clear_key(tmp_path) -> None:
    env_path = tmp_path / ".env"
    env_path.write_text("DEEP_TRANSLATION_API_KEY=existing-key\n", encoding="utf-8")

    save_deep_translation_config(
        base_url="https://ark.cn-beijing.volces.com/api/plan",
        api_key="",
        model="Doubao-Seed-2.1-turbo",
        temperature="0.1",
        clear_api_key=True,
        env_path=env_path,
    )

    assert "DEEP_TRANSLATION_API_KEY=" in env_path.read_text(encoding="utf-8")
