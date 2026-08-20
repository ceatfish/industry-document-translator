import json

from translator_app.models.database import connect, init_db
from translator_app.services.usage_service import get_token_usage_overview


def test_get_token_usage_overview_aggregates_local_ai_runs(tmp_path) -> None:
    db_path = tmp_path / "translator.db"
    init_db(db_path)
    with connect(db_path) as conn:
        conn.execute(
            """
            INSERT INTO ai_runs (
                provider, model, task_type, input_summary, output_summary,
                token_usage, latency_ms, status, error, created_at
            )
            VALUES (?, ?, ?, '', '', ?, 120, 'success', NULL, '2026-07-03 10:00:00')
            """,
            ("openai-compatible", "deepseek-chat", "translate_segment", json.dumps({"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15})),
        )
        conn.execute(
            """
            INSERT INTO ai_runs (
                provider, model, task_type, input_summary, output_summary,
                token_usage, latency_ms, status, error, created_at
            )
            VALUES (?, ?, ?, '', '', ?, 80, 'failed', 'boom', '2026-07-03 10:01:00')
            """,
            ("doubao-ark", "Doubao-Seed-2.1-turbo", "deep_translate_review_segment", json.dumps({"input_tokens": 7, "output_tokens": 3})),
        )
        conn.execute(
            """
            INSERT INTO ai_runs (
                provider, model, task_type, input_summary, output_summary,
                token_usage, latency_ms, status, error, created_at
            )
            VALUES (?, ?, ?, '', '', ?, 60, 'success', NULL, '2026-07-03 10:02:00')
            """,
            ("legacy-character-provider", "legacy-general", "translate_segment", json.dumps({"source_chars": 12, "billing_unit": "characters"})),
        )
        conn.commit()

    overview = get_token_usage_overview(db_path)

    assert overview.total_runs == 3
    assert overview.success_runs == 2
    assert overview.failed_runs == 1
    assert overview.prompt_tokens == 17
    assert overview.completion_tokens == 8
    assert overview.total_tokens == 25
    assert overview.total_characters == 12
    assert {item["task_type"]: item["runs"] for item in overview.by_task_type} == {
        "translate_segment": 2,
        "deep_translate_review_segment": 1,
    }
