from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from translator_app.models.database import connect


@dataclass(frozen=True)
class TokenUsageOverview:
    total_runs: int
    success_runs: int
    failed_runs: int
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    total_characters: int
    by_model: list[dict[str, Any]]
    by_task_type: list[dict[str, Any]]
    by_day: list[dict[str, Any]]
    recent_runs: list[dict[str, Any]]


def get_token_usage_overview(db_path: str | Path, limit: int = 20) -> TokenUsageOverview:
    with connect(db_path) as conn:
        rows = [
            dict(row)
            for row in conn.execute(
                """
                SELECT provider, model, task_type, token_usage, latency_ms, status, error, created_at
                FROM ai_runs
                ORDER BY created_at DESC, id DESC
                """
            ).fetchall()
        ]

    enriched = [_with_tokens(row) for row in rows]
    success_runs = sum(1 for row in enriched if row["status"] == "success")
    failed_runs = sum(1 for row in enriched if row["status"] != "success")
    return TokenUsageOverview(
        total_runs=len(enriched),
        success_runs=success_runs,
        failed_runs=failed_runs,
        prompt_tokens=sum(row["prompt_tokens"] for row in enriched),
        completion_tokens=sum(row["completion_tokens"] for row in enriched),
        total_tokens=sum(row["total_tokens"] for row in enriched),
        total_characters=sum(row["source_chars"] for row in enriched),
        by_model=_aggregate(enriched, ["provider", "model"]),
        by_task_type=_aggregate(enriched, ["task_type"]),
        by_day=_aggregate(enriched, ["day"]),
        recent_runs=enriched[:limit],
    )


def _with_tokens(row: dict[str, Any]) -> dict[str, Any]:
    usage = _parse_usage(row.get("token_usage"))
    prompt_tokens = _token_value(usage, "prompt_tokens", "input_tokens")
    completion_tokens = _token_value(usage, "completion_tokens", "output_tokens")
    total_tokens = _token_value(usage, "total_tokens") or prompt_tokens + completion_tokens
    source_chars = _token_value(usage, "source_chars")
    return {
        **row,
        "day": str(row.get("created_at") or "")[:10] or "-",
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": total_tokens,
        "source_chars": source_chars,
    }


def _parse_usage(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    if not raw:
        return {}
    try:
        parsed = json.loads(str(raw))
    except json.JSONDecodeError:
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _token_value(usage: dict[str, Any], *keys: str) -> int:
    for key in keys:
        value = usage.get(key)
        if isinstance(value, bool):
            continue
        if isinstance(value, int):
            return value
        if isinstance(value, float):
            return int(value)
        if isinstance(value, str) and value.isdigit():
            return int(value)
    return 0


def _aggregate(rows: list[dict[str, Any]], keys: list[str]) -> list[dict[str, Any]]:
    buckets: dict[tuple[Any, ...], dict[str, Any]] = {}
    for row in rows:
        key = tuple(row.get(item) or "-" for item in keys)
        bucket = buckets.setdefault(
            key,
            {
                **{item: key[index] for index, item in enumerate(keys)},
                "runs": 0,
                "success_runs": 0,
                "failed_runs": 0,
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "total_tokens": 0,
                "source_chars": 0,
            },
        )
        bucket["runs"] += 1
        if row.get("status") == "success":
            bucket["success_runs"] += 1
        else:
            bucket["failed_runs"] += 1
        bucket["prompt_tokens"] += row["prompt_tokens"]
        bucket["completion_tokens"] += row["completion_tokens"]
        bucket["total_tokens"] += row["total_tokens"]
        bucket["source_chars"] += row["source_chars"]
    return sorted(buckets.values(), key=lambda item: (item["total_tokens"] + item["source_chars"], item["runs"]), reverse=True)
