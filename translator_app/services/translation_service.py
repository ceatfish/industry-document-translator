from __future__ import annotations

import json
import re
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import httpx

from translator_app.models.database import DEFAULT_DOCUMENT_DOMAIN, DEFAULT_DOCUMENT_TYPE, DEFAULT_PROFILE_NOTE, connect
from translator_app.models.schemas import TermMatch
from translator_app.services.knowledge_service import build_knowledge_usage, find_similar_translation_examples, find_term_matches
from translator_app.services.ocr_service import is_ignored_ocr_text
from translator_app.settings import AppSettings

TRANSLATION_CONCURRENCY = 3
TRANSLATION_CHUNK_CHAR_LIMIT = 1600
DEEP_TRANSLATION_API_TEST_TIMEOUT_SECONDS = 10
DEEP_TRANSLATION_API_TEST_MAX_TOKENS = 16

_PRESERVED_TOKEN_RE = re.compile(
    r"""
    (?<![A-Za-z0-9])
    (?:
        \d+\s*/\s*\d+\s*(?:[\"”″]|in|inch|inches)?
        |[A-Za-z]{1,12}[-_/]?[A-Za-z0-9]*\d[A-Za-z0-9._\-/]*
        |\d+(?:[.,]\d+)*\s*[xX×]\s*\d+(?:[.,]\d+)*(?:\s*[xX×]\s*\d+(?:[.,]\d+)*)?
        |\d+(?:[.,]\d+)*(?:\s*(?:%|°C|°F|mm|cm|m|kg|g|mg|lb|lbs|oz|d|D|gsm|GSM|tex|denier|DPI|dpi))?
    )
    (?![A-Za-z0-9])
    """,
    re.VERBOSE,
)
_NUMERIC_OR_CODE_ALLOWED_RE = re.compile(r"^[A-Za-z0-9\s.,/%°℃℉$€¥£+\-–—_/\\()xX×]+$")
_NUMERIC_OR_CODE_UNITS = {
    "x",
    "mm",
    "cm",
    "m",
    "kg",
    "g",
    "mg",
    "lb",
    "lbs",
    "oz",
    "d",
    "gsm",
    "tex",
    "denier",
    "dpi",
    "pcs",
    "pc",
    "yd",
    "in",
    "ft",
}
_CONTEXT_TEXT_LIMIT = 120
_PAGE_CONTEXT_SEGMENT_LIMIT = 80
_PAGE_CONTEXT_TEXT_LIMIT = 120
_APPAREL_SENSITIVE_ABBREVIATION_RE = re.compile(r"(?<![A-Za-z0-9])(?:CF|CB|HPS|SS)(?![A-Za-z0-9])", re.IGNORECASE)
_FRACTIONAL_INCH_RE = re.compile(r"(?<!\d)(\d+)\s*/\s*(\d+)\s*(?:[\"”″]|in(?:ch(?:es)?)?)?", re.IGNORECASE)
_APPAREL_PROCESS_OPERATION_RE = re.compile(
    r"(?<![A-Za-z0-9])(?:serge|overlock|merrow|cover\s*stitch|coverstitch|top\s*stitch|topstitch|edge\s*stitch|edgestitch)(?![A-Za-z0-9])",
    re.IGNORECASE,
)
_APPAREL_PROCESS_MATERIAL_RE = re.compile(r"(?<![A-Za-z0-9])(?:clear\s+elastic|elastic|tape|binding)(?![A-Za-z0-9])", re.IGNORECASE)
_APPAREL_PROCESS_LOCATION_RE = re.compile(
    r"(?<![A-Za-z0-9])(?:neckline|armhole|upper\s+back|interior|inside|outside|seam\s+allowance|DN)(?![A-Za-z0-9])",
    re.IGNORECASE,
)
_APPAREL_PROCESS_SYMBOL_RE = re.compile(r"(?:@|\bW/|\+)", re.IGNORECASE)
_APPAREL_PROCESS_RAW_ENGLISH_RE = re.compile(
    r"(?<![A-Za-z0-9])(?:serge|overlock|merrow|cover\s*stitch|coverstitch|elastic|neckline|armhole|upper\s+back|interior)(?![A-Za-z0-9])",
    re.IGNORECASE,
)
_UNKNOWN_ABBREVIATION_RE = re.compile(r"(?<![A-Za-z0-9])([A-Z]{2,8})(?![A-Za-z0-9])")
_KNOWN_ABBREVIATION_TOKENS = {"CF", "CB", "HPS", "SS", "DN"}
_IGNORED_ABBREVIATION_TOKENS = {
    "XS",
    "S",
    "M",
    "L",
    "XL",
    "XXL",
    "XXXL",
    "MM",
    "CM",
    "KG",
    "GSM",
    "DPI",
    "PCS",
    "PC",
    "YD",
    "IN",
    "FT",
    "AT",
    "AND",
    "WITH",
    "SERGE",
    "OVERLOCK",
    "MERROW",
    "COVERSTITCH",
    "TOPSTITCH",
    "EDGESTITCH",
    "NECKLINE",
    "ARMHOLE",
    "UPPER",
    "BACK",
    "INTERIOR",
    "INSIDE",
    "OUTSIDE",
    "CLEAR",
    "ELASTIC",
    "TAPE",
    "BINDING",
}


class TranslationServiceError(ValueError):
    pass


@dataclass(frozen=True)
class ChatApiConfig:
    base_url: str
    api_key: str
    model: str
    temperature: float


@dataclass(frozen=True)
class ChatApiResult:
    content: str
    token_usage: dict[str, Any]


@dataclass(frozen=True)
class DocumentTranslationProfile:
    domain: str
    document_type: str
    profile_note: str


@dataclass(frozen=True)
class SegmentTranslationContext:
    page_index: int | None
    segment_index: int
    previous: tuple[str, ...]
    next: tuple[str, ...]
    layout_kind: str = "line"
    layout_group_key: str | None = None
    layout_row: int | None = None
    layout_column: int | None = None
    row_context: tuple[str, ...] = ()
    column_context: tuple[str, ...] = ()


@dataclass(frozen=True)
class PageTranslationContext:
    page_id: int
    page_index: int
    summary: str


class MockTranslationClient:
    provider = "mock"
    model = "mock"

    def translate(
        self,
        source_text: str,
        term_matches: list[TermMatch] | None = None,
        document_profile: DocumentTranslationProfile | None = None,
        segment_context: SegmentTranslationContext | None = None,
        page_context: PageTranslationContext | None = None,
        learned_examples: list[dict[str, str]] | None = None,
    ) -> ChatApiResult:
        return ChatApiResult(content=f"[模拟译文] {source_text}", token_usage={})


class HttpTranslationClient:
    provider = "openai-compatible"

    def __init__(self, settings: AppSettings) -> None:
        self.settings = settings
        self.model = settings.translation_model

    def translate(
        self,
        source_text: str,
        term_matches: list[TermMatch] | None = None,
        document_profile: DocumentTranslationProfile | None = None,
        segment_context: SegmentTranslationContext | None = None,
        page_context: PageTranslationContext | None = None,
        learned_examples: list[dict[str, str]] | None = None,
    ) -> ChatApiResult:
        return _call_chat_api(
            ChatApiConfig(
                base_url=self.settings.translation_api_base_url,
                api_key=self.settings.translation_api_key,
                model=self.settings.translation_model,
                temperature=self.settings.translation_temperature,
            ),
            _build_translation_messages(source_text, term_matches or [], document_profile, segment_context, page_context, learned_examples),
            timeout=45,
        )


def has_real_api_key(settings: AppSettings) -> bool:
    return _has_real_api_key_value(settings.translation_api_key)


def has_deep_translation_api_key(settings: AppSettings) -> bool:
    return _has_real_api_key_value(settings.deep_translation_api_key) and bool(settings.deep_translation_model.strip())


def _has_real_api_key_value(api_key: str) -> bool:
    key = api_key.strip()
    return bool(key and key not in {"your-api-key-here", "your-ark-api-key-here"})


def test_translation_api(settings: AppSettings) -> str:
    if not has_real_api_key(settings):
        raise TranslationServiceError("API Key 未配置，当前会使用模拟翻译。")
    return HttpTranslationClient(settings).translate("Translate this short sentence into Chinese: API test.").content


def test_deep_translation_api(settings: AppSettings) -> str:
    if not has_deep_translation_api_key(settings):
        raise TranslationServiceError("深度校对 API Key 或模型未配置。")
    return _call_chat_api(
        ChatApiConfig(
            base_url=settings.deep_translation_api_base_url,
            api_key=settings.deep_translation_api_key,
            model=settings.deep_translation_model,
            temperature=0,
        ),
        [
            {"role": "system", "content": "只回复 OK。"},
            {"role": "user", "content": "ping"},
        ],
        timeout=DEEP_TRANSLATION_API_TEST_TIMEOUT_SECONDS,
        max_tokens=DEEP_TRANSLATION_API_TEST_MAX_TOKENS,
    ).content


def deep_translate_segment_candidate(db_path: str | Path, settings: AppSettings, segment_id: int) -> str:
    if not has_deep_translation_api_key(settings):
        raise TranslationServiceError("深度校对 API Key 或模型未配置。")

    with connect(db_path) as conn:
        row = conn.execute(
            """
            SELECT *
            FROM segments
            WHERE id = ?
            """,
            (segment_id,),
        ).fetchone()
        if row is None:
            raise TranslationServiceError(f"Segment {segment_id} not found")
        document_profile = _get_document_translation_profile(conn, row["document_id"])
        term_matches = find_term_matches(conn, row["source_text"], domain=document_profile.domain)
        all_rows = _load_document_segment_rows(conn, row["document_id"])
        segment_context = _build_segment_context(all_rows, row["id"])
        page_context = _get_or_build_page_translation_context(conn, settings, document_profile, row["page_id"])
        learned_examples = _find_relevant_translation_examples(
            conn,
            row["source_text"],
            domain=document_profile.domain,
            document_type=document_profile.document_type,
        )
        current_translation = ((row["edited_text"] or "").strip() or (row["translated_text"] or "").strip())

    started = time.perf_counter()
    try:
        api_result = _call_deep_translation_api(
            settings,
            _build_deep_translation_messages(
                source_text=row["source_text"],
                current_translation=current_translation,
                notes=row["notes"] or "",
                term_matches=term_matches,
                document_profile=document_profile,
                segment_context=segment_context,
                page_context=page_context,
                learned_examples=learned_examples,
            ),
        )
        candidate = api_result.content
        if not candidate.strip():
            raise TranslationServiceError("深度校对返回空结果。")
        _review_status, notes = _validate_translation_quality(
            row["source_text"],
            candidate,
            term_matches,
            row["review_status"],
            row["notes"],
        )
        with connect(db_path) as conn:
            _insert_ai_run(
                conn,
                document_id=row["document_id"],
                provider="doubao-ark",
                model=settings.deep_translation_model,
                task_type="deep_translate_review_segment",
                input_summary=row["source_text"][:300],
                output_summary=candidate[:300],
                latency_ms=int((time.perf_counter() - started) * 1000),
                status="success",
                error=None,
                token_usage=api_result.token_usage,
            )
            if notes != row["notes"]:
                conn.execute(
                    """
                    UPDATE segments
                    SET notes = ?, updated_at = CURRENT_TIMESTAMP
                    WHERE id = ?
                    """,
                    (notes, segment_id),
                )
            conn.commit()
        return candidate.strip()
    except Exception as exc:
        with connect(db_path) as conn:
            _insert_ai_run(
                conn,
                document_id=row["document_id"],
                provider="doubao-ark",
                model=settings.deep_translation_model,
                task_type="deep_translate_review_segment",
                input_summary=row["source_text"][:300],
                output_summary="",
                latency_ms=int((time.perf_counter() - started) * 1000),
                status="failed",
                error=str(exc),
            )
            conn.commit()
        if isinstance(exc, TranslationServiceError):
            raise
        raise TranslationServiceError(str(exc)) from exc


def generate_page_translation_contexts_for_document(
    db_path: str | Path,
    settings: AppSettings,
    document_id: int,
    cancel_check: Callable[[], None] | None = None,
) -> None:
    with connect(db_path) as conn:
        document_profile = _get_document_translation_profile(conn, document_id)
        pages = _load_pages_for_context(conn, document_id)

    if not pages:
        return

    for page in pages:
        if cancel_check:
            cancel_check()
        source_lines = _page_source_lines(page["segments"])
        if not source_lines:
            continue
        try:
            context = _generate_page_translation_context(settings, document_profile, page["page_index"], source_lines)
        except Exception:
            context = _fallback_page_translation_context(document_profile, source_lines)
        if not context.strip():
            continue
        if cancel_check:
            cancel_check()
        with connect(db_path) as conn:
            conn.execute(
                """
                UPDATE pages
                SET translation_context = ?
                WHERE id = ?
                """,
                (context.strip(), page["id"]),
            )
            conn.commit()


def translate_segments_for_document(
    db_path: str | Path,
    settings: AppSettings,
    document_id: int,
    segment_ids: Sequence[int] | None = None,
    cancel_check: Callable[[], None] | None = None,
) -> None:
    if cancel_check:
        cancel_check()
    api_groups: dict[tuple[str, tuple[Any, ...]], list[dict[str, Any]]] = {}
    target_segment_ids = {int(segment_id) for segment_id in segment_ids} if segment_ids is not None else None

    with connect(db_path) as conn:
        document_profile = _get_document_translation_profile(conn, document_id)
        all_rows = _load_document_segment_rows(conn, document_id)
        rows = [
            row
            for row in all_rows
            if row["translation_status"] == "pending" and (target_segment_ids is None or row["id"] in target_segment_ids)
        ]

        for row in rows:
            if cancel_check:
                cancel_check()
            if is_ignored_ocr_text(row["source_text"]):
                continue
            if _is_numeric_or_code_only_text(row["source_text"]):
                conn.execute(
                    """
                    UPDATE segments
                    SET translated_text = ?,
                        translation_status = 'numeric_bypassed',
                        review_status = 'approved',
                        updated_at = CURRENT_TIMESTAMP
                    WHERE id = ?
                    """,
                    (row["source_text"], row["id"]),
                )
                continue
            term_matches = find_term_matches(conn, row["source_text"], domain=document_profile.domain)
            segment_context = _build_segment_context(all_rows, row["id"])
            memory = _find_translation_memory(
                conn,
                row["source_text"],
                domain=document_profile.domain,
                document_type=document_profile.document_type,
                term_matches=term_matches,
            )
            if memory:
                review_status, notes = _validate_translation_quality(
                    row["source_text"],
                    memory["target_text"],
                    term_matches,
                    "approved",
                    row["notes"],
                )
                conn.execute(
                    """
                    UPDATE segments
                    SET translated_text = ?,
                        translation_status = 'memory_reused',
                        review_status = ?,
                        notes = ?,
                        updated_at = CURRENT_TIMESTAMP
                    WHERE id = ?
                    """,
                    (memory["target_text"], review_status, notes, row["id"]),
                )
                conn.execute(
                    """
                    UPDATE translation_memory
                    SET usage_count = usage_count + 1, updated_at = CURRENT_TIMESTAMP
                    WHERE id = ?
                    """,
                    (memory["id"],),
                )
            else:
                row_data = _row_to_dict(row)
                row_data["term_matches"] = term_matches
                row_data["document_profile"] = document_profile
                row_data["segment_context"] = segment_context
                row_data["page_context"] = _page_context_from_segment_row(row)
                row_data["learned_examples"] = _find_relevant_translation_examples(
                    conn,
                    row["source_text"],
                    domain=document_profile.domain,
                    document_type=document_profile.document_type,
                )
                group_key = (row["source_text"], _segment_context_key(segment_context), _page_context_key(row_data["page_context"]))
                api_groups.setdefault(group_key, []).append(row_data)
        conn.commit()

    if cancel_check:
        cancel_check()
    if not api_groups:
        return

    api_rows = [group[0] for group in api_groups.values()]
    duplicate_groups = {group[0]["id"]: group[1:] for group in api_groups.values() if len(group) > 1}
    clients = _get_translation_clients(settings)

    for row in api_rows:
        if cancel_check:
            cancel_check()
        row["translation_provider"] = _choose_translation_provider(row, row.get("term_matches") or [], settings)
        row["translation_client"] = clients.get(row["translation_provider"], clients["openai-compatible"])
        row["translation_provider"] = row["translation_client"].provider
        row["translation_model"] = row["translation_client"].model

    if cancel_check:
        cancel_check()
    if all(row["translation_client"].provider == "mock" for row in api_rows):
        for row in api_rows:
            if cancel_check:
                cancel_check()
            result = _translate_row(row["translation_client"], row)
            _store_translation_result(db_path, settings, document_id, row, result)
            _store_duplicate_translation_results(db_path, duplicate_groups.get(row["id"], []), result)
        return

    for start in range(0, len(api_rows), TRANSLATION_CONCURRENCY):
        if cancel_check:
            cancel_check()
        batch = api_rows[start : start + TRANSLATION_CONCURRENCY]
        with ThreadPoolExecutor(max_workers=TRANSLATION_CONCURRENCY) as executor:
            futures = {executor.submit(_translate_row, row["translation_client"], row): row for row in batch}
            for future in as_completed(futures):
                row = futures[future]
                try:
                    result = future.result()
                except Exception as exc:
                    result = _failed_result(row, exc, latency_ms=0)
                _store_translation_result(db_path, settings, document_id, row, result)
                _store_duplicate_translation_results(db_path, duplicate_groups.get(row["id"], []), result)
        if cancel_check:
            cancel_check()


def _translate_row(client: MockTranslationClient | HttpTranslationClient, row: dict[str, Any]) -> dict[str, Any]:
    started = time.perf_counter()
    try:
        term_matches = row.get("term_matches") or []
        api_result = _translate_text_with_optional_chunks(client, row, term_matches)
        translated = api_result.content
        latency_ms = int((time.perf_counter() - started) * 1000)
        status = "mock_translated" if client.provider == "mock" else "translated"
        review_status = "needs_review" if client.provider == "mock" else row["review_status"]
        notes = row["notes"]
        translated, notes = _apply_uncertain_abbreviation_preservation(row["source_text"], translated, term_matches, notes)
        if client.provider == "mock":
            notes = _append_note(notes, "当前译文由模拟翻译生成，请人工确认。")
        review_status, notes = _validate_translation_quality(
            row["source_text"],
            translated,
            term_matches,
            review_status,
            notes,
        )
        if not translated.strip():
            translated = "[空译文，请人工补充]"
            status = "failed"
            review_status = "needs_review"
            notes = _append_note(notes, "翻译结果为空，请人工编辑。")
        return {
            "ok": True,
            "translated_text": translated,
            "translation_status": status,
            "review_status": review_status,
            "notes": notes,
            "latency_ms": latency_ms,
            "error": None,
            "token_usage": api_result.token_usage,
            "provider": client.provider,
            "model": client.model,
        }
    except Exception as exc:
        latency_ms = int((time.perf_counter() - started) * 1000)
        if client.provider == "mock":
            raise
        return _failed_result(row, exc, latency_ms)


def _translate_text_with_optional_chunks(
    client: MockTranslationClient | HttpTranslationClient,
    row: dict[str, Any],
    term_matches: list[TermMatch],
) -> ChatApiResult:
    chunks = _split_text_for_translation_chunks(row["source_text"])
    if len(chunks) <= 1:
        return client.translate(
            row["source_text"],
            term_matches,
            row.get("document_profile"),
            row.get("segment_context"),
            row.get("page_context"),
            row.get("learned_examples"),
        )

    results: list[ChatApiResult] = []
    for index, chunk in enumerate(chunks, 1):
        try:
            results.append(
                client.translate(
                    chunk,
                    term_matches,
                    row.get("document_profile"),
                    row.get("segment_context"),
                    row.get("page_context"),
                    row.get("learned_examples"),
                )
            )
        except Exception as exc:
            raise TranslationServiceError(f"长段分块翻译失败（第 {index}/{len(chunks)} 块）：{exc}") from exc
    return ChatApiResult(
        content="\n\n".join(result.content.strip() for result in results if result.content.strip()),
        token_usage=_merge_token_usage(result.token_usage for result in results),
    )


def _split_text_for_translation_chunks(text: str, max_chars: int = TRANSLATION_CHUNK_CHAR_LIMIT) -> list[str]:
    text = (text or "").strip()
    if not text:
        return []
    if len(text) <= max_chars:
        paragraphs = [paragraph.strip() for paragraph in re.split(r"\n\s*\n", text) if paragraph.strip()]
        if len(paragraphs) <= 1:
            return [text]
        return paragraphs

    chunks: list[str] = []
    current: list[str] = []
    current_length = 0
    for paragraph in _paragraph_chunks(text, max_chars):
        separator_length = 2 if current else 0
        if current and current_length + separator_length + len(paragraph) > max_chars:
            chunks.append("\n\n".join(current))
            current = [paragraph]
            current_length = len(paragraph)
        else:
            current.append(paragraph)
            current_length += separator_length + len(paragraph)
    if current:
        chunks.append("\n\n".join(current))
    return chunks or [text]


def _paragraph_chunks(text: str, max_chars: int) -> list[str]:
    paragraphs = [paragraph.strip() for paragraph in re.split(r"\n\s*\n", text) if paragraph.strip()]
    result: list[str] = []
    for paragraph in paragraphs or [text.strip()]:
        if len(paragraph) <= max_chars:
            result.append(paragraph)
        else:
            result.extend(_split_oversized_paragraph(paragraph, max_chars))
    return result


def _split_oversized_paragraph(paragraph: str, max_chars: int) -> list[str]:
    lines = [line.strip() for line in paragraph.splitlines() if line.strip()]
    if len(lines) > 1:
        return _pack_translation_units(lines, max_chars, separator="\n")
    return _split_long_text_window(paragraph.strip(), max_chars)


def _pack_translation_units(units: list[str], max_chars: int, *, separator: str) -> list[str]:
    chunks: list[str] = []
    current: list[str] = []
    current_length = 0
    for unit in units:
        if len(unit) > max_chars:
            if current:
                chunks.append(separator.join(current))
                current = []
                current_length = 0
            chunks.extend(_split_long_text_window(unit, max_chars))
            continue
        separator_length = len(separator) if current else 0
        if current and current_length + separator_length + len(unit) > max_chars:
            chunks.append(separator.join(current))
            current = [unit]
            current_length = len(unit)
        else:
            current.append(unit)
            current_length += separator_length + len(unit)
    if current:
        chunks.append(separator.join(current))
    return chunks


def _split_long_text_window(text: str, max_chars: int) -> list[str]:
    chunks: list[str] = []
    remaining = text.strip()
    while len(remaining) > max_chars:
        split_at = max(remaining.rfind(" ", 0, max_chars + 1), remaining.rfind("，", 0, max_chars + 1), remaining.rfind("。", 0, max_chars + 1), remaining.rfind(";", 0, max_chars + 1), remaining.rfind(".", 0, max_chars + 1))
        if split_at < max_chars // 2:
            split_at = max_chars
        chunks.append(remaining[:split_at].strip())
        remaining = remaining[split_at:].strip()
    if remaining:
        chunks.append(remaining)
    return chunks


def _merge_token_usage(usages: Sequence[dict[str, Any]]) -> dict[str, Any]:
    merged: dict[str, Any] = {}
    for usage in usages:
        for key, value in (usage or {}).items():
            if isinstance(value, (int, float)):
                merged[key] = merged.get(key, 0) + value
            elif key not in merged:
                merged[key] = value
    return merged


def _failed_result(row: dict[str, Any], exc: Exception, latency_ms: int) -> dict[str, Any]:
    return {
        "ok": False,
        "translated_text": None,
        "translation_status": "api_failed",
        "review_status": "needs_review",
        "notes": _append_note(row["notes"], f"真实翻译 API 调用失败，请检查设置：{exc}"),
        "latency_ms": latency_ms,
        "error": str(exc),
        "token_usage": {},
        "provider": row.get("translation_provider", "openai-compatible"),
        "model": row.get("translation_model", ""),
    }


def _store_translation_result(
    db_path: str | Path,
    settings: AppSettings,
    document_id: int,
    row: dict[str, Any],
    result: dict[str, Any],
) -> None:
    with connect(db_path) as conn:
        _update_segment_translation(conn, row["id"], result)
        if result["translation_status"] != "mock_translated":
            _insert_ai_run(
                conn,
                document_id=document_id,
                provider=result.get("provider") or row.get("translation_provider") or "openai-compatible",
                model=result.get("model") or row.get("translation_model") or settings.translation_model,
                task_type="translate_segment",
                input_summary=row["source_text"][:300],
                output_summary=(result["translated_text"] or "")[:300],
                latency_ms=result["latency_ms"],
                status="success" if result["ok"] else "failed",
                error=result["error"],
                token_usage=result.get("token_usage") or {},
            )
        conn.commit()


def _store_duplicate_translation_results(
    db_path: str | Path,
    rows: list[dict[str, Any]],
    result: dict[str, Any],
) -> None:
    if not rows:
        return
    with connect(db_path) as conn:
        for row in rows:
            _update_segment_translation(conn, row["id"], _duplicate_result_for_row(row, result))
        conn.commit()


def _apply_uncertain_abbreviation_preservation(
    source_text: str,
    translated: str,
    term_matches: list[TermMatch],
    notes: str | None,
) -> tuple[str, str | None]:
    unknown = _unknown_abbreviations(source_text, term_matches)
    if not unknown or len(source_text.strip()) > 40:
        return translated, notes
    if all(re.search(rf"(?<![A-Za-z0-9]){re.escape(token)}(?![A-Za-z0-9])", translated or "") for token in unknown):
        return translated, notes
    notes = _append_note(notes, "发现未确认缩写且译文未完整保留，已保留原文等待人工确认。")
    return source_text, notes


def _duplicate_result_for_row(row: dict[str, Any], result: dict[str, Any]) -> dict[str, Any]:
    duplicate_result = dict(result)
    if not result["ok"]:
        duplicate_result["notes"] = _append_note(row["notes"], result["error"] or "真实翻译 API 调用失败。")
        return duplicate_result

    review_status = "needs_review" if result["translation_status"] == "mock_translated" else row["review_status"]
    notes = row["notes"]
    if result["translation_status"] == "mock_translated":
        notes = _append_note(notes, "当前译文由模拟翻译生成，请人工确认。")
    review_status, notes = _validate_translation_quality(
        row["source_text"],
        result["translated_text"] or "",
        row.get("term_matches") or [],
        review_status,
        notes,
    )
    duplicate_result["review_status"] = review_status
    duplicate_result["notes"] = notes
    if result["translation_status"] != "mock_translated":
        duplicate_result["translation_status"] = "api_reused"
    return duplicate_result


def _update_segment_translation(conn, segment_id: int, result: dict[str, Any]) -> None:
    conn.execute(
        """
        UPDATE segments
        SET translated_text = ?,
            translation_status = ?,
            review_status = ?,
            notes = ?,
            updated_at = CURRENT_TIMESTAMP
        WHERE id = ?
        """,
        (
            result["translated_text"],
            result["translation_status"],
            result["review_status"],
            result["notes"],
            segment_id,
        ),
    )


def _get_translation_clients(settings: AppSettings) -> dict[str, MockTranslationClient | HttpTranslationClient]:
    primary_client: MockTranslationClient | HttpTranslationClient
    if has_real_api_key(settings):
        primary_client = HttpTranslationClient(settings)
    else:
        primary_client = MockTranslationClient()
    return {"openai-compatible": primary_client}


def _choose_translation_provider(row: dict[str, Any], term_matches: list[TermMatch], settings: AppSettings) -> str:
    return "openai-compatible"


def _is_apparel_sensitive_row(row: dict[str, Any]) -> bool:
    profile = row.get("document_profile")
    source_text = row.get("source_text") or ""
    return bool(
        isinstance(profile, DocumentTranslationProfile)
        and profile.domain == "apparel"
        and (_contains_apparel_sensitive_abbreviation(source_text) or _contains_apparel_process_signal(source_text))
    )


def _contains_apparel_sensitive_abbreviation(source_text: str) -> bool:
    return bool(_APPAREL_SENSITIVE_ABBREVIATION_RE.search(source_text or ""))


def _contains_apparel_process_signal(source_text: str) -> bool:
    text = source_text or ""
    if not text.strip():
        return False
    has_operation = bool(_APPAREL_PROCESS_OPERATION_RE.search(text))
    has_material = bool(_APPAREL_PROCESS_MATERIAL_RE.search(text))
    has_location = bool(_APPAREL_PROCESS_LOCATION_RE.search(text))
    has_fraction = bool(_FRACTIONAL_INCH_RE.search(text))
    has_symbol = bool(_APPAREL_PROCESS_SYMBOL_RE.search(text))
    if has_operation:
        return True
    return sum([has_material, has_location, has_fraction, has_symbol]) >= 2


def _is_apparel_process_fragment(source_text: str, document_profile: DocumentTranslationProfile | None) -> bool:
    return bool(document_profile and document_profile.domain == "apparel" and _contains_apparel_process_signal(source_text))


def _load_document_segment_rows(conn, document_id: int):
    return conn.execute(
        """
        SELECT segments.*, pages.page_index, pages.translation_context AS page_translation_context
        FROM segments
        JOIN pages ON pages.id = segments.page_id
        WHERE segments.document_id = ?
          AND COALESCE(segments.is_active, 1) = 1
          AND COALESCE(segments.export_enabled, 1) = 1
        ORDER BY pages.page_index, segments.segment_index
        """,
        (document_id,),
    ).fetchall()


def _load_pages_for_context(conn, document_id: int) -> list[dict[str, Any]]:
    rows = conn.execute(
        """
        SELECT p.id AS page_id,
               p.page_index,
               s.segment_index,
               s.source_text,
               s.layout_kind,
               s.layout_group_key,
               s.layout_row,
               s.layout_column
        FROM pages p
        LEFT JOIN segments s
          ON s.page_id = p.id
         AND COALESCE(s.is_active, 1) = 1
         AND COALESCE(s.export_enabled, 1) = 1
        WHERE p.document_id = ? AND p.status != 'skipped'
        ORDER BY p.page_index, s.segment_index
        """,
        (document_id,),
    ).fetchall()
    pages: dict[int, dict[str, Any]] = {}
    for row in rows:
        page = pages.setdefault(
            row["page_id"],
            {"id": row["page_id"], "page_index": row["page_index"], "segments": []},
        )
        if row["source_text"] is not None:
            prefix = _layout_context_prefix(row)
            page["segments"].append(f"{prefix}{row['source_text']}" if prefix else row["source_text"])
    return list(pages.values())


def _build_segment_context(rows, current_segment_id: int, window: int = 2) -> SegmentTranslationContext | None:
    current_index = next((index for index, row in enumerate(rows) if row["id"] == current_segment_id), None)
    if current_index is None:
        return None

    previous = _collect_context_texts(reversed(rows[:current_index]), window)
    previous.reverse()
    next_texts = _collect_context_texts(rows[current_index + 1 :], window)
    current = rows[current_index]
    row_context, column_context = _collect_layout_contexts(rows, current_index)
    return SegmentTranslationContext(
        page_index=current["page_index"],
        segment_index=current["segment_index"],
        previous=tuple(previous),
        next=tuple(next_texts),
        layout_kind=current["layout_kind"] or "line",
        layout_group_key=current["layout_group_key"],
        layout_row=current["layout_row"],
        layout_column=current["layout_column"],
        row_context=tuple(row_context),
        column_context=tuple(column_context),
    )


def _collect_layout_contexts(rows, current_index: int, limit: int = 4) -> tuple[list[str], list[str]]:
    current = rows[current_index]
    layout_kind = current["layout_kind"] or "line"
    if layout_kind not in {"table_cell", "excel_cell"} or not current["layout_group_key"]:
        return [], []
    row_context: list[str] = []
    column_context: list[str] = []
    for row in rows:
        if row["id"] == current["id"] or row["layout_group_key"] != current["layout_group_key"]:
            continue
        text = _trim_context_text(row["source_text"])
        if not text or is_ignored_ocr_text(text):
            continue
        if row["layout_row"] == current["layout_row"] and len(row_context) < limit:
            row_context.append(text)
        if row["layout_column"] == current["layout_column"] and len(column_context) < limit:
            column_context.append(text)
    return row_context, column_context


def _collect_context_texts(rows, limit: int) -> list[str]:
    texts: list[str] = []
    for row in rows:
        text = _trim_context_text(row["source_text"])
        if not text or is_ignored_ocr_text(text):
            continue
        texts.append(text)
        if len(texts) >= limit:
            break
    return texts


def _trim_context_text(text: str) -> str:
    normalized = " ".join((text or "").split())
    if len(normalized) <= _CONTEXT_TEXT_LIMIT:
        return normalized
    return normalized[: _CONTEXT_TEXT_LIMIT - 1].rstrip() + "…"


def _segment_context_key(segment_context: SegmentTranslationContext | None) -> tuple[Any, ...]:
    if not segment_context:
        return ()
    return (
        segment_context.previous,
        segment_context.next,
        segment_context.layout_kind,
        segment_context.row_context,
        segment_context.column_context,
    )


def _page_context_from_segment_row(row) -> PageTranslationContext | None:
    summary = (row["page_translation_context"] or "").strip()
    if not summary:
        return None
    return PageTranslationContext(page_id=row["page_id"], page_index=row["page_index"], summary=summary)


def _page_context_key(page_context: PageTranslationContext | None) -> tuple[Any, ...]:
    if not page_context:
        return ()
    return (page_context.page_id, page_context.summary)


def _get_page_translation_context(conn, page_id: int) -> PageTranslationContext | None:
    row = conn.execute(
        """
        SELECT id, page_index, translation_context
        FROM pages
        WHERE id = ?
        """,
        (page_id,),
    ).fetchone()
    return _page_context_from_page_row(row)


def _get_or_build_page_translation_context(
    conn,
    settings: AppSettings,
    document_profile: DocumentTranslationProfile,
    page_id: int,
) -> PageTranslationContext | None:
    row = conn.execute(
        """
        SELECT id, page_index, translation_context
        FROM pages
        WHERE id = ?
        """,
        (page_id,),
    ).fetchone()
    page_context = _page_context_from_page_row(row)
    if page_context:
        return page_context
    if row is None:
        return None
    source_rows = conn.execute(
        """
        SELECT source_text, layout_kind, layout_group_key, layout_row, layout_column
        FROM segments
        WHERE page_id = ?
          AND COALESCE(is_active, 1) = 1
          AND COALESCE(export_enabled, 1) = 1
        ORDER BY segment_index
        """,
        (page_id,),
    ).fetchall()
    source_lines = _page_source_lines([
        f"{_layout_context_prefix(source_row)}{source_row['source_text']}" if _layout_context_prefix(source_row) else source_row["source_text"]
        for source_row in source_rows
    ])
    if not source_lines:
        return None
    try:
        summary = _generate_page_translation_context(settings, document_profile, row["page_index"], source_lines)
    except Exception:
        summary = _fallback_page_translation_context(document_profile, source_lines)
    summary = summary.strip()
    if not summary:
        return None
    conn.execute(
        """
        UPDATE pages
        SET translation_context = ?
        WHERE id = ?
        """,
        (summary, page_id),
    )
    conn.commit()
    return PageTranslationContext(page_id=row["id"], page_index=row["page_index"], summary=summary)


def _page_context_from_page_row(row) -> PageTranslationContext | None:
    if row is None or not (row["translation_context"] or "").strip():
        return None
    return PageTranslationContext(
        page_id=row["id"],
        page_index=row["page_index"],
        summary=row["translation_context"].strip(),
    )


def _layout_context_prefix(row) -> str:
    layout_kind = row["layout_kind"] if "layout_kind" in row.keys() else None
    if layout_kind not in {"table_cell", "excel_cell"}:
        return ""
    row_index = row["layout_row"] if "layout_row" in row.keys() else None
    column_index = row["layout_column"] if "layout_column" in row.keys() else None
    if row_index is None or column_index is None:
        return "[table] "
    return f"[table r{row_index + 1} c{column_index + 1}] "


def _page_source_lines(source_texts: list[str]) -> list[str]:
    lines: list[str] = []
    for source_text in source_texts:
        text = _trim_page_context_source_text(source_text)
        if not text or is_ignored_ocr_text(text):
            continue
        lines.append(text)
        if len(lines) >= _PAGE_CONTEXT_SEGMENT_LIMIT:
            break
    return lines


def _trim_page_context_source_text(text: str) -> str:
    normalized = " ".join((text or "").split())
    if len(normalized) <= _PAGE_CONTEXT_TEXT_LIMIT:
        return normalized
    return normalized[: _PAGE_CONTEXT_TEXT_LIMIT - 1].rstrip() + "…"


def _generate_page_translation_context(
    settings: AppSettings,
    document_profile: DocumentTranslationProfile,
    page_index: int,
    source_lines: list[str],
) -> str:
    if not has_real_api_key(settings):
        return _fallback_page_translation_context(document_profile, source_lines)
    result = _call_chat_api(
        ChatApiConfig(
            base_url=settings.translation_api_base_url,
            api_key=settings.translation_api_key,
            model=settings.translation_model,
            temperature=0.1,
        ),
        _build_page_context_messages(document_profile, page_index, source_lines),
        timeout=45,
        max_tokens=512,
    )
    return result.content.strip() or _fallback_page_translation_context(document_profile, source_lines)


def _build_page_context_messages(
    document_profile: DocumentTranslationProfile,
    page_index: int,
    source_lines: list[str],
) -> list[dict[str, str]]:
    numbered_lines = "\n".join(f"{index}. {text}" for index, text in enumerate(source_lines, start=1))
    system_prompt = (
        "你是服装/纺织外贸业务员和工艺单翻译顾问。"
        "下面是一页 PDF 中提取出的英文片段，顺序大致按页面阅读顺序排列。"
        "请不要逐条翻译，而是提炼本页用于后续翻译的上下文大纲。"
        "只能根据页面原文片段推断；不确定就写待人工确认，不要编造未出现的款式、材料或工艺。"
        "如果出现 CF、CB、HPS、SS 等服装缩写，优先按服装结构解释，并标出禁用误译。"
        "输出简洁中文，控制在 300-500 字。"
    )
    user_prompt = "\n".join(
        [
            "文档翻译场景：",
            f"- domain: {document_profile.domain}",
            f"- document_type: {document_profile.document_type}",
            f"- 说明：{document_profile.profile_note}",
            "",
            f"目标页：第 {page_index + 1} 页",
            "页面原文片段：",
            numbered_lines,
            "",
            "请输出：本页业务场景、主要内容、高频术语/建议译法、缩写判断、高风险误译提醒、翻译风格建议。",
        ]
    )
    return [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}]


def _fallback_page_translation_context(document_profile: DocumentTranslationProfile, source_lines: list[str]) -> str:
    hints = [
        f"本页按文档场景处理：{document_profile.profile_note}",
        "短标签和缩写需结合页面内其它片段判断，不要按孤立单词机械直译。",
    ]
    joined = "\n".join(source_lines)
    if document_profile.domain == "apparel":
        hints.append("服装/纺织语境中，CF 优先为 Center Front/前中，不得译为碳纤维，除非明确讨论材料。")
        hints.append("CB=Center Back/后中；HPS=High Point Shoulder/肩高点；SS=Side Seam/侧缝。")
        if re.search(r"\bInterior\b", joined, re.IGNORECASE):
            hints.append("Interior 在服装结构页中通常按内侧/内里理解。")
        if re.search(r"\bLining\b", joined, re.IGNORECASE):
            hints.append("Lining 通常按里布/内衬理解。")
        if re.search(r"\bPocket\b", joined, re.IGNORECASE):
            hints.append("Pocket 通常按口袋理解。")
    return "\n".join(hints)


def _get_document_translation_profile(conn, document_id: int) -> DocumentTranslationProfile:
    row = conn.execute(
        """
        SELECT domain, document_type, profile_note
        FROM documents
        WHERE id = ?
        """,
        (document_id,),
    ).fetchone()
    if row is None:
        return DocumentTranslationProfile(DEFAULT_DOCUMENT_DOMAIN, DEFAULT_DOCUMENT_TYPE, DEFAULT_PROFILE_NOTE)
    return DocumentTranslationProfile(
        domain=row["domain"] or DEFAULT_DOCUMENT_DOMAIN,
        document_type=row["document_type"] or DEFAULT_DOCUMENT_TYPE,
        profile_note=row["profile_note"] or DEFAULT_PROFILE_NOTE,
    )


def _find_translation_memory(
    conn,
    source_text: str,
    domain: str | None = None,
    document_type: str | None = None,
    term_matches: list[TermMatch] | None = None,
):
    rows = conn.execute(
        """
        SELECT id, target_text
        FROM translation_memory
        WHERE source_text = ? AND approved = 1
          AND (COALESCE(domain, '') = '' OR COALESCE(domain, '') = COALESCE(?, ''))
        ORDER BY
            CASE
                WHEN COALESCE(domain, '') = COALESCE(?, '')
                 AND COALESCE(document_type, '') = COALESCE(?, '') THEN 0
                WHEN COALESCE(domain, '') = COALESCE(?, '') THEN 1
                WHEN COALESCE(domain, '') = '' AND COALESCE(document_type, '') = '' THEN 2
                ELSE 3
            END,
            usage_count DESC,
            updated_at DESC
        LIMIT 10
        """,
        (source_text, domain, domain, document_type, domain),
    ).fetchall()
    for row in rows:
        if not _translation_conflicts_with_terms(row["target_text"], term_matches or []):
            return row
    return None


def _find_relevant_translation_examples(
    conn,
    source_text: str,
    domain: str | None = None,
    document_type: str | None = None,
    limit: int = 2,
) -> list[dict[str, str]]:
    return find_similar_translation_examples(
        conn,
        source_text,
        domain=domain,
        document_type=document_type,
        limit=limit,
    )


def _informative_tokens(text: str) -> set[str]:
    stopwords = {"the", "and", "for", "of", "to", "in", "on", "with", "a", "an", "use", "using"}
    tokens: set[str] = set()
    for match in re.finditer(r"[A-Za-z][A-Za-z0-9_+./-]*", text):
        token = match.group(0).strip(".,;:()[]{}").lower()
        if not token or token in stopwords:
            continue
        if len(token) < 3 and not match.group(0).isupper():
            continue
        tokens.add(token)
    return tokens


def _split_term_matches(term_matches: list[TermMatch]) -> tuple[list[TermMatch], list[TermMatch]]:
    certain_terms = [term for term in term_matches if not term.is_uncertain]
    uncertain_terms = [term for term in term_matches if term.is_uncertain]
    return certain_terms, uncertain_terms


def _uncertainty_prompt_instruction() -> str:
    return (
        "遇到未确认候选术语、无法从上下文判断的缩写、工厂代码或歧义内容时，禁止自行脑补含义；"
        "应保留原缩写。如果整段含义依赖该缩写且无法可靠翻译，可以保留整段原文作为译文，等待人工确认。"
    )


def _term_match_user_lines(term_matches: list[TermMatch]) -> list[str]:
    certain_terms, uncertain_terms = _split_term_matches(term_matches)
    lines: list[str] = []
    if certain_terms:
        lines.append("已确认术语表：")
        for term in certain_terms:
            line = f"- {term.source_term} -> {term.target_term}"
            if term.forbidden_terms:
                line += f"；禁用译法：{', '.join(term.forbidden_terms)}"
            if term.note:
                line += f"；备注：{term.note}"
            lines.append(line)
        lines.append("")
    if uncertain_terms:
        lines.append("未确认候选术语/存疑缩写：")
        for term in uncertain_terms:
            line = f"- {term.source_term} -> {term.target_term or '含义待确认'}（候选，仅供参考）"
            if term.note:
                line += f"；备注：{term.note}"
            lines.append(line)
        lines.append("这些候选译法不是最终规则；如上下文无法确认，请保留原缩写或原文片段，不要猜测扩写。")
        lines.append("")
    return lines


def _build_translation_messages(
    source_text: str,
    term_matches: list[TermMatch],
    document_profile: DocumentTranslationProfile | None = None,
    segment_context: SegmentTranslationContext | None = None,
    page_context: PageTranslationContext | None = None,
    learned_examples: list[dict[str, str]] | None = None,
) -> list[dict[str, str]]:
    system_prompt = (
        "你是服装/纺织外贸业务员和工艺单翻译员，专门翻译工艺单、尺寸表、装箱单中的英文短标签、部位名、规格说明、辅料、颜色和缩写。"
        "这些原文常常不是完整句子；你的任务不是普通直译，也不是按孤立单词机械翻译，而是先在内部判断其服装行业语境，再给出可直接回填的简体中文译文。"
        "必须结合文档场景、页面上下文大纲、术语表、相邻片段和人工确认案例判断含义；对短标签、部位名、辅料名称、颜色/材质组合要优先按服装工艺单语境翻译。"
        "首要目标是高准确率，其次是自然、清楚、可读；润色不得改变原意，不得遗漏技术细节。"
        "所有数字、型号、单位、代码、标准号、品牌名必须原样保留。"
        f"{_uncertainty_prompt_instruction()}"
        "只输出最终译文，不要解释，不要加引号。"
    )
    if document_profile:
        system_prompt += _document_profile_instruction(document_profile)
    certain_terms, uncertain_terms = _split_term_matches(term_matches)
    if certain_terms:
        system_prompt += (
            "如果原文中出现已确认术语表的 source_term，必须严格使用对应 target_term；"
            "如果 target_term 中用 /、／、|、｜、或 、 分隔多个译法，表示这些译法任选其一即可，不要求输出完整分隔串；"
            "不得自行改写已确认术语；不得使用 forbidden_terms 中列出的禁用译法。"
        )
    if uncertain_terms:
        system_prompt += "未确认候选术语只可作为参考，不能当作强制术语；无法确认时保留原缩写或原文片段。"
    user_parts = []
    if document_profile:
        user_parts.extend(_document_profile_user_lines(document_profile))
        user_parts.append("")
    user_parts.extend(_term_match_user_lines(term_matches))
    user_parts.extend(_page_context_user_lines(page_context))
    user_parts.extend(_segment_context_user_lines(segment_context))
    user_parts.extend(_learned_example_user_lines(learned_examples))
    user_parts.extend(_apparel_process_hint_user_lines(source_text, document_profile))
    user_parts.append("待翻译片段：")
    user_parts.append(source_text)
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": "\n".join(user_parts)},
    ]


def _document_profile_instruction(profile: DocumentTranslationProfile) -> str:
    if profile.domain == "apparel":
        return (
            f"文档场景：{profile.profile_note}"
            "翻译时必须优先按服装结构、部位、面辅料、工艺、版型、尺码和装箱语境理解短标签和缩写。"
            "服装文档里的 CF 默认表示 Center Front/前中，必须按前中理解，不得译为 Carbon Fiber/碳纤维，"
            "除非原文上下文明确、直接讨论复合材料或碳纤维材料。"
            "Interior、Front、Back、Panel、Pocket、Lining、Seam、HPS、CB、SS、尺码、缝线和工艺标签都属于服装语境，不是碳纤维语境。"
            "Interior CF 必须按内侧/内里 + 前中理解，译文必须包含前中，不得包含碳纤维。"
            "CB 表示 Center Back/后中；HPS 表示 High Point Shoulder/肩高点；SS 表示 Side Seam/侧缝。"
            "遇到服装工艺片段时，必须先在内部识别部位、主工艺、辅料/材料、尺寸/止口、内外侧/位置和固定方式，"
            "再按中文工艺单语序重组为自然译文，不要按英文词序逐词堆叠。"
            "@ 表示用于/位于某部位，W/ 表示 with，应按上下文自然表达为用/加/配/带，不保留 W/；+ 通常表示并列或附加工序，禁止机械保留为加号。"
            "在无术语表或人工记忆覆盖时，serge/overlock 优先译为锁边或拷边，coverstitch 译为绷缝，clear elastic 译为透明松紧带，upper back 译为后上片。"
            "工艺句优先整理为“部位采用尺寸+工艺，内嵌/配尺寸+辅料，位置以尺寸+止口+线迹固定”的表达；禁止输出“1/8 下”“上后背”等机械错译。"
        )
    return f"文档场景：{profile.profile_note}请根据该场景谨慎解释缩写和短标签。"


def _document_profile_user_lines(profile: DocumentTranslationProfile) -> list[str]:
    return [
        "文档翻译场景：",
        f"- domain: {profile.domain}",
        f"- document_type: {profile.document_type}",
        f"- 说明：{profile.profile_note}",
    ]


def _page_context_user_lines(page_context: PageTranslationContext | None) -> list[str]:
    if not page_context or not page_context.summary.strip():
        return []
    return [
        "页面翻译上下文大纲：",
        page_context.summary.strip(),
        "",
    ]


def _segment_context_user_lines(segment_context: SegmentTranslationContext | None) -> list[str]:
    if not segment_context:
        return []
    has_neighbors = bool(segment_context.previous or segment_context.next)
    has_layout_context = bool(segment_context.row_context or segment_context.column_context)
    if not has_neighbors and not has_layout_context and segment_context.layout_kind not in {"table_cell", "excel_cell", "text_box"}:
        return []

    lines: list[str] = []
    if segment_context.layout_kind in {"table_cell", "excel_cell"}:
        lines.append("当前原文是表格单元格。只翻译当前单元格内容；同行、同列内容仅用于理解字段含义、单位、色号或供应商关系，不要合并进译文。")
        if segment_context.layout_row is not None and segment_context.layout_column is not None:
            lines.append(f"表格位置：第 {segment_context.layout_row + 1} 行，第 {segment_context.layout_column + 1} 列。")
        if segment_context.row_context:
            lines.append("同一行其它单元格：")
            for text in segment_context.row_context:
                lines.append(f"- {text}")
        if segment_context.column_context:
            lines.append("同一列其它单元格/可能表头：")
            for text in segment_context.column_context:
                lines.append(f"- {text}")
        lines.append("")
    elif segment_context.layout_kind == "text_box":
        lines.append("当前原文是同一文本框/说明框合并后的片段，请按整体工艺说明翻译，不要逐词拆译。")
        lines.append("")

    if has_neighbors:
        lines.append("相邻原文片段，仅用于判断当前片段含义，不要翻译这些上下文：")
        for index, text in enumerate(segment_context.previous, start=1):
            lines.append(f"- 上文{index}：{text}")
        for index, text in enumerate(segment_context.next, start=1):
            lines.append(f"- 下文{index}：{text}")
        lines.append("")
    return lines


def _learned_example_user_lines(examples: list[dict[str, str]] | None) -> list[str]:
    if not examples:
        return []
    lines = ["人工确认参考案例，仅用于学习术语、表达和风格，不要机械套用整句："]
    for example in examples[:3]:
        lines.append(f"- 原文：{example['source_text']}")
        lines.append(f"  译文：{example['target_text']}")
    lines.append("")
    return lines


def _apparel_process_hint_user_lines(
    source_text: str,
    document_profile: DocumentTranslationProfile | None,
) -> list[str]:
    if not _is_apparel_process_fragment(source_text, document_profile):
        return []
    return [
        "服装工艺片段提示：",
        "- 当前片段疑似包含工艺、部位、辅料和尺寸；请按中文工艺单语序重组，不要逐词贴原文词序。",
        "- 先判断部位、主工艺、辅料/材料、尺寸/止口、内外侧/位置、固定方式，再输出一条自然中文工艺句。",
        "- @ 表示用于/位于某部位；W/ 表示 with，应按上下文自然表达为用/加/配/带，不保留 W/；+ 表示附加工序或固定关系，通常应改写为“配/并/以……固定”。",
        "- 例如 Coverstitch @neckline W/ clear elastic 可自然表达为“领口用透明松紧带绷缝”；不要固定套一个词，但优先中文顺畅。",
        "- 分数英寸可保留为 1/4\" 或写成“1/4 英寸”；DN/Seam allowance 语境优先按“止口”处理。",
        "",
    ]


def _call_deep_translation_api(settings: AppSettings, messages: list[dict[str, str]]) -> ChatApiResult:
    return _call_chat_api(
        ChatApiConfig(
            base_url=settings.deep_translation_api_base_url,
            api_key=settings.deep_translation_api_key,
            model=settings.deep_translation_model,
            temperature=settings.deep_translation_temperature,
        ),
        messages,
        timeout=settings.deep_translation_timeout_seconds,
    )


def _build_deep_translation_messages(
    *,
    source_text: str,
    current_translation: str,
    notes: str,
    term_matches: list[TermMatch],
    document_profile: DocumentTranslationProfile | None = None,
    segment_context: SegmentTranslationContext | None = None,
    page_context: PageTranslationContext | None = None,
    learned_examples: list[dict[str, str]] | None = None,
) -> list[dict[str, str]]:
    system_prompt = (
        "你是服装/纺织外贸业务员和工艺单校对员，专门审校工艺单、尺寸表、装箱单中的英文短标签。"
        "你的任务不是普通直译，而是先判断当前译文是否符合服装行业语境，再给出可直接回填的简体中文最终译文。"
        "这些原文常常是短标签、部位名、规格说明或缩写，不一定是完整句子；必须结合文档场景、页面上下文大纲、术语表、相邻片段和当前译文候选来审校。"
        "请在内部按步骤判断：当前译文是否误解行业缩写；原文里的缩写在服装语境中应如何理解；最终译文是否简洁、准确、适合业务单据回填。"
        "当前译文候选只用于发现可能错误，不代表正确答案；如果它明显违反服装术语或上下文，请忽略它并重新翻译。"
        "必须忠实保留原意，不得遗漏技术细节；所有数字、型号、单位、代码、标准号、品牌名必须原样保留。"
        f"{_uncertainty_prompt_instruction()}"
        "如果原文是服装工艺片段，必须先在内部拆解部位、工艺、辅料、尺寸/止口、位置和固定方式，再重写成自然中文工艺句。"
        "如果当前译文候选逐词堆叠、沿用英文语序或出现“1/8 下”“上后背”等机械表达，必须忽略候选并重新翻译。"
        "只输出最终译文，不要输出分析，不要输出原文，不要加引号。"
        "示例：Interior CF 在服装工艺单中不是内部碳纤维，应按 CF=Center Front 译为内侧前中或前中内侧。"
        "示例：CB seam 中 CB=Center Back，译为后中缝。"
        "示例：HPS to hem 中 HPS=High Point Shoulder，译为肩高点至下摆。"
    )
    if document_profile:
        system_prompt += _document_profile_instruction(document_profile)
        system_prompt += "如果当前译文候选可能误解行业缩写，应重新按文档场景判断，不要被当前错误译文锚定。"
    certain_terms, uncertain_terms = _split_term_matches(term_matches)
    if certain_terms:
        system_prompt += (
            "如果出现已确认术语表中的 source_term，必须严格使用对应 target_term。"
            "如果 target_term 中用 /、／、|、｜、或 、 分隔多个译法，表示这些译法任选其一即可，不要求输出完整分隔串。"
        )
    if uncertain_terms:
        system_prompt += "未确认候选术语只可作为参考，不能当作强制术语；无法确认时保留原缩写或原文片段。"

    user_parts = []
    if document_profile:
        user_parts.extend(_document_profile_user_lines(document_profile))
        user_parts.append("")
    user_parts.extend(_term_match_user_lines(term_matches))
    user_parts.extend(_page_context_user_lines(page_context))
    user_parts.extend(_segment_context_user_lines(segment_context))
    user_parts.extend(_learned_example_user_lines(learned_examples))
    user_parts.extend(_apparel_process_hint_user_lines(source_text, document_profile))
    user_parts.append("原文：")
    user_parts.append(source_text)
    if current_translation:
        user_parts.append("")
        user_parts.append("当前译文候选：")
        user_parts.append(current_translation)
    if notes:
        user_parts.append("")
        user_parts.append("存疑原因/备注：")
        user_parts.append(notes)
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": "\n".join(user_parts)},
    ]


def _target_term_alternatives(target_term: str) -> list[str]:
    target = (target_term or "").strip()
    if not target:
        return []
    alternatives = [part.strip() for part in re.split(r"[/／|｜、]", target) if part.strip()]
    return alternatives or [target]


def _target_term_present(translated: str, target_term: str) -> bool:
    alternatives = _target_term_alternatives(target_term)
    if not alternatives:
        return True
    return any(alternative in translated for alternative in alternatives)


def _translation_conflicts_with_terms(translated: str, term_matches: list[TermMatch]) -> bool:
    if not term_matches or not translated.strip():
        return False
    for term in term_matches:
        if term.is_uncertain:
            continue
        if term.target_term and not _target_term_present(translated, term.target_term):
            return True
        if any(forbidden and forbidden in translated for forbidden in term.forbidden_terms):
            return True
    return False


def _validate_translation_quality(
    source_text: str,
    translated: str,
    term_matches: list[TermMatch],
    review_status: str,
    notes: str | None,
) -> tuple[str, str | None]:
    review_status, notes = _validate_term_usage(translated, term_matches, review_status, notes)
    review_status, notes = _validate_uncertain_term_matches(term_matches, review_status, notes)
    review_status, notes = _validate_unknown_abbreviations(source_text, translated, term_matches, review_status, notes)
    review_status, notes = _validate_number_preservation(source_text, translated, review_status, notes)
    review_status, notes = _validate_apparel_phrase_sanity(source_text, translated, review_status, notes)
    return review_status, notes


def _validate_term_usage(
    translated: str,
    term_matches: list[TermMatch],
    review_status: str,
    notes: str | None,
) -> tuple[str, str | None]:
    if not term_matches or not translated.strip():
        return review_status, notes
    for term in term_matches:
        if term.is_uncertain:
            continue
        if term.target_term and not _target_term_present(translated, term.target_term):
            review_status = "needs_review"
            notes = _append_note(notes, f"术语未按已确认术语表使用：{term.source_term} -> {term.target_term}")
        for forbidden in term.forbidden_terms:
            if forbidden and forbidden in translated:
                review_status = "needs_review"
                notes = _append_note(notes, f"出现禁用译法：{forbidden}（应使用：{term.target_term}）")
    return review_status, notes


def _validate_uncertain_term_matches(
    term_matches: list[TermMatch],
    review_status: str,
    notes: str | None,
) -> tuple[str, str | None]:
    uncertain_terms = [term.source_term for term in term_matches if term.is_uncertain]
    if not uncertain_terms:
        return review_status, notes
    review_status = "needs_review"
    shown = "、".join(uncertain_terms[:5])
    notes = _append_note(notes, f"包含未确认术语/缩写：{shown}。候选译法仅供参考，请人工确认。")
    return review_status, notes


def _unknown_abbreviations(source_text: str, term_matches: list[TermMatch]) -> list[str]:
    covered = {term.source_term.upper() for term in term_matches}
    result: list[str] = []
    for match in _UNKNOWN_ABBREVIATION_RE.finditer(source_text or ""):
        token = match.group(1).upper()
        if (
            token in covered
            or token in _KNOWN_ABBREVIATION_TOKENS
            or token in _IGNORED_ABBREVIATION_TOKENS
            or _looks_like_regular_uppercase_word(token)
        ):
            continue
        if token not in result:
            result.append(token)
    return result


def _looks_like_regular_uppercase_word(token: str) -> bool:
    if len(token) < 4:
        return False
    if not re.search(r"[AEIOU]", token):
        return False
    return bool(re.fullmatch(r"[A-Z]+", token))


def _validate_unknown_abbreviations(
    source_text: str,
    translated: str,
    term_matches: list[TermMatch],
    review_status: str,
    notes: str | None,
) -> tuple[str, str | None]:
    unknown = _unknown_abbreviations(source_text, term_matches)
    if not unknown:
        return review_status, notes
    review_status = "needs_review"
    shown = "、".join(unknown[:5])
    missing = [token for token in unknown if not re.search(rf"(?<![A-Za-z0-9]){re.escape(token)}(?![A-Za-z0-9])", translated or "")]
    if missing:
        notes = _append_note(notes, f"发现未确认缩写：{shown}。译文未保留原缩写，可能存在误译或遗漏，请人工确认。")
    else:
        notes = _append_note(notes, f"发现未确认缩写：{shown}。已保留原缩写，请人工确认。")
    return review_status, notes


def _validate_apparel_phrase_sanity(
    source_text: str,
    translated: str,
    review_status: str,
    notes: str | None,
) -> tuple[str, str | None]:
    review_status, notes = _validate_tear_away_sanity(source_text, translated, review_status, notes)
    review_status, notes = _validate_apparel_process_sanity(source_text, translated, review_status, notes)
    return review_status, notes


def _validate_tear_away_sanity(
    source_text: str,
    translated: str,
    review_status: str,
    notes: str | None,
) -> tuple[str, str | None]:
    if not re.search(r"(?<![A-Za-z0-9])tear\s+away(?![A-Za-z0-9])", source_text or "", flags=re.IGNORECASE):
        return review_status, notes
    if not any(word in (translated or "") for word in ("眼泪", "流泪", "泪", "流走")):
        return review_status, notes
    review_status = "needs_review"
    notes = _append_note(notes, "疑似服装/辅料短语误译：tear away 通常表示可撕/撕离，请人工确认。")
    return review_status, notes


def _validate_apparel_process_sanity(
    source_text: str,
    translated: str,
    review_status: str,
    notes: str | None,
) -> tuple[str, str | None]:
    source = source_text or ""
    target = translated or ""
    if not _contains_apparel_process_signal(source):
        return review_status, notes

    process_notes: list[str] = []
    if _APPAREL_PROCESS_OPERATION_RE.search(source):
        if re.search(r"(?<![A-Za-z0-9])(?:serge|overlock|merrow)(?![A-Za-z0-9])", source, flags=re.IGNORECASE) and not any(
            word in target for word in ("锁边", "拷边", "包缝")
        ):
            process_notes.append("serge/overlock/merrow 应体现为锁边/拷边/包缝")
        if re.search(r"(?<![A-Za-z0-9])(?:cover\s*stitch|coverstitch)(?![A-Za-z0-9])", source, flags=re.IGNORECASE) and "绷缝" not in target:
            process_notes.append("coverstitch 应体现为绷缝")
    if re.search(r"(?<![A-Za-z0-9])clear\s+elastic(?![A-Za-z0-9])", source, flags=re.IGNORECASE) and not (
        "透明" in target and any(word in target for word in ("松紧带", "橡筋"))
    ):
        process_notes.append("clear elastic 应体现为透明松紧带/透明橡筋")
    elif re.search(r"(?<![A-Za-z0-9])elastic(?![A-Za-z0-9])", source, flags=re.IGNORECASE) and not any(
        word in target for word in ("松紧带", "橡筋")
    ):
        process_notes.append("elastic 应体现为松紧带/橡筋")
    if re.search(r"(?<![A-Za-z0-9])upper\s+back(?![A-Za-z0-9])", source, flags=re.IGNORECASE):
        if "上后背" in target or "后上片" not in target:
            process_notes.append("UPPER BACK 在服装工艺中应优先译为后上片")
    if re.search(r"\d+\s*/\s*\d+\s*(?:[\"”″]|in|inch|inches)?\s*(?:DN|seam\s+allowance)", source, flags=re.IGNORECASE):
        if "止口" not in target or re.search(r"\d+\s*/\s*\d+\s*(?:英寸)?\s*下", target):
            process_notes.append("DN/seam allowance 尺寸应体现为止口，避免译成“下”")
    if _APPAREL_PROCESS_RAW_ENGLISH_RE.search(target):
        process_notes.append("译文仍包含未翻译的英文工艺/部位词")
    if "+" in target:
        process_notes.append("服装工艺片段中的 + 应改写为配/并/以……固定等中文关系")

    if not process_notes:
        return review_status, notes
    review_status = "needs_review"
    notes = _append_note(notes, "疑似服装工艺片段翻译不完整或逐词翻译：" + "；".join(process_notes) + "。")
    return review_status, notes


def _validate_number_preservation(
    source_text: str,
    translated: str,
    review_status: str,
    notes: str | None,
) -> tuple[str, str | None]:
    missing_tokens = _missing_preserved_tokens(source_text, translated)
    if not missing_tokens:
        return review_status, notes
    review_status = "needs_review"
    shown = "、".join(missing_tokens[:8])
    if len(missing_tokens) > 8:
        shown += " 等"
    notes = _append_note(notes, f"数字/型号可能未保留：{shown}。请人工确认。")
    return review_status, notes


def _is_numeric_or_code_only_text(source_text: str) -> bool:
    text = " ".join((source_text or "").split())
    if not text or not any(char.isdigit() for char in text):
        return False
    if not _NUMERIC_OR_CODE_ALLOWED_RE.fullmatch(text):
        return False

    value = r"(?:[$€¥£]\s*)?\d+(?:[.,]\d+)*\s*(?:%|°C|°F|℃|℉|mm|cm|m|kg|g|mg|lb|lbs|oz|d|D|gsm|GSM|tex|denier|DPI|dpi|pcs|pc|yd|in|ft)?"
    if re.fullmatch(value, text):
        return True
    if re.fullmatch(rf"{value}(?:\s*(?:[xX×/\-–—])\s*{value})+", text):
        return True

    compact = re.sub(r"\s+", "", text)
    if re.fullmatch(r"\d{1,4}[-/.]\d{1,2}[-/.]\d{1,4}", compact):
        return True
    if " " not in text and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._\-/]*", compact) and re.search(r"[A-Za-z]", compact):
        return True

    alpha_tokens = re.findall(r"[A-Za-z]+", text)
    non_unit_tokens = [token for token in alpha_tokens if token.casefold() not in _NUMERIC_OR_CODE_UNITS]
    return bool(non_unit_tokens) and len(non_unit_tokens) <= 3 and any(mark in text for mark in "-/\\_")


def _missing_preserved_tokens(source_text: str, translated: str) -> list[str]:
    target_text = _normalize_preserved_token_text(translated)
    missing: list[str] = []
    seen: set[str] = set()
    for token in _preserved_tokens(source_text):
        key = _normalize_preserved_token(token)
        if key in seen:
            continue
        seen.add(key)
        if key and key not in target_text:
            missing.append(token)
    return missing


def _preserved_tokens(text: str) -> list[str]:
    return [match.group(0).strip() for match in _PRESERVED_TOKEN_RE.finditer(text) if match.group(0).strip()]


def _normalize_preserved_token(token: str) -> str:
    text = re.sub(r"\s+", "", token).lower().replace("×", "x")
    fraction = re.fullmatch(r"(\d+)/(\d+)(?:[\"”″]|in|inch|inches)?", text)
    if fraction:
        return f"{fraction.group(1)}/{fraction.group(2)}"
    return text


def _normalize_preserved_token_text(text: str) -> str:
    return _normalize_preserved_token(text)


def _insert_ai_run(
    conn,
    *,
    document_id: int,
    provider: str,
    model: str,
    task_type: str,
    input_summary: str,
    output_summary: str,
    latency_ms: int,
    status: str,
    error: str | None,
    token_usage: dict[str, Any] | None = None,
) -> None:
    conn.execute(
        """
        INSERT INTO ai_runs (
            document_id, provider, model, task_type, input_summary,
            output_summary, token_usage, latency_ms, status, error
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            document_id,
            provider,
            model,
            task_type,
            input_summary,
            output_summary,
            json.dumps(token_usage or {}, ensure_ascii=False),
            latency_ms,
            status,
            error,
        ),
    )


def _row_to_dict(row) -> dict[str, Any]:
    return {key: row[key] for key in row.keys()}


def _append_note(existing: str | None, note: str) -> str:
    existing = (existing or "").strip()
    if not existing:
        return note
    if note in existing:
        return existing
    return f"{existing}\n{note}"


def _call_chat_api(
    config: ChatApiConfig,
    messages: list[dict[str, str]],
    timeout: int = 45,
    max_tokens: int | None = None,
) -> ChatApiResult:
    endpoint = _chat_completions_url(config.base_url)
    payload = {
        "model": config.model,
        "temperature": config.temperature,
        "messages": messages,
    }
    if max_tokens is not None:
        payload["max_tokens"] = max_tokens
    headers = {
        "Authorization": f"Bearer {config.api_key}",
        "Content-Type": "application/json",
    }
    try:
        with httpx.Client(timeout=timeout, trust_env=False) as client:
            response = client.post(endpoint, headers=headers, json=payload)
            try:
                response.raise_for_status()
            except httpx.HTTPStatusError as exc:
                raise TranslationServiceError(_format_http_error(exc.response)) from exc
            data = response.json()
    except httpx.ReadTimeout as exc:
        raise TranslationServiceError(
            f"读取超时：{timeout} 秒内未收到接口响应。可能是模型生成耗时过长、接口拥塞或网络不稳定；"
            f"请稍后重试，或提高 DEEP_TRANSLATION_TIMEOUT_SECONDS。接口：{endpoint}"
        ) from exc
    except httpx.ConnectTimeout as exc:
        raise TranslationServiceError(
            f"连接超时：{timeout} 秒内无法连接到接口，请检查网络、代理、防火墙或 API 地址。接口：{endpoint}"
        ) from exc
    except httpx.ConnectError as exc:
        raise TranslationServiceError(f"连接失败：无法访问接口，请检查网络或 API 地址。接口：{endpoint}") from exc
    except httpx.RequestError as exc:
        raise TranslationServiceError(f"请求失败：{exc.__class__.__name__}，接口：{endpoint}") from exc
    try:
        content = data["choices"][0]["message"]["content"].strip()
    except (KeyError, IndexError, TypeError) as exc:
        raise TranslationServiceError("Translation API response did not contain message content") from exc
    usage = data.get("usage")
    return ChatApiResult(content=content, token_usage=usage if isinstance(usage, dict) else {})


def _chat_completions_url(base_url: str) -> str:
    base = base_url.rstrip("/")
    if base.endswith("/chat/completions") or base.endswith("/api/plan"):
        return base
    return f"{base}/chat/completions"


def _format_http_error(response: httpx.Response) -> str:
    detail = response.text[:500]
    try:
        data = response.json()
        if isinstance(data, dict):
            error = data.get("error")
            if isinstance(error, dict):
                detail = error.get("message") or detail
            elif isinstance(error, str):
                detail = error
            elif data.get("message"):
                detail = str(data["message"])
    except ValueError:
        pass
    return f"HTTP {response.status_code}: {detail}"
