from __future__ import annotations

import csv
import io
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import httpx
from fastapi import UploadFile

from translator_app.models.database import connect
from translator_app.models.schemas import KnowledgeUsage, TermMatch
from translator_app.settings import AppSettings

KNOWLEDGE_EXTENSIONS = {".csv", ".xlsx", ".xlsm"}

_TERM_HEADER_ALIASES = {
    "source_term": {"source_term", "source", "term", "原文术语", "源词", "英文术语", "原文", "英文"},
    "target_term": {"target_term", "target", "translation", "译文术语", "译文", "中文术语", "目标译文", "中文"},
    "domain": {"domain", "领域", "行业"},
    "category": {"category", "类别", "分类"},
    "forbidden_terms": {"forbidden_terms", "forbidden", "禁用译法", "禁用词"},
    "note": {"note", "notes", "备注", "说明"},
    "priority": {"priority", "优先级"},
    "enabled": {"enabled", "启用", "是否启用"},
}

_MEMORY_HEADER_ALIASES = {
    "source_text": {"source_text", "source", "原文", "英文", "源文"},
    "target_text": {"target_text", "target", "translation", "译文", "中文", "目标译文"},
    "domain": {"domain", "领域", "行业"},
    "document_type": {"document_type", "文档类型", "文件类型"},
    "approved": {"approved", "确认", "已确认", "是否确认"},
}


class KnowledgeServiceError(ValueError):
    pass


@dataclass(frozen=True)
class ImportSummary:
    imported: int = 0
    updated: int = 0
    skipped: int = 0
    errors: list[str] = field(default_factory=list)

    @property
    def total_changed(self) -> int:
        return self.imported + self.updated


@dataclass(frozen=True)
class KnowledgeOverview:
    enabled_terms: int
    candidate_terms: int
    memory_entries: int
    recent_terms: list[dict[str, Any]]
    candidate_terms_list: list[dict[str, Any]]
    recent_memory: list[dict[str, Any]]


def import_glossary_file(db_path: str | Path, upload_file: UploadFile, default_domain: str = "") -> ImportSummary:
    rows = _read_rows(upload_file)
    if not rows:
        raise KnowledgeServiceError("术语表为空。")
    mapped_rows = _map_rows(rows, _TERM_HEADER_ALIASES, required={"source_term", "target_term"})

    imported = updated = skipped = 0
    errors: list[str] = []
    with connect(db_path) as conn:
        for index, row in enumerate(mapped_rows, start=2):
            source_term = _clean(row.get("source_term"))
            target_term = _clean(row.get("target_term"))
            if not source_term or not target_term:
                skipped += 1
                continue
            domain = _clean(row.get("domain")) or default_domain.strip() or None
            category = _clean(row.get("category")) or None
            forbidden_terms = _clean(row.get("forbidden_terms")) or None
            note = _clean(row.get("note")) or None
            priority = _parse_int(row.get("priority"), default=100)
            enabled = _parse_enabled(row.get("enabled"), default=True)
            try:
                was_update = _upsert_term(
                    conn,
                    source_term=source_term,
                    target_term=target_term,
                    domain=domain,
                    category=category,
                    forbidden_terms=forbidden_terms,
                    note=note,
                    priority=priority,
                    enabled=enabled,
                )
            except Exception as exc:
                errors.append(f"第 {index} 行导入失败：{exc}")
                continue
            if was_update:
                updated += 1
            else:
                imported += 1
        conn.commit()
    return ImportSummary(imported=imported, updated=updated, skipped=skipped, errors=errors[:20])


def import_translation_memory_file(
    db_path: str | Path,
    upload_file: UploadFile,
    default_domain: str = "",
    default_document_type: str = "",
) -> ImportSummary:
    rows = _read_rows(upload_file)
    if not rows:
        raise KnowledgeServiceError("人工案例表为空。")
    mapped_rows = _map_rows(rows, _MEMORY_HEADER_ALIASES, required={"source_text", "target_text"})

    imported = updated = skipped = 0
    errors: list[str] = []
    with connect(db_path) as conn:
        for index, row in enumerate(mapped_rows, start=2):
            source_text = _clean(row.get("source_text"))
            target_text = _clean(row.get("target_text"))
            if not source_text or not target_text:
                skipped += 1
                continue
            domain = _clean(row.get("domain")) or default_domain.strip() or None
            document_type = _clean(row.get("document_type")) or default_document_type.strip() or None
            approved = _parse_enabled(row.get("approved"), default=True)
            try:
                was_update = _upsert_memory(
                    conn,
                    source_text=source_text,
                    target_text=target_text,
                    domain=domain,
                    document_type=document_type,
                    approved=approved,
                )
            except Exception as exc:
                errors.append(f"第 {index} 行导入失败：{exc}")
                continue
            if was_update:
                updated += 1
            else:
                imported += 1
        conn.commit()
    return ImportSummary(imported=imported, updated=updated, skipped=skipped, errors=errors[:20])


def extract_candidate_terms(settings: AppSettings, limit: int = 30) -> ImportSummary:
    if not settings.translation_api_key.strip() or settings.translation_api_key.strip() == "your-api-key-here":
        raise KnowledgeServiceError("需要先配置真实翻译 API，才能从案例中自动提取候选术语。")

    with connect(settings.db_path) as conn:
        rows = conn.execute(
            """
            SELECT source_text, target_text
            FROM translation_memory
            WHERE approved = 1
            ORDER BY updated_at DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()

    if not rows:
        raise KnowledgeServiceError("翻译记忆库还没有可用于提取术语的已确认案例。")

    prompt = _build_term_extraction_prompt([dict(row) for row in rows])
    candidates = _call_term_extraction_api(settings, prompt)
    if not candidates:
        return ImportSummary(skipped=len(rows), errors=["没有提取到可靠候选术语。"])

    imported = updated = skipped = 0
    errors: list[str] = []
    with connect(settings.db_path) as conn:
        for item in candidates[:50]:
            source_term = _clean(item.get("source_term"))
            target_term = _clean(item.get("target_term"))
            if (
                not source_term
                or not target_term
                or target_term == "待确认"
                or not _candidate_supported_by_memory(source_term, target_term, rows)
            ):
                skipped += 1
                continue
            note_parts = ["AI 从人工确认案例中提取的候选术语，启用前请人工确认。"]
            if _clean(item.get("note")):
                note_parts.append(_clean(item.get("note")))
            if item.get("confidence") is not None:
                note_parts.append(f"置信度：{item.get('confidence')}")
            try:
                was_update = _upsert_ai_candidate_term(
                    conn,
                    source_term=source_term,
                    target_term=target_term,
                    domain=_clean(item.get("domain")) or None,
                    category=_clean(item.get("category")) or None,
                    note="\n".join(note_parts),
                )
            except Exception as exc:
                errors.append(f"候选术语 {source_term} 导入失败：{exc}")
                continue
            if was_update:
                updated += 1
            else:
                imported += 1
        conn.commit()
    return ImportSummary(imported=imported, updated=updated, skipped=skipped, errors=errors[:20])


def get_knowledge_overview(db_path: str | Path) -> KnowledgeOverview:
    with connect(db_path) as conn:
        enabled_terms = conn.execute("SELECT COUNT(*) AS count FROM terms WHERE enabled = 1").fetchone()["count"]
        candidate_terms = conn.execute("SELECT COUNT(*) AS count FROM terms WHERE enabled = 0").fetchone()["count"]
        memory_entries = conn.execute("SELECT COUNT(*) AS count FROM translation_memory WHERE approved = 1").fetchone()["count"]
        recent_terms = [
            dict(row)
            for row in conn.execute(
                """
                SELECT id, source_term, target_term, domain, category, forbidden_terms, note, priority, enabled
                FROM terms
                WHERE enabled = 1
                ORDER BY updated_at DESC, id DESC
                LIMIT 20
                """
            ).fetchall()
        ]
        candidate_terms_list = [
            dict(row)
            for row in conn.execute(
                """
                SELECT id, source_term, target_term, domain, category, forbidden_terms, note, priority, enabled
                FROM terms
                WHERE enabled = 0
                ORDER BY updated_at DESC, id DESC
                LIMIT 30
                """
            ).fetchall()
        ]
        recent_memory = [
            dict(row)
            for row in conn.execute(
                """
                SELECT id, source_text, target_text, domain, document_type, usage_count
                FROM translation_memory
                WHERE approved = 1
                ORDER BY updated_at DESC, id DESC
                LIMIT 20
                """
            ).fetchall()
        ]
    return KnowledgeOverview(
        enabled_terms=enabled_terms,
        candidate_terms=candidate_terms,
        memory_entries=memory_entries,
        recent_terms=recent_terms,
        candidate_terms_list=candidate_terms_list,
        recent_memory=recent_memory,
    )


def create_or_update_term(
    db_path: str | Path,
    *,
    source_term: str,
    target_term: str,
    domain: str = "",
    category: str = "",
    forbidden_terms: str = "",
    note: str = "",
    priority: str | int | None = None,
    enabled: bool = True,
) -> ImportSummary:
    source_term = _clean(source_term)
    target_term = _clean(target_term)
    if not source_term or not target_term:
        raise KnowledgeServiceError("原文术语和译文术语不能为空。")
    with connect(db_path) as conn:
        was_update = _upsert_term(
            conn,
            source_term=source_term,
            target_term=target_term,
            domain=_clean(domain) or None,
            category=_clean(category) or None,
            forbidden_terms=_clean(forbidden_terms) or None,
            note=_clean(note) or None,
            priority=_parse_int(str(priority) if priority is not None else None, default=100),
            enabled=enabled,
        )
        conn.commit()
    return ImportSummary(imported=0 if was_update else 1, updated=1 if was_update else 0)


def set_term_enabled(db_path: str | Path, term_id: int, enabled: bool) -> None:
    with connect(db_path) as conn:
        cursor = conn.execute(
            """
            UPDATE terms
            SET enabled = ?, updated_at = CURRENT_TIMESTAMP
            WHERE id = ?
            """,
            (1 if enabled else 0, term_id),
        )
        if cursor.rowcount == 0:
            raise KnowledgeServiceError(f"术语 {term_id} 不存在。")
        conn.commit()


def batch_set_terms_enabled(db_path: str | Path, term_ids: Sequence[int], enabled: bool) -> int:
    unique_ids = _unique_int_ids(term_ids)
    if not unique_ids:
        raise KnowledgeServiceError("请先选择术语。")
    placeholders = ", ".join("?" for _ in unique_ids)
    with connect(db_path) as conn:
        cursor = conn.execute(
            f"""
            UPDATE terms
            SET enabled = ?, updated_at = CURRENT_TIMESTAMP
            WHERE id IN ({placeholders})
            """,
            [1 if enabled else 0, *unique_ids],
        )
        if cursor.rowcount == 0:
            raise KnowledgeServiceError("没有找到可更新的术语。")
        conn.commit()
        return cursor.rowcount


def batch_delete_candidate_terms(db_path: str | Path, term_ids: Sequence[int]) -> int:
    unique_ids = _unique_int_ids(term_ids)
    if not unique_ids:
        raise KnowledgeServiceError("请先选择术语。")
    placeholders = ", ".join("?" for _ in unique_ids)
    with connect(db_path) as conn:
        cursor = conn.execute(
            f"""
            DELETE FROM terms
            WHERE enabled = 0 AND id IN ({placeholders})
            """,
            unique_ids,
        )
        conn.commit()
        return cursor.rowcount


def build_knowledge_usage(
    conn,
    source_text: str,
    translated_text: str | None,
    *,
    domain: str | None = None,
    document_type: str | None = None,
    similar_limit: int = 2,
) -> KnowledgeUsage:
    term_matches = find_term_matches(conn, source_text, domain=domain)
    references: list[str] = []
    checks: list[str] = []

    for term in term_matches:
        label = "候选推荐译法" if term.is_uncertain else "已确认推荐译法"
        references.append(f"{label}：{term.source_term} -> {term.target_term or '待确认'}")
        if term.forbidden_terms:
            references.append(f"禁用译法：{term.source_term} 不应译为 {'、'.join(term.forbidden_terms)}")

    for example in find_similar_translation_examples(
        conn,
        source_text,
        domain=domain,
        document_type=document_type,
        limit=similar_limit,
    ):
        source = _truncate_display(example["source_text"], 80)
        target = _truncate_display(example["target_text"], 80)
        references.append(f"参考案例：{source} -> {target}")

    if _looks_like_apparel_expression(source_text):
        references.extend(_apparel_expression_reference_lines(source_text))

    translated = (translated_text or "").strip()
    if translated:
        for term in term_matches:
            if term.is_uncertain:
                checks.append(f"命中未确认候选译法：{term.source_term} -> {term.target_term or '待确认'}，请确认。")
                continue
            if term.target_term and not _target_term_present(translated, term.target_term):
                checks.append(f"可能未采用已确认推荐译法：{term.source_term} -> {term.target_term}")
            for forbidden in term.forbidden_terms:
                if forbidden and forbidden in translated:
                    checks.append(f"出现禁用译法：{forbidden}（推荐：{term.target_term}）")
        if re.search(r"(?<![A-Za-z0-9])W/", source_text or "", flags=re.IGNORECASE) and "W/" in translated:
            checks.append("译文仍保留 W/，建议按上下文表达为用/加/配/带。")
        if not checks:
            checks.append("未发现知识库冲突。")

    return KnowledgeUsage(translation_references=references, translation_checks=checks)


def find_similar_translation_examples(
    conn,
    source_text: str,
    domain: str | None = None,
    document_type: str | None = None,
    limit: int = 2,
) -> list[dict[str, str]]:
    source_tokens = _informative_tokens(source_text)
    if not source_tokens:
        return []
    rows = conn.execute(
        """
        SELECT source_text, target_text, domain, document_type, usage_count
        FROM translation_memory
        WHERE approved = 1
          AND source_text <> ?
          AND COALESCE(domain, '') = COALESCE(?, '')
        ORDER BY updated_at DESC, id DESC
        LIMIT 120
        """,
        (source_text, domain),
    ).fetchall()
    scored: list[tuple[int, dict[str, str]]] = []
    for row in rows:
        row_tokens = _informative_tokens(row["source_text"])
        overlap = source_tokens & row_tokens
        if len(overlap) < _minimum_overlap(source_tokens):
            continue
        profile_score = 0
        if (row["document_type"] or "") == (document_type or ""):
            profile_score += 8
        score = len(overlap) * 10 + profile_score + min(row["usage_count"] or 0, 5)
        scored.append((score, {"source_text": row["source_text"], "target_text": row["target_text"]}))
    scored.sort(key=lambda item: item[0], reverse=True)
    return [item for _score, item in scored[:limit]]


def find_term_matches(conn, source_text: str, limit: int = 20, domain: str | None = None) -> list[TermMatch]:
    rows = conn.execute(
        """
        SELECT source_term, target_term, forbidden_terms, note, priority, domain, enabled
        FROM terms
        WHERE COALESCE(domain, '') = '' OR COALESCE(domain, '') = COALESCE(?, '')
        ORDER BY
            CASE WHEN COALESCE(domain, '') = COALESCE(?, '') THEN 0 ELSE 1 END,
            CASE WHEN enabled = 1 THEN 0 ELSE 1 END,
            priority ASC,
            LENGTH(source_term) DESC,
            updated_at DESC
        """,
        (domain, domain),
    ).fetchall()
    matches: list[TermMatch] = []
    seen: set[str] = set()
    for row in rows:
        source_term = (row["source_term"] or "").strip()
        if not source_term:
            continue
        key = source_term.lower()
        if key in seen or not source_term_matches(source_text, source_term):
            continue
        seen.add(key)
        matches.append(
            TermMatch(
                source_term=source_term,
                target_term=(row["target_term"] or "").strip(),
                forbidden_terms=_split_forbidden_terms(row["forbidden_terms"]),
                note=(row["note"] or "").strip(),
                priority=row["priority"] or 100,
                is_uncertain=not bool(row["enabled"]),
            )
        )
        if len(matches) >= limit:
            break
    return matches


def source_term_matches(source_text: str, source_term: str) -> bool:
    source = source_text or ""
    term = _clean(source_term)
    if not source or not term:
        return False
    pieces = [re.escape(piece) for piece in term.split()]
    pattern = r"\s+".join(pieces)
    if _is_ascii_alnum(term[0]):
        pattern = rf"(?<![A-Za-z0-9]){pattern}"
    if _is_ascii_alnum(term[-1]):
        pattern = rf"{pattern}(?![A-Za-z0-9])"
    return re.search(pattern, source, flags=re.IGNORECASE) is not None


def _is_ascii_alnum(char: str) -> bool:
    return bool(re.fullmatch(r"[A-Za-z0-9]", char))


def _informative_tokens(text: str) -> set[str]:
    stopwords = {"the", "and", "for", "of", "to", "in", "on", "with", "a", "an", "use", "using", "at"}
    tokens: set[str] = set()
    for match in re.finditer(r"[A-Za-z][A-Za-z0-9_+./-]*", text or ""):
        token = match.group(0).strip(".,;:()[]{}").lower()
        if not token or token in stopwords:
            continue
        if len(token) < 3 and not match.group(0).isupper():
            continue
        tokens.add(token)
    return tokens


def _minimum_overlap(source_tokens: set[str]) -> int:
    return 2 if len(source_tokens) >= 4 else 1


def _looks_like_apparel_expression(source_text: str) -> bool:
    text = source_text or ""
    return bool(re.search(r"@|(?<![A-Za-z0-9])W/", text, flags=re.IGNORECASE))


def _apparel_expression_reference_lines(source_text: str) -> list[str]:
    lines: list[str] = []
    if "@" in (source_text or ""):
        lines.append("表达习惯：@ 表示用于/位于某部位，中文优先重组为“部位 + 尺寸 + 工艺”。")
    if re.search(r"(?<![A-Za-z0-9])W/", source_text or "", flags=re.IGNORECASE):
        lines.append("表达习惯：W/ 表示 with，按上下文自然表达为用/加/配/带，不保留 W/。")
    return lines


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


def _truncate_display(text: str, limit: int) -> str:
    normalized = " ".join((text or "").split())
    if len(normalized) <= limit:
        return normalized
    return normalized[: limit - 1].rstrip() + "…"


def _unique_int_ids(values: Sequence[int]) -> list[int]:
    result: list[int] = []
    seen: set[int] = set()
    for value in values:
        try:
            candidate = int(value)
        except (TypeError, ValueError):
            continue
        if candidate <= 0 or candidate in seen:
            continue
        seen.add(candidate)
        result.append(candidate)
    return result


def _read_rows(upload_file: UploadFile) -> list[dict[str, str]]:
    filename = upload_file.filename or "knowledge_file"
    extension = Path(filename).suffix.lower()
    if extension not in KNOWLEDGE_EXTENSIONS:
        supported = ", ".join(sorted(KNOWLEDGE_EXTENSIONS))
        raise KnowledgeServiceError(f"不支持的知识库文件类型：{extension or 'unknown'}。支持：{supported}")
    upload_file.file.seek(0)
    if extension == ".csv":
        content = upload_file.file.read()
        if isinstance(content, str):
            text = content
        else:
            text = content.decode("utf-8-sig")
        reader = csv.DictReader(io.StringIO(text))
        return [{str(key or ""): _clean(value) for key, value in row.items()} for row in reader]
    return _read_excel_rows(upload_file.file)


def _read_excel_rows(file_obj) -> list[dict[str, str]]:
    try:
        from openpyxl import load_workbook
    except ImportError as exc:
        raise KnowledgeServiceError("Excel 导入需要安装 openpyxl。") from exc

    file_obj.seek(0)
    try:
        workbook = load_workbook(file_obj, data_only=True, read_only=True)
    except Exception as exc:
        raise KnowledgeServiceError(f"无法打开 Excel 文件：{exc}") from exc

    try:
        worksheet = next((sheet for sheet in workbook.worksheets if sheet.sheet_state == "visible"), None)
        if worksheet is None:
            raise KnowledgeServiceError("Excel 文件没有可见工作表。")
        rows = list(worksheet.iter_rows(values_only=True))
    finally:
        workbook.close()

    if not rows:
        return []
    headers = [_format_cell_value(value) for value in rows[0]]
    result: list[dict[str, str]] = []
    for values in rows[1:]:
        row = {headers[index]: _format_cell_value(value) for index, value in enumerate(values) if index < len(headers)}
        if any(value for value in row.values()):
            result.append(row)
    return result


def _map_rows(rows: list[dict[str, str]], aliases: dict[str, set[str]], required: set[str]) -> list[dict[str, str]]:
    header_map: dict[str, str] = {}
    first_headers = rows[0].keys() if rows else []
    for header in first_headers:
        normalized = _normalize_header(header)
        for canonical, names in aliases.items():
            if normalized in {_normalize_header(name) for name in names}:
                header_map[header] = canonical
                break
    missing = sorted(required - set(header_map.values()))
    if missing:
        raise KnowledgeServiceError(f"缺少必填列：{', '.join(missing)}。请检查表头。")

    mapped: list[dict[str, str]] = []
    for row in rows:
        mapped_row: dict[str, str] = {}
        for original, canonical in header_map.items():
            mapped_row[canonical] = _clean(row.get(original))
        mapped.append(mapped_row)
    return mapped


def _upsert_term(conn, *, source_term: str, target_term: str, domain: str | None, category: str | None,
                 forbidden_terms: str | None, note: str | None, priority: int, enabled: bool) -> bool:
    existing = conn.execute(
        """
        SELECT id
        FROM terms
        WHERE source_term = ? AND COALESCE(domain, '') = COALESCE(?, '')
        ORDER BY enabled DESC, updated_at DESC
        LIMIT 1
        """,
        (source_term, domain),
    ).fetchone()
    if existing:
        conn.execute(
            """
            UPDATE terms
            SET target_term = ?, domain = ?, category = ?, forbidden_terms = ?, note = ?,
                priority = ?, enabled = ?, updated_at = CURRENT_TIMESTAMP
            WHERE id = ?
            """,
            (target_term, domain, category, forbidden_terms, note, priority, 1 if enabled else 0, existing["id"]),
        )
        return True
    conn.execute(
        """
        INSERT INTO terms (source_term, target_term, domain, category, forbidden_terms, note, priority, enabled)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (source_term, target_term, domain, category, forbidden_terms, note, priority, 1 if enabled else 0),
    )
    return False


def _upsert_ai_candidate_term(
    conn,
    *,
    source_term: str,
    target_term: str,
    domain: str | None,
    category: str | None,
    note: str,
) -> bool:
    enabled = conn.execute(
        """
        SELECT id, target_term, note
        FROM terms
        WHERE source_term = ? AND COALESCE(domain, '') = COALESCE(?, '') AND enabled = 1
        ORDER BY updated_at DESC
        LIMIT 1
        """,
        (source_term, domain),
    ).fetchone()
    if enabled and (enabled["target_term"] or "").strip() == target_term:
        conn.execute(
            """
            UPDATE terms
            SET note = ?, updated_at = CURRENT_TIMESTAMP
            WHERE id = ?
            """,
            (_append_note(enabled["note"], note), enabled["id"]),
        )
        return True
    if enabled:
        note = _append_note(note, f"与已启用术语不同：当前启用译法为 {enabled['target_term']}，请人工确认。")

    candidate = conn.execute(
        """
        SELECT id, note
        FROM terms
        WHERE source_term = ? AND COALESCE(domain, '') = COALESCE(?, '') AND enabled = 0
        ORDER BY updated_at DESC
        LIMIT 1
        """,
        (source_term, domain),
    ).fetchone()
    if candidate:
        conn.execute(
            """
            UPDATE terms
            SET target_term = ?, category = COALESCE(category, ?), note = ?,
                priority = MIN(priority, 100), enabled = 0, updated_at = CURRENT_TIMESTAMP
            WHERE id = ?
            """,
            (target_term, category or "AI提取", _append_note(candidate["note"], note), candidate["id"]),
        )
        return True
    conn.execute(
        """
        INSERT INTO terms (source_term, target_term, domain, category, note, priority, enabled)
        VALUES (?, ?, ?, ?, ?, 100, 0)
        """,
        (source_term, target_term, domain, category or "AI提取", note),
    )
    return False


def _append_note(existing: str | None, note: str) -> str:
    existing = (existing or "").strip()
    if not existing:
        return note
    if note in existing:
        return existing
    return f"{existing}\n{note}"


def _upsert_memory(conn, *, source_text: str, target_text: str, domain: str | None, document_type: str | None,
                   approved: bool) -> bool:
    existing = conn.execute(
        """
        SELECT id
        FROM translation_memory
        WHERE source_text = ?
          AND COALESCE(domain, '') = COALESCE(?, '')
          AND COALESCE(document_type, '') = COALESCE(?, '')
        ORDER BY approved DESC, usage_count DESC, updated_at DESC
        LIMIT 1
        """,
        (source_text, domain, document_type),
    ).fetchone()
    if existing:
        conn.execute(
            """
            UPDATE translation_memory
            SET target_text = ?, domain = ?, document_type = ?, approved = ?,
                usage_count = usage_count + 1, updated_at = CURRENT_TIMESTAMP
            WHERE id = ?
            """,
            (target_text, domain, document_type, 1 if approved else 0, existing["id"]),
        )
        return True
    conn.execute(
        """
        INSERT INTO translation_memory (source_text, target_text, domain, document_type, approved, usage_count)
        VALUES (?, ?, ?, ?, ?, 1)
        """,
        (source_text, target_text, domain, document_type, 1 if approved else 0),
    )
    return False


def _build_term_extraction_prompt(memory_rows: list[dict[str, str]]) -> str:
    examples = "\n".join(
        f"原文：{row['source_text']}\n译文：{row['target_text']}"
        for row in memory_rows
    )
    return f"""请从以下已经人工确认过的英中翻译案例中提取专业术语或可复用短语对。

只提取行业术语、材料名、功能名、标准名、工艺术语、产品部件名、服装缩写短语或固定搭配。不要提取普通词、无依据推测、只在英文单词内部出现的字母、未在案例原文中出现的词组。单字母术语只有在案例中作为独立缩写出现时才可输出。

请只输出 JSON 数组，每个对象包含：source_term、target_term、category、domain、confidence、note。
source_term 必须是案例原文中的连续片段；target_term 必须能在对应人工译文中找到。如果无法确定译法，请不要输出该术语。

案例：
{examples}"""


def _candidate_supported_by_memory(source_term: str, target_term: str, memory_rows) -> bool:
    for row in memory_rows:
        source_text = row["source_text"]
        target_text = row["target_text"]
        if source_term_matches(source_text, source_term) and target_term in target_text:
            return True
    return False


def _call_term_extraction_api(settings: AppSettings, prompt: str) -> list[dict[str, Any]]:
    endpoint = _chat_completions_url(settings.translation_api_base_url)
    payload = {
        "model": settings.translation_model,
        "temperature": 0.1,
        "messages": [
            {"role": "system", "content": "你是严谨的术语提取助手，只输出合法 JSON。"},
            {"role": "user", "content": prompt},
        ],
    }
    headers = {
        "Authorization": f"Bearer {settings.translation_api_key}",
        "Content-Type": "application/json",
    }
    with httpx.Client(timeout=60, trust_env=False) as client:
        response = client.post(endpoint, headers=headers, json=payload)
        try:
            response.raise_for_status()
        except httpx.HTTPStatusError as exc:
            raise KnowledgeServiceError(f"术语提取 API 调用失败：HTTP {exc.response.status_code}: {exc.response.text[:300]}") from exc
        data = response.json()
    try:
        content = data["choices"][0]["message"]["content"].strip()
    except (KeyError, IndexError, TypeError) as exc:
        raise KnowledgeServiceError("术语提取 API 响应格式不正确。") from exc
    content = _strip_json_fence(content)
    try:
        parsed = json.loads(content)
    except json.JSONDecodeError as exc:
        raise KnowledgeServiceError("术语提取 API 未返回合法 JSON。") from exc
    if not isinstance(parsed, list):
        raise KnowledgeServiceError("术语提取 API 返回内容不是数组。")
    return [item for item in parsed if isinstance(item, dict)]


def _strip_json_fence(content: str) -> str:
    match = re.search(r"```(?:json)?\s*(.*?)\s*```", content, flags=re.DOTALL | re.IGNORECASE)
    if match:
        return match.group(1).strip()
    return content


def _split_forbidden_terms(value: str | None) -> list[str]:
    if not value:
        return []
    return [item.strip() for item in re.split(r"[;,，；、\n]+", value) if item.strip()]


def _parse_enabled(value: str | None, default: bool) -> bool:
    text = _clean(value).lower()
    if not text:
        return default
    return text in {"1", "true", "yes", "y", "on", "启用", "是", "已确认", "确认"}


def _parse_int(value: str | None, default: int) -> int:
    text = _clean(value)
    if not text:
        return default
    try:
        return int(float(text))
    except ValueError:
        return default


def _normalize_header(value: str) -> str:
    return re.sub(r"\s+", "", value.strip().lower().replace("-", "_")).strip()


def _clean(value: Any) -> str:
    if value is None:
        return ""
    return " ".join(str(value).strip().split())


def _format_cell_value(value: Any) -> str:
    if value is None:
        return ""
    return " ".join(str(value).strip().split())


def _chat_completions_url(base_url: str) -> str:
    base = base_url.rstrip("/")
    if base.endswith("/chat/completions"):
        return base
    return f"{base}/chat/completions"
