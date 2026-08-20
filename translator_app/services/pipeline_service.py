from __future__ import annotations

import re
from pathlib import Path

from translator_app.models.database import connect
from translator_app.services.export_service import get_export_pdf_path, update_document_layout_statuses
from translator_app.services.ocr_service import recognize_pages_to_segments
from translator_app.services.render_service import render_document_pages
from translator_app.services.review_service import mark_low_confidence_segments, mark_segment_uncertain
from translator_app.services.translation_service import generate_page_translation_contexts_for_document, translate_segments_for_document
from translator_app.settings import AppSettings


class PipelineServiceError(RuntimeError):
    pass


class PipelineCancelled(PipelineServiceError):
    pass


def request_document_cancellation(db_path: str | Path, document_id: int) -> None:
    with connect(db_path) as conn:
        conn.execute(
            """
            UPDATE documents
            SET cancel_requested = 1, updated_at = CURRENT_TIMESTAMP
            WHERE id = ?
            """,
            (document_id,),
        )
        conn.commit()


def clear_document_cancellation(db_path: str | Path, document_id: int) -> None:
    with connect(db_path) as conn:
        conn.execute(
            """
            UPDATE documents
            SET cancel_requested = 0, updated_at = CURRENT_TIMESTAMP
            WHERE id = ?
            """,
            (document_id,),
        )
        conn.commit()


def is_document_cancellation_requested(db_path: str | Path, document_id: int) -> bool:
    with connect(db_path) as conn:
        row = conn.execute("SELECT cancel_requested FROM documents WHERE id = ?", (document_id,)).fetchone()
    return bool(row and row["cancel_requested"])


def raise_if_cancelled(db_path: str | Path, document_id: int) -> None:
    if is_document_cancellation_requested(db_path, document_id):
        raise PipelineCancelled("已请求停止，当前任务已在安全位置停止。")


def process_document(settings: AppSettings, document_id: int, page_range: tuple[int, int] | None = None) -> None:
    clear_document_cancellation(settings.db_path, document_id)
    _set_document_status(settings.db_path, document_id, "processing")
    try:
        raise_if_cancelled(settings.db_path, document_id)
        page_ids = render_document_pages(settings, document_id)
        if not page_ids:
            raise PipelineServiceError("No pages were rendered")
        raise_if_cancelled(settings.db_path, document_id)
        _apply_page_range(settings.db_path, document_id, page_range)
        raise_if_cancelled(settings.db_path, document_id)

        segment_count = recognize_pages_to_segments(
            settings.db_path,
            settings,
            document_id,
            cancel_check=lambda: raise_if_cancelled(settings.db_path, document_id),
        )
        if not segment_count:
            raise PipelineServiceError("No OCR segments were created")

        _set_document_status(settings.db_path, document_id, "ocr_review")
    except PipelineCancelled:
        _set_resumable_status_after_cancellation(settings.db_path, document_id)
        raise
    except Exception as exc:
        _set_document_status(settings.db_path, document_id, "failed")
        raise PipelineServiceError(str(exc)) from exc


def continue_process_document(
    settings: AppSettings,
    document_id: int,
    page_range: tuple[int, int] | None = None,
) -> None:
    clear_document_cancellation(settings.db_path, document_id)
    _set_document_status(settings.db_path, document_id, "processing")
    try:
        target_page_ids = _select_continue_page_ids(settings.db_path, document_id, page_range)
        if not target_page_ids:
            raise PipelineServiceError("没有需要继续翻译的页面。")
        raise_if_cancelled(settings.db_path, document_id)

        _prepare_pages_for_ocr(settings.db_path, target_page_ids)
        raise_if_cancelled(settings.db_path, document_id)
        segment_count = recognize_pages_to_segments(
            settings.db_path,
            settings,
            document_id,
            page_ids=target_page_ids,
            replace_existing=False,
            cancel_check=lambda: raise_if_cancelled(settings.db_path, document_id),
        )
        if not segment_count:
            raise PipelineServiceError("选中的页面没有新的可翻译文本。")

        _invalidate_export_pdf(settings, document_id)
        _set_document_status(settings.db_path, document_id, "ocr_review")
    except PipelineCancelled:
        _set_resumable_status_after_cancellation(settings.db_path, document_id)
        raise
    except Exception as exc:
        _set_document_status(settings.db_path, document_id, "failed")
        raise PipelineServiceError(str(exc)) from exc


def reprocess_document_pages(
    settings: AppSettings,
    document_id: int,
    page_range: tuple[int, int] | None = None,
) -> None:
    clear_document_cancellation(settings.db_path, document_id)
    _set_document_status(settings.db_path, document_id, "processing")
    try:
        target_page_ids = _select_page_ids(settings.db_path, document_id, page_range)
        if not target_page_ids:
            raise PipelineServiceError("没有可重新识别的页面。")
        raise_if_cancelled(settings.db_path, document_id)

        _prepare_pages_for_ocr(settings.db_path, target_page_ids)
        raise_if_cancelled(settings.db_path, document_id)
        segment_count = recognize_pages_to_segments(
            settings.db_path,
            settings,
            document_id,
            page_ids=target_page_ids,
            replace_existing=True,
            cancel_check=lambda: raise_if_cancelled(settings.db_path, document_id),
        )
        if not segment_count:
            raise PipelineServiceError("选中的页面没有提取到可翻译文本。")

        _invalidate_export_pdf(settings, document_id)
        _set_document_status(settings.db_path, document_id, "ocr_review")
    except PipelineCancelled:
        _set_resumable_status_after_cancellation(settings.db_path, document_id)
        raise
    except Exception as exc:
        _set_document_status(settings.db_path, document_id, "failed")
        raise PipelineServiceError(str(exc)) from exc


def translate_document_after_ocr_review(settings: AppSettings, document_id: int) -> None:
    clear_document_cancellation(settings.db_path, document_id)
    _set_document_status(settings.db_path, document_id, "translating")
    try:
        _finish_translation_pipeline(settings, document_id)
    except PipelineCancelled:
        _set_document_status(settings.db_path, document_id, "ocr_review")
        clear_document_cancellation(settings.db_path, document_id)
        raise
    except Exception as exc:
        _set_document_status(settings.db_path, document_id, "failed")
        raise PipelineServiceError(str(exc)) from exc


def _finish_translation_pipeline(settings: AppSettings, document_id: int) -> None:
    cancel_check = lambda: raise_if_cancelled(settings.db_path, document_id)
    cancel_check()
    generate_page_translation_contexts_for_document(settings.db_path, settings, document_id, cancel_check=cancel_check)
    cancel_check()
    translate_segments_for_document(settings.db_path, settings, document_id, cancel_check=cancel_check)
    cancel_check()
    update_document_layout_statuses(settings, document_id)
    mark_low_confidence_segments(settings.db_path, document_id=document_id)
    _mark_problem_segments(settings.db_path, document_id)
    _set_document_status(settings.db_path, document_id, "ready_for_review")


def _apply_page_range(db_path: str | Path, document_id: int, page_range: tuple[int, int] | None) -> None:
    with connect(db_path) as conn:
        pages = conn.execute(
            """
            SELECT id, page_index
            FROM pages
            WHERE document_id = ?
            ORDER BY page_index
            """,
            (document_id,),
        ).fetchall()
        if not pages:
            raise PipelineServiceError("No pages were rendered")

        if page_range is None:
            conn.execute(
                """
                UPDATE pages
                SET status = 'rendered'
                WHERE document_id = ?
                """,
                (document_id,),
            )
            conn.commit()
            return

        start_page, end_page = page_range
        max_page_number = max(row["page_index"] for row in pages) + 1
        if start_page < 1 or end_page < start_page or end_page > max_page_number:
            raise PipelineServiceError(f"页码范围无效：当前文档共有 {max_page_number} 页。")

        start_index = start_page - 1
        end_index = end_page - 1
        selected = 0
        for page in pages:
            status = "rendered" if start_index <= page["page_index"] <= end_index else "skipped"
            if status == "rendered":
                selected += 1
            conn.execute(
                """
                UPDATE pages
                SET status = ?
                WHERE id = ?
                """,
                (status, page["id"]),
            )
        conn.commit()
        if not selected:
            raise PipelineServiceError("页码范围没有选中任何页面。")


def _select_continue_page_ids(
    db_path: str | Path,
    document_id: int,
    page_range: tuple[int, int] | None,
) -> list[int]:
    pages = _load_pages_for_selection(db_path, document_id)
    if page_range is not None:
        candidates = _filter_pages_by_range(pages, page_range)
    else:
        candidates = [row for row in pages if row["status"] == "skipped" or row["segment_count"] == 0]
    return [row["id"] for row in candidates if row["segment_count"] == 0 or row["status"] == "skipped"]


def _select_page_ids(
    db_path: str | Path,
    document_id: int,
    page_range: tuple[int, int] | None,
) -> list[int]:
    pages = _load_pages_for_selection(db_path, document_id)
    if page_range is None:
        return [row["id"] for row in pages]
    return [row["id"] for row in _filter_pages_by_range(pages, page_range)]


def _load_pages_for_selection(db_path: str | Path, document_id: int):
    with connect(db_path) as conn:
        pages = conn.execute(
            """
            SELECT p.id,
                   p.page_index,
                   p.status,
                   COUNT(s.id) AS segment_count
            FROM pages p
            LEFT JOIN segments s ON s.page_id = p.id
            WHERE p.document_id = ?
            GROUP BY p.id
            ORDER BY p.page_index
            """,
            (document_id,),
        ).fetchall()
    if not pages:
        raise PipelineServiceError("文档还没有渲染页面，请先开始处理。")
    return pages


def _filter_pages_by_range(pages, page_range: tuple[int, int]):
    start_page, end_page = page_range
    max_page_number = max(row["page_index"] for row in pages) + 1
    if start_page < 1 or end_page < start_page or end_page > max_page_number:
        raise PipelineServiceError(f"页码范围无效：当前文档共有 {max_page_number} 页。")
    start_index = start_page - 1
    end_index = end_page - 1
    return [row for row in pages if start_index <= row["page_index"] <= end_index]


def _prepare_pages_for_ocr(db_path: str | Path, page_ids: list[int]) -> None:
    with connect(db_path) as conn:
        placeholders = ", ".join("?" for _ in page_ids)
        conn.execute(
            f"""
            UPDATE pages
            SET status = 'rendered', translated_image_path = NULL, layout_image_path = NULL
            WHERE id IN ({placeholders})
            """,
            page_ids,
        )
        conn.commit()


def _set_resumable_status_after_cancellation(db_path: str | Path, document_id: int) -> None:
    with connect(db_path) as conn:
        page_count = conn.execute("SELECT COUNT(*) AS count FROM pages WHERE document_id = ?", (document_id,)).fetchone()["count"]
        segment_count = conn.execute("SELECT COUNT(*) AS count FROM segments WHERE document_id = ?", (document_id,)).fetchone()["count"]
        status = "ocr_review" if page_count or segment_count else "uploaded"
        conn.execute(
            """
            UPDATE documents
            SET status = ?, cancel_requested = 0, updated_at = CURRENT_TIMESTAMP
            WHERE id = ?
            """,
            (status, document_id),
        )
        conn.commit()


def _invalidate_export_pdf(settings: AppSettings, document_id: int) -> None:
    for export_mode in ("annotation", "layout"):
        try:
            export_path = get_export_pdf_path(settings, document_id, export_mode=export_mode)
        except Exception:
            continue
        if export_path.exists():
            export_path.unlink()


def _mark_problem_segments(db_path: str | Path, document_id: int) -> None:
    with connect(db_path) as conn:
        rows = conn.execute(
            """
            SELECT id, source_text, translated_text, translation_status, layout_status
            FROM segments
            WHERE document_id = ? AND review_status != 'approved'
            """,
            (document_id,),
        ).fetchall()

    for row in rows:
        translated = (row["translated_text"] or "").strip()
        source = (row["source_text"] or "").strip()
        if not translated:
            mark_segment_uncertain(db_path, row["id"], "翻译结果为空，请人工编辑。")
        elif translated == source:
            mark_segment_uncertain(db_path, row["id"], "译文与原文完全相同，请确认是否需要翻译。")
        elif row["translation_status"] in {"mock_translated", "api_failed_mock_translated", "failed"}:
            mark_segment_uncertain(db_path, row["id"], "该段翻译需要人工确认。")
    _mark_inconsistent_numbered_template_segments(db_path, document_id)


_NUMERIC_TEMPLATE_RE = re.compile(r"(?<![A-Za-z0-9])\d+(?![A-Za-z0-9])")


def _mark_inconsistent_numbered_template_segments(db_path: str | Path, document_id: int) -> None:
    with connect(db_path) as conn:
        rows = conn.execute(
            """
            SELECT id, source_text, translated_text, edited_text, review_status
            FROM segments
            WHERE document_id = ?
            """,
            (document_id,),
        ).fetchall()

    groups: dict[str, list] = {}
    for row in rows:
        template = _normalize_numbered_source_template(row["source_text"] or "")
        if template is None:
            continue
        groups.setdefault(template, []).append(row)

    for template, group in groups.items():
        if len(group) < 2:
            continue
        target_templates = {
            normalized
            for row in group
            if (normalized := _normalize_numbered_translation_template(row["edited_text"] or row["translated_text"] or ""))
        }
        if len(target_templates) <= 1:
            continue
        for row in group:
            if row["review_status"] == "approved":
                continue
            mark_segment_uncertain(db_path, row["id"], f"同模板原文存在不一致译法，请统一术语：{template}")


def _normalize_numbered_source_template(source_text: str) -> str | None:
    text = " ".join((source_text or "").split())
    if not text or not re.search(r"[A-Za-z]", text) or not _NUMERIC_TEMPLATE_RE.search(text):
        return None
    if len(text) > 80:
        return None
    return _NUMERIC_TEMPLATE_RE.sub("{n}", text.casefold())


def _normalize_numbered_translation_template(translated_text: str) -> str | None:
    text = " ".join((translated_text or "").split())
    if not text:
        return None
    return _NUMERIC_TEMPLATE_RE.sub("{n}", text)


def _set_document_status(db_path: str | Path, document_id: int, status: str) -> None:
    with connect(db_path) as conn:
        conn.execute(
            """
            UPDATE documents
            SET status = ?, updated_at = CURRENT_TIMESTAMP
            WHERE id = ?
            """,
            (status, document_id),
        )
        conn.commit()
