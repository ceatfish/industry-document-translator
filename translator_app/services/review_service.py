from __future__ import annotations

import json
import re
import sqlite3
from dataclasses import dataclass
from typing import Sequence
from difflib import SequenceMatcher
from pathlib import Path

from translator_app.models.database import connect
from translator_app.models.schemas import BoundingBox, KnowledgeUsage, ReviewSegment
from translator_app.services.knowledge_service import build_knowledge_usage, source_term_matches
from translator_app.services.ocr_service import is_ignored_ocr_text
from translator_app.services.translation_service import ChatApiConfig, _call_chat_api, has_real_api_key
from translator_app.settings import AppSettings

LOW_OCR_CONFIDENCE_THRESHOLD = 0.85
_LEARNED_TERM_NOTE = "人工校对自动提取的候选术语，启用前请人工确认。"
_WORD_RE = re.compile(r"[A-Za-z][A-Za-z0-9_+./-]*")
_CJK_RE = re.compile(r"[㐀-鿿豈-﫿]")
_FIELD_LABEL_RE = re.compile(r"^[A-Za-z0-9 _./()#&+-]{1,30}\s*[:：]\s*(?:#REF[!！]?|[-–—]*)\s*$", re.IGNORECASE)

DOCUMENT_PROFILE_OPTIONS = [
    {
        "value": "apparel:production_spec",
        "label": "服装/纺织工艺单",
        "domain": "apparel",
        "document_type": "production_spec",
        "profile_note": "服装/纺织外贸工艺单、工艺说明、装箱/尺码/部件文本；服装缩写优先按服装结构语境理解。",
    },
    {
        "value": "apparel:packing_list",
        "label": "服装装箱/物流",
        "domain": "apparel",
        "document_type": "packing_list",
        "profile_note": "服装/纺织装箱单、物流和数量规格文本；重点保留箱规、数量、尺码、颜色、毛净重和编码。",
    },
    {
        "value": "manufacturing:general",
        "label": "通用制造文档",
        "domain": "manufacturing",
        "document_type": "general",
        "profile_note": "通用制造业技术文档；按上下文谨慎解释缩写，不强制套用服装版型缩写。",
    },
]


class ReviewServiceError(ValueError):
    pass


@dataclass(frozen=True)
class ReviewPage:
    id: int
    document_id: int
    page_index: int
    image_path: str
    width: int
    height: int
    status: str
    segments: list[ReviewSegment]
    translation_context: str | None = None


@dataclass(frozen=True)
class ReviewDocument:
    id: int
    filename: str
    status: str
    domain: str
    document_type: str
    profile_note: str | None
    profile_source: str
    profile_label: str
    pages: list[ReviewPage]


def effective_translation(row: sqlite3.Row) -> str:
    edited = (row["edited_text"] or "").strip()
    if edited:
        return edited
    return (row["translated_text"] or "").strip()


def _row_to_segment(row: sqlite3.Row) -> ReviewSegment:
    layout_metadata = _row_value(row, "layout_metadata")
    layout_bbox = _row_layout_bbox(row)
    try:
        parsed_layout_metadata = json.loads(layout_metadata) if layout_metadata else None
    except json.JSONDecodeError:
        parsed_layout_metadata = None
    return ReviewSegment(
        id=row["id"],
        document_id=row["document_id"],
        page_id=row["page_id"],
        segment_index=row["segment_index"],
        source_text=row["source_text"],
        translated_text=row["translated_text"],
        edited_text=row["edited_text"],
        effective_text=effective_translation(row),
        bbox=BoundingBox(row["x1"], row["y1"], row["x2"], row["y2"]),
        ocr_confidence=row["ocr_confidence"] or 1.0,
        translation_status=row["translation_status"],
        review_status=row["review_status"],
        layout_status=row["layout_status"],
        layout_bbox=layout_bbox,
        export_enabled=bool(_row_value(row, "export_enabled", 1)),
        layout_kind=_row_value(row, "layout_kind", "line") or "line",
        layout_group_key=_row_value(row, "layout_group_key"),
        layout_row=_row_value(row, "layout_row"),
        layout_column=_row_value(row, "layout_column"),
        layout_rowspan=_row_value(row, "layout_rowspan", 1) or 1,
        layout_colspan=_row_value(row, "layout_colspan", 1) or 1,
        layout_confidence=_row_value(row, "layout_confidence", 1.0) or 1.0,
        layout_metadata=parsed_layout_metadata,
        layout_source=_row_value(row, "layout_source", "ocr") or "ocr",
        is_active=bool(_row_value(row, "is_active", 1)),
        notes=row["notes"],
        deep_candidate_id=_row_value(row, "deep_candidate_id"),
        deep_candidate_text=_row_value(row, "deep_candidate_text"),
        deep_candidate_note=_row_value(row, "deep_candidate_note"),
        knowledge_usage=_row_knowledge_usage(row),
    )


def _row_layout_bbox(row: sqlite3.Row) -> BoundingBox | None:
    values = [
        _row_value(row, "layout_x1"),
        _row_value(row, "layout_y1"),
        _row_value(row, "layout_x2"),
        _row_value(row, "layout_y2"),
    ]
    if any(value is None for value in values):
        return None
    return BoundingBox(float(values[0]), float(values[1]), float(values[2]), float(values[3]))



def _row_value(row: sqlite3.Row, key: str, default=None):
    if key not in row.keys():
        return default
    return row[key]


def _row_knowledge_usage(row: sqlite3.Row) -> KnowledgeUsage:
    references = _json_string_list(_row_value(row, "knowledge_translation_references"))
    checks = _json_string_list(_row_value(row, "knowledge_translation_checks"))
    return KnowledgeUsage(translation_references=references, translation_checks=checks)


def _json_string_list(value: str | None) -> list[str]:
    try:
        parsed = json.loads(value or "[]")
    except json.JSONDecodeError:
        return []
    if not isinstance(parsed, list):
        return []
    return [str(item) for item in parsed if str(item).strip()]


def _attach_knowledge_usage_to_rows(conn: sqlite3.Connection, rows: Sequence[sqlite3.Row]) -> list[dict[str, object]]:
    result: list[dict[str, object]] = []
    for row in rows:
        row_data = {key: row[key] for key in row.keys()}
        usage = build_knowledge_usage(
            conn,
            row["source_text"],
            effective_translation(row),
            domain=_row_value(row, "knowledge_domain"),
            document_type=_row_value(row, "knowledge_document_type"),
        )
        row_data["knowledge_translation_references"] = json.dumps(usage.translation_references, ensure_ascii=False)
        row_data["knowledge_translation_checks"] = json.dumps(usage.translation_checks, ensure_ascii=False)
        result.append(row_data)
    return result


def get_review_page(db_path: str | Path, page_id: int) -> ReviewPage:
    with connect(db_path) as conn:
        page = conn.execute(
            """
            SELECT id, document_id, page_index, image_path, width, height, status, translation_context
            FROM pages
            WHERE id = ?
            """,
            (page_id,),
        ).fetchone()
        if page is None:
            raise ReviewServiceError(f"Page {page_id} not found")

        rows = conn.execute(
            """
            SELECT
                s.*,
                c.id AS deep_candidate_id,
                c.candidate_text AS deep_candidate_text,
                c.note AS deep_candidate_note,
                d.domain AS knowledge_domain,
                d.document_type AS knowledge_document_type
            FROM segments s
            JOIN documents d ON d.id = s.document_id
            LEFT JOIN deep_translation_candidates c
                ON c.id = (
                    SELECT id
                    FROM deep_translation_candidates
                    WHERE segment_id = s.id AND status = 'pending'
                    ORDER BY created_at DESC, id DESC
                    LIMIT 1
                )
            WHERE s.page_id = ? AND COALESCE(s.is_active, 1) = 1
            ORDER BY s.y1, s.x1, s.segment_index, s.id
            """,
            (page_id,),
        ).fetchall()
        rows = _sort_segment_rows_for_review(rows)
        rows = _attach_knowledge_usage_to_rows(conn, rows)

    return ReviewPage(
        id=page["id"],
        document_id=page["document_id"],
        page_index=page["page_index"],
        image_path=page["image_path"],
        width=page["width"],
        height=page["height"],
        status=page["status"],
        segments=[_row_to_segment(row) for row in rows if not is_ignored_ocr_text(row["source_text"])],
        translation_context=page["translation_context"],
    )


def get_review_document(db_path: str | Path, document_id: int) -> ReviewDocument:
    with connect(db_path) as conn:
        document = conn.execute(
            """
            SELECT id, filename, status, domain, document_type, profile_note, profile_source
            FROM documents
            WHERE id = ?
            """,
            (document_id,),
        ).fetchone()
        if document is None:
            raise ReviewServiceError(f"Document {document_id} not found")

        pages = conn.execute(
            """
            SELECT id
            FROM pages
            WHERE document_id = ?
            ORDER BY page_index
            """,
            (document_id,),
        ).fetchall()

    return ReviewDocument(
        id=document["id"],
        filename=document["filename"],
        status=document["status"],
        domain=document["domain"] or "apparel",
        document_type=document["document_type"] or "production_spec",
        profile_note=document["profile_note"],
        profile_source=document["profile_source"] or "auto_default",
        profile_label=_profile_label(document["domain"], document["document_type"]),
        pages=[get_review_page(db_path, page["id"]) for page in pages],
    )


def update_document_profile(
    db_path: str | Path,
    document_id: int,
    profile_value: str,
    profile_note: str | None = None,
) -> None:
    option = _profile_option(profile_value)
    note = (profile_note or "").strip() or option["profile_note"]
    with connect(db_path) as conn:
        cursor = conn.execute(
            """
            UPDATE documents
            SET domain = ?, document_type = ?, profile_note = ?, profile_source = 'manual', updated_at = CURRENT_TIMESTAMP
            WHERE id = ?
            """,
            (option["domain"], option["document_type"], note, document_id),
        )
        if cursor.rowcount == 0:
            raise ReviewServiceError(f"Document {document_id} not found")
        conn.commit()


def _profile_option(profile_value: str) -> dict[str, str]:
    value = (profile_value or "").strip()
    return next((option for option in DOCUMENT_PROFILE_OPTIONS if option["value"] == value), DOCUMENT_PROFILE_OPTIONS[0])


def _profile_label(domain: str | None, document_type: str | None) -> str:
    value = f"{domain or ''}:{document_type or ''}"
    return next((option["label"] for option in DOCUMENT_PROFILE_OPTIONS if option["value"] == value), "自定义场景")


def set_segment_export_enabled(db_path: str | Path, segment_id: int, enabled: bool) -> ReviewSegment:
    with connect(db_path) as conn:
        _get_active_segment(conn, segment_id)
        conn.execute(
            """
            UPDATE segments
            SET export_enabled = ?, updated_at = CURRENT_TIMESTAMP
            WHERE id = ?
            """,
            (1 if enabled else 0, segment_id),
        )
        conn.commit()
        return _row_to_segment(_get_segment(conn, segment_id))


def batch_hide_ref_field_segments(db_path: str | Path, page_id: int) -> list[int]:
    with connect(db_path) as conn:
        rows = conn.execute(
            """
            SELECT id, source_text, translated_text, edited_text
            FROM segments
            WHERE page_id = ? AND COALESCE(export_enabled, 1) = 1 AND COALESCE(is_active, 1) = 1
            """,
            (page_id,),
        ).fetchall()
        matched_ids = [
            row["id"]
            for row in rows
            if _should_hide_from_export(row["source_text"], row["translated_text"], row["edited_text"])
        ]
        if not matched_ids:
            return []
        placeholders = ", ".join("?" for _ in matched_ids)
        conn.execute(
            f"""
            UPDATE segments
            SET export_enabled = 0, updated_at = CURRENT_TIMESTAMP
            WHERE id IN ({placeholders})
            """,
            matched_ids,
        )
        conn.commit()
        return matched_ids


def restore_page_export_segments(db_path: str | Path, page_id: int) -> int:
    with connect(db_path) as conn:
        cursor = conn.execute(
            """
            UPDATE segments
            SET export_enabled = 1, updated_at = CURRENT_TIMESTAMP
            WHERE page_id = ? AND COALESCE(export_enabled, 1) = 0 AND COALESCE(is_active, 1) = 1
            """,
            (page_id,),
        )
        conn.commit()
        return cursor.rowcount


def set_page_segments_export_enabled(
    db_path: str | Path,
    page_id: int,
    segment_ids: Sequence[int],
    enabled: bool,
) -> list[ReviewSegment]:
    unique_ids = _unique_int_ids(segment_ids)
    if not unique_ids:
        raise ReviewServiceError("请先选择片段")

    with connect(db_path) as conn:
        rows = [_get_active_segment(conn, segment_id) for segment_id in unique_ids]
        if any(row["page_id"] != page_id for row in rows):
            raise ReviewServiceError("只能操作同一页的片段")
        placeholders = ", ".join("?" for _ in rows)
        conn.execute(
            f"""
            UPDATE segments
            SET export_enabled = ?, updated_at = CURRENT_TIMESTAMP
            WHERE id IN ({placeholders}) AND page_id = ?
            """,
            [1 if enabled else 0, *[row["id"] for row in rows], page_id],
        )
        conn.commit()
        return [_row_to_segment(_get_segment(conn, row["id"])) for row in rows]


def update_page_segment_bboxes(
    db_path: str | Path,
    page_id: int,
    positions: Sequence[dict[str, object]],
) -> list[ReviewSegment]:
    if not positions:
        raise ReviewServiceError("请先调整至少一个译文框")

    with connect(db_path) as conn:
        page = conn.execute("SELECT width, height FROM pages WHERE id = ?", (page_id,)).fetchone()
        if page is None:
            raise ReviewServiceError(f"Page {page_id} not found")

        updates: list[tuple[sqlite3.Row, BoundingBox]] = []
        seen_ids: set[int] = set()
        for position in positions:
            segment_id = _position_segment_id(position)
            if segment_id in seen_ids:
                continue
            seen_ids.add(segment_id)
            row = _get_active_segment(conn, segment_id)
            if row["page_id"] != page_id:
                raise ReviewServiceError("只能调整同一页的译文框")
            bbox = _validated_page_bbox(position, float(page["width"]), float(page["height"]))
            updates.append((row, bbox))

        if not updates:
            raise ReviewServiceError("请先调整至少一个译文框")

        before = [_segment_operation_snapshot(row) for row, _ in updates]
        for row, bbox in updates:
            conn.execute(
                """
                UPDATE segments
                SET layout_x1 = ?, layout_y1 = ?, layout_x2 = ?, layout_y2 = ?,
                    layout_source = 'manual', updated_at = CURRENT_TIMESTAMP
                WHERE id = ? AND page_id = ?
                """,
                (bbox.x1, bbox.y1, bbox.x2, bbox.y2, row["id"], page_id),
            )
        updated_ids = [row["id"] for row, _ in updates]
        after = [_segment_operation_snapshot(_get_segment(conn, segment_id)) for segment_id in updated_ids]
        _insert_layout_operation(
            conn,
            page_id,
            "manual_position",
            updated_ids,
            [],
            {"before": before, "after": after},
        )
        conn.commit()
        return [_row_to_segment(_get_segment(conn, segment_id)) for segment_id in updated_ids]



def reset_segment_layout_bbox(db_path: str | Path, segment_id: int) -> ReviewSegment:
    with connect(db_path) as conn:
        row = _get_active_segment(conn, segment_id)
        before = _segment_operation_snapshot(row)
        conn.execute(
            """
            UPDATE segments
            SET layout_x1 = NULL, layout_y1 = NULL, layout_x2 = NULL, layout_y2 = NULL,
                layout_source = 'manual', updated_at = CURRENT_TIMESTAMP
            WHERE id = ?
            """,
            (segment_id,),
        )
        after = _segment_operation_snapshot(_get_segment(conn, segment_id))
        _insert_layout_operation(
            conn,
            row["page_id"],
            "manual_position_reset",
            [segment_id],
            [],
            {"before": before, "after": after},
        )
        conn.commit()
        return _row_to_segment(_get_segment(conn, segment_id))



def reset_page_layout_bboxes(db_path: str | Path, page_id: int) -> list[ReviewSegment]:
    with connect(db_path) as conn:
        rows = conn.execute(
            """
            SELECT *
            FROM segments
            WHERE page_id = ?
              AND COALESCE(is_active, 1) = 1
              AND (layout_x1 IS NOT NULL OR layout_y1 IS NOT NULL OR layout_x2 IS NOT NULL OR layout_y2 IS NOT NULL)
            ORDER BY segment_index, id
            """,
            (page_id,),
        ).fetchall()
        if not rows:
            return []
        before = [_segment_operation_snapshot(row) for row in rows]
        ids = [row["id"] for row in rows]
        placeholders = ", ".join("?" for _ in ids)
        conn.execute(
            f"""
            UPDATE segments
            SET layout_x1 = NULL, layout_y1 = NULL, layout_x2 = NULL, layout_y2 = NULL,
                layout_source = 'manual', updated_at = CURRENT_TIMESTAMP
            WHERE id IN ({placeholders}) AND page_id = ?
            """,
            [*ids, page_id],
        )
        after = [_segment_operation_snapshot(_get_segment(conn, segment_id)) for segment_id in ids]
        _insert_layout_operation(
            conn,
            page_id,
            "manual_position_reset",
            ids,
            [],
            {"before": before, "after": after},
        )
        conn.commit()
        return [_row_to_segment(_get_segment(conn, segment_id)) for segment_id in ids]



def hide_page_segments(db_path: str | Path, page_id: int, segment_ids: Sequence[int]) -> list[int]:
    unique_ids = _unique_int_ids(segment_ids)
    if not unique_ids:
        raise ReviewServiceError("请先选择片段")

    with connect(db_path) as conn:
        rows = [_get_active_segment(conn, segment_id) for segment_id in unique_ids]
        if any(row["page_id"] != page_id for row in rows):
            raise ReviewServiceError("只能隐藏同一页的片段")
        rows = _sort_segment_rows_for_review(rows)
        source_ids = [row["id"] for row in rows]
        before = [_segment_operation_snapshot(row) for row in rows]
        placeholders = ", ".join("?" for _ in source_ids)
        conn.execute(
            f"""
            UPDATE segments
            SET is_active = 0, export_enabled = 0, updated_at = CURRENT_TIMESTAMP
            WHERE id IN ({placeholders}) AND page_id = ?
            """,
            [*source_ids, page_id],
        )
        _insert_layout_operation(
            conn,
            page_id,
            "manual_hide",
            source_ids,
            [],
            {"before": before, "after": []},
        )
        _renumber_page_segments(conn, page_id)
        conn.commit()
        return source_ids


def merge_page_segments(db_path: str | Path, page_id: int, segment_ids: Sequence[int]) -> ReviewSegment:
    unique_ids = _unique_int_ids(segment_ids)
    if len(unique_ids) < 2:
        raise ReviewServiceError("至少选择两个片段才能合并")

    with connect(db_path) as conn:
        rows = [_get_active_segment(conn, segment_id) for segment_id in unique_ids]
        if any(row["page_id"] != page_id for row in rows):
            raise ReviewServiceError("只能合并同一页的片段")
        rows = _sort_segment_rows_for_review(rows)
        document_id = rows[0]["document_id"]
        source_text = "\n".join((row["source_text"] or "").strip() for row in rows if (row["source_text"] or "").strip())
        if not source_text:
            raise ReviewServiceError("合并后的原文不能为空")
        bbox = _union_segment_rows(rows)
        before = [_segment_operation_snapshot(row) for row in rows]
        metadata = {
            "source": "manual_layout",
            "operation": "manual_merge",
            "source_segment_ids": [row["id"] for row in rows],
            "source_segments": before,
        }
        notes = "人工合并片段生成；请重新翻译或校对。"
        conn.execute(
            f"UPDATE segments SET is_active = 0, export_enabled = 0, updated_at = CURRENT_TIMESTAMP WHERE id IN ({', '.join('?' for _ in rows)})",
            [row["id"] for row in rows],
        )
        cursor = conn.execute(
            """
            INSERT INTO segments (
                document_id, page_id, segment_index, source_text, translated_text, edited_text,
                x1, y1, x2, y2, ocr_confidence, translation_status, review_status, layout_status,
                export_enabled, layout_kind, layout_group_key, layout_row, layout_column,
                layout_rowspan, layout_colspan, layout_confidence, layout_metadata, layout_source, is_active, notes
            )
            VALUES (?, ?, ?, ?, NULL, NULL, ?, ?, ?, ?, ?, 'pending', 'needs_review', 'pending',
                    1, 'manual_merge', NULL, NULL, NULL, 1, 1, ?, ?, 'manual', 1, ?)
            """,
            (
                document_id,
                page_id,
                _next_segment_index(conn, page_id),
                source_text,
                bbox.x1,
                bbox.y1,
                bbox.x2,
                bbox.y2,
                min(row["ocr_confidence"] or 1.0 for row in rows),
                1.0,
                json.dumps(metadata, ensure_ascii=False),
                notes,
            ),
        )
        new_segment_id = cursor.lastrowid
        payload = {
            "before": before,
            "after": _segment_operation_snapshot(_get_segment(conn, new_segment_id)),
        }
        _insert_layout_operation(
            conn,
            page_id,
            "manual_merge",
            [row["id"] for row in rows],
            [new_segment_id],
            payload,
        )
        _renumber_page_segments(conn, page_id)
        conn.commit()
        return _row_to_segment(_get_segment(conn, new_segment_id))


def split_segment(db_path: str | Path, segment_id: int, pieces: Sequence[str]) -> list[ReviewSegment]:
    clean_pieces = [piece.strip() for piece in pieces if piece and piece.strip()]
    if len(clean_pieces) < 2:
        raise ReviewServiceError("至少输入两段非空原文才能拆分")

    with connect(db_path) as conn:
        row = _get_active_segment(conn, segment_id)
        before = _segment_operation_snapshot(row)
        boxes, split_metadata = _split_bbox_for_pieces(
            BoundingBox(row["x1"], row["y1"], row["x2"], row["y2"]),
            row["source_text"] or "",
            clean_pieces,
            layout_kind=_row_value(row, "layout_kind"),
            layout_metadata=_json_object(_row_value(row, "layout_metadata")),
        )
        conn.execute(
            """
            UPDATE segments
            SET is_active = 0, export_enabled = 0, updated_at = CURRENT_TIMESTAMP
            WHERE id = ?
            """,
            (segment_id,),
        )
        created_ids: list[int] = []
        for piece, bbox in zip(clean_pieces, boxes):
            metadata = {
                "source": "manual_layout",
                "operation": "manual_split",
                "source_segment_ids": [segment_id],
                "source_segment": before,
                **split_metadata,
            }
            cursor = conn.execute(
                """
                INSERT INTO segments (
                    document_id, page_id, segment_index, source_text, translated_text, edited_text,
                    x1, y1, x2, y2, ocr_confidence, translation_status, review_status, layout_status,
                    export_enabled, layout_kind, layout_group_key, layout_row, layout_column,
                    layout_rowspan, layout_colspan, layout_confidence, layout_metadata, layout_source, is_active, notes
                )
                VALUES (?, ?, ?, ?, NULL, NULL, ?, ?, ?, ?, ?, 'pending', 'needs_review', 'pending',
                        1, 'manual_split', NULL, NULL, NULL, 1, 1, ?, ?, 'manual', 1, ?)
                """,
                (
                    row["document_id"],
                    row["page_id"],
                    _next_segment_index(conn, row["page_id"]),
                    piece,
                    bbox.x1,
                    bbox.y1,
                    bbox.x2,
                    bbox.y2,
                    row["ocr_confidence"] or 1.0,
                    1.0,
                    json.dumps(metadata, ensure_ascii=False),
                    "人工拆分片段生成；请重新翻译或校对。",
                ),
            )
            created_ids.append(cursor.lastrowid)
        payload = {
            "before": before,
            "after": [_segment_operation_snapshot(_get_segment(conn, created_id)) for created_id in created_ids],
        }
        _insert_layout_operation(conn, row["page_id"], "manual_split", [segment_id], created_ids, payload)
        _renumber_page_segments(conn, row["page_id"])
        conn.commit()
        return [_row_to_segment(_get_segment(conn, created_id)) for created_id in created_ids]


def undo_last_layout_operation(db_path: str | Path, page_id: int) -> list[ReviewSegment]:
    with connect(db_path) as conn:
        operation = conn.execute(
            """
            SELECT id, operation_type, source_segment_ids, created_segment_ids, payload
            FROM layout_operations
            WHERE page_id = ? AND status = 'applied' AND operation_type IN ('manual_merge', 'manual_split', 'manual_hide')
            ORDER BY created_at DESC, id DESC
            LIMIT 1
            """,
            (page_id,),
        ).fetchone()
        if operation is None:
            raise ReviewServiceError("没有可撤销的结构操作")

        source_ids = _json_int_list(operation["source_segment_ids"])
        created_ids = _json_int_list(operation["created_segment_ids"])
        if not source_ids or (operation["operation_type"] != "manual_hide" and not created_ids):
            raise ReviewServiceError("结构操作记录不完整，无法撤销")

        payload = _json_object(operation["payload"])
        source_export_states = _source_export_states_from_payload(payload)
        if created_ids:
            created_placeholders = ", ".join("?" for _ in created_ids)
            conn.execute(
                f"""
                UPDATE segments
                SET is_active = 0, export_enabled = 0, updated_at = CURRENT_TIMESTAMP
                WHERE id IN ({created_placeholders}) AND page_id = ?
                """,
                [*created_ids, page_id],
            )
        for source_id in source_ids:
            conn.execute(
                f"""
                UPDATE segments
                SET is_active = 1, export_enabled = ?, updated_at = CURRENT_TIMESTAMP
                WHERE id = ? AND page_id = ?
                """,
                (1 if source_export_states.get(source_id, True) else 0, source_id, page_id),
            )
        conn.execute("UPDATE layout_operations SET status = 'undone' WHERE id = ?", (operation["id"],))
        _renumber_page_segments(conn, page_id)
        conn.commit()
        return [_row_to_segment(_get_segment(conn, source_id)) for source_id in source_ids]


def get_pending_page_segment_ids(db_path: str | Path, page_id: int) -> tuple[int, list[int]]:
    with connect(db_path) as conn:
        page = conn.execute("SELECT document_id FROM pages WHERE id = ?", (page_id,)).fetchone()
        if page is None:
            raise ReviewServiceError(f"Page {page_id} not found")
        rows = conn.execute(
            """
            SELECT id, source_text
            FROM segments
            WHERE page_id = ?
              AND COALESCE(is_active, 1) = 1
              AND COALESCE(export_enabled, 1) = 1
              AND translation_status = 'pending'
            ORDER BY segment_index, y1, x1, id
            """,
            (page_id,),
        ).fetchall()
    return page["document_id"], [row["id"] for row in rows if not is_ignored_ocr_text(row["source_text"])]


def _json_int_list(value: str | None) -> list[int]:
    try:
        parsed = json.loads(value or "[]")
    except json.JSONDecodeError:
        return []
    if not isinstance(parsed, list):
        return []
    result: list[int] = []
    for item in parsed:
        try:
            result.append(int(item))
        except (TypeError, ValueError):
            continue
    return result


def _json_object(value: str | None) -> dict[str, object]:
    try:
        parsed = json.loads(value or "{}")
    except json.JSONDecodeError:
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _source_export_states_from_payload(payload: dict[str, object]) -> dict[int, bool]:
    before = payload.get("before")
    snapshots = before if isinstance(before, list) else [before]
    result: dict[int, bool] = {}
    for snapshot in snapshots:
        if not isinstance(snapshot, dict) or "id" not in snapshot:
            continue
        try:
            segment_id = int(snapshot["id"])
        except (TypeError, ValueError):
            continue
        result[segment_id] = bool(snapshot.get("export_enabled", True))
    return result


def _should_hide_from_export(source_text: str | None, translated_text: str | None, edited_text: str | None) -> bool:
    texts = [source_text or "", translated_text or "", edited_text or ""]
    if any(_contains_reference_error(text) for text in texts):
        return True
    return any(_looks_like_empty_field_label(text) for text in texts)


def _contains_reference_error(text: str) -> bool:
    return "#REF!" in text.replace("！", "!").upper()


def _looks_like_empty_field_label(text: str) -> bool:
    normalized = " ".join((text or "").strip().split())
    if not normalized or len(normalized) > 40:
        return False
    return bool(_FIELD_LABEL_RE.match(normalized.replace("！", "!")))


def mark_segment_uncertain(db_path: str | Path, segment_id: int, reason: str) -> ReviewSegment:
    reason = reason.strip()
    if not reason:
        raise ReviewServiceError("Uncertainty reason cannot be empty")

    with connect(db_path) as conn:
        existing = _get_active_segment(conn, segment_id)
        notes = _append_note(existing["notes"], reason)
        conn.execute(
            """
            UPDATE segments
            SET review_status = 'needs_review', notes = ?, updated_at = CURRENT_TIMESTAMP
            WHERE id = ?
            """,
            (notes, segment_id),
        )
        conn.commit()
        return _row_to_segment(_get_segment(conn, segment_id))


def mark_low_confidence_segments(
    db_path: str | Path,
    threshold: float = LOW_OCR_CONFIDENCE_THRESHOLD,
    document_id: int | None = None,
) -> int:
    reason = f"OCR 置信度低于 {threshold:.2f}，建议人工确认。"
    filters = ["ocr_confidence < ?", "review_status != 'approved'"]
    params: list[float | int] = [threshold]
    if document_id is not None:
        filters.append("document_id = ?")
        params.append(document_id)

    with connect(db_path) as conn:
        rows = conn.execute(
            f"""
            SELECT id, notes
            FROM segments
            WHERE {' AND '.join(filters)}
            """,
            params,
        ).fetchall()
        for row in rows:
            conn.execute(
                """
                UPDATE segments
                SET review_status = 'needs_review',
                    notes = ?,
                    updated_at = CURRENT_TIMESTAMP
                WHERE id = ?
                """,
                (_append_note(row["notes"], reason), row["id"]),
            )
        conn.commit()
        return len(rows)


def confirm_segment(db_path: str | Path, segment_id: int) -> ReviewSegment:
    with connect(db_path) as conn:
        row = _get_active_segment(conn, segment_id)
        target_text = effective_translation(row)
        if not target_text:
            raise ReviewServiceError("Cannot confirm an empty translation")

        conn.execute(
            """
            UPDATE segments
            SET review_status = 'approved', updated_at = CURRENT_TIMESTAMP
            WHERE id = ?
            """,
            (segment_id,),
        )
        profile = _get_document_profile(conn, row["document_id"])
        _upsert_translation_memory(conn, row["source_text"], target_text, profile["domain"], profile["document_type"])
        _learn_candidate_terms_from_edit(conn, row["source_text"], row["translated_text"] or "", target_text, profile["domain"], None)
        conn.commit()
        return _row_to_segment(_get_segment(conn, segment_id))


def edit_segment(
    db_path: str | Path,
    segment_id: int,
    edited_text: str,
    settings: AppSettings | None = None,
) -> ReviewSegment:
    edited_text = edited_text.strip()
    if not edited_text:
        raise ReviewServiceError("Edited translation cannot be empty")

    with connect(db_path) as conn:
        row = _get_active_segment(conn, segment_id)
        conn.execute(
            """
            UPDATE segments
            SET edited_text = ?, review_status = 'approved', updated_at = CURRENT_TIMESTAMP
            WHERE id = ?
            """,
            (edited_text, segment_id),
        )
        profile = _get_document_profile(conn, row["document_id"])
        _upsert_translation_memory(conn, row["source_text"], edited_text, profile["domain"], profile["document_type"])
        _learn_candidate_terms_from_edit(conn, row["source_text"], row["translated_text"] or "", edited_text, profile["domain"], settings)
        conn.commit()
        return _row_to_segment(_get_segment(conn, segment_id))


def stage_deep_translation_candidate(
    db_path: str | Path,
    segment_id: int,
    candidate_text: str,
    note: str | None = None,
    provider: str = "doubao-ark",
    model: str | None = None,
) -> ReviewSegment:
    candidate_text = candidate_text.strip()
    if not candidate_text:
        raise ReviewServiceError("Deep translation candidate cannot be empty")

    with connect(db_path) as conn:
        row = _get_active_segment(conn, segment_id)
        candidate_note = note or "深度校对候选已生成，请比较后选择是否采纳。"
        notes = _append_note(row["notes"], candidate_note)
        conn.execute(
            """
            UPDATE deep_translation_candidates
            SET status = 'superseded', updated_at = CURRENT_TIMESTAMP
            WHERE segment_id = ? AND status = 'pending'
            """,
            (segment_id,),
        )
        conn.execute(
            """
            INSERT INTO deep_translation_candidates (segment_id, candidate_text, provider, model, status, note)
            VALUES (?, ?, ?, ?, 'pending', ?)
            """,
            (segment_id, candidate_text, provider, model, candidate_note),
        )
        conn.execute(
            """
            UPDATE segments
            SET notes = ?, updated_at = CURRENT_TIMESTAMP
            WHERE id = ?
            """,
            (notes, segment_id),
        )
        conn.commit()
        return _row_to_segment(_get_segment_with_deep_candidate(conn, segment_id))


def adopt_deep_translation_candidate_and_confirm(
    db_path: str | Path,
    segment_id: int,
    settings: AppSettings | None = None,
) -> ReviewSegment:
    with connect(db_path) as conn:
        row = _get_active_segment(conn, segment_id)
        candidate = _get_pending_deep_candidate(conn, segment_id)
        if candidate is None:
            raise ReviewServiceError("No pending deep translation candidate to adopt")
        candidate_text = (candidate["candidate_text"] or "").strip()
        if not candidate_text:
            raise ReviewServiceError("Deep translation candidate cannot be empty")

        conn.execute(
            """
            UPDATE segments
            SET edited_text = ?, review_status = 'approved', updated_at = CURRENT_TIMESTAMP
            WHERE id = ?
            """,
            (candidate_text, segment_id),
        )
        conn.execute(
            """
            UPDATE deep_translation_candidates
            SET status = CASE WHEN id = ? THEN 'adopted' ELSE 'superseded' END,
                updated_at = CURRENT_TIMESTAMP
            WHERE segment_id = ? AND status = 'pending'
            """,
            (candidate["id"], segment_id),
        )
        profile = _get_document_profile(conn, row["document_id"])
        _upsert_translation_memory(conn, row["source_text"], candidate_text, profile["domain"], profile["document_type"])
        _learn_candidate_terms_from_edit(conn, row["source_text"], row["translated_text"] or "", candidate_text, profile["domain"], settings)
        conn.commit()
        return _row_to_segment(_get_segment_with_deep_candidate(conn, segment_id))


def _learn_candidate_terms_from_edit(
    conn: sqlite3.Connection,
    source_text: str,
    translated_text: str,
    edited_text: str,
    domain: str | None = None,
    settings: AppSettings | None = None,
) -> int:
    pairs = _extract_edit_term_candidates(source_text, translated_text, edited_text)
    pairs.extend(_extract_edit_term_candidates_with_ai(settings, source_text, translated_text, edited_text))
    changed = 0
    for source_term, target_term in _dedupe_candidate_pairs(pairs):
        if not _is_valid_learned_candidate(source_text, edited_text, source_term, target_term):
            continue
        if _upsert_candidate_term(conn, source_term, target_term, domain):
            changed += 1
    return changed


def _extract_edit_term_candidates(source_text: str, translated_text: str, edited_text: str) -> list[tuple[str, str]]:
    if not source_text.strip() or not translated_text.strip() or not edited_text.strip():
        return []
    if translated_text.strip() == edited_text.strip():
        return []

    source_words = _source_word_candidates(source_text)
    if not source_words:
        return []

    matcher = SequenceMatcher(None, _target_tokens(translated_text), _target_tokens(edited_text), autojunk=False)
    candidates: list[tuple[str, str]] = []
    source_index = 0
    for tag, _old_start, _old_end, new_start, new_end in matcher.get_opcodes():
        if tag == "equal":
            source_index += max(1, round((new_end - new_start) / 2))
            continue
        replacement = "".join(_target_tokens(edited_text)[new_start:new_end]).strip()
        if not _is_good_target_term(replacement):
            continue
        if source_index >= len(source_words):
            source_index = len(source_words) - 1
        source_term = source_words[source_index]
        if _is_good_source_term(source_term):
            candidates.append((source_term, replacement))
        source_index += 1

    return _dedupe_candidate_pairs(candidates)


def _source_word_candidates(source_text: str) -> list[str]:
    words = [match.group(0).strip(".,;:()[]{}") for match in _WORD_RE.finditer(source_text)]
    return [word for word in words if _is_good_source_term(word)]


def _target_tokens(text: str) -> list[str]:
    tokens: list[str] = []
    buffer = ""
    for char in text:
        if _CJK_RE.match(char):
            if buffer:
                tokens.append(buffer)
                buffer = ""
            tokens.append(char)
        elif char.isspace():
            if buffer:
                tokens.append(buffer)
                buffer = ""
        else:
            buffer += char
    if buffer:
        tokens.append(buffer)
    return tokens


def _is_good_source_term(value: str) -> bool:
    text = value.strip()
    if len(text) < 2 or text.isdigit():
        return False
    if not re.search(r"[A-Za-z]", text):
        return False
    return True


def _is_good_target_term(value: str) -> bool:
    text = value.strip()
    if len(text) < 1 or text.isdigit():
        return False
    return bool(_CJK_RE.search(text))


def _extract_edit_term_candidates_with_ai(
    settings: AppSettings | None,
    source_text: str,
    translated_text: str,
    edited_text: str,
) -> list[tuple[str, str]]:
    if settings is None or not has_real_api_key(settings):
        return []
    if not source_text.strip() or not edited_text.strip() or translated_text.strip() == edited_text.strip():
        return []
    prompt = f"""请从这次人工校对中提取可复用的专业术语或短语候选。

要求：
- 只提取原文中真实出现、且人工译文中有明确对应译法的术语/短语。
- 优先提取服装/纺织工艺单中的材料名、部件名、工艺术语、缩写短语、固定搭配。
- 不要提取普通词、无依据推测、只在英文单词内部出现的字母。
- source_term 必须是原文里的连续片段；target_term 必须出现在人工译文中。
- 只输出 JSON 数组，每个对象包含 source_term、target_term、note。
- 如果没有可靠候选，输出 []。

原文：{source_text}
机器译文：{translated_text}
人工译文：{edited_text}"""
    try:
        result = _call_chat_api(
            ChatApiConfig(
                base_url=settings.translation_api_base_url,
                api_key=settings.translation_api_key,
                model=settings.translation_model,
                temperature=0.1,
            ),
            [
                {"role": "system", "content": "你是严谨的术语学习助手，只输出合法 JSON。"},
                {"role": "user", "content": prompt},
            ],
            timeout=30,
        )
        parsed = json.loads(_strip_json_fence(result.content.strip()))
    except Exception:
        return []
    if not isinstance(parsed, list):
        return []
    pairs: list[tuple[str, str]] = []
    for item in parsed:
        if not isinstance(item, dict):
            continue
        source_term = str(item.get("source_term") or "").strip()
        target_term = str(item.get("target_term") or "").strip()
        if source_term and target_term:
            pairs.append((source_term, target_term))
    return pairs


def _is_valid_learned_candidate(source_text: str, edited_text: str, source_term: str, target_term: str) -> bool:
    source = source_term.strip()
    target = target_term.strip()
    if not source or not target:
        return False
    if source.isdigit() or not re.search(r"[A-Za-z]", source):
        return False
    if len(source) == 1 and not source.isupper():
        return False
    if source.lower() in {"the", "and", "for", "with", "from", "this", "that", "use"}:
        return False
    if not _is_good_target_term(target):
        return False
    if target not in edited_text:
        return False
    return source_term_matches(source_text, source)


def _strip_json_fence(content: str) -> str:
    match = re.search(r"```(?:json)?\s*(.*?)\s*```", content, flags=re.DOTALL | re.IGNORECASE)
    if match:
        return match.group(1).strip()
    return content


def _dedupe_candidate_pairs(pairs: list[tuple[str, str]]) -> list[tuple[str, str]]:
    result: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for source_term, target_term in pairs:
        key = (source_term.lower(), target_term)
        if key in seen:
            continue
        seen.add(key)
        result.append((source_term, target_term))
    return result[:5]


def _upsert_candidate_term(conn: sqlite3.Connection, source_term: str, target_term: str, domain: str | None = None) -> bool:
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
            (_append_note(enabled["note"], _LEARNED_TERM_NOTE), enabled["id"]),
        )
        return True

    note = _LEARNED_TERM_NOTE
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
            SET target_term = ?, category = COALESCE(category, '人工校对'), note = ?,
                priority = MIN(priority, 80), enabled = 0, updated_at = CURRENT_TIMESTAMP
            WHERE id = ?
            """,
            (target_term, _append_note(candidate["note"], note), candidate["id"]),
        )
        return True
    conn.execute(
        """
        INSERT INTO terms (source_term, target_term, domain, category, note, priority, enabled)
        VALUES (?, ?, ?, '人工校对', ?, 80, 0)
        """,
        (source_term, target_term, domain, note),
    )
    return True


def _get_segment(conn: sqlite3.Connection, segment_id: int) -> sqlite3.Row:
    row = conn.execute(
        """
        SELECT *
        FROM segments
        WHERE id = ?
        """,
        (segment_id,),
    ).fetchone()
    if row is None:
        raise ReviewServiceError(f"Segment {segment_id} not found")
    return row


def _get_active_segment(conn: sqlite3.Connection, segment_id: int) -> sqlite3.Row:
    row = _get_segment(conn, segment_id)
    if not bool(_row_value(row, "is_active", 1)):
        raise ReviewServiceError("页面结构已变化，请刷新后重试。")
    return row


def _sort_segment_rows_for_review(rows: Sequence[sqlite3.Row]) -> list[sqlite3.Row]:
    return sorted(rows, key=lambda row: (row["y1"], row["x1"], row["segment_index"], row["id"]))


def _unique_int_ids(segment_ids: Sequence[int]) -> list[int]:
    result: list[int] = []
    for segment_id in segment_ids:
        value = int(segment_id)
        if value not in result:
            result.append(value)
    return result


def _position_segment_id(position: dict[str, object]) -> int:
    try:
        return int(position.get("segment_id") or position.get("id"))
    except (AttributeError, TypeError, ValueError) as exc:
        raise ReviewServiceError("排版位置缺少有效片段 ID") from exc



def _validated_page_bbox(position: dict[str, object], page_width: float, page_height: float) -> BoundingBox:
    try:
        x1 = float(position["x1"])
        y1 = float(position["y1"])
        x2 = float(position["x2"])
        y2 = float(position["y2"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ReviewServiceError("排版位置坐标必须是数字") from exc

    if x2 <= x1 or y2 <= y1:
        raise ReviewServiceError("译文框宽高必须大于 0")

    min_size = 4.0
    width = max(min_size, x2 - x1)
    height = max(min_size, y2 - y1)
    page_width = max(min_size, page_width)
    page_height = max(min_size, page_height)
    width = min(width, page_width)
    height = min(height, page_height)
    x1 = max(0.0, min(x1, page_width - width))
    y1 = max(0.0, min(y1, page_height - height))
    return BoundingBox(x1, y1, x1 + width, y1 + height)



def _union_segment_rows(rows: Sequence[sqlite3.Row]) -> BoundingBox:
    return BoundingBox(
        min(row["x1"] for row in rows),
        min(row["y1"] for row in rows),
        max(row["x2"] for row in rows),
        max(row["y2"] for row in rows),
    )


def _split_bbox_for_pieces(
    bbox: BoundingBox,
    original_text: str,
    pieces: Sequence[str],
    *,
    layout_kind: str | None = None,
    layout_metadata: dict[str, object] | None = None,
) -> tuple[list[BoundingBox], dict[str, object]]:
    clean_pieces = [piece.strip() for piece in pieces if piece and piece.strip()]
    line_boxes = _split_bbox_by_text_lines_if_confident(
        bbox,
        original_text,
        clean_pieces,
        allow_strong_horizontal=layout_kind == "excel_text_box",
    )
    if line_boxes is not None:
        return line_boxes, {
            "split_orientation": "line_aware",
            "bbox_strategy": "line_text_span",
            "source_bbox": [bbox.x1, bbox.y1, bbox.x2, bbox.y2],
            "source_layout_kind": layout_kind,
            "source_layout_metadata_available": bool(layout_metadata),
        }
    if _should_split_bbox_horizontally(bbox, original_text):
        boxes, strategy = _split_bbox_horizontally(bbox, original_text, clean_pieces)
        return boxes, {
            "split_orientation": "horizontal",
            "bbox_strategy": strategy,
            "source_bbox": [bbox.x1, bbox.y1, bbox.x2, bbox.y2],
            "source_layout_kind": layout_kind,
            "source_layout_metadata_available": bool(layout_metadata),
        }
    return _split_bbox_vertically(bbox, len(clean_pieces)), {
        "split_orientation": "vertical",
        "bbox_strategy": "equal_height",
        "source_bbox": [bbox.x1, bbox.y1, bbox.x2, bbox.y2],
        "source_layout_kind": layout_kind,
        "source_layout_metadata_available": bool(layout_metadata),
    }


def _should_split_bbox_horizontally(bbox: BoundingBox, original_text: str) -> bool:
    return _is_wide_horizontal_bbox(bbox)


def _is_wide_horizontal_bbox(bbox: BoundingBox) -> bool:
    return bbox.width >= max(20.0, bbox.height * 2.2)


def _is_strongly_horizontal_bbox(bbox: BoundingBox) -> bool:
    return bbox.width >= max(20.0, bbox.height * 4.0)


def _split_bbox_by_text_lines_if_confident(
    bbox: BoundingBox,
    original_text: str,
    pieces: Sequence[str],
    *,
    allow_strong_horizontal: bool = False,
) -> list[BoundingBox] | None:
    lines = _non_empty_text_lines_with_offsets(original_text)
    if len(lines) < 2 or (_is_strongly_horizontal_bbox(bbox) and not allow_strong_horizontal):
        return None

    matched: list[tuple[int, str, int, int]] = []
    line_cursor = 0
    for piece in pieces:
        needle = piece.strip()
        if not needle:
            return None
        needle_lower = needle.casefold()
        found: tuple[int, str, int, int] | None = None
        for line_index in range(line_cursor, len(lines)):
            line_text, _line_start, _line_end = lines[line_index]
            start = line_text.casefold().find(needle_lower)
            if start >= 0:
                found = (line_index, line_text, start, start + len(needle))
                line_cursor = line_index + 1
                break
        if found is None:
            return None
        matched.append(found)

    if len({line_index for line_index, _text, _start, _end in matched}) != len(matched):
        return None

    line_height = bbox.height / len(lines)
    boxes: list[BoundingBox] = []
    for line_index, line_text, start, end in matched:
        line_bbox = BoundingBox(
            bbox.x1,
            bbox.y1 + line_height * line_index,
            bbox.x2,
            bbox.y2 if line_index == len(lines) - 1 else bbox.y1 + line_height * (line_index + 1),
        )
        boxes.append(_box_for_character_span(line_bbox, len(line_text), start, end))
    return _clamp_boxes_to_source(boxes, bbox)


def _non_empty_text_lines_with_offsets(text: str) -> list[tuple[str, int, int]]:
    lines: list[tuple[str, int, int]] = []
    cursor = 0
    for raw_line in (text or "").splitlines(True):
        line = raw_line.rstrip("\r\n")
        stripped = line.strip()
        if stripped:
            leading = len(line) - len(line.lstrip())
            start = cursor + leading
            lines.append((stripped, start, start + len(stripped)))
        cursor += len(raw_line)
    if not lines and (text or "").strip():
        stripped = text.strip()
        leading = len(text) - len(text.lstrip())
        lines.append((stripped, leading, leading + len(stripped)))
    return lines


def _split_bbox_horizontally(bbox: BoundingBox, original_text: str, pieces: Sequence[str]) -> tuple[list[BoundingBox], str]:
    spans = _piece_character_spans(original_text, pieces)
    if spans:
        padding = min(max(2.0, bbox.width * 0.015), bbox.width * 0.05)
        min_width = min(bbox.width, max(10.0, bbox.width * 0.04))
        boxes = [
            _box_for_character_span(
                bbox,
                len(original_text),
                start,
                end,
                padding=padding,
                min_width=min_width,
            )
            for start, end in spans
        ]
        return _clamp_split_boxes(boxes, bbox), "text_span"
    return _split_bbox_by_piece_lengths(bbox, pieces), "length_proportional"


def _piece_character_spans(original_text: str, pieces: Sequence[str]) -> list[tuple[int, int]] | None:
    spans: list[tuple[int, int]] = []
    cursor = 0
    source = original_text or ""
    source_lower = source.casefold()
    for piece in pieces:
        needle = piece.strip()
        if not needle:
            return None
        start = source_lower.find(needle.casefold(), cursor)
        if start < 0:
            return None
        end = start + len(needle)
        spans.append((start, end))
        cursor = end
    return spans


def _box_for_character_span(
    bbox: BoundingBox,
    text_length: int,
    start: int,
    end: int,
    *,
    padding: float = 0.0,
    min_width: float = 0.0,
) -> BoundingBox:
    text_length = max(1, text_length)
    left = bbox.x1 + bbox.width * max(0, start) / text_length
    right = bbox.x1 + bbox.width * min(text_length, max(end, start + 1)) / text_length
    if padding > 0:
        left -= padding
        right += padding
    if min_width > 0 and right - left < min_width:
        center = (left + right) / 2
        left = center - min_width / 2
        right = center + min_width / 2
    return BoundingBox(left, bbox.y1, right, bbox.y2)


def _split_bbox_by_piece_lengths(bbox: BoundingBox, pieces: Sequence[str]) -> list[BoundingBox]:
    weights = [max(1, len(piece.strip())) for piece in pieces]
    total = max(1, sum(weights))
    boxes: list[BoundingBox] = []
    cursor = bbox.x1
    for index, weight in enumerate(weights):
        right = bbox.x2 if index == len(weights) - 1 else cursor + bbox.width * weight / total
        boxes.append(BoundingBox(cursor, bbox.y1, right, bbox.y2))
        cursor = right
    return _clamp_split_boxes(boxes, bbox)


def _clamp_split_boxes(boxes: Sequence[BoundingBox], source_bbox: BoundingBox) -> list[BoundingBox]:
    result: list[BoundingBox] = []
    for box in boxes:
        x1 = min(max(box.x1, source_bbox.x1), source_bbox.x2)
        x2 = min(max(box.x2, x1), source_bbox.x2)
        result.append(BoundingBox(x1, source_bbox.y1, x2, source_bbox.y2))
    return result


def _clamp_boxes_to_source(boxes: Sequence[BoundingBox], source_bbox: BoundingBox) -> list[BoundingBox]:
    result: list[BoundingBox] = []
    for box in boxes:
        x1 = min(max(box.x1, source_bbox.x1), source_bbox.x2)
        x2 = min(max(box.x2, x1), source_bbox.x2)
        y1 = min(max(box.y1, source_bbox.y1), source_bbox.y2)
        y2 = min(max(box.y2, y1), source_bbox.y2)
        result.append(BoundingBox(x1, y1, x2, y2))
    return result


def _split_bbox_vertically(bbox: BoundingBox, count: int) -> list[BoundingBox]:
    height = bbox.height / count if count else bbox.height
    boxes: list[BoundingBox] = []
    for index in range(count):
        y1 = bbox.y1 + height * index
        y2 = bbox.y2 if index == count - 1 else bbox.y1 + height * (index + 1)
        boxes.append(BoundingBox(bbox.x1, y1, bbox.x2, y2))
    return boxes


def _segment_operation_snapshot(row: sqlite3.Row) -> dict[str, object]:
    return {
        "id": row["id"],
        "segment_index": row["segment_index"],
        "source_text": row["source_text"],
        "translated_text": row["translated_text"],
        "edited_text": row["edited_text"],
        "bbox": [row["x1"], row["y1"], row["x2"], row["y2"]],
        "layout_bbox": [
            _row_value(row, "layout_x1"),
            _row_value(row, "layout_y1"),
            _row_value(row, "layout_x2"),
            _row_value(row, "layout_y2"),
        ],
        "export_enabled": bool(_row_value(row, "export_enabled", 1)),
        "translation_status": row["translation_status"],
        "review_status": row["review_status"],
        "layout_status": row["layout_status"],
        "layout_kind": _row_value(row, "layout_kind", "line") or "line",
        "layout_source": _row_value(row, "layout_source", "ocr") or "ocr",
        "is_active": bool(_row_value(row, "is_active", 1)),
        "notes": row["notes"],
    }


def _insert_layout_operation(
    conn: sqlite3.Connection,
    page_id: int,
    operation_type: str,
    source_segment_ids: Sequence[int],
    created_segment_ids: Sequence[int],
    payload: dict[str, object],
) -> int:
    cursor = conn.execute(
        """
        INSERT INTO layout_operations (page_id, operation_type, source_segment_ids, created_segment_ids, payload, status)
        VALUES (?, ?, ?, ?, ?, 'applied')
        """,
        (
            page_id,
            operation_type,
            json.dumps(list(source_segment_ids), ensure_ascii=False),
            json.dumps(list(created_segment_ids), ensure_ascii=False),
            json.dumps(payload, ensure_ascii=False),
        ),
    )
    return cursor.lastrowid


def _next_segment_index(conn: sqlite3.Connection, page_id: int) -> int:
    row = conn.execute("SELECT COALESCE(MAX(segment_index), -1) + 1 AS next_index FROM segments WHERE page_id = ?", (page_id,)).fetchone()
    return int(row["next_index"])


def _renumber_page_segments(conn: sqlite3.Connection, page_id: int) -> None:
    rows = conn.execute(
        """
        SELECT id, COALESCE(is_active, 1) AS is_active
        FROM segments
        WHERE page_id = ?
        ORDER BY COALESCE(is_active, 1) DESC, y1, x1, segment_index, id
        """,
        (page_id,),
    ).fetchall()
    offset = len(rows) + 1000
    for index, row in enumerate(rows):
        conn.execute("UPDATE segments SET segment_index = ? WHERE id = ?", (offset + index, row["id"]))
    active_rows = [row for row in rows if row["is_active"]]
    inactive_rows = [row for row in rows if not row["is_active"]]
    for index, row in enumerate(active_rows + inactive_rows):
        conn.execute("UPDATE segments SET segment_index = ?, updated_at = CURRENT_TIMESTAMP WHERE id = ?", (index, row["id"]))


def _get_segment_with_deep_candidate(conn: sqlite3.Connection, segment_id: int) -> sqlite3.Row:
    row = conn.execute(
        """
        SELECT
            s.*,
            c.id AS deep_candidate_id,
            c.candidate_text AS deep_candidate_text,
            c.note AS deep_candidate_note
        FROM segments s
        LEFT JOIN deep_translation_candidates c
            ON c.id = (
                SELECT id
                FROM deep_translation_candidates
                WHERE segment_id = s.id AND status = 'pending'
                ORDER BY created_at DESC, id DESC
                LIMIT 1
            )
        WHERE s.id = ?
        """,
        (segment_id,),
    ).fetchone()
    if row is None:
        raise ReviewServiceError(f"Segment {segment_id} not found")
    return row


def _get_pending_deep_candidate(conn: sqlite3.Connection, segment_id: int) -> sqlite3.Row | None:
    return conn.execute(
        """
        SELECT id, candidate_text, note
        FROM deep_translation_candidates
        WHERE segment_id = ? AND status = 'pending'
        ORDER BY created_at DESC, id DESC
        LIMIT 1
        """,
        (segment_id,),
    ).fetchone()


def _append_note(existing: str | None, note: str) -> str:
    existing = (existing or "").strip()
    if not existing:
        return note
    if note in existing:
        return existing
    return f"{existing}\n{note}"


def _get_document_profile(conn: sqlite3.Connection, document_id: int) -> dict[str, str]:
    row = conn.execute(
        """
        SELECT domain, document_type
        FROM documents
        WHERE id = ?
        """,
        (document_id,),
    ).fetchone()
    return {
        "domain": (row["domain"] if row else None) or "apparel",
        "document_type": (row["document_type"] if row else None) or "production_spec",
    }


def _upsert_translation_memory(
    conn: sqlite3.Connection,
    source_text: str,
    target_text: str,
    domain: str | None = None,
    document_type: str | None = None,
) -> None:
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
            SET target_text = ?,
                domain = ?,
                document_type = ?,
                approved = 1,
                usage_count = usage_count + 1,
                updated_at = CURRENT_TIMESTAMP
            WHERE id = ?
            """,
            (target_text, domain, document_type, existing["id"]),
        )
        return

    conn.execute(
        """
        INSERT INTO translation_memory (source_text, target_text, domain, document_type, approved, usage_count)
        VALUES (?, ?, ?, ?, 1, 1)
        """,
        (source_text, target_text, domain, document_type),
    )
