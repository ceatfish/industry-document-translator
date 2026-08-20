from __future__ import annotations

import json
import sqlite3
from pathlib import Path

DEFAULT_DOCUMENT_DOMAIN = "apparel"
DEFAULT_DOCUMENT_TYPE = "production_spec"
DEFAULT_PROFILE_NOTE = "服装/纺织外贸工艺单、工艺说明、装箱/尺码/部件文本；服装缩写优先按服装结构语境理解。"
DEFAULT_PROFILE_SOURCE = "auto_default"

_APPAREL_SEED_TERMS = [
    {
        "source_term": "CF",
        "target_term": "前中",
        "forbidden_terms": "碳纤维",
        "note": "服装缩写：Center Front。不是 Carbon Fiber。",
        "priority": 10,
    },
    {
        "source_term": "CB",
        "target_term": "后中",
        "forbidden_terms": "",
        "note": "服装缩写：Center Back。",
        "priority": 10,
    },
    {
        "source_term": "HPS",
        "target_term": "肩高点",
        "forbidden_terms": "",
        "note": "服装缩写：High Point Shoulder。",
        "priority": 10,
    },
    {
        "source_term": "SS",
        "target_term": "侧缝",
        "forbidden_terms": "",
        "note": "服装缩写：Side Seam。",
        "priority": 10,
    },
]


SCHEMA = """
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS documents (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    filename TEXT NOT NULL,
    source_path TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'uploaded',
    cancel_requested INTEGER NOT NULL DEFAULT 0,
    domain TEXT NOT NULL DEFAULT 'apparel',
    document_type TEXT NOT NULL DEFAULT 'production_spec',
    profile_note TEXT,
    profile_source TEXT NOT NULL DEFAULT 'auto_default',
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS pages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    document_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    page_index INTEGER NOT NULL,
    image_path TEXT NOT NULL,
    translated_image_path TEXT,
    layout_image_path TEXT,
    translation_context TEXT,
    width INTEGER NOT NULL,
    height INTEGER NOT NULL,
    status TEXT NOT NULL DEFAULT 'rendered',
    UNIQUE(document_id, page_index)
);

CREATE TABLE IF NOT EXISTS segments (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    document_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    page_id INTEGER NOT NULL REFERENCES pages(id) ON DELETE CASCADE,
    segment_index INTEGER NOT NULL,
    source_text TEXT NOT NULL,
    translated_text TEXT,
    edited_text TEXT,
    x1 REAL NOT NULL,
    y1 REAL NOT NULL,
    x2 REAL NOT NULL,
    y2 REAL NOT NULL,
    layout_x1 REAL,
    layout_y1 REAL,
    layout_x2 REAL,
    layout_y2 REAL,
    ocr_confidence REAL DEFAULT 1.0,
    translation_status TEXT NOT NULL DEFAULT 'pending',
    review_status TEXT NOT NULL DEFAULT 'unreviewed',
    layout_status TEXT NOT NULL DEFAULT 'pending',
    export_enabled INTEGER NOT NULL DEFAULT 1,
    layout_kind TEXT NOT NULL DEFAULT 'line',
    layout_group_key TEXT,
    layout_row INTEGER,
    layout_column INTEGER,
    layout_rowspan INTEGER NOT NULL DEFAULT 1,
    layout_colspan INTEGER NOT NULL DEFAULT 1,
    layout_confidence REAL DEFAULT 1.0,
    layout_metadata TEXT,
    layout_source TEXT NOT NULL DEFAULT 'ocr',
    is_active INTEGER NOT NULL DEFAULT 1,
    notes TEXT,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    UNIQUE(page_id, segment_index)
);

CREATE TABLE IF NOT EXISTS terms (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    source_term TEXT NOT NULL,
    target_term TEXT NOT NULL,
    domain TEXT,
    category TEXT,
    forbidden_terms TEXT,
    note TEXT,
    priority INTEGER NOT NULL DEFAULT 100,
    enabled INTEGER NOT NULL DEFAULT 1,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS translation_memory (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    source_text TEXT NOT NULL,
    target_text TEXT NOT NULL,
    domain TEXT,
    document_type TEXT,
    approved INTEGER NOT NULL DEFAULT 1,
    usage_count INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS style_rules (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    rule_text TEXT NOT NULL,
    domain TEXT,
    enabled INTEGER NOT NULL DEFAULT 1
);

CREATE TABLE IF NOT EXISTS ai_runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    document_id INTEGER REFERENCES documents(id) ON DELETE SET NULL,
    provider TEXT NOT NULL,
    model TEXT NOT NULL,
    task_type TEXT NOT NULL,
    input_summary TEXT,
    output_summary TEXT,
    token_usage TEXT,
    latency_ms INTEGER,
    status TEXT NOT NULL,
    error TEXT,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS deep_translation_candidates (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    segment_id INTEGER NOT NULL REFERENCES segments(id) ON DELETE CASCADE,
    candidate_text TEXT NOT NULL,
    provider TEXT NOT NULL DEFAULT 'doubao-ark',
    model TEXT,
    status TEXT NOT NULL DEFAULT 'pending',
    note TEXT,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS layout_operations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    page_id INTEGER NOT NULL REFERENCES pages(id) ON DELETE CASCADE,
    operation_type TEXT NOT NULL,
    source_segment_ids TEXT NOT NULL,
    created_segment_ids TEXT NOT NULL,
    payload TEXT,
    status TEXT NOT NULL DEFAULT 'applied',
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_layout_operations_page_created
ON layout_operations(page_id, created_at);

CREATE INDEX IF NOT EXISTS idx_deep_translation_candidates_segment_status
ON deep_translation_candidates(segment_id, status, created_at);

CREATE INDEX IF NOT EXISTS idx_terms_source_enabled
ON terms(source_term, enabled);

CREATE INDEX IF NOT EXISTS idx_terms_domain_enabled
ON terms(domain, enabled);

CREATE INDEX IF NOT EXISTS idx_translation_memory_source_approved
ON translation_memory(source_text, approved);
"""


class ClosingConnection(sqlite3.Connection):
    def __exit__(self, exc_type, exc_value, traceback):
        try:
            return super().__exit__(exc_type, exc_value, traceback)
        finally:
            self.close()


def connect(db_path: str | Path) -> sqlite3.Connection:
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, timeout=30, factory=ClosingConnection)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA busy_timeout = 30000")
    return conn


def init_db(db_path: str | Path) -> None:
    with connect(db_path) as conn:
        conn.executescript(SCHEMA)
        _migrate_pages_translation_context(conn)
        _migrate_pages_layout_image_path(conn)
        _migrate_segments_export_enabled(conn)
        _migrate_segments_layout_metadata(conn)
        _migrate_segments_manual_layout_fields(conn)
        _migrate_segments_layout_bbox_fields(conn)
        _migrate_layout_operations(conn)
        _migrate_manual_position_layout_boxes(conn)
        _migrate_documents_profile(conn)
        _migrate_documents_cancel_requested(conn)
        _seed_apparel_abbreviation_terms(conn)


def _migrate_pages_translation_context(conn: sqlite3.Connection) -> None:
    columns = {row["name"] for row in conn.execute("PRAGMA table_info(pages)")}
    if "translation_context" not in columns:
        conn.execute("ALTER TABLE pages ADD COLUMN translation_context TEXT")


def _migrate_pages_layout_image_path(conn: sqlite3.Connection) -> None:
    columns = {row["name"] for row in conn.execute("PRAGMA table_info(pages)")}
    if "layout_image_path" not in columns:
        conn.execute("ALTER TABLE pages ADD COLUMN layout_image_path TEXT")


def _migrate_segments_export_enabled(conn: sqlite3.Connection) -> None:
    columns = {row["name"] for row in conn.execute("PRAGMA table_info(segments)")}
    if "export_enabled" not in columns:
        conn.execute("ALTER TABLE segments ADD COLUMN export_enabled INTEGER NOT NULL DEFAULT 1")


def _migrate_segments_layout_metadata(conn: sqlite3.Connection) -> None:
    columns = {row["name"] for row in conn.execute("PRAGMA table_info(segments)")}
    migrations = {
        "layout_kind": "ALTER TABLE segments ADD COLUMN layout_kind TEXT NOT NULL DEFAULT 'line'",
        "layout_group_key": "ALTER TABLE segments ADD COLUMN layout_group_key TEXT",
        "layout_row": "ALTER TABLE segments ADD COLUMN layout_row INTEGER",
        "layout_column": "ALTER TABLE segments ADD COLUMN layout_column INTEGER",
        "layout_rowspan": "ALTER TABLE segments ADD COLUMN layout_rowspan INTEGER NOT NULL DEFAULT 1",
        "layout_colspan": "ALTER TABLE segments ADD COLUMN layout_colspan INTEGER NOT NULL DEFAULT 1",
        "layout_confidence": "ALTER TABLE segments ADD COLUMN layout_confidence REAL DEFAULT 1.0",
        "layout_metadata": "ALTER TABLE segments ADD COLUMN layout_metadata TEXT",
    }
    for column, statement in migrations.items():
        if column not in columns:
            conn.execute(statement)


def _migrate_segments_manual_layout_fields(conn: sqlite3.Connection) -> None:
    columns = {row["name"] for row in conn.execute("PRAGMA table_info(segments)")}
    migrations = {
        "layout_source": "ALTER TABLE segments ADD COLUMN layout_source TEXT NOT NULL DEFAULT 'ocr'",
        "is_active": "ALTER TABLE segments ADD COLUMN is_active INTEGER NOT NULL DEFAULT 1",
    }
    for column, statement in migrations.items():
        if column not in columns:
            conn.execute(statement)


def _migrate_segments_layout_bbox_fields(conn: sqlite3.Connection) -> None:
    columns = {row["name"] for row in conn.execute("PRAGMA table_info(segments)")}
    migrations = {
        "layout_x1": "ALTER TABLE segments ADD COLUMN layout_x1 REAL",
        "layout_y1": "ALTER TABLE segments ADD COLUMN layout_y1 REAL",
        "layout_x2": "ALTER TABLE segments ADD COLUMN layout_x2 REAL",
        "layout_y2": "ALTER TABLE segments ADD COLUMN layout_y2 REAL",
    }
    for column, statement in migrations.items():
        if column not in columns:
            conn.execute(statement)


def _migrate_layout_operations(conn: sqlite3.Connection) -> None:
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS layout_operations (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            page_id INTEGER NOT NULL REFERENCES pages(id) ON DELETE CASCADE,
            operation_type TEXT NOT NULL,
            source_segment_ids TEXT NOT NULL,
            created_segment_ids TEXT NOT NULL,
            payload TEXT,
            status TEXT NOT NULL DEFAULT 'applied',
            created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
        )
        """
    )
    conn.execute(
        """
        CREATE INDEX IF NOT EXISTS idx_layout_operations_page_created
        ON layout_operations(page_id, created_at)
        """
    )


def _migrate_manual_position_layout_boxes(conn: sqlite3.Connection) -> None:
    columns = {row["name"] for row in conn.execute("PRAGMA table_info(segments)")}
    if not {"layout_x1", "layout_y1", "layout_x2", "layout_y2"}.issubset(columns):
        return
    operations = conn.execute(
        """
        SELECT id, payload
        FROM layout_operations
        WHERE operation_type = 'manual_position' AND status = 'applied'
        ORDER BY created_at, id
        """
    ).fetchall()
    first_before: dict[int, list[float]] = {}
    latest_after: dict[int, list[float]] = {}
    for operation in operations:
        try:
            payload = json.loads(operation["payload"] or "{}")
        except json.JSONDecodeError:
            continue
        before_items = payload.get("before")
        after_items = payload.get("after")
        if isinstance(before_items, dict):
            before_items = [before_items]
        if isinstance(after_items, dict):
            after_items = [after_items]
        if not isinstance(before_items, list) or not isinstance(after_items, list):
            continue
        for item in before_items:
            segment_id, bbox = _manual_position_snapshot_bbox(item)
            if segment_id is not None and bbox is not None and segment_id not in first_before:
                first_before[segment_id] = bbox
        for item in after_items:
            segment_id, bbox = _manual_position_snapshot_bbox(item)
            if segment_id is not None and bbox is not None:
                latest_after[segment_id] = bbox

    for segment_id, layout_bbox in latest_after.items():
        source_bbox = first_before.get(segment_id)
        if source_bbox is None:
            continue
        row = conn.execute(
            """
            SELECT layout_x1, layout_y1, layout_x2, layout_y2
            FROM segments
            WHERE id = ? AND COALESCE(is_active, 1) = 1
            """,
            (segment_id,),
        ).fetchone()
        if row is None or any(row[column] is not None for column in row.keys()):
            continue
        conn.execute(
            """
            UPDATE segments
            SET x1 = ?, y1 = ?, x2 = ?, y2 = ?,
                layout_x1 = ?, layout_y1 = ?, layout_x2 = ?, layout_y2 = ?
            WHERE id = ?
            """,
            (*source_bbox, *layout_bbox, segment_id),
        )


def _manual_position_snapshot_bbox(item) -> tuple[int | None, list[float] | None]:
    if not isinstance(item, dict):
        return None, None
    try:
        segment_id = int(item["id"])
        bbox = [float(value) for value in item["bbox"]]
    except (KeyError, TypeError, ValueError):
        return None, None
    if len(bbox) != 4 or bbox[2] <= bbox[0] or bbox[3] <= bbox[1]:
        return None, None
    return segment_id, bbox


def _migrate_documents_profile(conn: sqlite3.Connection) -> None:
    columns = {row["name"] for row in conn.execute("PRAGMA table_info(documents)")}
    if "domain" not in columns:
        conn.execute(f"ALTER TABLE documents ADD COLUMN domain TEXT NOT NULL DEFAULT '{DEFAULT_DOCUMENT_DOMAIN}'")
    if "document_type" not in columns:
        conn.execute(f"ALTER TABLE documents ADD COLUMN document_type TEXT NOT NULL DEFAULT '{DEFAULT_DOCUMENT_TYPE}'")
    if "profile_note" not in columns:
        conn.execute("ALTER TABLE documents ADD COLUMN profile_note TEXT")
    if "profile_source" not in columns:
        conn.execute(f"ALTER TABLE documents ADD COLUMN profile_source TEXT NOT NULL DEFAULT '{DEFAULT_PROFILE_SOURCE}'")
    conn.execute(
        """
        UPDATE documents
        SET profile_note = ?
        WHERE profile_note IS NULL OR TRIM(profile_note) = ''
        """,
        (DEFAULT_PROFILE_NOTE,),
    )


def _migrate_documents_cancel_requested(conn: sqlite3.Connection) -> None:
    columns = {row["name"] for row in conn.execute("PRAGMA table_info(documents)")}
    if "cancel_requested" not in columns:
        conn.execute("ALTER TABLE documents ADD COLUMN cancel_requested INTEGER NOT NULL DEFAULT 0")


def _seed_apparel_abbreviation_terms(conn: sqlite3.Connection) -> None:
    for term in _APPAREL_SEED_TERMS:
        existing = conn.execute(
            """
            SELECT id, enabled
            FROM terms
            WHERE source_term = ? AND COALESCE(domain, '') = ?
            ORDER BY enabled DESC, updated_at DESC
            LIMIT 1
            """,
            (term["source_term"], DEFAULT_DOCUMENT_DOMAIN),
        ).fetchone()
        values = (
            term["target_term"],
            "服装缩写",
            term["forbidden_terms"] or None,
            term["note"],
            term["priority"],
        )
        if existing:
            continue
        conn.execute(
            """
            INSERT INTO terms (source_term, target_term, domain, category, forbidden_terms, note, priority, enabled)
            VALUES (?, ?, ?, ?, ?, ?, ?, 1)
            """,
            (
                term["source_term"],
                term["target_term"],
                DEFAULT_DOCUMENT_DOMAIN,
                "服装缩写",
                term["forbidden_terms"] or None,
                term["note"],
                term["priority"],
            ),
        )
