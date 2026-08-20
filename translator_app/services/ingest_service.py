from __future__ import annotations

import re
import shutil
import sqlite3
from pathlib import Path

from fastapi import UploadFile

from translator_app.models.database import (
    DEFAULT_DOCUMENT_DOMAIN,
    DEFAULT_DOCUMENT_TYPE,
    DEFAULT_PROFILE_NOTE,
    DEFAULT_PROFILE_SOURCE,
    connect,
)

SUPPORTED_EXTENSIONS = {".pdf", ".xlsx", ".xlsm"}


class IngestServiceError(ValueError):
    pass


def create_uploaded_document(db_path: str | Path, upload_dir: str | Path, upload_file: UploadFile) -> int:
    original_name = Path(upload_file.filename or "uploaded_document").name
    extension = Path(original_name).suffix.lower()
    if extension not in SUPPORTED_EXTENSIONS:
        supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise IngestServiceError(f"Unsupported file type: {extension or 'unknown'}. Supported: {supported}")

    upload_dir = Path(upload_dir)
    upload_dir.mkdir(parents=True, exist_ok=True)

    with connect(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO documents (filename, source_path, status, domain, document_type, profile_note, profile_source)
            VALUES (?, '', 'uploaded', ?, ?, ?, ?)
            """,
            (
                original_name,
                DEFAULT_DOCUMENT_DOMAIN,
                DEFAULT_DOCUMENT_TYPE,
                DEFAULT_PROFILE_NOTE,
                DEFAULT_PROFILE_SOURCE,
            ),
        )
        document_id = cursor.lastrowid
        stored_name = f"{document_id:06d}_{_safe_filename(original_name)}"
        stored_path = upload_dir / stored_name

        try:
            with stored_path.open("wb") as target:
                shutil.copyfileobj(upload_file.file, target)
        except Exception:
            conn.execute("DELETE FROM documents WHERE id = ?", (document_id,))
            conn.commit()
            raise

        conn.execute(
            """
            UPDATE documents
            SET source_path = ?, updated_at = CURRENT_TIMESTAMP
            WHERE id = ?
            """,
            (str(stored_path), document_id),
        )
        conn.commit()
        return document_id


def get_document(conn: sqlite3.Connection, document_id: int) -> sqlite3.Row:
    row = conn.execute(
        """
        SELECT *
        FROM documents
        WHERE id = ?
        """,
        (document_id,),
    ).fetchone()
    if row is None:
        raise IngestServiceError(f"Document {document_id} not found")
    return row


def _safe_filename(filename: str) -> str:
    stem = Path(filename).stem.strip() or "document"
    suffix = Path(filename).suffix.lower()
    stem = re.sub(r"[^0-9A-Za-z._\-一-鿿]+", "_", stem).strip("._-") or "document"
    return f"{stem[:80]}{suffix}"
