from __future__ import annotations

import shutil
from pathlib import Path

from translator_app.models.database import connect
from translator_app.settings import AppSettings


class DocumentServiceError(ValueError):
    pass


def delete_document(settings: AppSettings, document_id: int) -> None:
    source_path: Path | None = None
    with connect(settings.db_path) as conn:
        document = conn.execute(
            """
            SELECT source_path
            FROM documents
            WHERE id = ?
            """,
            (document_id,),
        ).fetchone()
        if document is not None and document["source_path"]:
            source_path = Path(document["source_path"])
        conn.execute("DELETE FROM documents WHERE id = ?", (document_id,))
        conn.commit()

    if source_path is not None:
        _remove_upload_file(source_path, settings.upload_dir)
    _remove_upload_files_by_document_id(settings.upload_dir, document_id)
    _remove_directory(settings.project_dir / str(document_id), settings.project_dir)
    _remove_directory(settings.export_dir / str(document_id), settings.export_dir)


def _remove_upload_file(path: Path, upload_dir: Path) -> None:
    if not path:
        return
    resolved_path = _resolve_path(path)
    resolved_upload_dir = _resolve_path(upload_dir)
    if not _is_inside(resolved_path, resolved_upload_dir):
        return
    if resolved_path.exists() and resolved_path.is_file():
        resolved_path.unlink()


def _remove_upload_files_by_document_id(upload_dir: Path, document_id: int) -> None:
    resolved_upload_dir = _resolve_path(upload_dir)
    if not resolved_upload_dir.exists() or not resolved_upload_dir.is_dir():
        return
    prefix = f"{document_id:06d}_"
    for path in resolved_upload_dir.iterdir():
        if path.is_file() and path.name.startswith(prefix):
            path.unlink()


def _remove_directory(path: Path, allowed_parent: Path) -> None:
    resolved_path = _resolve_path(path)
    resolved_parent = _resolve_path(allowed_parent)
    if not _is_inside(resolved_path, resolved_parent):
        return
    if resolved_path.exists() and resolved_path.is_dir():
        shutil.rmtree(resolved_path)


def _resolve_path(path: Path) -> Path:
    if path.is_absolute():
        return path.resolve()
    return (Path.cwd() / path).resolve()


def _is_inside(path: Path, parent: Path) -> bool:
    return path == parent or parent in path.parents
