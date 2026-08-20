from __future__ import annotations

from dataclasses import replace
from time import perf_counter
from pathlib import Path
from urllib.parse import urlencode

import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from translator_app.logging_config import configure_logging
from translator_app.models.database import (
    DEFAULT_DOCUMENT_DOMAIN,
    DEFAULT_DOCUMENT_TYPE,
    DEFAULT_PROFILE_NOTE,
    connect,
    init_db,
)
from translator_app.services.config_service import (
    ConfigServiceError,
    mask_secret,
    save_deep_translation_config,
    save_translation_config,
)
from translator_app.services.document_service import DocumentServiceError, delete_document
from translator_app.services.export_service import (
    ExportServiceError,
    export_document_pdf,
    get_export_pdf_path,
    get_layout_page_image,
    get_translated_page_image,
)
from translator_app.services.ingest_service import IngestServiceError, create_uploaded_document
from translator_app.services.knowledge_service import (
    ImportSummary,
    KnowledgeServiceError,
    batch_delete_candidate_terms,
    batch_set_terms_enabled,
    create_or_update_term,
    extract_candidate_terms,
    get_knowledge_overview,
    import_glossary_file,
    import_translation_memory_file,
    set_term_enabled,
)
from translator_app.services.pipeline_service import (
    PipelineCancelled,
    PipelineServiceError,
    continue_process_document,
    process_document,
    reprocess_document_pages,
    request_document_cancellation,
    translate_document_after_ocr_review,
)
from translator_app.services.translation_service import (
    TranslationServiceError,
    deep_translate_segment_candidate,
    has_deep_translation_api_key,
    has_real_api_key,
    test_deep_translation_api,
    test_translation_api,
    translate_segments_for_document,
)
from translator_app.services.usage_service import get_token_usage_overview
from translator_app.services.review_service import (
    DOCUMENT_PROFILE_OPTIONS,
    ReviewServiceError,
    adopt_deep_translation_candidate_and_confirm,
    batch_hide_ref_field_segments,
    confirm_segment,
    edit_segment,
    get_pending_page_segment_ids,
    get_review_document,
    get_review_page,
    hide_page_segments,
    merge_page_segments,
    reset_page_layout_bboxes,
    reset_segment_layout_bbox,
    restore_page_export_segments,
    set_page_segments_export_enabled,
    set_segment_export_enabled,
    split_segment,
    stage_deep_translation_candidate,
    undo_last_layout_operation,
    update_document_profile,
    update_page_segment_bboxes,
)
from translator_app.settings import AppSettings, get_settings

BASE_DIR = Path(__file__).resolve().parent
TEMPLATES_DIR = BASE_DIR / "templates"
STATIC_DIR = BASE_DIR / "static"

settings = get_settings()
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))


def _static_version(path: str) -> str:
    asset_path = STATIC_DIR / path.lstrip("/")
    try:
        return str(int(asset_path.stat().st_mtime))
    except OSError:
        return "0"


templates.env.globals["static_version"] = _static_version


def create_app(app_settings: AppSettings | None = None) -> FastAPI:
    app_settings = app_settings or settings
    app_settings.ensure_directories()
    configure_logging(app_settings.log_level)
    init_db(app_settings.db_path)

    app = FastAPI(title="行业文档智能翻译软件")
    app.state.settings = app_settings
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/")
    def index(request: Request, error: str | None = None):
        return templates.TemplateResponse(
            request,
            "index.html",
            {
                "documents": _list_documents(app_settings),
                "document_profile_options": DOCUMENT_PROFILE_OPTIONS,
                "error": error,
            },
        )

    @app.get("/documents/progress")
    def documents_progress():
        return JSONResponse({"documents": _list_documents(app_settings)})

    @app.get("/settings")
    def settings_page(
        request: Request,
        saved: int = 0,
        test_status: str | None = None,
        test_message: str | None = None,
    ):
        current = get_settings()
        return templates.TemplateResponse(
            request,
            "settings.html",
            {
                "settings": current,
                "api_key_masked": mask_secret(current.translation_api_key),
                "saved": bool(saved),
                "api_configured": has_real_api_key(current),
                "deep_api_key_masked": mask_secret(current.deep_translation_api_key),
                "deep_api_configured": has_deep_translation_api_key(current),
                "document_profile_options": DOCUMENT_PROFILE_OPTIONS,
                "usage_overview": get_token_usage_overview(current.db_path),
                "test_status": test_status,
                "test_message": test_message,
            },
        )

    @app.get("/knowledge")
    def knowledge_page(
        request: Request,
        imported: str | None = None,
        imported_count: int = 0,
        updated_count: int = 0,
        skipped_count: int = 0,
        error: str | None = None,
    ):
        return templates.TemplateResponse(
            request,
            "knowledge.html",
            {
                "overview": get_knowledge_overview(app_settings.db_path),
                "imported": imported,
                "imported_count": imported_count,
                "updated_count": updated_count,
                "skipped_count": skipped_count,
                "error": error,
            },
        )

    @app.post("/knowledge/import-glossary")
    def import_glossary(file: UploadFile = File(...), domain: str = Form("")):
        try:
            summary = import_glossary_file(app_settings.db_path, file, domain)
        except KnowledgeServiceError as exc:
            return RedirectResponse(url=_knowledge_error_url(str(exc)), status_code=303)
        return RedirectResponse(url=_knowledge_result_url("glossary", summary), status_code=303)

    @app.post("/knowledge/import-memory")
    def import_memory(
        file: UploadFile = File(...),
        domain: str = Form(""),
        document_type: str = Form(""),
    ):
        try:
            summary = import_translation_memory_file(app_settings.db_path, file, domain, document_type)
        except KnowledgeServiceError as exc:
            return RedirectResponse(url=_knowledge_error_url(str(exc)), status_code=303)
        return RedirectResponse(url=_knowledge_result_url("memory", summary), status_code=303)

    @app.post("/knowledge/extract-terms")
    def extract_terms_from_memory():
        try:
            summary = extract_candidate_terms(app_settings)
        except KnowledgeServiceError as exc:
            return RedirectResponse(url=_knowledge_error_url(str(exc)), status_code=303)
        return RedirectResponse(url=_knowledge_result_url("candidates", summary), status_code=303)

    @app.post("/knowledge/terms")
    def create_knowledge_term(
        source_term: str = Form(""),
        target_term: str = Form(""),
        domain: str = Form(""),
        category: str = Form(""),
        forbidden_terms: str = Form(""),
        note: str = Form(""),
        priority: str = Form("100"),
        enabled: str = Form("1"),
    ):
        try:
            summary = create_or_update_term(
                app_settings.db_path,
                source_term=source_term,
                target_term=target_term,
                domain=domain,
                category=category,
                forbidden_terms=forbidden_terms,
                note=note,
                priority=priority,
                enabled=enabled == "1",
            )
        except KnowledgeServiceError as exc:
            return RedirectResponse(url=_knowledge_error_url(str(exc)), status_code=303)
        return RedirectResponse(url=_knowledge_result_url("term", summary), status_code=303)

    @app.post("/knowledge/terms/batch-enable")
    async def batch_enable_knowledge_terms(request: Request):
        try:
            term_ids = await _form_int_list(request, "term_ids")
            updated = batch_set_terms_enabled(app_settings.db_path, term_ids, True)
        except KnowledgeServiceError as exc:
            return RedirectResponse(url=_knowledge_error_url(str(exc)), status_code=303)
        return RedirectResponse(url=_knowledge_result_url("terms", _summary_updated(updated)), status_code=303)

    @app.post("/knowledge/terms/batch-disable")
    async def batch_disable_knowledge_terms(request: Request):
        try:
            term_ids = await _form_int_list(request, "term_ids")
            updated = batch_set_terms_enabled(app_settings.db_path, term_ids, False)
        except KnowledgeServiceError as exc:
            return RedirectResponse(url=_knowledge_error_url(str(exc)), status_code=303)
        return RedirectResponse(url=_knowledge_result_url("terms", _summary_updated(updated)), status_code=303)

    @app.post("/knowledge/terms/batch-delete-candidates")
    async def batch_delete_knowledge_candidates(request: Request):
        try:
            term_ids = await _form_int_list(request, "term_ids")
            updated = batch_delete_candidate_terms(app_settings.db_path, term_ids)
        except KnowledgeServiceError as exc:
            return RedirectResponse(url=_knowledge_error_url(str(exc)), status_code=303)
        return RedirectResponse(url=_knowledge_result_url("terms", _summary_updated(updated)), status_code=303)

    @app.post("/knowledge/terms/{term_id}/approve")
    def approve_knowledge_term(term_id: int):
        try:
            set_term_enabled(app_settings.db_path, term_id, True)
        except KnowledgeServiceError as exc:
            return RedirectResponse(url=_knowledge_error_url(str(exc)), status_code=303)
        return RedirectResponse(url="/knowledge", status_code=303)

    @app.post("/knowledge/terms/{term_id}/disable")
    def disable_knowledge_term(term_id: int):
        try:
            set_term_enabled(app_settings.db_path, term_id, False)
        except KnowledgeServiceError as exc:
            return RedirectResponse(url=_knowledge_error_url(str(exc)), status_code=303)
        return RedirectResponse(url="/knowledge", status_code=303)

    @app.post("/settings")
    def save_settings(
        translation_api_base_url: str = Form(...),
        translation_api_key: str = Form(""),
        translation_model: str = Form(...),
        translation_temperature: str = Form("0.2"),
        clear_api_key: bool = Form(False),
        pdf_adaptive_background_fill: bool = Form(False),
        deep_translation_api_base_url: str = Form(...),
        deep_translation_api_key: str = Form(""),
        deep_translation_model: str = Form(...),
        deep_translation_temperature: str = Form("0.1"),
        clear_deep_translation_api_key: bool = Form(False),
    ):
        nonlocal app_settings
        try:
            save_translation_config(
                base_url=translation_api_base_url,
                api_key=translation_api_key,
                model=translation_model,
                temperature=translation_temperature,
                clear_api_key=clear_api_key,
                pdf_adaptive_background_fill=pdf_adaptive_background_fill,
            )
            save_deep_translation_config(
                base_url=deep_translation_api_base_url,
                api_key=deep_translation_api_key,
                model=deep_translation_model,
                temperature=deep_translation_temperature,
                clear_api_key=clear_deep_translation_api_key,
            )
        except ConfigServiceError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        refreshed = get_settings()
        app.state.settings = refreshed
        app_settings = refreshed
        return RedirectResponse(url="/settings?saved=1", status_code=303)

    @app.post("/settings/test-api")
    def test_api_settings(
        request: Request,
        translation_api_base_url: str = Form(...),
        translation_api_key: str = Form(""),
        translation_model: str = Form(...),
        translation_temperature: str = Form("0.2"),
        clear_api_key: bool = Form(False),
        pdf_adaptive_background_fill: bool = Form(False),
        deep_translation_api_base_url: str = Form(""),
        deep_translation_api_key: str = Form(""),
        deep_translation_model: str = Form(""),
        deep_translation_temperature: str = Form("0.1"),
        clear_deep_translation_api_key: bool = Form(False),
    ):
        current = get_settings()
        try:
            temperature_value = float(translation_temperature)
        except ValueError:
            candidate = current
            test_status = "failed"
            test_message = "Temperature 必须是数字。"
        else:
            candidate = replace(
                current,
                translation_api_base_url=translation_api_base_url.strip().rstrip("/"),
                translation_api_key="" if clear_api_key else translation_api_key.strip() or current.translation_api_key,
                translation_model=translation_model.strip(),
                translation_temperature=temperature_value,
                pdf_adaptive_background_fill=pdf_adaptive_background_fill,
                deep_translation_api_base_url=(deep_translation_api_base_url.strip().rstrip("/") or current.deep_translation_api_base_url),
                deep_translation_api_key=""
                if clear_deep_translation_api_key
                else deep_translation_api_key.strip() or current.deep_translation_api_key,
                deep_translation_model=deep_translation_model.strip() or current.deep_translation_model,
                deep_translation_temperature=float(deep_translation_temperature or current.deep_translation_temperature),
            )
            try:
                result = test_translation_api(candidate)
            except Exception as exc:
                test_status = "failed"
                test_message = str(exc)
            else:
                test_status = "success"
                test_message = f"API 连接成功，测试译文：{result[:120]}"

        return templates.TemplateResponse(
            request,
            "settings.html",
            {
                "settings": candidate,
                "api_key_masked": mask_secret(candidate.translation_api_key),
                "saved": False,
                "api_configured": has_real_api_key(candidate),
                "deep_api_key_masked": mask_secret(candidate.deep_translation_api_key),
                "deep_api_configured": has_deep_translation_api_key(candidate),
                "usage_overview": get_token_usage_overview(candidate.db_path),
                "test_status": test_status,
                "test_message": test_message,
            },
        )

    @app.post("/settings/test-deep-api")
    def test_deep_api_settings(
        request: Request,
        translation_api_base_url: str = Form(""),
        translation_api_key: str = Form(""),
        translation_model: str = Form(""),
        translation_temperature: str = Form("0.2"),
        clear_api_key: bool = Form(False),
        pdf_adaptive_background_fill: bool = Form(False),
        deep_translation_api_base_url: str = Form(...),
        deep_translation_api_key: str = Form(""),
        deep_translation_model: str = Form(...),
        deep_translation_temperature: str = Form("0.1"),
        clear_deep_translation_api_key: bool = Form(False),
    ):
        current = get_settings()
        try:
            deep_temperature_value = float(deep_translation_temperature)
        except ValueError:
            candidate = current
            test_status = "failed"
            test_message = "深度校对 Temperature 必须是数字。"
        else:
            candidate = replace(
                current,
                translation_api_base_url=(translation_api_base_url.strip().rstrip("/") or current.translation_api_base_url),
                translation_api_key="" if clear_api_key else translation_api_key.strip() or current.translation_api_key,
                translation_model=translation_model.strip() or current.translation_model,
                translation_temperature=float(translation_temperature or current.translation_temperature),
                pdf_adaptive_background_fill=pdf_adaptive_background_fill,
                deep_translation_api_base_url=deep_translation_api_base_url.strip().rstrip("/"),
                deep_translation_api_key=""
                if clear_deep_translation_api_key
                else deep_translation_api_key.strip() or current.deep_translation_api_key,
                deep_translation_model=deep_translation_model.strip(),
                deep_translation_temperature=deep_temperature_value,
            )
            started = perf_counter()
            try:
                result = test_deep_translation_api(candidate)
            except Exception as exc:
                elapsed = perf_counter() - started
                test_status = "failed"
                test_message = f"{exc}（耗时 {elapsed:.1f} 秒）"
            else:
                elapsed = perf_counter() - started
                test_status = "success"
                slow_hint = "，响应偏慢，正式生成候选可能等待更久" if elapsed >= 5 else ""
                test_message = f"深度校对 API 连接成功，轻量测试返回：{result[:120]}（耗时 {elapsed:.1f} 秒{slow_hint}）"

        return templates.TemplateResponse(
            request,
            "settings.html",
            {
                "settings": candidate,
                "api_key_masked": mask_secret(candidate.translation_api_key),
                "saved": False,
                "api_configured": has_real_api_key(candidate),
                "deep_api_key_masked": mask_secret(candidate.deep_translation_api_key),
                "deep_api_configured": has_deep_translation_api_key(candidate),
                "usage_overview": get_token_usage_overview(candidate.db_path),
                "test_status": test_status,
                "test_message": test_message,
            },
        )

    @app.post("/documents/upload")
    def upload_document(file: UploadFile = File(...)):
        try:
            document_id = create_uploaded_document(app_settings.db_path, app_settings.upload_dir, file)
        except IngestServiceError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return RedirectResponse(url="/", status_code=303)

    @app.post("/documents/{document_id}/process")
    def process_uploaded_document(document_id: int, page_range: str = Form("")):
        try:
            parsed_range = _parse_page_range(page_range)
            process_document(app_settings, document_id, parsed_range)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except PipelineCancelled:
            return RedirectResponse(url="/", status_code=303)
        except PipelineServiceError as exc:
            return RedirectResponse(url=_index_error_url(str(exc)), status_code=303)
        return RedirectResponse(url=f"/documents/{document_id}/review", status_code=303)

    @app.post("/documents/{document_id}/continue")
    def continue_uploaded_document(document_id: int, page_range: str = Form("")):
        try:
            parsed_range = _parse_page_range(page_range)
            continue_process_document(app_settings, document_id, parsed_range)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except PipelineCancelled:
            return RedirectResponse(url="/", status_code=303)
        except PipelineServiceError as exc:
            return RedirectResponse(url=_index_error_url(str(exc)), status_code=303)
        return RedirectResponse(url=f"/documents/{document_id}/review", status_code=303)

    @app.post("/documents/{document_id}/reprocess")
    def reprocess_uploaded_document(document_id: int, page_range: str = Form(""), return_to: str = Form("")):
        try:
            parsed_range = _parse_page_range(page_range)
            reprocess_document_pages(app_settings, document_id, parsed_range)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except PipelineCancelled:
            return RedirectResponse(url="/", status_code=303)
        except PipelineServiceError as exc:
            return RedirectResponse(url=_index_error_url(str(exc)), status_code=303)
        return RedirectResponse(url=_safe_return_to(return_to or f"/documents/{document_id}/review"), status_code=303)

    @app.post("/documents/{document_id}/translate")
    def translate_reviewed_document(document_id: int, return_to: str = Form("")):
        try:
            translate_document_after_ocr_review(app_settings, document_id)
        except PipelineCancelled:
            return RedirectResponse(url="/", status_code=303)
        except PipelineServiceError as exc:
            return RedirectResponse(url=_index_error_url(str(exc)), status_code=303)
        return RedirectResponse(url=_safe_return_to(return_to or f"/documents/{document_id}/review"), status_code=303)

    @app.post("/documents/{document_id}/cancel")
    def cancel_document_task(document_id: int, return_to: str = Form("/")):
        request_document_cancellation(app_settings.db_path, document_id)
        return RedirectResponse(url=_safe_return_to(return_to or "/"), status_code=303)

    @app.post("/documents/{document_id}/profile")
    def update_uploaded_document_profile(
        document_id: int,
        profile_value: str = Form("apparel:production_spec"),
        profile_note: str = Form(""),
        return_to: str = Form("/"),
    ):
        try:
            update_document_profile(app_settings.db_path, document_id, profile_value, profile_note)
        except ReviewServiceError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return RedirectResponse(url=_safe_return_to(return_to), status_code=303)

    @app.post("/documents/{document_id}/delete")
    def delete_uploaded_document(document_id: int):
        try:
            delete_document(app_settings, document_id)
        except DocumentServiceError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return RedirectResponse(url="/", status_code=303)

    @app.get("/documents/{document_id}/review")
    def document_review(document_id: int):
        try:
            document = get_review_document(app_settings.db_path, document_id)
        except ReviewServiceError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        if not document.pages:
            raise HTTPException(status_code=404, detail="Document has no rendered pages")

        first_page = next((page for page in document.pages if page.segments), document.pages[0])
        return RedirectResponse(url=f"/pages/{first_page.id}/review", status_code=303)

    @app.get("/documents/{document_id}/layout")
    def document_layout(document_id: int):
        try:
            document = get_review_document(app_settings.db_path, document_id)
        except ReviewServiceError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        if not document.pages:
            raise HTTPException(status_code=404, detail="Document has no rendered pages")

        first_page = next((page for page in document.pages if page.segments), document.pages[0])
        return RedirectResponse(url=f"/pages/{first_page.id}/layout", status_code=303)

    @app.get("/pages/{page_id}/layout")
    def page_layout(request: Request, page_id: int):
        try:
            page = get_review_page(app_settings.db_path, page_id)
            document = get_review_document(app_settings.db_path, page.document_id)
        except ReviewServiceError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        layout_export_path = get_export_pdf_path(app_settings, document.id, export_mode="layout")
        return templates.TemplateResponse(
            request,
            "layout_page.html",
            {
                "document": document,
                "page": page,
                "image_url": f"/pages/{page.id}/image",
                "layout_export_exists": layout_export_path.exists(),
            },
        )

    @app.get("/pages/{page_id}/review")
    def page_review(request: Request, page_id: int):
        try:
            page = get_review_page(app_settings.db_path, page_id)
            document = get_review_document(app_settings.db_path, page.document_id)
        except ReviewServiceError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        export_path = get_export_pdf_path(app_settings, document.id)
        return templates.TemplateResponse(
            request,
            "review_page.html",
            {
                "document": document,
                "page": page,
                "image_url": f"/pages/{page.id}/image",
                "export_exists": export_path.exists(),
                "deep_api_configured": has_deep_translation_api_key(app_settings),
                "document_profile_options": DOCUMENT_PROFILE_OPTIONS,
            },
        )

    @app.get("/pages/{page_id}/image")
    def page_image(page_id: int):
        try:
            page = get_review_page(app_settings.db_path, page_id)
        except ReviewServiceError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        image_path = Path(page.image_path)
        if not image_path.is_absolute():
            image_path = Path.cwd() / image_path
        if not image_path.exists() or not image_path.is_file():
            raise HTTPException(status_code=404, detail="Page image file not found")
        return FileResponse(image_path)

    @app.get("/pages/{page_id}/translated-image")
    def translated_page_image(page_id: int):
        try:
            image_path = get_translated_page_image(app_settings, page_id)
        except ExportServiceError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return FileResponse(image_path)

    @app.get("/pages/{page_id}/layout-image")
    def layout_page_image(page_id: int):
        try:
            image_path = get_layout_page_image(app_settings, page_id)
        except ExportServiceError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return FileResponse(image_path)

    @app.post("/segments/{segment_id}/confirm")
    def confirm_review_segment(segment_id: int, return_to: str = Form("/")):
        try:
            confirm_segment(app_settings.db_path, segment_id)
        except ReviewServiceError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return RedirectResponse(url=_safe_return_to(return_to), status_code=303)

    @app.post("/segments/{segment_id}/edit")
    def edit_review_segment(
        segment_id: int,
        edited_text: str = Form(...),
        return_to: str = Form("/"),
    ):
        try:
            edit_segment(app_settings.db_path, segment_id, edited_text, app_settings)
        except ReviewServiceError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return RedirectResponse(url=_safe_return_to(return_to), status_code=303)

    @app.post("/segments/{segment_id}/export")
    def set_review_segment_export(segment_id: int, export_enabled: bool = Form(...)):
        try:
            segment = set_segment_export_enabled(app_settings.db_path, segment_id, export_enabled)
        except ReviewServiceError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return JSONResponse({"segment_id": segment.id, "export_enabled": segment.export_enabled})

    @app.post("/pages/{page_id}/segments/export/batch-hide-ref-fields")
    def batch_hide_review_page_ref_fields(page_id: int):
        try:
            segment_ids = batch_hide_ref_field_segments(app_settings.db_path, page_id)
        except ReviewServiceError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return JSONResponse({"updated": len(segment_ids), "segment_ids": segment_ids})

    @app.post("/pages/{page_id}/segments/export/restore")
    def restore_review_page_export(page_id: int):
        try:
            updated = restore_page_export_segments(app_settings.db_path, page_id)
        except ReviewServiceError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return JSONResponse({"updated": updated})

    @app.post("/pages/{page_id}/segments/layout/positions")
    async def update_layout_positions(request: Request, page_id: int):
        try:
            data = await request.json()
            segments = update_page_segment_bboxes(app_settings.db_path, page_id, data.get("segments") or [])
        except ReviewServiceError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=400, detail="排版位置请求格式不正确。") from exc
        return JSONResponse({"segment_ids": [segment.id for segment in segments], "updated": len(segments)})

    @app.post("/segments/{segment_id}/layout/reset")
    def reset_layout_segment_position(segment_id: int):
        try:
            segment = reset_segment_layout_bbox(app_settings.db_path, segment_id)
        except ReviewServiceError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return JSONResponse({"segment_id": segment.id, "updated": 1})

    @app.post("/pages/{page_id}/segments/layout/reset")
    def reset_layout_page_positions(page_id: int):
        try:
            segments = reset_page_layout_bboxes(app_settings.db_path, page_id)
        except ReviewServiceError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return JSONResponse({"segment_ids": [segment.id for segment in segments], "updated": len(segments)})

    @app.post("/pages/{page_id}/segments/no-translate")
    async def set_review_page_segments_no_translate(request: Request, page_id: int):
        try:
            data = await request.json()
            enabled = bool(data.get("enabled"))
            segments = set_page_segments_export_enabled(app_settings.db_path, page_id, data.get("segment_ids") or [], enabled)
        except ReviewServiceError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=400, detail="批量设置请求格式不正确。") from exc
        return JSONResponse({"segment_ids": [segment.id for segment in segments], "export_enabled": enabled, "updated": len(segments)})

    @app.post("/pages/{page_id}/segments/layout/hide")
    async def hide_review_page_segments(request: Request, page_id: int):
        try:
            data = await request.json()
            segment_ids = hide_page_segments(app_settings.db_path, page_id, data.get("segment_ids") or [])
        except ReviewServiceError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=400, detail="隐藏请求格式不正确。") from exc
        return JSONResponse({"segment_ids": segment_ids, "redirect_url": f"/pages/{page_id}/review"})

    @app.post("/pages/{page_id}/segments/merge")
    async def merge_review_page_segments(request: Request, page_id: int):
        try:
            data = await request.json()
            segment = merge_page_segments(app_settings.db_path, page_id, data.get("segment_ids") or [])
        except ReviewServiceError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=400, detail="合并请求格式不正确。") from exc
        return JSONResponse({"segment_id": segment.id, "redirect_url": f"/pages/{page_id}/review?selected_segment={segment.id}"})

    @app.post("/segments/{segment_id}/split")
    async def split_review_segment(request: Request, segment_id: int):
        try:
            data = await request.json()
            pieces = data.get("pieces") or []
            segments = split_segment(app_settings.db_path, segment_id, pieces)
        except ReviewServiceError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=400, detail="拆分请求格式不正确。") from exc
        page_id = segments[0].page_id
        selected = ",".join(str(segment.id) for segment in segments)
        return JSONResponse({"segment_ids": [segment.id for segment in segments], "redirect_url": f"/pages/{page_id}/review?selected_segments={selected}"})

    @app.post("/pages/{page_id}/segments/layout/undo")
    def undo_review_page_layout_operation(page_id: int):
        try:
            restored = undo_last_layout_operation(app_settings.db_path, page_id)
        except ReviewServiceError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        selected = ",".join(str(segment.id) for segment in restored)
        return JSONResponse({"restored_segment_ids": [segment.id for segment in restored], "redirect_url": f"/pages/{page_id}/review?selected_segments={selected}"})

    @app.post("/pages/{page_id}/segments/translate-pending")
    def translate_review_page_pending_segments(page_id: int):
        try:
            document_id, segment_ids = get_pending_page_segment_ids(app_settings.db_path, page_id)
            if segment_ids:
                translate_segments_for_document(app_settings.db_path, app_settings, document_id, segment_ids=segment_ids)
        except (ReviewServiceError, TranslationServiceError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        selected = ",".join(str(segment_id) for segment_id in segment_ids[:1])
        suffix = f"?selected_segment={selected}" if selected else ""
        return JSONResponse({"translated": len(segment_ids), "segment_ids": segment_ids, "redirect_url": f"/pages/{page_id}/review{suffix}"})

    @app.post("/segments/{segment_id}/deep-translate")
    def deep_translate_review_segment(request: Request, segment_id: int, return_to: str = Form("/")):
        wants_json = "application/json" in request.headers.get("accept", "")
        if not has_deep_translation_api_key(app_settings):
            message = "深度校对 API 未配置，请先到设置页配置。"
            redirect_url = _review_action_url(return_to, segment_id, "failed", message)
            if wants_json:
                return JSONResponse({"status": "failed", "message": message, "redirect_url": redirect_url})
            return RedirectResponse(url=redirect_url, status_code=303)
        try:
            candidate = deep_translate_segment_candidate(app_settings.db_path, app_settings, segment_id)
            stage_deep_translation_candidate(
                app_settings.db_path,
                segment_id,
                candidate,
                model=app_settings.deep_translation_model,
            )
        except (ReviewServiceError, TranslationServiceError) as exc:
            redirect_url = _review_action_url(return_to, segment_id, "failed", str(exc))
            if wants_json:
                return JSONResponse({"status": "failed", "message": str(exc), "redirect_url": redirect_url})
            return RedirectResponse(url=redirect_url, status_code=303)
        redirect_url = _review_action_url(return_to, segment_id, "success")
        if wants_json:
            return JSONResponse({"status": "success", "redirect_url": redirect_url})
        return RedirectResponse(url=redirect_url, status_code=303)

    @app.post("/segments/{segment_id}/adopt-deep-translation")
    def adopt_deep_translation(segment_id: int, return_to: str = Form("/")):
        try:
            adopt_deep_translation_candidate_and_confirm(app_settings.db_path, segment_id, app_settings)
        except ReviewServiceError as exc:
            return RedirectResponse(
                url=_review_action_url(return_to, segment_id, "failed", str(exc)),
                status_code=303,
            )
        return RedirectResponse(url=_review_action_url(return_to, segment_id, "adopted"), status_code=303)

    @app.post("/documents/{document_id}/export")
    def export_document(document_id: int, return_to: str = Form("/"), export_mode: str = Form("annotation")):
        try:
            export_document_pdf(app_settings, document_id, export_mode=export_mode)
        except ExportServiceError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return RedirectResponse(url=_safe_return_to(return_to), status_code=303)

    @app.get("/documents/{document_id}/export.pdf")
    def download_export(document_id: int):
        try:
            export_path = get_export_pdf_path(app_settings, document_id)
        except ExportServiceError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        if not export_path.exists():
            raise HTTPException(status_code=404, detail="Exported PDF has not been generated yet")
        return FileResponse(export_path, filename=export_path.name, media_type="application/pdf")

    @app.get("/documents/{document_id}/layout-export.pdf")
    def download_layout_export(document_id: int):
        try:
            export_path = get_export_pdf_path(app_settings, document_id, export_mode="layout")
        except ExportServiceError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        if not export_path.exists():
            raise HTTPException(status_code=404, detail="Layout PDF has not been generated yet")
        return FileResponse(export_path, filename=export_path.name, media_type="application/pdf")

    return app


def _safe_return_to(return_to: str) -> str:
    if not return_to.startswith("/") or return_to.startswith("//"):
        return "/"
    return return_to


def _review_action_url(return_to: str, segment_id: int, status: str, message: str | None = None) -> str:
    base = _safe_return_to(return_to)
    separator = "&" if "?" in base else "?"
    query = {"selected_segment": segment_id, "deep_status": status}
    if message:
        query["deep_message"] = " ".join(message.split())[:300]
    return f"{base}{separator}{urlencode(query)}"


def _knowledge_result_url(kind: str, summary) -> str:
    query = urlencode(
        {
            "imported": kind,
            "imported_count": summary.imported,
            "updated_count": summary.updated,
            "skipped_count": summary.skipped,
        }
    )
    return f"/knowledge?{query}"


def _knowledge_error_url(message: str) -> str:
    return f"/knowledge?{urlencode({'error': message})}"


def _index_error_url(message: str) -> str:
    return f"/?{urlencode({'error': ' '.join(message.split())[:500]})}"


def _summary_updated(updated: int) -> ImportSummary:
    return ImportSummary(updated=updated)


async def _form_int_list(request: Request, field_name: str) -> list[int]:
    form = await request.form()
    values = form.getlist(field_name)
    result: list[int] = []
    for value in values:
        try:
            result.append(int(value))
        except (TypeError, ValueError):
            continue
    return result


def _parse_page_range(value: str) -> tuple[int, int] | None:
    value = value.strip()
    if not value:
        return None
    if "-" in value:
        parts = [part.strip() for part in value.split("-", 1)]
        if len(parts) != 2 or not parts[0] or not parts[1]:
            raise ValueError("页码范围格式错误，请输入类似 3-5 的范围。")
        start_text, end_text = parts
    else:
        start_text = value
        end_text = value
    if not start_text.isdigit() or not end_text.isdigit():
        raise ValueError("页码范围只能包含数字和短横线，例如 3-5。")
    start = int(start_text)
    end = int(end_text)
    if start < 1 or end < start:
        raise ValueError("页码范围无效，请确认起止页码。")
    return start, end


def _document_profile_label(domain: str | None, document_type: str | None) -> str:
    value = f"{domain or DEFAULT_DOCUMENT_DOMAIN}:{document_type or DEFAULT_DOCUMENT_TYPE}"
    return next((option["label"] for option in DOCUMENT_PROFILE_OPTIONS if option["value"] == value), "自定义场景")


def _list_documents(app_settings: AppSettings) -> list[dict]:
    with connect(app_settings.db_path) as conn:
        rows = conn.execute(
            """
            WITH active_segments AS (
                SELECT *
                FROM segments
                WHERE COALESCE(is_active, 1) = 1
                  AND UPPER(REPLACE(TRIM(source_text), '！', '!')) NOT IN ('#REF!', ',', '，')
            ),
            translatable_segments AS (
                SELECT *
                FROM active_segments
                WHERE COALESCE(export_enabled, 1) = 1
            ),
            page_segment_counts AS (
                SELECT
                    p.document_id,
                    p.id,
                    p.status,
                    COUNT(s.id) AS page_segment_count
                FROM pages p
                LEFT JOIN active_segments s ON s.page_id = p.id
                GROUP BY p.id
            ),
            page_counts AS (
                SELECT
                    document_id,
                    COUNT(*) AS page_count,
                    SUM(CASE WHEN status = 'skipped' THEN 1 ELSE 0 END) AS skipped_page_count,
                    SUM(CASE WHEN status = 'skipped' OR page_segment_count = 0 THEN 1 ELSE 0 END) AS unprocessed_page_count
                FROM page_segment_counts
                GROUP BY document_id
            ),
            segment_counts AS (
                SELECT
                    document_id,
                    COUNT(*) AS segment_count,
                    SUM(CASE WHEN translation_status IN ('translated', 'memory_reused', 'mock_translated', 'numeric_bypassed', 'api_reused') THEN 1 ELSE 0 END) AS translated_count,
                    SUM(CASE WHEN translation_status IN ('translated', 'memory_reused', 'mock_translated', 'numeric_bypassed', 'api_reused', 'api_failed', 'failed', 'api_failed_mock_translated') THEN 1 ELSE 0 END) AS processed_count,
                    SUM(CASE WHEN translation_status IN ('api_failed', 'failed', 'api_failed_mock_translated') THEN 1 ELSE 0 END) AS api_failed_count,
                    SUM(CASE WHEN translation_status = 'pending' THEN 1 ELSE 0 END) AS pending_translation_count,
                    SUM(CASE WHEN review_status = 'approved' THEN 1 ELSE 0 END) AS approved_count,
                    SUM(CASE WHEN review_status = 'needs_review' THEN 1 ELSE 0 END) AS pending_review_count
                FROM translatable_segments
                GROUP BY document_id
            )
            SELECT
                d.id,
                d.filename,
                d.status,
                d.cancel_requested,
                d.domain,
                d.document_type,
                d.profile_note,
                d.profile_source,
                pc.page_count,
                pc.skipped_page_count,
                pc.unprocessed_page_count,
                sc.segment_count,
                sc.translated_count,
                sc.processed_count,
                sc.api_failed_count,
                sc.pending_translation_count,
                sc.approved_count,
                sc.pending_review_count
            FROM documents d
            LEFT JOIN page_counts pc ON pc.document_id = d.id
            LEFT JOIN segment_counts sc ON sc.document_id = d.id
            ORDER BY d.created_at DESC
            """
        ).fetchall()

    documents = []
    for row in rows:
        export_path = get_export_pdf_path(app_settings, row["id"])
        segment_count = row["segment_count"] or 0
        translated_count = row["translated_count"] or 0
        processed_count = row["processed_count"] or 0
        api_failed_count = row["api_failed_count"] or 0
        pending_translation_count = row["pending_translation_count"] or 0
        approved_count = row["approved_count"] or 0
        cancel_requested = bool(row["cancel_requested"])
        can_cancel = row["status"] in {"processing", "translating"}
        documents.append(
            {
                "id": row["id"],
                "filename": row["filename"],
                "status": row["status"],
                "cancel_requested": cancel_requested,
                "can_cancel": can_cancel,
                "status_label": _status_label(row["status"], segment_count, processed_count, pending_translation_count, cancel_requested),
                "domain": row["domain"] or DEFAULT_DOCUMENT_DOMAIN,
                "document_type": row["document_type"] or DEFAULT_DOCUMENT_TYPE,
                "profile_value": f"{row['domain'] or DEFAULT_DOCUMENT_DOMAIN}:{row['document_type'] or DEFAULT_DOCUMENT_TYPE}",
                "profile_label": _document_profile_label(row["domain"], row["document_type"]),
                "profile_note": row["profile_note"] or DEFAULT_PROFILE_NOTE,
                "profile_source": row["profile_source"] or "auto_default",
                "page_count": row["page_count"] or 0,
                "skipped_page_count": row["skipped_page_count"] or 0,
                "unprocessed_page_count": row["unprocessed_page_count"] or 0,
                "can_continue": bool(
                    (row["page_count"] or 0)
                    and row["status"] not in {"processing", "translating"}
                    and (row["unprocessed_page_count"] or 0)
                ),
                "segment_count": segment_count,
                "translated_count": translated_count,
                "processed_count": processed_count,
                "api_failed_count": api_failed_count,
                "pending_translation_count": pending_translation_count,
                "approved_count": approved_count,
                "pending_review_count": row["pending_review_count"] or 0,
                "segment_summary": _segment_summary(segment_count, translated_count, api_failed_count),
                "progress_label": _progress_label(
                    row["status"],
                    segment_count,
                    translated_count,
                    processed_count,
                    approved_count,
                    api_failed_count,
                    pending_translation_count,
                    cancel_requested,
                ),
                "progress_percent": _progress_percent(row["status"], segment_count, processed_count, approved_count),
                "export_exists": export_path.exists(),
            }
        )
    return documents


def _status_label(
    status: str,
    segment_count: int = 0,
    processed_count: int = 0,
    pending_translation_count: int = 0,
    cancel_requested: bool = False,
) -> str:
    if cancel_requested and status in {"processing", "translating"}:
        return "正在停止"
    if status == "failed" and segment_count and processed_count >= segment_count and not pending_translation_count:
        return "待校对"
    labels = {
        "uploaded": "已上传",
        "processing": "处理中",
        "ocr_review": "待检查原文结构",
        "translating": "翻译中",
        "ready_for_review": "待校对",
        "failed": "失败",
        "exported": "已导出",
    }
    return labels.get(status, status)


def _segment_summary(segment_count: int, translated_count: int, api_failed_count: int) -> str:
    if api_failed_count:
        return f"{translated_count}/{segment_count}（失败 {api_failed_count}）"
    return f"{translated_count}/{segment_count}"


def _progress_label(
    status: str,
    segment_count: int,
    translated_count: int,
    processed_count: int,
    approved_count: int,
    api_failed_count: int,
    pending_translation_count: int,
    cancel_requested: bool = False,
) -> str:
    if cancel_requested and status == "translating":
        return "已请求停止，已发出的翻译请求完成后停止"
    if cancel_requested and status == "processing":
        return "已请求停止，当前页面处理完成后停止"
    if status == "uploaded":
        return "等待处理"
    if status == "failed":
        if not segment_count:
            return "处理失败，可重新处理"
        if pending_translation_count:
            return f"处理失败，已处理 {processed_count}/{segment_count} 段，待翻译 {pending_translation_count} 段"
        if api_failed_count:
            return f"处理完成但有 {api_failed_count} 段翻译失败，请进入校对"
        if processed_count >= segment_count:
            return f"待校对，已确认 {approved_count}/{segment_count} 段"
        return f"处理失败，已处理 {processed_count}/{segment_count} 段"
    if not segment_count:
        return "正在渲染/提取文本"
    if status == "processing":
        return "正在识别原文文本"
    if status == "ocr_review":
        return f"待检查原文结构，待翻译 {pending_translation_count}/{segment_count} 段"
    if status == "translating":
        return f"正在翻译 {processed_count}/{segment_count} 段"
    if status == "ready_for_review":
        if api_failed_count:
            return f"待校对，{api_failed_count} 段翻译失败，已确认 {approved_count}/{segment_count} 段"
        return f"待校对，已确认 {approved_count}/{segment_count} 段"
    return f"已处理 {processed_count}/{segment_count} 段"


def _progress_percent(status: str, segment_count: int, processed_count: int, approved_count: int) -> int:
    if status == "uploaded":
        return 0
    if not segment_count:
        return 10 if status == "processing" else 0
    if status == "ocr_review":
        return 100
    if status == "ready_for_review":
        return max(1, min(100, int((approved_count / segment_count) * 100)))
    return max(1, min(100, int((processed_count / segment_count) * 100)))


app = create_app()


if __name__ == "__main__":
    uvicorn.run(app, host=settings.host, port=settings.port, reload=False)
