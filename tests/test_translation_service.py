import httpx

from translator_app.models.database import connect, init_db
from translator_app.models.schemas import TermMatch
from translator_app.settings import AppSettings
from translator_app.services.translation_service import (
    DEEP_TRANSLATION_API_TEST_MAX_TOKENS,
    DEEP_TRANSLATION_API_TEST_TIMEOUT_SECONDS,
    ChatApiConfig,
    ChatApiResult,
    DocumentTranslationProfile,
    PageTranslationContext,
    SegmentTranslationContext,
    TranslationServiceError,
    deep_translate_segment_candidate,
    _apply_uncertain_abbreviation_preservation,
    _build_translation_messages,
    _choose_translation_provider,
    _build_deep_translation_messages,
    _call_chat_api,
    _call_deep_translation_api,
    _find_relevant_translation_examples,
    _chat_completions_url,
    _is_numeric_or_code_only_text,
    _missing_preserved_tokens,
    _split_text_for_translation_chunks,
    _translate_row,
    _translation_conflicts_with_terms,
    _validate_translation_quality,
    generate_page_translation_contexts_for_document,
    test_deep_translation_api,
    translate_segments_for_document,
)

test_deep_translation_api.__test__ = False


def test_numeric_or_code_only_text_is_bypassed() -> None:
    assert _is_numeric_or_code_only_text("100")
    assert _is_numeric_or_code_only_text("100%")
    assert _is_numeric_or_code_only_text("25mm")
    assert _is_numeric_or_code_only_text("10 x 20 cm")
    assert _is_numeric_or_code_only_text("60×40×30cm")
    assert _is_numeric_or_code_only_text("2026-07-08")
    assert _is_numeric_or_code_only_text("AB-123")
    assert not _is_numeric_or_code_only_text("Pocket lining 100%.")
    assert not _is_numeric_or_code_only_text("Size 10 x 20 cm")
    assert not _is_numeric_or_code_only_text("Use 25mm elastic")
    assert not _is_numeric_or_code_only_text("Total: 100 pcs")


def test_choose_translation_provider_uses_main_translation_api(tmp_path) -> None:
    settings = _settings(tmp_path)
    term = TermMatch(source_term="Power Mesh", target_term="强力网布", forbidden_terms=[])

    assert _choose_translation_provider({"source_text": "Made in China"}, [], settings) == "openai-compatible"
    assert _choose_translation_provider({"source_text": "Power Mesh"}, [term], settings) == "openai-compatible"



def test_false_single_letter_terms_do_not_force_provider_or_prompt(monkeypatch, tmp_path) -> None:
    settings = _settings(tmp_path)
    document_id = _create_document_with_segments(settings.db_path, ["TRANSFER"])
    captured = {}
    with connect(settings.db_path) as conn:
        conn.execute(
            """
            INSERT INTO terms (source_term, target_term, domain, priority, enabled)
            VALUES ('S', '小号', 'apparel', 10, 1), ('H', '高度', 'apparel', 10, 1)
            """
        )
        conn.commit()

    def fake_translate_row(client, row):
        captured["provider"] = client.provider
        captured["term_matches"] = row["term_matches"]
        return {
            "ok": True,
            "translated_text": "转印",
            "translation_status": "translated",
            "review_status": row["review_status"],
            "notes": row["notes"],
            "latency_ms": 0,
            "error": None,
            "token_usage": {},
            "provider": client.provider,
            "model": client.model,
        }

    monkeypatch.setattr("translator_app.services.translation_service._translate_row", fake_translate_row)

    translate_segments_for_document(settings.db_path, settings, document_id)

    assert captured["term_matches"] == []
    assert captured["provider"] == "openai-compatible"



def test_translation_prompt_includes_apparel_profile_context() -> None:
    profile = DocumentTranslationProfile(
        domain="apparel",
        document_type="production_spec",
        profile_note="服装/纺织工艺单。",
    )

    messages = _build_translation_messages("Interior CF", [], profile)

    assert "英文短标签、部位名、规格说明、辅料、颜色和缩写" in messages[0]["content"]
    assert "不是普通直译" in messages[0]["content"]
    assert "孤立单词机械翻译" in messages[0]["content"]
    assert "结合文档场景、页面上下文大纲、术语表、相邻片段和人工确认案例" in messages[0]["content"]
    assert "所有数字、型号、单位、代码、标准号、品牌名必须原样保留" in messages[0]["content"]
    assert "只输出最终译文" in messages[0]["content"]
    assert "CF 默认表示 Center Front/前中" in messages[0]["content"]
    assert "必须按前中理解" in messages[0]["content"]
    assert "Interior CF 必须按内侧/内里 + 前中理解" in messages[0]["content"]
    assert "Carbon Fiber/碳纤维" in messages[0]["content"]
    assert "domain: apparel" in messages[1]["content"]



def test_translation_prompt_includes_apparel_process_rewrite_hint() -> None:
    profile = DocumentTranslationProfile(
        domain="apparel",
        document_type="production_spec",
        profile_note="服装/纺织工艺单。",
    )

    messages = _build_translation_messages('1/4" SERGE @ NECKLINE W/ CLEAR ELASTIC + 1/8" COVERSTITCH @ INTERIOR', [], profile)

    assert "部位、主工艺、辅料/材料、尺寸/止口" in messages[0]["content"]
    assert "中文工艺单语序" in messages[0]["content"]
    assert "+ 通常表示并列或附加工序" in messages[0]["content"]
    assert "coverstitch 译为绷缝" in messages[0]["content"]
    assert "服装工艺片段提示" in messages[1]["content"]
    assert "1/4 英寸" in messages[1]["content"]
    assert "DN/Seam allowance" in messages[1]["content"]



def test_translation_prompt_skips_process_hint_for_simple_apparel_label() -> None:
    profile = DocumentTranslationProfile(
        domain="apparel",
        document_type="production_spec",
        profile_note="服装/纺织工艺单。",
    )

    messages = _build_translation_messages("Made in China", [], profile)

    assert "服装工艺片段提示" not in messages[1]["content"]



def test_translation_prompt_includes_neighbor_context_for_disambiguation() -> None:
    profile = DocumentTranslationProfile(
        domain="apparel",
        document_type="production_spec",
        profile_note="服装/纺织工艺单。",
    )
    context = SegmentTranslationContext(
        page_index=0,
        segment_index=1,
        previous=("Front panel",),
        next=("Pocket lining",),
    )

    page_context = PageTranslationContext(
        page_id=1,
        page_index=0,
        summary="本页是服装结构说明页；CF=前中，不是碳纤维。",
    )

    messages = _build_translation_messages("Interior CF", [], profile, context, page_context)

    assert "页面翻译上下文大纲" in messages[1]["content"]
    assert "CF=前中，不是碳纤维" in messages[1]["content"]
    assert "相邻原文片段，仅用于判断当前片段含义，不要翻译这些上下文" in messages[1]["content"]
    assert "上文1：Front panel" in messages[1]["content"]
    assert "下文1：Pocket lining" in messages[1]["content"]



def test_translation_prompt_includes_learned_examples_as_soft_reference() -> None:
    messages = _build_translation_messages(
        "Power Mesh pocket bag",
        [],
        learned_examples=[{"source_text": "Power Mesh lining", "target_text": "强力网布里布"}],
    )

    assert "人工确认参考案例" in messages[1]["content"]
    assert "Power Mesh lining" in messages[1]["content"]
    assert "强力网布里布" in messages[1]["content"]
    assert "不要机械套用整句" in messages[1]["content"]



def test_deep_translation_prompt_warns_not_to_anchor_on_wrong_candidate() -> None:
    profile = DocumentTranslationProfile(
        domain="apparel",
        document_type="production_spec",
        profile_note="服装/纺织工艺单。",
    )
    context = SegmentTranslationContext(
        page_index=0,
        segment_index=1,
        previous=("Front panel",),
        next=("Pocket lining",),
    )

    page_context = PageTranslationContext(
        page_id=1,
        page_index=0,
        summary="本页是服装结构说明页；CF=前中，不是碳纤维。",
    )

    messages = _build_deep_translation_messages(
        source_text="Interior CF",
        current_translation="内部碳纤维",
        notes="当前译文可能误解缩写。",
        term_matches=[],
        document_profile=profile,
        segment_context=context,
        page_context=page_context,
    )

    assert "不是普通直译" in messages[0]["content"]
    assert "内部按步骤判断" in messages[0]["content"]
    assert "CF 默认表示 Center Front/前中" in messages[0]["content"]
    assert "不要被当前错误译文锚定" in messages[0]["content"]
    assert "Interior CF 在服装工艺单中不是内部碳纤维" in messages[0]["content"]
    assert "页面翻译上下文大纲" in messages[1]["content"]
    assert "CF=前中，不是碳纤维" in messages[1]["content"]
    assert "上文1：Front panel" in messages[1]["content"]
    assert "下文1：Pocket lining" in messages[1]["content"]
    assert "内部碳纤维" in messages[1]["content"]



def test_relevant_translation_examples_use_similar_approved_memory(tmp_path) -> None:
    settings = _settings(tmp_path)
    _create_document_with_segments(settings.db_path, ["Power Mesh pocket bag"])
    with connect(settings.db_path) as conn:
        conn.execute(
            """
            INSERT INTO translation_memory (source_text, target_text, domain, document_type, approved, usage_count)
            VALUES ('Power Mesh lining', '强力网布里布', 'apparel', 'production_spec', 1, 2)
            """
        )
        conn.execute(
            """
            INSERT INTO translation_memory (source_text, target_text, domain, document_type, approved, usage_count)
            VALUES ('Carton size', '纸箱尺寸', 'apparel', 'packing_list', 1, 20)
            """
        )
        conn.commit()

        examples = _find_relevant_translation_examples(
            conn,
            "Power Mesh pocket bag",
            domain="apparel",
            document_type="production_spec",
        )

    assert examples == [{"source_text": "Power Mesh lining", "target_text": "强力网布里布"}]



def test_translation_memory_prefers_same_document_profile(tmp_path) -> None:
    settings = _settings(tmp_path)
    document_id = _create_document_with_segments(settings.db_path, ["CF"])
    with connect(settings.db_path) as conn:
        conn.execute(
            """
            INSERT INTO translation_memory (source_text, target_text, domain, document_type, approved, usage_count)
            VALUES ('CF', '碳纤维', 'manufacturing', 'general', 1, 99)
            """
        )
        conn.execute(
            """
            INSERT INTO translation_memory (source_text, target_text, domain, document_type, approved, usage_count)
            VALUES ('CF', '前中', 'apparel', 'production_spec', 1, 1)
            """
        )
        conn.commit()

    translate_segments_for_document(settings.db_path, settings, document_id)

    with connect(settings.db_path) as conn:
        segment = conn.execute("SELECT translated_text, translation_status FROM segments WHERE document_id = ?", (document_id,)).fetchone()

    assert segment["translated_text"] == "前中"
    assert segment["translation_status"] == "memory_reused"



def test_missing_preserved_tokens_accepts_numbers_models_and_dimensions() -> None:
    source = "Model AB-123 uses 10 x 20 cm fabric at 35%."
    translated = "型号 AB-123 使用 10×20cm 面料，占比 35%。"

    assert _missing_preserved_tokens(source, translated) == []



def test_missing_preserved_tokens_accepts_fractional_inches_as_chinese_inches() -> None:
    source = '1/4" clear elastic + 1/8" coverstitch'
    translated = "1/4 英寸透明松紧带，1/8 英寸绷缝固定"

    assert _missing_preserved_tokens(source, translated) == []



def test_missing_preserved_tokens_reports_lost_fractional_inches() -> None:
    source = '1/4" clear elastic + 1/8" coverstitch'
    translated = "透明松紧带，绷缝固定"

    assert _missing_preserved_tokens(source, translated) == ['1/4"', '1/8"']



def test_term_validation_accepts_slash_target_alternative() -> None:
    term = TermMatch(source_term="Nylon", target_term="尼龙/锦纶", forbidden_terms=[])

    status, notes = _validate_translation_quality("Nylon fabric", "尼龙面料", [term], "unreviewed", None)

    assert status == "unreviewed"
    assert notes is None



def test_term_validation_accepts_second_slash_target_alternative() -> None:
    term = TermMatch(source_term="Nylon", target_term="尼龙/锦纶", forbidden_terms=[])

    status, notes = _validate_translation_quality("Nylon fabric", "锦纶面料", [term], "unreviewed", None)

    assert status == "unreviewed"
    assert notes is None



def test_term_validation_flags_when_no_target_alternative_is_present() -> None:
    term = TermMatch(source_term="Nylon", target_term="尼龙/锦纶", forbidden_terms=[])

    status, notes = _validate_translation_quality("Nylon fabric", "聚酯面料", [term], "unreviewed", None)

    assert status == "needs_review"
    assert "Nylon -> 尼龙/锦纶" in notes



def test_translation_memory_conflict_accepts_target_alternative() -> None:
    term = TermMatch(source_term="Nylon", target_term="尼龙/锦纶", forbidden_terms=[])

    assert _translation_conflicts_with_terms("尼龙面料", [term]) is False
    assert _translation_conflicts_with_terms("聚酯面料", [term]) is True



def test_translation_prompt_explains_target_term_alternatives() -> None:
    term = TermMatch(source_term="Nylon", target_term="尼龙/锦纶", forbidden_terms=[])

    messages = _build_translation_messages("Nylon fabric", [term])

    assert "任选其一" in messages[0]["content"]
    assert "不要求输出完整分隔串" in messages[0]["content"]



def test_translation_prompt_separates_uncertain_terms() -> None:
    certain = TermMatch(source_term="CF", target_term="前中", forbidden_terms=["碳纤维"])
    uncertain = TermMatch(source_term="SNST", target_term="单针明线", forbidden_terms=[], is_uncertain=True)

    messages = _build_translation_messages("1/8 SNST @ CF", [certain, uncertain])

    assert "已确认术语表" in messages[1]["content"]
    assert "CF -> 前中" in messages[1]["content"]
    assert "未确认候选术语/存疑缩写" in messages[1]["content"]
    assert "SNST -> 单针明线（候选，仅供参考）" in messages[1]["content"]
    assert "保留原缩写" in messages[0]["content"]
    assert "不要猜测扩写" in messages[1]["content"]



def test_uncertain_term_marks_needs_review_without_strict_target_requirement() -> None:
    term = TermMatch(source_term="SNST", target_term="单针明线", forbidden_terms=[], is_uncertain=True)

    status, notes = _validate_translation_quality("1/8 SNST @ ARMHOLE", "袖窿处 1/8 SNST", [term], "unreviewed", None)

    assert status == "needs_review"
    assert "包含未确认术语/缩写：SNST" in notes
    assert "术语未按" not in notes



def test_unknown_abbreviation_marks_review_and_reports_preservation() -> None:
    status, notes = _validate_translation_quality("1/8 SNST @ ARMHOLE", "袖窿处 1/8 SNST", [], "unreviewed", None)

    assert status == "needs_review"
    assert "发现未确认缩写：SNST" in notes
    assert "已保留原缩写" in notes



def test_unknown_abbreviation_reports_when_not_preserved() -> None:
    status, notes = _validate_translation_quality("1/8 SNST @ ARMHOLE", "袖窿处 1/8 单针明线", [], "unreviewed", None)

    assert status == "needs_review"
    assert "发现未确认缩写：SNST" in notes
    assert "译文未保留原缩写" in notes



def test_regular_uppercase_process_words_are_not_unknown_abbreviations() -> None:
    status, notes = _validate_translation_quality("CLEAN FINISH", "净边", [], "unreviewed", None)

    assert status == "unreviewed"
    assert notes is None



def test_uppercase_process_words_do_not_force_source_preservation() -> None:
    translated, notes = _apply_uncertain_abbreviation_preservation("CLEAN FINISH", "净边", [], None)

    assert translated == "净边"
    assert notes is None



def test_real_short_unknown_abbreviation_still_preserves_for_review() -> None:
    translated, notes = _apply_uncertain_abbreviation_preservation("1/8 SNST @ ARMHOLE", "袖窿处 1/8 单针明线", [], None)

    assert translated == "1/8 SNST @ ARMHOLE"
    assert "未确认缩写" in notes



def test_translation_memory_reuse_keeps_uncertain_term_in_review(tmp_path) -> None:
    settings = _settings(tmp_path)
    document_id = _create_document_with_segments(settings.db_path, ["1/8 SNST @ ARMHOLE"])
    with connect(settings.db_path) as conn:
        conn.execute(
            """
            INSERT INTO terms (source_term, target_term, domain, priority, enabled)
            VALUES ('SNST', '单针明线', 'apparel', 80, 0)
            """
        )
        conn.execute(
            """
            INSERT INTO translation_memory (source_text, target_text, domain, document_type, approved, usage_count)
            VALUES ('1/8 SNST @ ARMHOLE', '袖窿处 1/8 SNST', 'apparel', 'production_spec', 1, 1)
            """
        )
        conn.commit()

    translate_segments_for_document(settings.db_path, settings, document_id)

    with connect(settings.db_path) as conn:
        row = conn.execute("SELECT translated_text, translation_status, review_status, notes FROM segments").fetchone()

    assert row["translated_text"] == "袖窿处 1/8 SNST"
    assert row["translation_status"] == "memory_reused"
    assert row["review_status"] == "needs_review"
    assert "包含未确认术语/缩写：SNST" in row["notes"]



def test_apparel_phrase_sanity_flags_tear_away_literal_mistranslation() -> None:
    status, notes = _validate_translation_quality("White tear away", "白眼泪流走了", [], "unreviewed", None)

    assert status == "needs_review"
    assert "tear away" in notes
    assert "可撕" in notes



def test_apparel_phrase_sanity_allows_tear_away_apparel_translation() -> None:
    status, notes = _validate_translation_quality("White tear away", "白色可撕标", [], "unreviewed", None)

    assert status == "unreviewed"
    assert notes is None



def test_apparel_process_sanity_flags_raw_english_and_plus() -> None:
    source = '1/4" SERGE @ NECKLINE W/ CLEAR ELASTIC + 1/8" COVERSTITCH @ INTERIOR'
    translated = '1/4 英寸 SERGE 在 NECKLINE，CLEAR ELASTIC + 1/8 英寸 COVERSTITCH INTERIOR'

    status, notes = _validate_translation_quality(source, translated, [], "unreviewed", None)

    assert status == "needs_review"
    assert "服装工艺片段" in notes
    assert "未翻译的英文" in notes
    assert "+" in notes



def test_apparel_process_sanity_allows_doubao_like_translation() -> None:
    source = '1/4" SERGE @ NECKLINE, ARMHOLE & UPPER BACK W/ 1/4" CLEAR ELASTIC + 1/8 DN COVERSTITCH @ INTERIOR'
    translated = "领口、袖窿及后上片采用 1/4 英寸锁边，内嵌 1/4 英寸透明松紧带，内侧以 1/8 英寸止口绷缝固定"

    status, notes = _validate_translation_quality(source, translated, [], "unreviewed", None)

    assert status == "unreviewed"
    assert notes is None



def test_apparel_process_sanity_allows_kaobian_variant() -> None:
    source = '1/4" SERGE @ NECKLINE W/ CLEAR ELASTIC + 1/8" COVERSTITCH @ INTERIOR'
    translated = "领口采用 1/4 英寸拷边，配透明松紧带，内侧以 1/8 英寸止口绷缝固定"

    status, notes = _validate_translation_quality(source, translated, [], "unreviewed", None)

    assert status == "unreviewed"
    assert notes is None



def test_apparel_process_sanity_flags_known_bad_patterns() -> None:
    source = '1/4" SERGE @ UPPER BACK W/ CLEAR ELASTIC + 1/8 DN COVERSTITCH @ INTERIOR'
    translated = '1/4 英寸锁边 在上后背 宽 透明松紧带 + 1/8 下 绷缝 在内侧'

    status, notes = _validate_translation_quality(source, translated, [], "unreviewed", None)

    assert status == "needs_review"
    assert "UPPER BACK" in notes
    assert "止口" in notes



def test_missing_preserved_tokens_reports_lost_model_code() -> None:
    source = "Model ZX-900 width is 25mm."
    translated = "型号宽度为 25mm。"

    assert _missing_preserved_tokens(source, translated) == ["ZX-900"]


def test_chat_url_accepts_ark_plan_endpoint() -> None:
    assert _chat_completions_url("https://ark.cn-beijing.volces.com/api/plan") == "https://ark.cn-beijing.volces.com/api/plan"


def test_deep_translation_prompt_prioritizes_textile_foreign_trade_instruction() -> None:
    messages = _build_deep_translation_messages(
        source_text="Carton size 60 x 40 x 30 cm.",
        current_translation="纸箱尺寸 60 x 40 x 30 cm。",
        notes="数字需要保留。",
        term_matches=[],
    )

    assert messages[0]["role"] == "system"
    system_prompt = messages[0]["content"]
    assert system_prompt.startswith("你是服装/纺织外贸业务员和工艺单校对员")
    assert "不是普通直译" in system_prompt
    assert "所有数字、型号、单位、代码、标准号、品牌名必须原样保留" in system_prompt
    assert "只输出最终译文" in system_prompt
    assert "服装/纺织外贸业务员和工艺单校对员" in system_prompt


def test_deep_translation_api_uses_configured_timeout(monkeypatch, tmp_path) -> None:
    settings = AppSettings(
        host="127.0.0.1",
        port=8123,
        data_dir=tmp_path,
        db_path=tmp_path / "app.db",
        log_level="INFO",
        upload_dir=tmp_path / "uploads",
        project_dir=tmp_path / "projects",
        export_dir=tmp_path / "exports",
        font_path=None,
        ocr_provider="pdf_text",
        ocr_lang="en",
        translation_api_base_url="https://api.deepseek.com",
        translation_api_key="primary-key",
        translation_model="deepseek-chat",
        translation_temperature=0.2,
        deep_translation_api_base_url="https://ark.example.com",
        deep_translation_api_key="secret-key",
        deep_translation_model="doubao-test",
        deep_translation_temperature=0.1,
        deep_translation_timeout_seconds=321,
        pdf_render_dpi=300,
        pdf_export_dpi=300,
        pdf_adaptive_background_fill=False,
    )
    captured = {}

    def fake_call(config, messages, timeout=45):
        captured["timeout"] = timeout
        return ChatApiResult(content="候选译文", token_usage={})

    monkeypatch.setattr("translator_app.services.translation_service._call_chat_api", fake_call)

    result = _call_deep_translation_api(settings, [{"role": "user", "content": "test"}])

    assert result.content == "候选译文"
    assert captured["timeout"] == 321


def test_deep_translate_segment_candidate_allows_approved_without_changing_status(monkeypatch, tmp_path) -> None:
    settings = _settings(tmp_path)
    segment_id = _create_review_segment(settings.db_path, review_status="approved")

    def fake_deep_call(app_settings, messages):
        return ChatApiResult(content="口袋内衬。", token_usage={"total_tokens": 7})

    monkeypatch.setattr("translator_app.services.translation_service._call_deep_translation_api", fake_deep_call)

    result = deep_translate_segment_candidate(settings.db_path, settings, segment_id)

    with connect(settings.db_path) as conn:
        segment = conn.execute("SELECT review_status, notes FROM segments WHERE id = ?", (segment_id,)).fetchone()
        ai_run = conn.execute("SELECT status, token_usage FROM ai_runs").fetchone()

    assert result == "口袋内衬。"
    assert segment["review_status"] == "approved"
    assert "数字/型号可能未保留：100%" in segment["notes"]
    assert ai_run["status"] == "success"
    assert "total_tokens" in ai_run["token_usage"]


def test_deep_translate_segment_candidate_allows_unreviewed_without_changing_status(monkeypatch, tmp_path) -> None:
    settings = _settings(tmp_path)
    segment_id = _create_review_segment(settings.db_path, review_status="unreviewed")

    monkeypatch.setattr(
        "translator_app.services.translation_service._call_deep_translation_api",
        lambda app_settings, messages: ChatApiResult(content="口袋内衬 100%。", token_usage={}),
    )

    result = deep_translate_segment_candidate(settings.db_path, settings, segment_id)

    with connect(settings.db_path) as conn:
        segment = conn.execute("SELECT review_status FROM segments WHERE id = ?", (segment_id,)).fetchone()

    assert result == "口袋内衬 100%。"
    assert segment["review_status"] == "unreviewed"


def test_split_text_for_translation_chunks_uses_blank_line_paragraphs() -> None:
    text = "Line one\nLine two\n\nLine three"

    chunks = _split_text_for_translation_chunks(text, max_chars=20)

    assert chunks == ["Line one\nLine two", "Line three"]


def test_split_text_for_translation_chunks_keeps_short_single_paragraph_unchanged() -> None:
    text = "Line one\nLine two"

    chunks = _split_text_for_translation_chunks(text, max_chars=200)

    assert chunks == [text]


def test_split_text_for_translation_chunks_splits_oversized_single_line() -> None:
    text = "Alpha " * 20

    chunks = _split_text_for_translation_chunks(text, max_chars=30)

    assert len(chunks) > 1
    assert all(len(chunk) <= 30 for chunk in chunks)


def test_translate_row_translates_long_text_in_chunks() -> None:
    class FakeClient:
        provider = "openai-compatible"
        model = "fake-model"

        def __init__(self) -> None:
            self.calls = []

        def translate(self, source_text, *args):
            self.calls.append(source_text)
            return ChatApiResult(content=f"译文[{len(self.calls)}]", token_usage={"total_tokens": len(source_text)})

    client = FakeClient()
    row = _translation_row("Alpha paragraph\n\nBeta paragraph", review_status="unreviewed")

    result = _translate_row(client, row)

    assert client.calls == ["Alpha paragraph", "Beta paragraph"]
    assert result["translated_text"] == "译文[1]\n\n译文[2]"
    assert result["translation_status"] == "translated"
    assert result["token_usage"]["total_tokens"] == len("Alpha paragraph") + len("Beta paragraph")


def test_translate_row_reports_chunk_failure() -> None:
    class FakeClient:
        provider = "openai-compatible"
        model = "fake-model"

        def __init__(self) -> None:
            self.calls = 0

        def translate(self, source_text, *args):
            self.calls += 1
            if self.calls == 2:
                raise TranslationServiceError("读取超时")
            return ChatApiResult(content="译文", token_usage={})

    row = _translation_row("Alpha paragraph\n\nBeta paragraph", review_status="unreviewed")

    result = _translate_row(FakeClient(), row)

    assert result["ok"] is False
    assert result["translation_status"] == "api_failed"
    assert "第 2/2 块" in result["error"]
    assert "长段分块翻译失败" in result["notes"]


def test_call_chat_api_read_timeout_message_is_actionable(monkeypatch) -> None:
    def raise_read_timeout(self, endpoint, headers, json):
        request = httpx.Request("POST", endpoint)
        raise httpx.ReadTimeout("timed out", request=request)

    monkeypatch.setattr(httpx.Client, "post", raise_read_timeout)

    try:
        _call_chat_api(
            config=type(
                "Config",
                (),
                {
                    "base_url": "https://ark.example.com",
                    "api_key": "secret-key",
                    "model": "doubao-test",
                    "temperature": 0.1,
                },
            )(),
            messages=[{"role": "user", "content": "test"}],
            timeout=7,
        )
    except TranslationServiceError as exc:
        message = str(exc)
    else:
        raise AssertionError("Expected TranslationServiceError")

    assert "读取超时" in message
    assert "7 秒" in message
    assert "https://ark.example.com/chat/completions" in message
    assert "secret-key" not in message


def test_call_chat_api_adds_max_tokens_only_when_requested(monkeypatch) -> None:
    captured_payloads = []

    def fake_post(self, endpoint, headers, json):
        captured_payloads.append(json)
        request = httpx.Request("POST", endpoint)
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "OK"}}]},
            request=request,
        )

    monkeypatch.setattr(httpx.Client, "post", fake_post)
    config = ChatApiConfig(
        base_url="https://ark.example.com",
        api_key="secret-key",
        model="doubao-test",
        temperature=0.1,
    )

    _call_chat_api(config, [{"role": "user", "content": "ping"}])
    _call_chat_api(config, [{"role": "user", "content": "ping"}], max_tokens=16)

    assert "max_tokens" not in captured_payloads[0]
    assert captured_payloads[1]["max_tokens"] == 16


def test_translate_segments_with_segment_ids_only_updates_targeted_active_pending_rows(monkeypatch, tmp_path) -> None:
    settings = _settings(tmp_path)
    document_id = _create_document_with_segments(settings.db_path, ["Alpha", "Beta", "Gamma", "Delta"])
    with connect(settings.db_path) as conn:
        rows = conn.execute("SELECT id, source_text FROM segments WHERE document_id = ? ORDER BY segment_index", (document_id,)).fetchall()
        alpha_id, beta_id, gamma_id, delta_id = [row["id"] for row in rows]
        conn.execute("UPDATE segments SET is_active = 0 WHERE id = ?", (gamma_id,))
        conn.execute("UPDATE segments SET export_enabled = 0 WHERE id = ?", (delta_id,))
        conn.commit()
    translated_sources = []

    def fake_translate_row(client, row):
        translated_sources.append(row["source_text"])
        return {
            "ok": True,
            "translated_text": f"译文：{row['source_text']}",
            "translation_status": "translated",
            "review_status": row["review_status"],
            "notes": row["notes"],
            "latency_ms": 0,
            "error": None,
            "token_usage": {},
        }

    monkeypatch.setattr("translator_app.services.translation_service._translate_row", fake_translate_row)

    translate_segments_for_document(settings.db_path, settings, document_id, segment_ids=[beta_id, gamma_id, delta_id])

    with connect(settings.db_path) as conn:
        stored = {
            row["source_text"]: row
            for row in conn.execute(
                "SELECT source_text, translated_text, translation_status FROM segments WHERE document_id = ?",
                (document_id,),
            )
        }

    assert translated_sources == ["Beta"]
    assert stored["Alpha"]["translation_status"] == "pending"
    assert stored["Beta"]["translated_text"] == "译文：Beta"
    assert stored["Beta"]["translation_status"] == "translated"
    assert stored["Gamma"]["translation_status"] == "pending"
    assert stored["Delta"]["translation_status"] == "pending"
    assert alpha_id != beta_id



def test_translate_segments_skips_ignored_ocr_text(monkeypatch, tmp_path) -> None:
    settings = _settings(tmp_path)
    document_id = _create_document_with_segments(settings.db_path, ["#REF!", "Pocket lining 100%."])
    translated_sources = []

    def fake_translate_row(client, row):
        translated_sources.append(row["source_text"])
        return {
            "ok": True,
            "translated_text": f"译文：{row['source_text']}",
            "translation_status": "translated",
            "review_status": row["review_status"],
            "notes": row["notes"],
            "latency_ms": 0,
            "error": None,
            "token_usage": {},
        }

    monkeypatch.setattr("translator_app.services.translation_service._translate_row", fake_translate_row)

    translate_segments_for_document(settings.db_path, settings, document_id)

    assert translated_sources == ["Pocket lining 100%."]


def test_translate_segments_bypasses_numeric_text_without_api(monkeypatch, tmp_path) -> None:
    settings = _settings(tmp_path)
    document_id = _create_document_with_segments(settings.db_path, ["#REF!", "100%", "Pocket lining 100%."])
    translated_sources = []

    def fake_translate_row(client, row):
        translated_sources.append(row["source_text"])
        return {
            "ok": True,
            "translated_text": f"译文：{row['source_text']}",
            "translation_status": "translated",
            "review_status": row["review_status"],
            "notes": row["notes"],
            "latency_ms": 0,
            "error": None,
            "token_usage": {},
        }

    monkeypatch.setattr("translator_app.services.translation_service._translate_row", fake_translate_row)

    translate_segments_for_document(settings.db_path, settings, document_id)

    with connect(settings.db_path) as conn:
        rows = {
            row["source_text"]: row
            for row in conn.execute(
                "SELECT source_text, translated_text, translation_status, review_status FROM segments WHERE document_id = ?",
                (document_id,),
            )
        }
        ai_run_count = conn.execute("SELECT COUNT(*) FROM ai_runs").fetchone()[0]

    assert translated_sources == ["Pocket lining 100%."]
    assert rows["100%"]["translated_text"] == "100%"
    assert rows["100%"]["translation_status"] == "numeric_bypassed"
    assert rows["100%"]["review_status"] == "approved"
    assert ai_run_count == 1


def test_generate_page_translation_contexts_stores_fallback_context(tmp_path) -> None:
    settings = _settings(tmp_path)
    document_id = _create_document_with_segments(settings.db_path, ["Front panel", "Interior CF", "Pocket lining"])
    no_api_settings = AppSettings(**{**settings.__dict__, "translation_api_key": "your-api-key-here"})

    generate_page_translation_contexts_for_document(no_api_settings.db_path, no_api_settings, document_id)

    with connect(settings.db_path) as conn:
        page = conn.execute("SELECT translation_context FROM pages WHERE document_id = ?", (document_id,)).fetchone()

    assert "CF 优先为 Center Front/前中" in page["translation_context"]
    assert "Interior 在服装结构页中通常按内侧/内里理解" in page["translation_context"]


def test_generate_page_translation_contexts_skips_hidden_segments(monkeypatch, tmp_path) -> None:
    settings = _settings(tmp_path)
    document_id = _create_document_with_segments(settings.db_path, ["Interior CF", "Hidden CF"])
    monkeypatch.setattr(
        "translator_app.services.translation_service._generate_page_translation_context",
        lambda settings, profile, page_index, source_lines: "\n".join(source_lines),
    )
    with connect(settings.db_path) as conn:
        hidden_id = conn.execute(
            "SELECT id FROM segments WHERE document_id = ? AND source_text = 'Hidden CF'",
            (document_id,),
        ).fetchone()["id"]
        conn.execute("UPDATE segments SET export_enabled = 0 WHERE id = ?", (hidden_id,))
        conn.commit()

    generate_page_translation_contexts_for_document(settings.db_path, settings, document_id)

    with connect(settings.db_path) as conn:
        page = conn.execute("SELECT translation_context FROM pages WHERE document_id = ?", (document_id,)).fetchone()

    assert "Interior CF" in page["translation_context"]
    assert "Hidden CF" not in page["translation_context"]



def test_generate_page_translation_contexts_falls_back_when_ai_fails(monkeypatch, tmp_path) -> None:
    settings = _settings(tmp_path)
    document_id = _create_document_with_segments(settings.db_path, ["Interior CF"])

    def fail_call(*args, **kwargs):
        raise TranslationServiceError("临时失败")

    monkeypatch.setattr("translator_app.services.translation_service._call_chat_api", fail_call)

    generate_page_translation_contexts_for_document(settings.db_path, settings, document_id)

    with connect(settings.db_path) as conn:
        page = conn.execute("SELECT translation_context FROM pages WHERE document_id = ?", (document_id,)).fetchone()

    assert "CF 优先为 Center Front/前中" in page["translation_context"]



def test_translation_memory_conflicting_with_apparel_term_is_skipped(monkeypatch, tmp_path) -> None:
    settings = _settings(tmp_path)
    document_id = _create_document_with_segments(settings.db_path, ["Interior CF"])
    with connect(settings.db_path) as conn:
        conn.execute(
            """
            INSERT INTO translation_memory (source_text, target_text, domain, document_type, approved, usage_count)
            VALUES ('Interior CF', '内部碳纤维', '', '', 1, 99)
            """
        )
        conn.commit()

    def fake_translate_row(client, row):
        return {
            "ok": True,
            "translated_text": "内侧前中",
            "translation_status": "translated",
            "review_status": row["review_status"],
            "notes": row["notes"],
            "latency_ms": 0,
            "error": None,
            "token_usage": {},
        }

    monkeypatch.setattr("translator_app.services.translation_service._translate_row", fake_translate_row)

    translate_segments_for_document(settings.db_path, settings, document_id)

    with connect(settings.db_path) as conn:
        segment = conn.execute("SELECT translated_text, translation_status FROM segments WHERE document_id = ?", (document_id,)).fetchone()
        memory = conn.execute("SELECT usage_count FROM translation_memory WHERE source_text = 'Interior CF'").fetchone()

    assert segment["translated_text"] == "内侧前中"
    assert segment["translation_status"] == "translated"
    assert memory["usage_count"] == 99



def test_translation_memory_uses_non_conflicting_candidate_after_bad_same_profile(tmp_path) -> None:
    settings = _settings(tmp_path)
    document_id = _create_document_with_segments(settings.db_path, ["Interior CF"])
    with connect(settings.db_path) as conn:
        conn.execute(
            """
            INSERT INTO translation_memory (source_text, target_text, domain, document_type, approved, usage_count)
            VALUES ('Interior CF', '内部碳纤维', 'apparel', 'production_spec', 1, 99)
            """
        )
        conn.execute(
            """
            INSERT INTO translation_memory (source_text, target_text, domain, document_type, approved, usage_count)
            VALUES ('Interior CF', '内侧前中', 'apparel', 'production_spec', 1, 1)
            """
        )
        conn.commit()

    translate_segments_for_document(settings.db_path, settings, document_id)

    with connect(settings.db_path) as conn:
        segment = conn.execute("SELECT translated_text, translation_status FROM segments WHERE document_id = ?", (document_id,)).fetchone()

    assert segment["translated_text"] == "内侧前中"
    assert segment["translation_status"] == "memory_reused"



def test_translate_segments_passes_page_and_neighbor_context_to_api_row(monkeypatch, tmp_path) -> None:
    settings = _settings(tmp_path)
    document_id = _create_document_with_segments(settings.db_path, ["Front panel", "Interior CF", "Pocket lining"])
    with connect(settings.db_path) as conn:
        conn.execute(
            "UPDATE pages SET translation_context = '本页是服装结构说明页；CF=前中，不是碳纤维。' WHERE document_id = ?",
            (document_id,),
        )
        conn.commit()
    captured_rows = []

    def fake_translate_row(client, row):
        captured_rows.append(row)
        return {
            "ok": True,
            "translated_text": f"译文：{row['source_text']}",
            "translation_status": "translated",
            "review_status": row["review_status"],
            "notes": row["notes"],
            "latency_ms": 0,
            "error": None,
            "token_usage": {},
        }

    monkeypatch.setattr("translator_app.services.translation_service._translate_row", fake_translate_row)

    translate_segments_for_document(settings.db_path, settings, document_id)

    interior_row = next(row for row in captured_rows if row["source_text"] == "Interior CF")
    context = interior_row["segment_context"]
    page_context = interior_row["page_context"]
    assert context.previous == ("Front panel",)
    assert context.next == ("Pocket lining",)
    assert page_context.summary == "本页是服装结构说明页；CF=前中，不是碳纤维。"



def test_translate_segments_records_main_provider_for_simple_text(monkeypatch, tmp_path) -> None:
    settings = _settings(tmp_path)
    document_id = _create_document_with_segments(settings.db_path, ["Made in China"])

    def fake_translate_row(client, row):
        return {
            "ok": True,
            "translated_text": "中国制造",
            "translation_status": "translated",
            "review_status": row["review_status"],
            "notes": row["notes"],
            "latency_ms": 0,
            "error": None,
            "token_usage": {"source_chars": 13, "billing_unit": "characters"},
            "provider": client.provider,
            "model": client.model,
        }

    monkeypatch.setattr("translator_app.services.translation_service._translate_row", fake_translate_row)

    translate_segments_for_document(settings.db_path, settings, document_id)

    with connect(settings.db_path) as conn:
        ai_run = conn.execute("SELECT provider, model, token_usage FROM ai_runs").fetchone()

    assert ai_run["provider"] == "openai-compatible"
    assert ai_run["model"] == "deepseek-chat"
    assert "source_chars" in ai_run["token_usage"]



def test_translate_segments_does_not_reuse_duplicate_source_with_different_context(monkeypatch, tmp_path) -> None:
    settings = _settings(tmp_path)
    document_id = _create_document_with_segments(settings.db_path, ["Front panel", "Pocket lining 100%.", "Back panel", "Pocket lining 100%."])
    translated_contexts = []

    def fake_translate_row(client, row):
        context = row["segment_context"]
        translated_contexts.append((context.previous, context.next))
        return {
            "ok": True,
            "translated_text": f"译文：{row['source_text']}",
            "translation_status": "translated",
            "review_status": row["review_status"],
            "notes": row["notes"],
            "latency_ms": 0,
            "error": None,
            "token_usage": {"total_tokens": 12},
        }

    monkeypatch.setattr("translator_app.services.translation_service._translate_row", fake_translate_row)

    translate_segments_for_document(settings.db_path, settings, document_id)

    with connect(settings.db_path) as conn:
        rows = conn.execute(
            "SELECT source_text, translation_status FROM segments WHERE document_id = ? ORDER BY segment_index",
            (document_id,),
        ).fetchall()
        ai_run_count = conn.execute("SELECT COUNT(*) FROM ai_runs").fetchone()[0]

    assert len(translated_contexts) == 4
    assert translated_contexts[1] != translated_contexts[3]
    assert [row["translation_status"] for row in rows] == ["translated", "translated", "translated", "translated"]
    assert ai_run_count == 4


def test_deep_translation_api_test_uses_lightweight_ping(monkeypatch, tmp_path) -> None:
    settings = _settings(tmp_path)
    captured = {}

    def fake_call(config, messages, timeout=45, max_tokens=None):
        captured["config"] = config
        captured["messages"] = messages
        captured["timeout"] = timeout
        captured["max_tokens"] = max_tokens
        return ChatApiResult(content="OK", token_usage={})

    monkeypatch.setattr("translator_app.services.translation_service._call_chat_api", fake_call)

    result = test_deep_translation_api(settings)

    assert result == "OK"
    assert captured["config"].base_url == "https://ark.example.com"
    assert captured["config"].model == "doubao-test"
    assert captured["config"].temperature == 0
    assert captured["timeout"] == DEEP_TRANSLATION_API_TEST_TIMEOUT_SECONDS
    assert captured["max_tokens"] == DEEP_TRANSLATION_API_TEST_MAX_TOKENS
    assert captured["messages"] == [
        {"role": "system", "content": "只回复 OK。"},
        {"role": "user", "content": "ping"},
    ]
    assert "纺织类外贸工艺单装箱单" not in captured["messages"][0]["content"]


def _translation_row(source_text: str, review_status: str = "needs_review") -> dict:
    return {
        "id": 1,
        "source_text": source_text,
        "review_status": review_status,
        "notes": None,
        "term_matches": [],
        "document_profile": None,
        "segment_context": None,
        "page_context": None,
        "learned_examples": [],
        "translation_provider": "openai-compatible",
        "translation_model": "fake-model",
    }


def _create_document_with_segments(db_path, source_texts: list[str]) -> int:
    init_db(db_path)
    with connect(db_path) as conn:
        conn.execute("INSERT INTO documents (filename, source_path, status) VALUES ('sample.pdf', 'sample.pdf', 'processing')")
        document_id = conn.execute("SELECT id FROM documents").fetchone()["id"]
        conn.execute(
            "INSERT INTO pages (document_id, page_index, image_path, width, height) VALUES (?, 0, 'page.png', 100, 100)",
            (document_id,),
        )
        page_id = conn.execute("SELECT id FROM pages").fetchone()["id"]
        for index, source_text in enumerate(source_texts):
            conn.execute(
                """
                INSERT INTO segments (document_id, page_id, segment_index, source_text, x1, y1, x2, y2, translation_status)
                VALUES (?, ?, ?, ?, 0, 0, 10, 10, 'pending')
                """,
                (document_id, page_id, index, source_text),
            )
        conn.commit()
    return document_id


def _create_review_segment(db_path, review_status: str = "needs_review") -> int:
    init_db(db_path)
    with connect(db_path) as conn:
        conn.execute(
            """
            INSERT INTO documents (filename, source_path, status)
            VALUES ('sample.pdf', 'sample.pdf', 'ready_for_review')
            """
        )
        document_id = conn.execute("SELECT id FROM documents").fetchone()["id"]
        conn.execute(
            """
            INSERT INTO pages (document_id, page_index, image_path, width, height)
            VALUES (?, 0, 'page.png', 100, 100)
            """,
            (document_id,),
        )
        page_id = conn.execute("SELECT id FROM pages").fetchone()["id"]
        conn.execute(
            """
            INSERT INTO segments (
                document_id, page_id, segment_index, source_text, translated_text,
                x1, y1, x2, y2, translation_status, review_status
            )
            VALUES (?, ?, 0, 'Pocket lining 100%.', '口袋里布 100%。', 0, 0, 50, 20, 'translated', ?)
            """,
            (document_id, page_id, review_status),
        )
        segment_id = conn.execute("SELECT id FROM segments").fetchone()["id"]
        conn.commit()
    return segment_id



def _settings(tmp_path) -> AppSettings:
    return AppSettings(
        host="127.0.0.1",
        port=8123,
        data_dir=tmp_path,
        db_path=tmp_path / "app.db",
        log_level="INFO",
        upload_dir=tmp_path / "uploads",
        project_dir=tmp_path / "projects",
        export_dir=tmp_path / "exports",
        font_path=None,
        ocr_provider="pdf_text",
        ocr_lang="en",
        translation_api_base_url="https://api.deepseek.com",
        translation_api_key="primary-key",
        translation_model="deepseek-chat",
        translation_temperature=0.2,
        deep_translation_api_base_url="https://ark.example.com",
        deep_translation_api_key="secret-key",
        deep_translation_model="doubao-test",
        deep_translation_temperature=0.1,
        deep_translation_timeout_seconds=240,
        pdf_render_dpi=300,
        pdf_export_dpi=300,
        pdf_adaptive_background_fill=False,
    )
