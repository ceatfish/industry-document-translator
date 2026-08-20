import pytest

from translator_app.models.database import connect, init_db
from translator_app.settings import AppSettings
from translator_app.services.review_service import (
    _extract_edit_term_candidates,
    adopt_deep_translation_candidate_and_confirm,
    batch_hide_ref_field_segments,
    confirm_segment,
    edit_segment,
    get_pending_page_segment_ids,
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
    update_page_segment_bboxes,
)


def test_extract_edit_term_candidates_learns_local_word_change() -> None:
    pairs = _extract_edit_term_candidates(
        "Use nylon lining for pocket.",
        "使用 尼龙 衬里 用于 口袋。",
        "使用 锦纶 衬里 用于 口袋。",
    )

    assert pairs == [("nylon", "锦纶")]


def test_edit_segment_saves_whole_memory_and_candidate_term(tmp_path) -> None:
    db_path = tmp_path / "translator.db"
    segment_id = _create_edit_learning_segment(db_path)

    edit_segment(db_path, segment_id, "使用 锦纶 衬里 用于 口袋。")

    with connect(db_path) as conn:
        memory = conn.execute("SELECT source_text, target_text, domain, document_type FROM translation_memory").fetchone()
        term = conn.execute("SELECT source_term, target_term, domain, enabled, note FROM terms WHERE source_term = 'nylon'").fetchone()

    assert memory["source_text"] == "Use nylon lining for pocket."
    assert memory["target_text"] == "使用 锦纶 衬里 用于 口袋。"
    assert memory["domain"] == "apparel"
    assert memory["document_type"] == "production_spec"
    assert term["source_term"] == "nylon"
    assert term["target_term"] == "锦纶"
    assert term["domain"] == "apparel"
    assert term["enabled"] == 0
    assert "人工校对" in term["note"]


def test_edit_segment_uses_ai_to_learn_phrase_candidate(monkeypatch, tmp_path) -> None:
    db_path = tmp_path / "translator.db"
    segment_id = _create_edit_learning_segment(
        db_path,
        source_text="Use Power Mesh lining for pocket.",
        translated_text="使用 电源网 衬里 用于 口袋。",
    )
    settings = _settings(tmp_path, db_path)

    def fake_call(config, messages, timeout=30):
        return type(
            "Result",
            (),
            {"content": '[{"source_term": "Power Mesh", "target_term": "强力网布"}]'},
        )()

    monkeypatch.setattr("translator_app.services.review_service._call_chat_api", fake_call)

    edit_segment(db_path, segment_id, "使用 强力网布 里布 用于 口袋。", settings)

    with connect(db_path) as conn:
        term = conn.execute(
            "SELECT source_term, target_term, enabled FROM terms WHERE source_term = 'Power Mesh'"
        ).fetchone()

    assert term["target_term"] == "强力网布"
    assert term["enabled"] == 0


def test_edit_segment_keeps_conflicting_enabled_term_and_adds_candidate(tmp_path) -> None:
    db_path = tmp_path / "translator.db"
    segment_id = _create_edit_learning_segment(db_path)
    with connect(db_path) as conn:
        conn.execute(
            """
            INSERT INTO terms (source_term, target_term, domain, category, note, priority, enabled)
            VALUES ('nylon', '尼龙', 'apparel', '人工维护', '原有词汇', 10, 1)
            """
        )
        conn.commit()

    edit_segment(db_path, segment_id, "使用 锦纶 衬里 用于 口袋。")

    with connect(db_path) as conn:
        rows = conn.execute("SELECT source_term, target_term, category, note, priority, enabled FROM terms WHERE source_term = 'nylon'").fetchall()

    assert len(rows) == 2
    enabled = next(row for row in rows if row["enabled"] == 1)
    candidate = next(row for row in rows if row["enabled"] == 0)
    assert enabled["target_term"] == "尼龙"
    assert enabled["category"] == "人工维护"
    assert enabled["priority"] == 10
    assert "原有词汇" in enabled["note"]
    assert candidate["target_term"] == "锦纶"
    assert candidate["category"] == "人工校对"
    assert "人工校对" in candidate["note"]
    assert "当前启用译法为 尼龙" in candidate["note"]


def test_edit_segment_replaces_existing_translation_memory(tmp_path) -> None:
    db_path = tmp_path / "translator.db"
    segment_id = _create_edit_learning_segment(db_path)
    with connect(db_path) as conn:
        conn.execute(
            """
            INSERT INTO translation_memory (source_text, target_text, domain, document_type, approved, usage_count)
            VALUES ('Use nylon lining for pocket.', '使用 尼龙 里布。', 'apparel', 'production_spec', 1, 3)
            """
        )
        conn.commit()

    edit_segment(db_path, segment_id, "使用 锦纶 衬里 用于 口袋。")

    with connect(db_path) as conn:
        rows = conn.execute("SELECT source_text, target_text, usage_count FROM translation_memory").fetchall()

    assert len(rows) == 1
    assert rows[0]["source_text"] == "Use nylon lining for pocket."
    assert rows[0]["target_text"] == "使用 锦纶 衬里 用于 口袋。"
    assert rows[0]["usage_count"] == 4


def test_review_page_hides_ignored_ocr_segments(tmp_path) -> None:
    db_path = tmp_path / "translator.db"
    init_db(db_path)
    with connect(db_path) as conn:
        conn.execute("INSERT INTO documents (filename, source_path, status) VALUES ('sample.pdf', 'sample.pdf', 'ready_for_review')")
        document_id = conn.execute("SELECT id FROM documents").fetchone()["id"]
        conn.execute(
            "INSERT INTO pages (document_id, page_index, image_path, width, height) VALUES (?, 0, 'page.png', 100, 100)",
            (document_id,),
        )
        page_id = conn.execute("SELECT id FROM pages").fetchone()["id"]
        conn.execute(
            """
            INSERT INTO segments (document_id, page_id, segment_index, source_text, translated_text, x1, y1, x2, y2, translation_status)
            VALUES (?, ?, 0, '#REF!', '有效但应隐藏', 0, 0, 10, 10, 'pending')
            """,
            (document_id, page_id),
        )
        conn.execute(
            """
            INSERT INTO segments (document_id, page_id, segment_index, source_text, translated_text, x1, y1, x2, y2, translation_status)
            VALUES (?, ?, 1, 'Pocket lining 100%.', '口袋里布 100%。', 10, 0, 50, 10, 'translated')
            """,
            (document_id, page_id),
        )
        conn.commit()

    page = get_review_page(db_path, page_id)

    assert [segment.source_text for segment in page.segments] == ["Pocket lining 100%."]


def test_review_page_segments_follow_visual_order(tmp_path) -> None:
    db_path = tmp_path / "translator.db"
    init_db(db_path)
    with connect(db_path) as conn:
        conn.execute("INSERT INTO documents (filename, source_path, status) VALUES ('sample.pdf', 'sample.pdf', 'ready_for_review')")
        document_id = conn.execute("SELECT id FROM documents").fetchone()["id"]
        conn.execute(
            "INSERT INTO pages (document_id, page_index, image_path, width, height) VALUES (?, 0, 'page.png', 100, 100)",
            (document_id,),
        )
        page_id = conn.execute("SELECT id FROM pages").fetchone()["id"]
        rows = [
            (0, "右侧旧序号", 60, 10, 80, 20),
            (1, "左侧旧序号", 10, 10, 30, 20),
            (2, "下一行", 10, 30, 30, 40),
        ]
        for segment_index, text, x1, y1, x2, y2 in rows:
            conn.execute(
                """
                INSERT INTO segments (document_id, page_id, segment_index, source_text, translated_text, x1, y1, x2, y2, translation_status)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'translated')
                """,
                (document_id, page_id, segment_index, text, text, x1, y1, x2, y2),
            )
        conn.commit()

    page = get_review_page(db_path, page_id)

    assert [segment.source_text for segment in page.segments] == ["左侧旧序号", "右侧旧序号", "下一行"]



def test_segment_export_state_can_be_toggled(tmp_path) -> None:
    db_path = tmp_path / "translator.db"
    segment_id = _create_review_segment(db_path)

    disabled = set_segment_export_enabled(db_path, segment_id, False)
    enabled = set_segment_export_enabled(db_path, segment_id, True)

    assert disabled.export_enabled is False
    assert enabled.export_enabled is True


def test_pending_page_segment_ids_skip_hidden_segments(tmp_path) -> None:
    db_path, page_id, segment_ids = _create_layout_page(db_path=tmp_path / "translator.db")
    with connect(db_path) as conn:
        conn.execute("UPDATE segments SET translation_status = 'pending' WHERE page_id = ?", (page_id,))
        conn.execute("UPDATE segments SET export_enabled = 0 WHERE id = ?", (segment_ids[1],))
        conn.commit()

    document_id, pending_ids = get_pending_page_segment_ids(db_path, page_id)

    assert document_id
    assert pending_ids == [segment_ids[0], segment_ids[2]]



def test_set_page_segments_export_enabled_marks_selected_no_translate(tmp_path) -> None:
    db_path, page_id, segment_ids = _create_layout_page(db_path=tmp_path / "translator.db")
    with connect(db_path) as conn:
        conn.execute("UPDATE segments SET translation_status = 'pending' WHERE page_id = ?", (page_id,))
        conn.commit()

    updated = set_page_segments_export_enabled(db_path, page_id, segment_ids[:2], False)
    page = get_review_page(db_path, page_id)
    _document_id, pending_ids = get_pending_page_segment_ids(db_path, page_id)

    assert [segment.id for segment in updated] == segment_ids[:2]
    assert [segment.export_enabled for segment in page.segments] == [False, False, True]
    assert [segment.is_active for segment in page.segments] == [True, True, True]
    assert pending_ids == [segment_ids[2]]



def test_set_page_segments_export_enabled_rejects_cross_page_selection(tmp_path) -> None:
    db_path, page_id, segment_ids = _create_layout_page(db_path=tmp_path / "translator.db")
    with connect(db_path) as conn:
        conn.execute(
            "INSERT INTO pages (document_id, page_index, image_path, width, height) VALUES (1, 1, 'page2.png', 100, 100)"
        )
        other_page_id = conn.execute("SELECT id FROM pages WHERE page_index = 1").fetchone()["id"]
        conn.execute(
            """
            INSERT INTO segments (document_id, page_id, segment_index, source_text, x1, y1, x2, y2)
            VALUES (1, ?, 0, 'Other page', 0, 0, 10, 10)
            """,
            (other_page_id,),
        )
        other_segment_id = conn.execute("SELECT id FROM segments WHERE page_id = ?", (other_page_id,)).fetchone()["id"]
        conn.commit()

    with pytest.raises(Exception, match="同一页"):
        set_page_segments_export_enabled(db_path, page_id, [segment_ids[0], other_segment_id], False)


def test_batch_hide_ref_field_segments_can_be_restored(tmp_path) -> None:
    db_path = tmp_path / "translator.db"
    init_db(db_path)
    with connect(db_path) as conn:
        conn.execute("INSERT INTO documents (filename, source_path, status) VALUES ('sample.pdf', 'sample.pdf', 'ready_for_review')")
        document_id = conn.execute("SELECT id FROM documents").fetchone()["id"]
        conn.execute(
            "INSERT INTO pages (document_id, page_index, image_path, width, height) VALUES (?, 0, 'page.png', 100, 100)",
            (document_id,),
        )
        page_id = conn.execute("SELECT id FROM pages").fetchone()["id"]
        for index, source_text in enumerate(["Style:#REF!", "DATE:#REF!", "Pocket lining 100%."]):
            conn.execute(
                """
                INSERT INTO segments (document_id, page_id, segment_index, source_text, translated_text, x1, y1, x2, y2, translation_status)
                VALUES (?, ?, ?, ?, '测试译文', 0, 0, 10, 10, 'translated')
                """,
                (document_id, page_id, index, source_text),
            )
        conn.commit()

    hidden_ids = batch_hide_ref_field_segments(db_path, page_id)
    page = get_review_page(db_path, page_id)
    restored = restore_page_export_segments(db_path, page_id)
    restored_page = get_review_page(db_path, page_id)

    assert len(hidden_ids) == 2
    assert [segment.export_enabled for segment in page.segments] == [False, False, True]
    assert restored == 2
    assert all(segment.export_enabled for segment in restored_page.segments)


def test_update_page_segment_bboxes_saves_positions_and_records_operation(tmp_path) -> None:
    db_path, page_id, segment_ids = _create_layout_page(db_path=tmp_path / "translator.db")

    updated = update_page_segment_bboxes(
        db_path,
        page_id,
        [{"segment_id": segment_ids[0], "x1": 10, "y1": 12, "x2": 80, "y2": 40}],
    )

    with connect(db_path) as conn:
        row = conn.execute(
            """
            SELECT x1, y1, x2, y2, layout_x1, layout_y1, layout_x2, layout_y2, layout_source
            FROM segments
            WHERE id = ?
            """,
            (segment_ids[0],),
        ).fetchone()
        operation = conn.execute("SELECT operation_type, source_segment_ids, created_segment_ids, payload FROM layout_operations").fetchone()

    assert [segment.id for segment in updated] == [segment_ids[0]]
    assert (row["x1"], row["y1"], row["x2"], row["y2"]) == (0, 0, 50, 10)
    assert (row["layout_x1"], row["layout_y1"], row["layout_x2"], row["layout_y2"]) == (10, 12, 80, 40)
    assert updated[0].bbox.x1 == 0
    assert updated[0].layout_bbox.x1 == 10
    assert row["layout_source"] == "manual"
    assert operation["operation_type"] == "manual_position"
    assert operation["created_segment_ids"] == "[]"
    assert str(segment_ids[0]) in operation["source_segment_ids"]
    assert "before" in operation["payload"]
    assert "after" in operation["payload"]



def test_update_page_segment_bboxes_rejects_cross_page_segment(tmp_path) -> None:
    db_path, page_id, segment_ids = _create_layout_page(db_path=tmp_path / "translator.db")
    with connect(db_path) as conn:
        conn.execute(
            "INSERT INTO pages (document_id, page_index, image_path, width, height) VALUES (1, 1, 'page2.png', 100, 100)"
        )
        other_page_id = conn.execute("SELECT id FROM pages WHERE page_index = 1").fetchone()["id"]
        conn.execute(
            """
            INSERT INTO segments (document_id, page_id, segment_index, source_text, x1, y1, x2, y2)
            VALUES (1, ?, 0, 'Other page', 0, 0, 10, 10)
            """,
            (other_page_id,),
        )
        other_segment_id = conn.execute("SELECT id FROM segments WHERE page_id = ?", (other_page_id,)).fetchone()["id"]
        conn.commit()

    with pytest.raises(Exception, match="同一页"):
        update_page_segment_bboxes(db_path, page_id, [{"segment_id": other_segment_id, "x1": 0, "y1": 0, "x2": 10, "y2": 10}])



def test_update_page_segment_bboxes_rejects_inactive_segment(tmp_path) -> None:
    db_path, page_id, segment_ids = _create_layout_page(db_path=tmp_path / "translator.db")
    with connect(db_path) as conn:
        conn.execute("UPDATE segments SET is_active = 0 WHERE id = ?", (segment_ids[0],))
        conn.commit()

    with pytest.raises(Exception, match="页面结构已变化"):
        update_page_segment_bboxes(db_path, page_id, [{"segment_id": segment_ids[0], "x1": 0, "y1": 0, "x2": 10, "y2": 10}])



def test_update_page_segment_bboxes_clamps_to_page_bounds(tmp_path) -> None:
    db_path, page_id, segment_ids = _create_layout_page(db_path=tmp_path / "translator.db")

    [segment] = update_page_segment_bboxes(
        db_path,
        page_id,
        [{"segment_id": segment_ids[0], "x1": 90, "y1": 95, "x2": 140, "y2": 130}],
    )

    assert segment.bbox.x1 == 0
    assert segment.bbox.y1 == 0
    assert segment.bbox.x2 == 50
    assert segment.bbox.y2 == 10
    assert segment.layout_bbox.x1 == 50
    assert segment.layout_bbox.y1 == 65
    assert segment.layout_bbox.x2 == 100
    assert segment.layout_bbox.y2 == 100



def test_reset_segment_layout_bbox_clears_layout_only(tmp_path) -> None:
    db_path, page_id, segment_ids = _create_layout_page(db_path=tmp_path / "translator.db")
    update_page_segment_bboxes(
        db_path,
        page_id,
        [{"segment_id": segment_ids[0], "x1": 10, "y1": 12, "x2": 80, "y2": 40}],
    )

    reset = reset_segment_layout_bbox(db_path, segment_ids[0])

    assert reset.bbox.x1 == 0
    assert reset.bbox.y1 == 0
    assert reset.layout_bbox is None
    with connect(db_path) as conn:
        operation = conn.execute("SELECT operation_type FROM layout_operations ORDER BY id DESC LIMIT 1").fetchone()
    assert operation["operation_type"] == "manual_position_reset"



def test_reset_page_layout_bboxes_clears_all_layout_overrides(tmp_path) -> None:
    db_path, page_id, segment_ids = _create_layout_page(db_path=tmp_path / "translator.db")
    update_page_segment_bboxes(
        db_path,
        page_id,
        [
            {"segment_id": segment_ids[0], "x1": 10, "y1": 12, "x2": 80, "y2": 40},
            {"segment_id": segment_ids[1], "x1": 20, "y1": 22, "x2": 90, "y2": 50},
        ],
    )

    reset = reset_page_layout_bboxes(db_path, page_id)
    page = get_review_page(db_path, page_id)

    assert [segment.id for segment in reset] == segment_ids[:2]
    assert all(segment.layout_bbox is None for segment in page.segments)



def test_hide_page_segments_removes_selected_segments_and_records_undo(tmp_path) -> None:
    db_path, page_id, segment_ids = _create_layout_page(db_path=tmp_path / "translator.db")
    with connect(db_path) as conn:
        conn.execute("UPDATE segments SET export_enabled = 0 WHERE id = ?", (segment_ids[1],))
        conn.commit()

    hidden_ids = hide_page_segments(db_path, page_id, segment_ids[:2])
    page = get_review_page(db_path, page_id)

    with connect(db_path) as conn:
        rows = conn.execute(
            "SELECT id, is_active, export_enabled FROM segments WHERE id IN (?, ?) ORDER BY id",
            tuple(segment_ids[:2]),
        ).fetchall()
        operation = conn.execute("SELECT operation_type, source_segment_ids, created_segment_ids, payload FROM layout_operations").fetchone()

    assert hidden_ids == segment_ids[:2]
    assert [row["is_active"] for row in rows] == [0, 0]
    assert [row["export_enabled"] for row in rows] == [0, 0]
    assert [segment.source_text for segment in page.segments] == ["Third line"]
    assert operation["operation_type"] == "manual_hide"
    assert operation["created_segment_ids"] == "[]"
    assert str(segment_ids[0]) in operation["source_segment_ids"]
    assert "export_enabled" in operation["payload"]



def test_undo_hide_restores_source_segments_and_export_states(tmp_path) -> None:
    db_path, page_id, segment_ids = _create_layout_page(db_path=tmp_path / "translator.db")
    with connect(db_path) as conn:
        conn.execute("UPDATE segments SET export_enabled = 0 WHERE id = ?", (segment_ids[1],))
        conn.commit()
    hide_page_segments(db_path, page_id, segment_ids[:2])

    restored = undo_last_layout_operation(db_path, page_id)
    page = get_review_page(db_path, page_id)

    with connect(db_path) as conn:
        rows = conn.execute(
            "SELECT id, is_active, export_enabled FROM segments WHERE id IN (?, ?) ORDER BY id",
            tuple(segment_ids[:2]),
        ).fetchall()
        operation = conn.execute("SELECT status FROM layout_operations").fetchone()

    assert [segment.id for segment in restored] == segment_ids[:2]
    assert [segment.source_text for segment in page.segments] == ["First line", "Second line", "Third line"]
    assert [row["is_active"] for row in rows] == [1, 1]
    assert [row["export_enabled"] for row in rows] == [1, 0]
    assert operation["status"] == "undone"



def test_hide_page_segments_rejects_inactive_selection(tmp_path) -> None:
    db_path, page_id, segment_ids = _create_layout_page(db_path=tmp_path / "translator.db")
    with connect(db_path) as conn:
        conn.execute("UPDATE segments SET is_active = 0 WHERE id = ?", (segment_ids[0],))
        conn.commit()

    with pytest.raises(Exception, match="页面结构已变化"):
        hide_page_segments(db_path, page_id, [segment_ids[0]])



def test_merge_page_segments_creates_manual_segment_and_hides_sources(tmp_path) -> None:
    db_path, page_id, segment_ids = _create_layout_page(db_path=tmp_path / "translator.db")

    merged = merge_page_segments(db_path, page_id, segment_ids[:2])

    page = get_review_page(db_path, page_id)
    with connect(db_path) as conn:
        inactive = conn.execute(
            "SELECT id, is_active, export_enabled FROM segments WHERE id IN (?, ?) ORDER BY id",
            tuple(segment_ids[:2]),
        ).fetchall()
        operation = conn.execute("SELECT operation_type, source_segment_ids, created_segment_ids FROM layout_operations").fetchone()

    assert merged.source_text == "First line\nSecond line"
    assert merged.layout_kind == "manual_merge"
    assert merged.layout_source == "manual"
    assert merged.review_status == "needs_review"
    assert [row["is_active"] for row in inactive] == [0, 0]
    assert [row["export_enabled"] for row in inactive] == [0, 0]
    assert [segment.source_text for segment in page.segments] == ["First line\nSecond line", "Third line"]
    assert operation["operation_type"] == "manual_merge"
    assert str(segment_ids[0]) in operation["source_segment_ids"]
    assert str(merged.id) in operation["created_segment_ids"]



def test_split_segment_creates_manual_segments_and_hides_source(tmp_path) -> None:
    db_path, page_id, segment_ids = _create_layout_page(db_path=tmp_path / "translator.db")

    created = split_segment(db_path, segment_ids[0], ["Alpha", "Beta"])

    page = get_review_page(db_path, page_id)
    with connect(db_path) as conn:
        original = conn.execute("SELECT is_active, export_enabled FROM segments WHERE id = ?", (segment_ids[0],)).fetchone()
        operation = conn.execute("SELECT operation_type, source_segment_ids, created_segment_ids FROM layout_operations").fetchone()

    assert [segment.source_text for segment in created] == ["Alpha", "Beta"]
    assert all(segment.layout_kind == "manual_split" for segment in created)
    assert all(segment.layout_source == "manual" for segment in created)
    assert original["is_active"] == 0
    assert original["export_enabled"] == 0
    assert [segment.source_text for segment in page.segments] == ["Alpha", "Beta", "Second line", "Third line"]
    assert operation["operation_type"] == "manual_split"
    assert str(segment_ids[0]) in operation["source_segment_ids"]



def test_merge_page_segments_rejects_cross_page_selection(tmp_path) -> None:
    db_path, page_id, segment_ids = _create_layout_page(db_path=tmp_path / "translator.db")
    with connect(db_path) as conn:
        conn.execute(
            "INSERT INTO pages (document_id, page_index, image_path, width, height) VALUES (1, 1, 'page2.png', 100, 100)"
        )
        other_page_id = conn.execute("SELECT id FROM pages WHERE page_index = 1").fetchone()["id"]
        conn.execute(
            """
            INSERT INTO segments (document_id, page_id, segment_index, source_text, x1, y1, x2, y2)
            VALUES (1, ?, 0, 'Other page', 0, 0, 10, 10)
            """,
            (other_page_id,),
        )
        other_segment_id = conn.execute("SELECT id FROM segments WHERE page_id = ?", (other_page_id,)).fetchone()["id"]
        conn.commit()

    with pytest.raises(Exception, match="同一页"):
        merge_page_segments(db_path, page_id, [segment_ids[0], other_segment_id])



def test_split_segment_rejects_single_piece(tmp_path) -> None:
    db_path, _page_id, segment_ids = _create_layout_page(db_path=tmp_path / "translator.db")

    with pytest.raises(Exception, match="至少输入两段"):
        split_segment(db_path, segment_ids[0], ["Only one"])



def test_split_segment_uses_horizontal_boxes_for_single_line_text(tmp_path) -> None:
    db_path, page_id, segment_ids = _create_layout_page(db_path=tmp_path / "translator.db", texts=["Alpha Beta", "Third line"])
    with connect(db_path) as conn:
        conn.execute("UPDATE segments SET x1 = 0, y1 = 0, x2 = 100, y2 = 10 WHERE id = ?", (segment_ids[0],))
        conn.commit()

    created = split_segment(db_path, segment_ids[0], ["Alpha", "Beta"])
    page = get_review_page(db_path, page_id)

    assert [segment.source_text for segment in created] == ["Alpha", "Beta"]
    assert created[0].bbox.y1 == 0
    assert created[0].bbox.y2 == 10
    assert created[1].bbox.y1 == 0
    assert created[1].bbox.y2 == 10
    assert created[0].bbox.x1 == 0
    assert created[0].bbox.x2 < created[1].bbox.x2
    assert created[0].bbox.width < 100
    assert created[1].bbox.width < 100
    assert [segment.source_text for segment in page.segments] == ["Alpha", "Beta", "Third line"]



def test_split_segment_preserves_height_for_wide_multiline_horizontal_text(tmp_path) -> None:
    db_path, _page_id, segment_ids = _create_layout_page(
        db_path=tmp_path / "translator.db",
        texts=["Alpha\nBeta\nGamma", "Third line"],
    )
    with connect(db_path) as conn:
        conn.execute("UPDATE segments SET x1 = 0, y1 = 0, x2 = 300, y2 = 60 WHERE id = ?", (segment_ids[0],))
        conn.commit()

    created = split_segment(db_path, segment_ids[0], ["Alpha", "Beta", "Gamma"])

    assert [segment.source_text for segment in created] == ["Alpha", "Beta", "Gamma"]
    assert created[0].bbox.x1 < created[1].bbox.x1 < created[2].bbox.x1
    assert {segment.bbox.y1 for segment in created} == {0}
    assert {segment.bbox.y2 for segment in created} == {60}
    assert all(segment.bbox.height == 60 for segment in created)
    assert created[0].layout_metadata["split_orientation"] == "horizontal"
    assert created[0].layout_metadata["bbox_strategy"] == "text_span"



def test_split_segment_pads_short_text_span_for_wide_horizontal_text(tmp_path) -> None:
    db_path, _page_id, segment_ids = _create_layout_page(
        db_path=tmp_path / "translator.db",
        texts=["A Long horizontal label", "Third line"],
    )
    with connect(db_path) as conn:
        conn.execute("UPDATE segments SET x1 = 0, y1 = 0, x2 = 300, y2 = 60 WHERE id = ?", (segment_ids[0],))
        conn.commit()

    created = split_segment(db_path, segment_ids[0], ["A", "Long horizontal label"])

    assert created[0].bbox.y1 == 0
    assert created[0].bbox.y2 == 60
    assert created[0].bbox.x1 == 0
    assert created[1].bbox.x2 == 300
    assert created[0].bbox.x1 < created[1].bbox.x1
    assert created[0].bbox.width > 13
    assert created[0].layout_metadata["split_orientation"] == "horizontal"
    assert created[0].layout_metadata["bbox_strategy"] == "text_span"



def test_split_segment_uses_line_aware_boxes_for_true_multiline_text(tmp_path) -> None:
    db_path, _page_id, segment_ids = _create_layout_page(
        db_path=tmp_path / "translator.db",
        texts=["Alpha\nBeta", "Third line"],
    )
    with connect(db_path) as conn:
        conn.execute("UPDATE segments SET x1 = 0, y1 = 0, x2 = 80, y2 = 40 WHERE id = ?", (segment_ids[0],))
        conn.commit()

    created = split_segment(db_path, segment_ids[0], ["Alpha", "Beta"])

    assert created[0].bbox.y1 < created[1].bbox.y1
    assert created[0].bbox.y2 <= created[1].bbox.y1
    assert created[0].layout_metadata["split_orientation"] == "line_aware"
    assert created[0].layout_metadata["bbox_strategy"] == "line_text_span"


def test_split_segment_uses_line_aware_boxes_for_wide_excel_text_box(tmp_path) -> None:
    db_path, _page_id, segment_ids = _create_layout_page(
        db_path=tmp_path / "translator.db",
        texts=["CONSTRUCTION\nBAR TACK @ SIDE SEAM", "Third line"],
    )
    with connect(db_path) as conn:
        conn.execute(
            "UPDATE segments SET x1 = 0, y1 = 0, x2 = 320, y2 = 60, layout_kind = 'excel_text_box' WHERE id = ?",
            (segment_ids[0],),
        )
        conn.commit()

    created = split_segment(db_path, segment_ids[0], ["CONSTRUCTION", "BAR TACK @ SIDE SEAM"])

    assert created[0].bbox.y1 < created[1].bbox.y1
    assert created[0].bbox.y2 <= created[1].bbox.y1
    assert created[0].layout_metadata["split_orientation"] == "line_aware"
    assert created[0].layout_metadata["source_layout_kind"] == "excel_text_box"



def test_split_segment_preserves_height_when_wide_multiline_pieces_do_not_match(tmp_path) -> None:
    db_path, _page_id, segment_ids = _create_layout_page(
        db_path=tmp_path / "translator.db",
        texts=["Alpha\nBeta\nGamma", "Third line"],
    )
    with connect(db_path) as conn:
        conn.execute("UPDATE segments SET x1 = 0, y1 = 0, x2 = 300, y2 = 60 WHERE id = ?", (segment_ids[0],))
        conn.commit()

    created = split_segment(db_path, segment_ids[0], ["One", "Two", "Three"])

    assert created[0].bbox.x1 < created[1].bbox.x1 < created[2].bbox.x1
    assert {segment.bbox.y1 for segment in created} == {0}
    assert {segment.bbox.y2 for segment in created} == {60}
    assert all(segment.bbox.height == 60 for segment in created)
    assert created[0].layout_metadata["split_orientation"] == "horizontal"
    assert created[0].layout_metadata["bbox_strategy"] == "length_proportional"



def test_undo_merge_restores_sources_and_hides_created_segment(tmp_path) -> None:
    db_path, page_id, segment_ids = _create_layout_page(db_path=tmp_path / "translator.db")
    merged = merge_page_segments(db_path, page_id, segment_ids[:2])

    restored = undo_last_layout_operation(db_path, page_id)
    page = get_review_page(db_path, page_id)

    with connect(db_path) as conn:
        merged_row = conn.execute("SELECT is_active, export_enabled FROM segments WHERE id = ?", (merged.id,)).fetchone()
        operation = conn.execute("SELECT status FROM layout_operations").fetchone()

    assert [segment.id for segment in restored] == segment_ids[:2]
    assert [segment.source_text for segment in page.segments] == ["First line", "Second line", "Third line"]
    assert merged_row["is_active"] == 0
    assert merged_row["export_enabled"] == 0
    assert operation["status"] == "undone"



def test_undo_split_restores_source_and_hides_created_segments(tmp_path) -> None:
    db_path, page_id, segment_ids = _create_layout_page(db_path=tmp_path / "translator.db")
    created = split_segment(db_path, segment_ids[0], ["Alpha", "Beta"])

    restored = undo_last_layout_operation(db_path, page_id)
    page = get_review_page(db_path, page_id)

    with connect(db_path) as conn:
        rows = conn.execute(
            "SELECT id, is_active, export_enabled FROM segments WHERE id IN (?, ?) ORDER BY id",
            (created[0].id, created[1].id),
        ).fetchall()

    assert [segment.id for segment in restored] == [segment_ids[0]]
    assert [segment.source_text for segment in page.segments] == ["First line", "Second line", "Third line"]
    assert [row["is_active"] for row in rows] == [0, 0]
    assert [row["export_enabled"] for row in rows] == [0, 0]



def test_merge_after_split_created_segments_succeeds(tmp_path) -> None:
    db_path, page_id, segment_ids = _create_layout_page(db_path=tmp_path / "translator.db", texts=["Alpha Beta", "Third line"])
    created = split_segment(db_path, segment_ids[0], ["Alpha", "Beta"])

    merged = merge_page_segments(db_path, page_id, [segment.id for segment in created])
    page = get_review_page(db_path, page_id)

    assert merged.source_text == "Alpha\nBeta"
    assert [segment.source_text for segment in page.segments] == ["Alpha\nBeta", "Third line"]



def test_stage_deep_translation_candidate_keeps_segment_pending(tmp_path) -> None:
    db_path = tmp_path / "translator.db"
    segment_id = _create_review_segment(db_path)

    result = stage_deep_translation_candidate(db_path, segment_id, "口袋内衬 100%。")

    with connect(db_path) as conn:
        segment = conn.execute("SELECT edited_text FROM segments WHERE id = ?", (segment_id,)).fetchone()
        candidate = conn.execute(
            "SELECT candidate_text, status FROM deep_translation_candidates WHERE segment_id = ?",
            (segment_id,),
        ).fetchone()
        memory_count = conn.execute("SELECT COUNT(*) AS count FROM translation_memory").fetchone()["count"]
        term_count = conn.execute("SELECT COUNT(*) AS count FROM terms").fetchone()["count"]

    assert segment["edited_text"] is None
    assert result.edited_text is None
    assert result.effective_text == "口袋里布 100%。"
    assert result.deep_candidate_text == "口袋内衬 100%。"
    assert result.review_status == "needs_review"
    assert "深度校对候选" in (result.notes or "")
    assert candidate["candidate_text"] == "口袋内衬 100%。"
    assert candidate["status"] == "pending"
    assert memory_count == 0
    assert term_count >= 4


_checks = ["approved", "unreviewed"]


def test_stage_deep_translation_candidate_allows_non_review_statuses(tmp_path) -> None:
    for review_status in _checks:
        db_path = tmp_path / f"{review_status}.db"
        segment_id = _create_review_segment(db_path, review_status=review_status)

        result = stage_deep_translation_candidate(db_path, segment_id, "口袋内衬 100%。")

        with connect(db_path) as conn:
            segment = conn.execute(
                "SELECT review_status, edited_text FROM segments WHERE id = ?",
                (segment_id,),
            ).fetchone()
            candidate = conn.execute(
                "SELECT candidate_text, status FROM deep_translation_candidates WHERE segment_id = ?",
                (segment_id,),
            ).fetchone()

        assert segment["review_status"] == review_status
        assert segment["edited_text"] is None
        assert result.review_status == review_status
        assert result.deep_candidate_text == "口袋内衬 100%。"
        assert candidate["candidate_text"] == "口袋内衬 100%。"
        assert candidate["status"] == "pending"


def test_adopt_deep_translation_candidate_confirms_and_writes_memory(tmp_path) -> None:
    db_path = tmp_path / "translator.db"
    segment_id = _create_review_segment(db_path)
    stage_deep_translation_candidate(db_path, segment_id, "口袋内衬 100%。")

    result = adopt_deep_translation_candidate_and_confirm(db_path, segment_id)

    with connect(db_path) as conn:
        memory = conn.execute("SELECT source_text, target_text, domain, document_type FROM translation_memory").fetchone()
        candidate = conn.execute("SELECT status FROM deep_translation_candidates WHERE segment_id = ?", (segment_id,)).fetchone()

    assert result.edited_text == "口袋内衬 100%。"
    assert result.effective_text == "口袋内衬 100%。"
    assert result.review_status == "approved"
    assert result.deep_candidate_text is None
    assert memory["source_text"] == "Pocket lining 100%."
    assert memory["target_text"] == "口袋内衬 100%。"
    assert memory["domain"] == "apparel"
    assert memory["document_type"] == "production_spec"
    assert candidate["status"] == "adopted"


def test_confirm_segment_does_not_adopt_deep_candidate(tmp_path) -> None:
    db_path = tmp_path / "translator.db"
    segment_id = _create_review_segment(db_path)
    stage_deep_translation_candidate(db_path, segment_id, "口袋内衬 100%。")

    result = confirm_segment(db_path, segment_id)

    with connect(db_path) as conn:
        memory = conn.execute("SELECT target_text FROM translation_memory").fetchone()
        candidate = conn.execute("SELECT candidate_text, status FROM deep_translation_candidates WHERE segment_id = ?", (segment_id,)).fetchone()

    assert result.edited_text is None
    assert result.effective_text == "口袋里布 100%。"
    assert result.review_status == "approved"
    assert memory["target_text"] == "口袋里布 100%。"
    assert candidate["candidate_text"] == "口袋内衬 100%。"
    assert candidate["status"] == "pending"


def test_new_deep_translation_candidate_supersedes_previous_pending_candidate(tmp_path) -> None:
    db_path = tmp_path / "translator.db"
    segment_id = _create_review_segment(db_path)

    stage_deep_translation_candidate(db_path, segment_id, "口袋内衬 100%。")
    result = stage_deep_translation_candidate(db_path, segment_id, "口袋衬里 100%。")

    with connect(db_path) as conn:
        rows = conn.execute(
            """
            SELECT candidate_text, status
            FROM deep_translation_candidates
            WHERE segment_id = ?
            ORDER BY id
            """,
            (segment_id,),
        ).fetchall()

    assert result.deep_candidate_text == "口袋衬里 100%。"
    assert [(row["candidate_text"], row["status"]) for row in rows] == [
        ("口袋内衬 100%。", "superseded"),
        ("口袋衬里 100%。", "pending"),
    ]


def _create_edit_learning_segment(
    db_path,
    source_text: str = "Use nylon lining for pocket.",
    translated_text: str = "使用 尼龙 衬里 用于 口袋。",
) -> int:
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
                x1, y1, x2, y2, translation_status
            )
            VALUES (?, ?, 0, ?, ?, 0, 0, 50, 20, 'translated')
            """,
            (document_id, page_id, source_text, translated_text),
        )
        segment_id = conn.execute("SELECT id FROM segments").fetchone()["id"]
        conn.commit()
    return segment_id



def _create_layout_page(db_path, texts=None):
    init_db(db_path)
    texts = texts or ["First line", "Second line", "Third line"]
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
        for index, text in enumerate(texts):
            conn.execute(
                """
                INSERT INTO segments (document_id, page_id, segment_index, source_text, x1, y1, x2, y2)
                VALUES (?, ?, ?, ?, 0, ?, 50, ?)
                """,
                (document_id, page_id, index, text, index * 20, index * 20 + 10),
            )
        segment_ids = [row["id"] for row in conn.execute("SELECT id FROM segments ORDER BY segment_index").fetchall()]
        conn.commit()
    return db_path, page_id, segment_ids



def _settings(tmp_path, db_path) -> AppSettings:
    return AppSettings(
        host="127.0.0.1",
        port=8123,
        data_dir=tmp_path,
        db_path=db_path,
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
