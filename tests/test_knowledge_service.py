import pytest

from translator_app.models.database import connect, init_db
from translator_app.services.knowledge_service import (
    KnowledgeServiceError,
    batch_delete_candidate_terms,
    batch_set_terms_enabled,
    create_or_update_term,
    find_term_matches,
    source_term_matches,
)


def test_seeded_apparel_abbreviation_terms_match_document_domain(tmp_path) -> None:
    db_path = tmp_path / "translator.db"
    init_db(db_path)

    with connect(db_path) as conn:
        matches = find_term_matches(conn, "Interior CF", domain="apparel")

    assert matches[0].source_term == "CF"
    assert matches[0].target_term == "前中"
    assert "碳纤维" in matches[0].forbidden_terms


def test_domain_specific_term_wins_over_global_term(tmp_path) -> None:
    db_path = tmp_path / "translator.db"
    init_db(db_path)
    with connect(db_path) as conn:
        conn.execute(
            """
            INSERT INTO terms (source_term, target_term, domain, priority, enabled)
            VALUES ('CF', '通用 CF', NULL, 1, 1)
            """
        )
        conn.commit()

        matches = find_term_matches(conn, "Interior CF", domain="apparel")

    assert matches[0].target_term == "前中"


def test_single_letter_terms_do_not_match_inside_words(tmp_path) -> None:
    db_path = tmp_path / "translator.db"
    init_db(db_path)
    with connect(db_path) as conn:
        conn.execute(
            """
            INSERT INTO terms (source_term, target_term, domain, priority, enabled)
            VALUES ('S', '小号', 'apparel', 10, 1), ('H', '高度', 'apparel', 10, 1)
            """
        )
        conn.commit()

        transfer_matches = find_term_matches(conn, "TRANSFER", domain="apparel")
        shoulder_matches = find_term_matches(conn, "SHOULDER HEIGHT", domain="apparel")

    assert [match.source_term for match in transfer_matches] == []
    assert [match.source_term for match in shoulder_matches] == []


def test_single_letter_terms_match_standalone_abbreviations(tmp_path) -> None:
    db_path = tmp_path / "translator.db"
    init_db(db_path)
    with connect(db_path) as conn:
        conn.execute(
            """
            INSERT INTO terms (source_term, target_term, domain, priority, enabled)
            VALUES ('S', '小号', 'apparel', 10, 1), ('H', '高度', 'apparel', 10, 1)
            """
        )
        conn.commit()

        size_matches = find_term_matches(conn, "Size S/M", domain="apparel")
        height_matches = find_term_matches(conn, "W x H=high", domain="apparel")

    assert any(match.source_term == "S" for match in size_matches)
    assert any(match.source_term == "H" for match in height_matches)


def test_uncertain_terms_participate_in_matching(tmp_path) -> None:
    db_path = tmp_path / "translator.db"
    init_db(db_path)
    with connect(db_path) as conn:
        conn.execute(
            """
            INSERT INTO terms (source_term, target_term, domain, priority, enabled)
            VALUES ('SNST', '单针明线', 'apparel', 80, 0)
            """
        )
        conn.commit()

        matches = find_term_matches(conn, "1/8 SNST @ ARMHOLE", domain="apparel")

    snst = next(match for match in matches if match.source_term == "SNST")
    assert snst.target_term == "单针明线"
    assert snst.is_uncertain is True



def test_confirmed_term_wins_over_uncertain_term(tmp_path) -> None:
    db_path = tmp_path / "translator.db"
    init_db(db_path)
    with connect(db_path) as conn:
        conn.execute(
            """
            INSERT INTO terms (source_term, target_term, domain, priority, enabled)
            VALUES ('SNST', '候选译法', 'apparel', 10, 0), ('SNST', '已确认译法', 'apparel', 90, 1)
            """
        )
        conn.commit()

        matches = find_term_matches(conn, "1/8 SNST @ ARMHOLE", domain="apparel")

    snst_matches = [match for match in matches if match.source_term == "SNST"]
    assert len(snst_matches) == 1
    assert snst_matches[0].target_term == "已确认译法"
    assert snst_matches[0].is_uncertain is False



def test_set_term_enabled_confirms_uncertain_term(tmp_path) -> None:
    from translator_app.services.knowledge_service import set_term_enabled

    db_path = tmp_path / "translator.db"
    init_db(db_path)
    with connect(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO terms (source_term, target_term, domain, priority, enabled)
            VALUES ('SNST', '单针明线', 'apparel', 80, 0)
            """
        )
        term_id = cursor.lastrowid
        conn.commit()

    set_term_enabled(db_path, term_id, True)

    with connect(db_path) as conn:
        matches = find_term_matches(conn, "1/8 SNST @ ARMHOLE", domain="apparel")

    snst = next(match for match in matches if match.source_term == "SNST")
    assert snst.is_uncertain is False



def test_create_or_update_term_adds_confirmed_term(tmp_path) -> None:
    db_path = tmp_path / "translator.db"
    init_db(db_path)

    summary = create_or_update_term(
        db_path,
        source_term="Power Mesh",
        target_term="强力网布",
        domain="apparel",
        forbidden_terms="电源网",
        note="人工录入",
        enabled=True,
    )

    with connect(db_path) as conn:
        matches = find_term_matches(conn, "Use Power Mesh lining.", domain="apparel")

    assert summary.imported == 1
    match = next(match for match in matches if match.source_term == "Power Mesh")
    assert match.target_term == "强力网布"
    assert match.forbidden_terms == ["电源网"]
    assert match.is_uncertain is False



def test_create_or_update_term_adds_candidate_term(tmp_path) -> None:
    db_path = tmp_path / "translator.db"
    init_db(db_path)

    create_or_update_term(db_path, source_term="SNST", target_term="单针明线", domain="apparel", enabled=False)

    with connect(db_path) as conn:
        matches = find_term_matches(conn, "1/8 SNST @ ARMHOLE", domain="apparel")

    snst = next(match for match in matches if match.source_term == "SNST")
    assert snst.target_term == "单针明线"
    assert snst.is_uncertain is True



def test_create_or_update_term_rejects_empty_terms(tmp_path) -> None:
    db_path = tmp_path / "translator.db"
    init_db(db_path)

    with pytest.raises(KnowledgeServiceError, match="不能为空"):
        create_or_update_term(db_path, source_term="", target_term="强力网布")



def test_batch_set_terms_enabled_updates_selected_terms(tmp_path) -> None:
    db_path = tmp_path / "translator.db"
    init_db(db_path)
    with connect(db_path) as conn:
        first = conn.execute(
            "INSERT INTO terms (source_term, target_term, domain, enabled) VALUES ('SNST', '单针明线', 'apparel', 0)"
        ).lastrowid
        second = conn.execute(
            "INSERT INTO terms (source_term, target_term, domain, enabled) VALUES ('DN', '下针', 'apparel', 0)"
        ).lastrowid
        untouched = conn.execute(
            "INSERT INTO terms (source_term, target_term, domain, enabled) VALUES ('CF', '前中', 'apparel', 0)"
        ).lastrowid
        conn.commit()

    updated = batch_set_terms_enabled(db_path, [first, second, first], True)

    with connect(db_path) as conn:
        rows = conn.execute("SELECT id, enabled FROM terms WHERE id IN (?, ?, ?)", (first, second, untouched)).fetchall()

    states = {row["id"]: row["enabled"] for row in rows}
    assert updated == 2
    assert states[first] == 1
    assert states[second] == 1
    assert states[untouched] == 0



def test_batch_set_terms_enabled_requires_selection(tmp_path) -> None:
    db_path = tmp_path / "translator.db"
    init_db(db_path)

    with pytest.raises(KnowledgeServiceError, match="请先选择术语"):
        batch_set_terms_enabled(db_path, [], True)



def test_batch_delete_candidate_terms_only_deletes_unconfirmed(tmp_path) -> None:
    db_path = tmp_path / "translator.db"
    init_db(db_path)
    with connect(db_path) as conn:
        candidate = conn.execute(
            "INSERT INTO terms (source_term, target_term, domain, enabled) VALUES ('SNST', '单针明线', 'apparel', 0)"
        ).lastrowid
        confirmed = conn.execute(
            "INSERT INTO terms (source_term, target_term, domain, enabled) VALUES ('CF', '前中', 'apparel', 1)"
        ).lastrowid
        conn.commit()

    deleted = batch_delete_candidate_terms(db_path, [candidate, confirmed])

    with connect(db_path) as conn:
        rows = conn.execute("SELECT id, enabled FROM terms WHERE id IN (?, ?)", (candidate, confirmed)).fetchall()

    assert deleted == 1
    assert {row["id"]: row["enabled"] for row in rows} == {confirmed: 1}



def test_source_term_matches_normalizes_phrase_whitespace() -> None:
    assert source_term_matches("Use Power\nMesh lining.", "Power Mesh")
    assert not source_term_matches("Use SuperPower Mesh lining.", "Power Mesh")
    assert not source_term_matches("CFO label", "CF")
