from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal


@dataclass(frozen=True)
class BoundingBox:
    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def width(self) -> float:
        return max(0.0, self.x2 - self.x1)

    @property
    def height(self) -> float:
        return max(0.0, self.y2 - self.y1)


@dataclass(frozen=True)
class OCRBlock:
    text: str
    bbox: BoundingBox
    confidence: float = 1.0
    layout_kind: str = "line"
    layout_group_key: str | None = None
    layout_row: int | None = None
    layout_column: int | None = None
    layout_rowspan: int = 1
    layout_colspan: int = 1
    layout_confidence: float = 1.0
    layout_metadata: dict[str, Any] | None = None


@dataclass(frozen=True)
class SegmentDraft:
    page_id: int
    segment_index: int
    source_text: str
    bbox: BoundingBox
    ocr_confidence: float = 1.0
    layout_kind: str = "line"
    layout_group_key: str | None = None
    layout_row: int | None = None
    layout_column: int | None = None
    layout_rowspan: int = 1
    layout_colspan: int = 1
    layout_confidence: float = 1.0
    layout_metadata: dict[str, Any] | None = None


@dataclass(frozen=True)
class TermMatch:
    source_term: str
    target_term: str
    forbidden_terms: list[str]
    note: str = ""
    priority: int = 100
    is_uncertain: bool = False


@dataclass(frozen=True)
class TranslationMemoryMatch:
    source_text: str
    target_text: str
    score: float


@dataclass(frozen=True)
class KnowledgeUsage:
    translation_references: list[str] = field(default_factory=list)
    translation_checks: list[str] = field(default_factory=list)


ReviewStatus = Literal["unreviewed", "needs_review", "approved"]
LayoutStatus = Literal["pending", "layout_ok", "text_too_long", "overflow", "manual_adjust"]


@dataclass(frozen=True)
class ReviewSegment:
    id: int
    document_id: int
    page_id: int
    segment_index: int
    source_text: str
    translated_text: str | None
    edited_text: str | None
    effective_text: str
    bbox: BoundingBox
    ocr_confidence: float
    translation_status: str
    review_status: ReviewStatus
    layout_status: LayoutStatus
    layout_bbox: BoundingBox | None = None
    export_enabled: bool = True
    layout_kind: str = "line"
    layout_group_key: str | None = None
    layout_row: int | None = None
    layout_column: int | None = None
    layout_rowspan: int = 1
    layout_colspan: int = 1
    layout_confidence: float = 1.0
    layout_metadata: dict[str, Any] | None = None
    layout_source: str = "ocr"
    is_active: bool = True
    notes: str | None = None
    deep_candidate_id: int | None = None
    deep_candidate_text: str | None = None
    deep_candidate_note: str | None = None
    knowledge_usage: KnowledgeUsage = field(default_factory=KnowledgeUsage)
