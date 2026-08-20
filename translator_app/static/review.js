const boxes = document.querySelectorAll(".segment-box");
const translationItems = document.querySelectorAll(".translation-list-item");
const translationList = document.querySelector(".translation-list");
const translationListItems = document.querySelector(".translation-list-items");
const pageStage = document.querySelector(".page-stage");
const comparisonStage = document.querySelector(".comparison-stage");
const pageViewport = document.querySelector(".page-viewport");
const pageScaleBox = document.querySelector(".page-scale-box");
const zoomFitWidthButton = document.getElementById("zoom-fit-width");
const zoomFitPageButton = document.getElementById("zoom-fit-page");
const zoomActualButton = document.getElementById("zoom-actual");
const zoomOutButton = document.getElementById("zoom-out");
const zoomInButton = document.getElementById("zoom-in");
const zoomValue = document.getElementById("zoom-value");
const batchHideRefFieldsButton = document.getElementById("batch-hide-ref-fields");
const restorePageExportButton = document.getElementById("restore-page-export");
const exportToolbarMessage = document.getElementById("export-toolbar-message");
const sourceBox = document.getElementById("panel-source");
const translationBox = document.getElementById("panel-translation");
const notesBox = document.getElementById("panel-notes");
const layoutBox = document.getElementById("panel-layout");
const knowledgeReferencesList = document.getElementById("panel-knowledge-references");
const knowledgeChecksList = document.getElementById("panel-knowledge-checks");
const deepCandidateBox = document.getElementById("panel-deep-candidate");
const deepCandidateNote = document.getElementById("panel-deep-candidate-note");
const confirmForm = document.getElementById("confirm-form");
const confirmButton = confirmForm?.querySelector("button");
const deepTranslateForm = document.getElementById("deep-translate-form");
const deepTranslateButton = deepTranslateForm?.querySelector("button");
const deepTranslateHint = deepTranslateForm?.querySelector(".hint");
const deepApiConfigured = deepTranslateForm?.dataset.deepApiConfigured === "true";
const deepTranslateDefaultHint = deepTranslateHint?.textContent || "";
const deepTranslateProgress = document.getElementById("deep-translate-progress");
const deepTranslateProgressBar = deepTranslateProgress?.querySelector("span");
const deepTranslateProgressText = document.getElementById("deep-translate-progress-text");
let deepTranslateProgressTimer;
const adoptDeepForm = document.getElementById("adopt-deep-form");
const adoptDeepButton = adoptDeepForm?.querySelector("button");
const showEditButton = document.getElementById("show-edit");
const editForm = document.getElementById("edit-form");
const editText = document.getElementById("edited_text");
const structureSelectionCount = document.getElementById("structure-selection-count");
const mergeSegmentsButton = document.getElementById("merge-segments");
const splitCurrentSegmentButton = document.getElementById("split-current-segment");
const selectedNoTranslateButton = document.getElementById("selected-no-translate");
const selectedRestoreTranslateButton = document.getElementById("selected-restore-translate");
const hideSelectedSegmentsButton = document.getElementById("hide-selected-segments");
const translatePendingSegmentsButton = document.getElementById("translate-pending-segments");
const undoLayoutOperationButton = document.getElementById("undo-layout-operation");
const splitSegmentForm = document.getElementById("split-segment-form");
const splitSourceText = document.getElementById("split-source-text");
const cancelSplitSegmentButton = document.getElementById("cancel-split-segment");
const structureToolbarMessage = document.getElementById("structure-toolbar-message");
const selectedSegmentIds = new Set();
const MIN_ZOOM = 0.15;
const MAX_ZOOM = 3;
const ZOOM_STEP = 0.1;
const DEFAULT_ZOOM_MODE = "fit-width";
const REVIEW_ZOOM_MODE_KEY = "reviewZoomMode";
const REVIEW_ZOOM_SCALE_KEY = "reviewZoomScale";
let lastSelectedBox;
let currentZoomScale = 1;
let zoomMode = window.localStorage?.getItem(REVIEW_ZOOM_MODE_KEY) || DEFAULT_ZOOM_MODE;
let customZoomScale = Number(window.localStorage?.getItem(REVIEW_ZOOM_SCALE_KEY)) || 1;

const layoutLabels = {
    pending: "尚未检测导出版面",
    layout_ok: "将作为页外批注导出",
    text_too_long: "历史状态：译文曾被判定过长",
    overflow: "历史状态：译文曾被判定可能超出版面",
    manual_adjust: "缺少可导出的译文，需要人工编辑",
};

function setupExportChoiceDialogs() {
    document.querySelectorAll(".export-choice-trigger").forEach((trigger) => {
        trigger.addEventListener("click", () => {
            const dialog = document.getElementById(trigger.dataset.dialogId);
            if (dialog?.showModal) {
                dialog.showModal();
            }
        });
    });
    document.querySelectorAll(".export-choice-close").forEach((button) => {
        button.addEventListener("click", () => {
            button.closest("dialog")?.close();
        });
    });
}

setupExportChoiceDialogs();

function resetDeepTranslateProgress() {
    window.clearInterval(deepTranslateProgressTimer);
    deepTranslateProgressTimer = undefined;
    deepTranslateButton?.classList.remove("loading");
    if (deepTranslateButton) {
        deepTranslateButton.textContent = deepApiConfigured ? "生成深度校对候选" : "深度校对 API 未配置";
    }
    deepTranslateProgress?.classList.add("hidden");
    deepTranslateProgress?.classList.remove("indeterminate");
    deepTranslateProgress?.setAttribute("aria-valuenow", "0");
    if (deepTranslateProgressBar) {
        deepTranslateProgressBar.style.width = "0%";
    }
    if (deepTranslateProgressText) {
        deepTranslateProgressText.textContent = "准备调用生成深度校对候选…";
        deepTranslateProgressText.classList.add("hidden");
    }
    if (deepTranslateHint) {
        deepTranslateHint.textContent = deepTranslateDefaultHint;
    }
}

function updateDeepTranslateProgress(value, text) {
    const cappedValue = Math.max(0, Math.min(95, value));
    deepTranslateProgress?.setAttribute("aria-valuenow", String(Math.round(cappedValue)));
    if (deepTranslateProgressBar) {
        deepTranslateProgressBar.style.width = `${cappedValue}%`;
    }
    if (text && deepTranslateProgressText) {
        deepTranslateProgressText.textContent = text;
    }
}

function startDeepTranslateProgress() {
    let progress = 8;
    deepTranslateProgress?.classList.remove("hidden");
    deepTranslateProgress?.classList.add("indeterminate");
    deepTranslateProgressText?.classList.remove("hidden");
    updateDeepTranslateProgress(progress, "正在调用生成深度校对候选，请勿关闭页面…");
    window.clearInterval(deepTranslateProgressTimer);
    deepTranslateProgressTimer = window.setInterval(() => {
        const increment = progress < 50 ? 7 : progress < 80 ? 4 : 1.5;
        progress = Math.min(94, progress + increment);
        updateDeepTranslateProgress(progress, "正在生成深度校对候选，完成后页面会自动刷新…");
    }, 800);
}

function closeInlineEditors(exceptItem) {
    translationItems.forEach((item) => {
        if (item === exceptItem) {
            return;
        }
        item.classList.remove("editing");
        item.querySelector(".translation-list-edit-form")?.classList.add("hidden");
    });
}

function openInlineEditor(item, box) {
    closeInlineEditors(item);
    item.classList.add("editing");
    const form = item.querySelector(".translation-list-edit-form");
    const textarea = form?.querySelector("textarea");
    if (!form || !textarea) {
        return;
    }
    textarea.value = box?.dataset.translation || textarea.value || "";
    form.classList.remove("hidden");
    textarea.focus();
    textarea.select();
}

function setExportToolbarMessage(message, isError = false) {
    if (!exportToolbarMessage) {
        return;
    }
    exportToolbarMessage.textContent = message;
    exportToolbarMessage.classList.toggle("error", isError);
}

function setStructureToolbarMessage(message, isError = false) {
    if (!structureToolbarMessage) {
        return;
    }
    structureToolbarMessage.textContent = message;
    structureToolbarMessage.classList.toggle("error", isError);
}

function selectedBoxes() {
    return Array.from(boxes).filter((box) => selectedSegmentIds.has(box.dataset.segmentId));
}

function applySelectionClasses() {
    boxes.forEach((box) => {
        const selected = selectedSegmentIds.has(box.dataset.segmentId);
        box.classList.toggle("selected", selected && selectedSegmentIds.size === 1);
        box.classList.toggle("multi-selected", selected && selectedSegmentIds.size > 1);
    });
    translationItems.forEach((item) => {
        const selected = selectedSegmentIds.has(item.dataset.segmentId);
        item.classList.toggle("selected", selected && selectedSegmentIds.size === 1);
        item.classList.toggle("multi-selected", selected && selectedSegmentIds.size > 1);
    });
    if (structureSelectionCount) {
        structureSelectionCount.textContent = `已选 ${selectedSegmentIds.size} 个片段`;
    }
    if (mergeSegmentsButton) {
        mergeSegmentsButton.disabled = selectedSegmentIds.size < 2;
    }
    if (splitCurrentSegmentButton) {
        splitCurrentSegmentButton.disabled = selectedSegmentIds.size !== 1;
    }
    if (selectedNoTranslateButton) {
        selectedNoTranslateButton.disabled = selectedSegmentIds.size === 0;
    }
    if (selectedRestoreTranslateButton) {
        selectedRestoreTranslateButton.disabled = selectedSegmentIds.size === 0;
    }
    if (hideSelectedSegmentsButton) {
        hideSelectedSegmentsButton.disabled = selectedSegmentIds.size === 0;
    }
    if (selectedSegmentIds.size !== 1) {
        splitSegmentForm?.classList.add("hidden");
    }
}

function setSingleSelection(box) {
    selectedSegmentIds.clear();
    selectedSegmentIds.add(box.dataset.segmentId);
    lastSelectedBox = box;
    applySelectionClasses();
}

function toggleMultiSelection(box) {
    const segmentId = box.dataset.segmentId;
    if (selectedSegmentIds.has(segmentId)) {
        selectedSegmentIds.delete(segmentId);
    } else {
        selectedSegmentIds.add(segmentId);
    }
    lastSelectedBox = box;
    applySelectionClasses();
}

function selectRange(box) {
    if (!lastSelectedBox) {
        setSingleSelection(box);
        return;
    }
    const ordered = Array.from(boxes);
    const start = ordered.indexOf(lastSelectedBox);
    const end = ordered.indexOf(box);
    if (start < 0 || end < 0) {
        setSingleSelection(box);
        return;
    }
    selectedSegmentIds.clear();
    ordered.slice(Math.min(start, end), Math.max(start, end) + 1).forEach((item) => selectedSegmentIds.add(item.dataset.segmentId));
    applySelectionClasses();
}

function selectedSegmentIdNumbers() {
    return Array.from(selectedSegmentIds).map((value) => Number(value)).filter((value) => Number.isFinite(value));
}

function rectsIntersect(first, second) {
    return first.left <= second.right && first.right >= second.left && first.top <= second.bottom && first.bottom >= second.top;
}

function selectionRectFromPoints(start, end) {
    return {
        left: Math.min(start.x, end.x),
        right: Math.max(start.x, end.x),
        top: Math.min(start.y, end.y),
        bottom: Math.max(start.y, end.y),
    };
}

function clampZoom(value) {
    return Math.max(MIN_ZOOM, Math.min(MAX_ZOOM, value));
}

function getPageNaturalSize() {
    const width = Number(pageScaleBox?.dataset.pageWidth) || pageStage?.offsetWidth || 1;
    const height = Number(pageScaleBox?.dataset.pageHeight) || pageStage?.offsetHeight || 1;
    return { width, height };
}

function availablePageViewportSize() {
    const stageRect = comparisonStage?.getBoundingClientRect();
    const viewportRect = pageViewport?.getBoundingClientRect();
    const width = pageViewport?.clientWidth || stageRect?.width || window.innerWidth;
    const top = viewportRect?.top || stageRect?.top || 0;
    const height = Math.max(320, window.innerHeight - top - 24);
    return { width, height };
}

function calculateFitWidthScale() {
    const { width: pageWidth } = getPageNaturalSize();
    const { width: availableWidth } = availablePageViewportSize();
    return clampZoom(availableWidth / pageWidth);
}

function calculateFitPageScale() {
    const { width: pageWidth, height: pageHeight } = getPageNaturalSize();
    const { width: availableWidth, height: availableHeight } = availablePageViewportSize();
    return clampZoom(Math.min(availableWidth / pageWidth, availableHeight / pageHeight));
}

function persistZoomState() {
    window.localStorage?.setItem(REVIEW_ZOOM_MODE_KEY, zoomMode);
    window.localStorage?.setItem(REVIEW_ZOOM_SCALE_KEY, String(customZoomScale));
}

function updateZoomButtons() {
    zoomFitWidthButton?.classList.toggle("active", zoomMode === "fit-width");
    zoomFitPageButton?.classList.toggle("active", zoomMode === "fit-page");
    zoomActualButton?.classList.toggle("active", zoomMode === "custom" && Math.abs(currentZoomScale - 1) < 0.01);
}

function applyReviewZoom() {
    if (!pageStage || !pageScaleBox) {
        return;
    }
    if (!["fit-width", "fit-page", "custom"].includes(zoomMode)) {
        zoomMode = DEFAULT_ZOOM_MODE;
    }
    const { width: pageWidth, height: pageHeight } = getPageNaturalSize();
    if (zoomMode === "fit-width") {
        currentZoomScale = calculateFitWidthScale();
    } else if (zoomMode === "fit-page") {
        currentZoomScale = calculateFitPageScale();
    } else {
        currentZoomScale = clampZoom(customZoomScale || 1);
        customZoomScale = currentZoomScale;
    }
    pageStage.style.setProperty("--review-zoom", String(currentZoomScale));
    pageScaleBox.style.width = `${Math.ceil(pageWidth * currentZoomScale)}px`;
    pageScaleBox.style.height = `${Math.ceil(pageHeight * currentZoomScale)}px`;
    if (zoomValue) {
        zoomValue.textContent = `${Math.round(currentZoomScale * 100)}%`;
    }
    updateZoomButtons();
    persistZoomState();
}

function setReviewZoomMode(nextMode) {
    zoomMode = nextMode;
    if (nextMode === "custom") {
        customZoomScale = currentZoomScale;
    }
    applyReviewZoom();
}

function setCustomReviewZoom(nextScale) {
    zoomMode = "custom";
    customZoomScale = clampZoom(nextScale);
    applyReviewZoom();
}

function setupReviewZoom() {
    if (!pageStage || !pageScaleBox) {
        return;
    }
    zoomFitWidthButton?.addEventListener("click", () => setReviewZoomMode("fit-width"));
    zoomFitPageButton?.addEventListener("click", () => setReviewZoomMode("fit-page"));
    zoomActualButton?.addEventListener("click", () => setCustomReviewZoom(1));
    zoomOutButton?.addEventListener("click", () => setCustomReviewZoom(currentZoomScale - ZOOM_STEP));
    zoomInButton?.addEventListener("click", () => setCustomReviewZoom(currentZoomScale + ZOOM_STEP));
    applyReviewZoom();
    const refreshFitZoom = () => {
        if (zoomMode === "fit-width" || zoomMode === "fit-page") {
            window.requestAnimationFrame(applyReviewZoom);
        }
    };
    if (window.ResizeObserver) {
        const resizeObserver = new ResizeObserver(refreshFitZoom);
        if (pageViewport) {
            resizeObserver.observe(pageViewport);
        }
        if (comparisonStage) {
            resizeObserver.observe(comparisonStage);
        }
    }
    window.addEventListener("resize", refreshFitZoom);
}

function updateDragSelectionOverlay(overlay, stageRect, selectionRect) {
    const scale = currentZoomScale || 1;
    overlay.style.left = `${(selectionRect.left - stageRect.left) / scale}px`;
    overlay.style.top = `${(selectionRect.top - stageRect.top) / scale}px`;
    overlay.style.width = `${(selectionRect.right - selectionRect.left) / scale}px`;
    overlay.style.height = `${(selectionRect.bottom - selectionRect.top) / scale}px`;
}

function focusFirstSelectedBox() {
    const firstBox = selectedBoxes()[0];
    if (firstBox) {
        lastSelectedBox = firstBox;
        selectSegment(firstBox, true);
    } else {
        applySelectionClasses();
    }
}

function scrollTranslationItemIntoView(item) {
    if (!item || !translationListItems) {
        return;
    }
    const itemRect = item.getBoundingClientRect();
    const listRect = translationListItems.getBoundingClientRect();
    if (itemRect.top < listRect.top) {
        translationListItems.scrollTop -= listRect.top - itemRect.top;
    } else if (itemRect.bottom > listRect.bottom) {
        translationListItems.scrollTop += itemRect.bottom - listRect.bottom;
    }
}

function parseJsonDataAttribute(value) {
    if (!value) {
        return [];
    }
    try {
        const parsed = JSON.parse(value);
        return Array.isArray(parsed) ? parsed.filter((item) => String(item).trim()) : [];
    } catch (_error) {
        return [];
    }
}

function updateKnowledgeUsageList(list, values, emptyText) {
    if (!list) {
        return;
    }
    list.replaceChildren();
    const shownValues = values.length ? values : [emptyText];
    shownValues.forEach((value) => {
        const item = document.createElement("li");
        item.textContent = value;
        list.appendChild(item);
    });
    list.classList.toggle("empty", !values.length);
}

async function postJsonState(url, data) {
    const response = await fetch(url, {
        method: "POST",
        body: JSON.stringify(data),
        headers: { Accept: "application/json", "Content-Type": "application/json" },
        credentials: "same-origin",
    });
    const result = await response.json();
    if (!response.ok) {
        throw new Error(result.detail || result.message || "结构操作失败。");
    }
    return result;
}

function applySegmentExportState(segmentId, exportEnabled) {
    const enabled = Boolean(exportEnabled);
    const box = Array.from(boxes).find((candidate) => candidate.dataset.segmentId === String(segmentId));
    const item = Array.from(translationItems).find((candidate) => candidate.dataset.segmentId === String(segmentId));
    [box, item].forEach((element) => {
        if (!element) {
            return;
        }
        element.dataset.exportEnabled = enabled ? "true" : "false";
        element.classList.toggle("export-disabled", !enabled);
    });
    const toggle = item?.querySelector(".translation-export-toggle");
    if (toggle) {
        toggle.textContent = enabled ? "设为不翻译" : "恢复翻译";
        toggle.setAttribute("aria-pressed", enabled ? "true" : "false");
    }
    const status = item?.querySelector(".translation-list-export-status");
    if (status) {
        status.textContent = enabled ? "翻译显示" : "不翻译";
    }
    if (box?.classList.contains("selected")) {
        const layoutStatus = box.dataset.layoutStatus || "pending";
        layoutBox.textContent = enabled ? layoutLabels[layoutStatus] || layoutStatus : "已设为不翻译/不显示；翻译和 PDF 批注会跳过该片段。";
        layoutBox.classList.toggle("warning", enabled && layoutStatus === "manual_adjust");
    }
}

async function postExportState(url, formData = undefined) {
    const response = await fetch(url, {
        method: "POST",
        body: formData,
        headers: { Accept: "application/json" },
        credentials: "same-origin",
    });
    const result = await response.json();
    if (!response.ok) {
        throw new Error(result.detail || result.message || "状态更新失败。");
    }
    return result;
}

function selectSegment(box, preserveSelection = false) {
    resetDeepTranslateProgress();
    closeInlineEditors();
    if (!preserveSelection) {
        setSingleSelection(box);
    } else {
        applySelectionClasses();
    }

    const segmentId = box.dataset.segmentId;
    const selectedTranslationItem = Array.from(translationItems).find((item) => item.dataset.segmentId === segmentId);
    scrollTranslationItemIntoView(selectedTranslationItem);

    const translation = box.dataset.translation || "";
    const translationStatus = box.dataset.translationStatus || "";
    const deepCandidate = box.dataset.deepCandidate || "";
    const candidateNote = box.dataset.deepCandidateNote || "";
    const notes = box.dataset.notes || "暂无说明";
    const layoutStatus = box.dataset.layoutStatus || "pending";
    const exportEnabled = box.dataset.exportEnabled !== "false";
    sourceBox.textContent = box.dataset.source || "";
    translationBox.textContent = translation || (translationStatus === "pending" ? "待翻译" : "暂无译文");
    deepCandidateBox.textContent = deepCandidate || "暂无深度译文候选";
    deepCandidateBox.classList.toggle("empty", !deepCandidate);
    deepCandidateNote.textContent = candidateNote || "候选不会影响导出；采纳后才会成为正式译文。";
    notesBox.textContent = notes;
    layoutBox.textContent = exportEnabled ? layoutLabels[layoutStatus] || layoutStatus : "已设为不翻译/不显示；翻译和 PDF 批注会跳过该片段。";
    layoutBox.classList.toggle("warning", exportEnabled && layoutStatus === "manual_adjust");
    updateKnowledgeUsageList(
        knowledgeReferencesList,
        parseJsonDataAttribute(box.dataset.knowledgeReferences),
        "没有匹配到翻译时参考。",
    );
    updateKnowledgeUsageList(
        knowledgeChecksList,
        parseJsonDataAttribute(box.dataset.knowledgeChecks),
        "暂无译文检查结果。",
    );

    confirmForm.action = `/segments/${segmentId}/confirm`;
    deepTranslateForm.action = `/segments/${segmentId}/deep-translate`;
    adoptDeepForm.action = `/segments/${segmentId}/adopt-deep-translation`;
    editForm.action = `/segments/${segmentId}/edit`;
    editText.value = translation;

    confirmButton.disabled = false;
    deepTranslateButton.disabled = !deepApiConfigured;
    adoptDeepButton.disabled = !deepCandidate;
    showEditButton.disabled = false;
    editForm.classList.add("hidden");
}

boxes.forEach((box) => {
    box.addEventListener("click", (event) => {
        if (event.shiftKey) {
            selectRange(box);
            selectSegment(box, true);
        } else if (event.ctrlKey || event.metaKey) {
            toggleMultiSelection(box);
            selectSegment(box, true);
        } else {
            selectSegment(box);
        }
    });
});

function setupDragSelection() {
    if (!pageStage || !boxes.length) {
        return;
    }
    let dragStart;
    let baseSelection = new Set();
    let overlay;
    let pointerId;
    let didDrag = false;

    pageStage.addEventListener("pointerdown", (event) => {
        if (event.button !== 0 || event.target.closest(".segment-box")) {
            return;
        }
        pointerId = event.pointerId;
        dragStart = { x: event.clientX, y: event.clientY };
        baseSelection = event.ctrlKey || event.metaKey ? new Set(selectedSegmentIds) : new Set();
        didDrag = false;
        overlay = document.createElement("div");
        overlay.className = "drag-selection-rect";
        pageStage.appendChild(overlay);
        pageStage.classList.add("drag-selecting");
        pageStage.setPointerCapture?.(pointerId);
        event.preventDefault();
    });

    pageStage.addEventListener("pointermove", (event) => {
        if (!dragStart || !overlay || event.pointerId !== pointerId) {
            return;
        }
        const dragCurrent = { x: event.clientX, y: event.clientY };
        const moved = Math.abs(dragCurrent.x - dragStart.x) > 3 || Math.abs(dragCurrent.y - dragStart.y) > 3;
        didDrag = didDrag || moved;
        const stageRect = pageStage.getBoundingClientRect();
        const selectionRect = selectionRectFromPoints(dragStart, dragCurrent);
        updateDragSelectionOverlay(overlay, stageRect, selectionRect);
        selectedSegmentIds.clear();
        baseSelection.forEach((segmentId) => selectedSegmentIds.add(segmentId));
        if (moved) {
            boxes.forEach((box) => {
                if (rectsIntersect(selectionRect, box.getBoundingClientRect())) {
                    selectedSegmentIds.add(box.dataset.segmentId);
                }
            });
        }
        applySelectionClasses();
        event.preventDefault();
    });

    function finishDrag(event) {
        if (!dragStart || event.pointerId !== pointerId) {
            return;
        }
        overlay?.remove();
        overlay = undefined;
        pageStage.classList.remove("drag-selecting");
        pageStage.releasePointerCapture?.(pointerId);
        dragStart = undefined;
        pointerId = undefined;
        if (didDrag) {
            focusFirstSelectedBox();
        } else if (!baseSelection.size) {
            selectedSegmentIds.clear();
            applySelectionClasses();
        }
        didDrag = false;
        event.preventDefault();
    }

    pageStage.addEventListener("pointerup", finishDrag);
    pageStage.addEventListener("pointercancel", finishDrag);
}

setupReviewZoom();
setupDragSelection();

translationItems.forEach((item) => {
    const selectButton = item.querySelector(".translation-list-select");
    const box = Array.from(boxes).find((candidate) => candidate.dataset.segmentId === item.dataset.segmentId);

    selectButton?.addEventListener("click", (event) => {
        if (!box) {
            return;
        }
        if (event.shiftKey) {
            selectRange(box);
            selectSegment(box, true);
        } else if (event.ctrlKey || event.metaKey) {
            toggleMultiSelection(box);
            selectSegment(box, true);
        } else {
            selectSegment(box);
        }
    });

    selectButton?.addEventListener("dblclick", () => {
        if (box) {
            selectSegment(box);
            openInlineEditor(item, box);
        }
    });

    item.querySelector(".translation-export-toggle")?.addEventListener("click", async (event) => {
        event.preventDefault();
        event.stopPropagation();
        const currentEnabled = item.dataset.exportEnabled !== "false";
        const nextEnabled = !currentEnabled;
        const formData = new FormData();
        formData.append("export_enabled", nextEnabled ? "true" : "false");
        try {
            const result = await postExportState(`/segments/${item.dataset.segmentId}/export`, formData);
            applySegmentExportState(item.dataset.segmentId, result.export_enabled);
            setExportToolbarMessage(nextEnabled ? "已恢复该片段翻译/显示。" : "已设为不翻译/不显示。");
        } catch (error) {
            setExportToolbarMessage(error.message || "状态更新失败。", true);
        }
    });

    item.querySelector(".translation-list-edit-form textarea")?.addEventListener("keydown", (event) => {
        if (event.key === "Escape") {
            event.preventDefault();
            closeInlineEditors();
        }
    });
});

batchHideRefFieldsButton?.addEventListener("click", async () => {
    const pageId = translationList?.dataset.pageId;
    if (!pageId) {
        return;
    }
    batchHideRefFieldsButton.disabled = true;
    try {
        const result = await postExportState(`/pages/${pageId}/segments/export/batch-hide-ref-fields`);
        (result.segment_ids || []).forEach((segmentId) => applySegmentExportState(segmentId, false));
        setExportToolbarMessage(`已将 ${result.updated || 0} 条 #REF!/空字段设为不翻译。`);
    } catch (error) {
        setExportToolbarMessage(error.message || "批量设置不翻译失败。", true);
    } finally {
        batchHideRefFieldsButton.disabled = false;
    }
});

restorePageExportButton?.addEventListener("click", async () => {
    const pageId = translationList?.dataset.pageId;
    if (!pageId) {
        return;
    }
    restorePageExportButton.disabled = true;
    try {
        const result = await postExportState(`/pages/${pageId}/segments/export/restore`);
        translationItems.forEach((item) => applySegmentExportState(item.dataset.segmentId, true));
        setExportToolbarMessage(`已恢复 ${result.updated || 0} 条翻译/显示。`);
    } catch (error) {
        setExportToolbarMessage(error.message || "恢复翻译/显示失败。", true);
    } finally {
        restorePageExportButton.disabled = false;
    }
});

async function setSelectedNoTranslate(enabled) {
    const pageId = translationList?.dataset.pageId;
    const segmentIds = selectedSegmentIdNumbers();
    if (!pageId || !segmentIds.length) {
        setStructureToolbarMessage("请先选择片段。", true);
        return;
    }
    selectedNoTranslateButton.disabled = true;
    selectedRestoreTranslateButton.disabled = true;
    try {
        const result = await postJsonState(`/pages/${pageId}/segments/no-translate`, { segment_ids: segmentIds, enabled });
        (result.segment_ids || []).forEach((segmentId) => applySegmentExportState(segmentId, result.export_enabled));
        setStructureToolbarMessage(enabled ? `已恢复 ${result.updated || 0} 个片段翻译/显示。` : `已将 ${result.updated || 0} 个片段设为不翻译/不显示。`);
    } catch (error) {
        setStructureToolbarMessage(error.message || "批量设置失败。", true);
    } finally {
        applySelectionClasses();
    }
}

selectedNoTranslateButton?.addEventListener("click", () => setSelectedNoTranslate(false));
selectedRestoreTranslateButton?.addEventListener("click", () => setSelectedNoTranslate(true));

hideSelectedSegmentsButton?.addEventListener("click", async () => {
    const pageId = translationList?.dataset.pageId;
    const segmentIds = selectedSegmentIdNumbers();
    if (!pageId || !segmentIds.length) {
        setStructureToolbarMessage("请先选择片段。", true);
        return;
    }
    const confirmed = window.confirm(`将隐藏 ${segmentIds.length} 个 OCR 区域；隐藏后不会翻译或导出，可用撤销恢复。是否继续？`);
    if (!confirmed) {
        return;
    }
    hideSelectedSegmentsButton.disabled = true;
    setStructureToolbarMessage("正在隐藏选中 OCR 区域…");
    try {
        const result = await postJsonState(`/pages/${pageId}/segments/layout/hide`, { segment_ids: segmentIds });
        window.location.assign(result.redirect_url || `/pages/${pageId}/review`);
    } catch (error) {
        setStructureToolbarMessage(error.message || "隐藏选中 OCR 区域失败。", true);
        applySelectionClasses();
    }
});

translatePendingSegmentsButton?.addEventListener("click", async () => {
    const pageId = translationList?.dataset.pageId;
    if (!pageId) {
        return;
    }
    translatePendingSegmentsButton.disabled = true;
    setStructureToolbarMessage("正在翻译本页待翻译片段…");
    try {
        const result = await postJsonState(`/pages/${pageId}/segments/translate-pending`, {});
        window.location.assign(result.redirect_url || `/pages/${pageId}/review`);
    } catch (error) {
        setStructureToolbarMessage(error.message || "翻译待翻译片段失败。", true);
        translatePendingSegmentsButton.disabled = false;
    }
});

undoLayoutOperationButton?.addEventListener("click", async () => {
    const pageId = translationList?.dataset.pageId;
    if (!pageId) {
        return;
    }
    const confirmed = window.confirm("撤销会恢复上一步合并/拆分/隐藏前的原片段，并隐藏本次生成的片段；如果生成片段已有译文或编辑，也会暂时不再生效。是否继续？");
    if (!confirmed) {
        return;
    }
    undoLayoutOperationButton.disabled = true;
    setStructureToolbarMessage("正在撤销上一步结构操作…");
    try {
        const result = await postJsonState(`/pages/${pageId}/segments/layout/undo`, {});
        window.location.assign(result.redirect_url || `/pages/${pageId}/review`);
    } catch (error) {
        setStructureToolbarMessage(error.message || "撤销失败。", true);
        undoLayoutOperationButton.disabled = false;
    }
});

mergeSegmentsButton?.addEventListener("click", async () => {
    const pageId = translationList?.dataset.pageId;
    const segmentIds = Array.from(selectedSegmentIds).map((value) => Number(value));
    if (!pageId || segmentIds.length < 2) {
        return;
    }
    const confirmed = window.confirm(`将把 ${segmentIds.length} 个片段合并成一个新的原文段落。原片段会隐藏但保留历史，是否继续？`);
    if (!confirmed) {
        return;
    }
    mergeSegmentsButton.disabled = true;
    setStructureToolbarMessage("正在合并片段…");
    try {
        const result = await postJsonState(`/pages/${pageId}/segments/merge`, { segment_ids: segmentIds });
        window.location.assign(result.redirect_url || `/pages/${pageId}/review`);
    } catch (error) {
        setStructureToolbarMessage(error.message || "合并失败。", true);
        applySelectionClasses();
    }
});

splitCurrentSegmentButton?.addEventListener("click", () => {
    if (selectedSegmentIds.size !== 1) {
        return;
    }
    const segmentId = Array.from(selectedSegmentIds)[0];
    const box = Array.from(boxes).find((candidate) => candidate.dataset.segmentId === segmentId);
    splitSourceText.value = box?.dataset.source || "";
    splitSegmentForm?.classList.remove("hidden");
    splitSourceText?.focus();
});

cancelSplitSegmentButton?.addEventListener("click", () => {
    splitSegmentForm?.classList.add("hidden");
});

splitSegmentForm?.addEventListener("submit", async (event) => {
    event.preventDefault();
    if (selectedSegmentIds.size !== 1) {
        return;
    }
    const segmentId = Array.from(selectedSegmentIds)[0];
    const pieces = (splitSourceText.value || "")
        .replace(/\r\n?/g, "\n")
        .split(/\n\s*\n+/)
        .map((piece) => piece.trim())
        .filter(Boolean);
    if (pieces.length < 2) {
        setStructureToolbarMessage("请至少输入两段原文；段落之间用空行分隔。", true);
        return;
    }
    const confirmed = window.confirm(`将把当前片段拆成 ${pieces.length} 个新片段。原片段会隐藏但保留历史，是否继续？`);
    if (!confirmed) {
        return;
    }
    setStructureToolbarMessage("正在拆分片段…");
    try {
        const result = await postJsonState(`/segments/${segmentId}/split`, { pieces });
        window.location.assign(result.redirect_url || window.location.pathname);
    } catch (error) {
        setStructureToolbarMessage(error.message || "拆分失败。", true);
    }
});

const params = new URLSearchParams(window.location.search);
const selectedSegments = (params.get("selected_segments") || "")
    .split(",")
    .map((value) => value.trim())
    .filter(Boolean);
const selectedSegment = params.get("selected_segment");
if (selectedSegments.length) {
    selectedSegmentIds.clear();
    selectedSegments.forEach((segmentId) => selectedSegmentIds.add(segmentId));
    const firstBox = Array.from(boxes).find((box) => box.dataset.segmentId === selectedSegments[0]);
    if (firstBox) {
        lastSelectedBox = firstBox;
        selectSegment(firstBox, true);
    } else {
        applySelectionClasses();
    }
} else if (selectedSegment) {
    const selectedBox = Array.from(boxes).find((box) => box.dataset.segmentId === selectedSegment);
    if (selectedBox) {
        selectSegment(selectedBox);
    }
} else {
    applySelectionClasses();
}

deepTranslateForm?.addEventListener("submit", async (event) => {
    event.preventDefault();
    if (!deepApiConfigured || deepTranslateButton.disabled) {
        return;
    }
    deepTranslateButton.disabled = true;
    deepTranslateButton.classList.add("loading");
    deepTranslateButton.textContent = "生成候选中…";
    if (deepTranslateHint) {
        deepTranslateHint.textContent = "正在调用生成深度校对候选，请等待页面自动刷新；较长片段可能需要数分钟。";
    }
    startDeepTranslateProgress();

    try {
        const response = await fetch(deepTranslateForm.action, {
            method: "POST",
            body: new FormData(deepTranslateForm),
            headers: { Accept: "application/json" },
            credentials: "same-origin",
        });
        const result = await response.json();
        if (result.redirect_url) {
            window.location.assign(result.redirect_url);
            return;
        }
        throw new Error(result.message || "生成深度校对候选请求没有返回跳转地址。");
    } catch (error) {
        window.clearInterval(deepTranslateProgressTimer);
        deepTranslateProgress?.classList.remove("indeterminate");
        updateDeepTranslateProgress(95, "请求失败，请刷新页面确认是否已生成候选；如果没有候选，请稍后重试。");
        deepTranslateButton.disabled = !deepApiConfigured;
        deepTranslateButton.classList.remove("loading");
        deepTranslateButton.textContent = deepApiConfigured ? "生成深度校对候选" : "深度校对 API 未配置";
        if (deepTranslateHint) {
            deepTranslateHint.textContent = error.message || "网络请求失败，请刷新页面确认是否已生成候选。";
        }
    }
});

showEditButton?.addEventListener("click", () => {
    editForm.classList.toggle("hidden");
    if (!editForm.classList.contains("hidden")) {
        editText.focus();
    }
});
