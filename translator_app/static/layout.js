const layoutRoot = document.querySelector(".layout-adjust-layout");
const layoutStage = document.querySelector(".layout-stage");
const layoutScaleBox = document.querySelector(".page-scale-box");
const layoutViewport = document.querySelector(".page-viewport");
const layoutBoxes = Array.from(document.querySelectorAll(".layout-text-box"));
const saveLayoutButton = document.getElementById("save-layout-positions");
const layoutMessage = document.getElementById("layout-toolbar-message");
const zoomFitWidthButton = document.getElementById("layout-zoom-fit-width");
const zoomActualButton = document.getElementById("layout-zoom-actual");
const zoomOutButton = document.getElementById("layout-zoom-out");
const zoomInButton = document.getElementById("layout-zoom-in");
const zoomValue = document.getElementById("layout-zoom-value");
const panelSource = document.getElementById("layout-panel-source");
const panelTranslation = document.getElementById("layout-panel-translation");
const inputX = document.getElementById("layout-input-x");
const inputY = document.getElementById("layout-input-y");
const inputWidth = document.getElementById("layout-input-width");
const inputHeight = document.getElementById("layout-input-height");
const resetCurrentButton = document.getElementById("reset-current-layout");
const resetPageButton = document.getElementById("reset-page-layout");
const layoutExportForm = document.getElementById("layout-export-form");

const MIN_ZOOM = 0.15;
const MAX_ZOOM = 3;
const ZOOM_STEP = 0.1;
const MIN_BOX_SIZE = 4;
const TEXT_PADDING = 6;
const MIN_FONT_SIZE = 8;
const dirtyBoxes = new Map();
const measureCanvas = document.createElement("canvas");
const measureContext = measureCanvas.getContext("2d");
let selectedBox;
let currentZoomScale = 1;
let zoomMode = "fit-width";

function setLayoutMessage(message, isError = false) {
    if (!layoutMessage) {
        return;
    }
    layoutMessage.textContent = message;
    layoutMessage.classList.toggle("error", isError);
}

function pageWidth() {
    return Number(layoutScaleBox?.dataset.pageWidth) || layoutStage?.offsetWidth || 1;
}

function pageHeight() {
    return Number(layoutScaleBox?.dataset.pageHeight) || layoutStage?.offsetHeight || 1;
}

function clamp(value, min, max) {
    return Math.max(min, Math.min(max, value));
}

function boxRect(box) {
    const x = Number.parseFloat(box.dataset.x1) || 0;
    const y = Number.parseFloat(box.dataset.y1) || 0;
    const width = Math.max(MIN_BOX_SIZE, (Number.parseFloat(box.dataset.x2) || 0) - x);
    const height = Math.max(MIN_BOX_SIZE, (Number.parseFloat(box.dataset.y2) || 0) - y);
    return { x, y, width, height };
}

function setBoxRect(box, rect, markDirty = true) {
    const width = Math.min(Math.max(MIN_BOX_SIZE, rect.width), pageWidth());
    const height = Math.min(Math.max(MIN_BOX_SIZE, rect.height), pageHeight());
    const x = clamp(rect.x, 0, pageWidth() - width);
    const y = clamp(rect.y, 0, pageHeight() - height);
    box.dataset.x1 = String(x);
    box.dataset.y1 = String(y);
    box.dataset.x2 = String(x + width);
    box.dataset.y2 = String(y + height);
    box.style.left = `${x}px`;
    box.style.top = `${y}px`;
    box.style.width = `${width}px`;
    box.style.height = `${height}px`;
    applyLayoutTextFit(box);
    if (markDirty) {
        dirtyBoxes.set(box.dataset.segmentId, box);
        box.classList.add("dirty");
        if (saveLayoutButton) {
            saveLayoutButton.disabled = false;
        }
        setLayoutMessage("有未保存排版，请先保存后再导出。");
    }
    if (box === selectedBox) {
        updatePositionInputs(box);
    }
}

function updatePositionInputs(box) {
    const rect = boxRect(box);
    inputX.value = String(Math.round(rect.x));
    inputY.value = String(Math.round(rect.y));
    inputWidth.value = String(Math.round(rect.width));
    inputHeight.value = String(Math.round(rect.height));
}

function setInputsEnabled(enabled) {
    [inputX, inputY, inputWidth, inputHeight].forEach((input) => {
        if (input) {
            input.disabled = !enabled;
        }
    });
}

function selectBox(box) {
    selectedBox?.classList.remove("selected");
    selectedBox = box;
    selectedBox.classList.add("selected");
    panelSource.textContent = box.dataset.source || "";
    panelTranslation.textContent = box.dataset.translation || "";
    setInputsEnabled(true);
    if (resetCurrentButton) {
        resetCurrentButton.disabled = false;
    }
    updatePositionInputs(box);
}

function fontFamilyForBox(box) {
    return window.getComputedStyle(box).fontFamily || '"Microsoft YaHei", "Segoe UI", sans-serif';
}

function textWidth(text, fontSize, fontFamily) {
    if (!measureContext || !text) {
        return 0;
    }
    measureContext.font = `${fontSize}px ${fontFamily}`;
    return measureContext.measureText(text).width;
}

function isCjk(char) {
    return (char >= "㐀" && char <= "鿿") || (char >= "豈" && char <= "﫿");
}

function textTokens(text) {
    const tokens = [];
    let buffer = "";
    for (const char of text || "") {
        if (isCjk(char)) {
            if (buffer) {
                tokens.push(buffer);
                buffer = "";
            }
            tokens.push(char);
        } else if (/\s/.test(char)) {
            if (buffer) {
                tokens.push(buffer);
                buffer = "";
            }
            tokens.push(char);
        } else {
            buffer += char;
        }
    }
    if (buffer) {
        tokens.push(buffer);
    }
    return tokens;
}

function splitOversizedToken(token, fontSize, fontFamily, maxWidth) {
    const pieces = [];
    let current = "";
    for (const char of token) {
        const candidate = current + char;
        if (textWidth(candidate, fontSize, fontFamily) <= maxWidth || !current) {
            current = candidate;
        } else {
            pieces.push(current);
            current = char;
        }
    }
    if (current) {
        pieces.push(current);
    }
    return pieces.length ? pieces : [token];
}

function wrapParagraph(text, fontSize, fontFamily, maxWidth) {
    if (!text) {
        return [""];
    }
    const lines = [];
    let current = "";
    for (const token of textTokens(text)) {
        if (/^\s+$/.test(token) && !current) {
            continue;
        }
        const candidate = current + token;
        if (textWidth(candidate, fontSize, fontFamily) <= maxWidth || !current) {
            if (textWidth(candidate, fontSize, fontFamily) <= maxWidth) {
                current = candidate;
                continue;
            }
            const pieces = splitOversizedToken(token, fontSize, fontFamily, maxWidth);
            lines.push(...pieces.slice(0, -1));
            current = pieces[pieces.length - 1];
            continue;
        }
        lines.push(current.trimEnd());
        current = token.trimStart();
        if (textWidth(current, fontSize, fontFamily) > maxWidth) {
            const pieces = splitOversizedToken(current, fontSize, fontFamily, maxWidth);
            lines.push(...pieces.slice(0, -1));
            current = pieces[pieces.length - 1];
        }
    }
    if (current) {
        lines.push(current.trimEnd());
    }
    return lines;
}

function wrapText(text, fontSize, fontFamily, maxWidth) {
    const wrapped = [];
    for (const paragraph of (text || "").replace(/\r\n/g, "\n").replace(/\r/g, "\n").split("\n")) {
        wrapped.push(...wrapParagraph(paragraph.trim(), fontSize, fontFamily, maxWidth));
    }
    return wrapped.length ? wrapped : [""];
}

function fitLayoutText(box) {
    const rect = boxRect(box);
    const text = box.dataset.translation || "";
    const fontFamily = fontFamilyForBox(box);
    const availableWidth = Math.max(1, rect.width - TEXT_PADDING * 2);
    const availableHeight = Math.max(1, rect.height - TEXT_PADDING * 2);
    const maxSize = Math.max(10, Math.min(42, Math.floor(rect.height * 0.55)));
    let fallback = { fontSize: MIN_FONT_SIZE, lineHeight: Math.ceil(MIN_FONT_SIZE * 1.2), fits: false };
    for (let size = maxSize; size >= MIN_FONT_SIZE; size -= 1) {
        const lineHeight = Math.ceil(size * 1.2);
        const lines = wrapText(text, size, fontFamily, availableWidth);
        const fit = { fontSize: size, lineHeight, fits: lineHeight * lines.length <= availableHeight };
        fallback = fit;
        if (fit.fits) {
            return fit;
        }
    }
    return fallback;
}

function applyLayoutTextFit(box) {
    const fit = fitLayoutText(box);
    box.style.setProperty("--layout-preview-font-size", `${fit.fontSize}px`);
    box.style.setProperty("--layout-preview-line-height", `${fit.lineHeight}px`);
    box.classList.toggle("overflow-preview", !fit.fits);
}

function fitWidthScale() {
    if (!layoutViewport || !layoutScaleBox) {
        return 1;
    }
    const available = Math.max(1, layoutViewport.clientWidth - 24);
    return clamp(available / pageWidth(), MIN_ZOOM, MAX_ZOOM);
}

function applyZoom(nextScale) {
    currentZoomScale = clamp(nextScale, MIN_ZOOM, MAX_ZOOM);
    if (layoutStage) {
        layoutStage.style.setProperty("--review-zoom", String(currentZoomScale));
    }
    if (layoutScaleBox) {
        layoutScaleBox.style.width = `${pageWidth() * currentZoomScale}px`;
        layoutScaleBox.style.height = `${pageHeight() * currentZoomScale}px`;
    }
    if (zoomValue) {
        zoomValue.textContent = `${Math.round(currentZoomScale * 100)}%`;
    }
    zoomFitWidthButton?.classList.toggle("active", zoomMode === "fit-width");
    zoomActualButton?.classList.toggle("active", zoomMode === "actual");
}

function setZoomMode(mode) {
    zoomMode = mode;
    applyZoom(mode === "fit-width" ? fitWidthScale() : 1);
}

function setCustomZoom(scale) {
    zoomMode = "custom";
    applyZoom(scale);
}

async function postJson(url, data) {
    const response = await fetch(url, {
        method: "POST",
        headers: { "Accept": "application/json", "Content-Type": "application/json" },
        body: JSON.stringify(data),
    });
    const text = await response.text();
    let payload = {};
    if (text) {
        try {
            payload = JSON.parse(text);
        } catch (error) {
            payload = { detail: text };
        }
    }
    if (!response.ok) {
        throw new Error(payload.detail || "请求失败");
    }
    return payload;
}

function setupPointerEditing(box) {
    let pointerId;
    let startPointer;
    let startRect;
    let mode;

    box.addEventListener("pointerdown", (event) => {
        if (event.button !== 0) {
            return;
        }
        selectBox(box);
        pointerId = event.pointerId;
        startPointer = { x: event.clientX, y: event.clientY };
        startRect = boxRect(box);
        mode = event.target.closest(".layout-resize-handle") ? "resize" : "move";
        box.setPointerCapture?.(pointerId);
        event.preventDefault();
    });

    box.addEventListener("pointermove", (event) => {
        if (event.pointerId !== pointerId || !startPointer || !startRect) {
            return;
        }
        const dx = (event.clientX - startPointer.x) / currentZoomScale;
        const dy = (event.clientY - startPointer.y) / currentZoomScale;
        if (mode === "resize") {
            setBoxRect(box, {
                x: startRect.x,
                y: startRect.y,
                width: startRect.width + dx,
                height: startRect.height + dy,
            });
        } else {
            setBoxRect(box, {
                x: startRect.x + dx,
                y: startRect.y + dy,
                width: startRect.width,
                height: startRect.height,
            });
        }
        event.preventDefault();
    });

    function finish(event) {
        if (event.pointerId !== pointerId) {
            return;
        }
        box.releasePointerCapture?.(pointerId);
        pointerId = undefined;
        startPointer = undefined;
        startRect = undefined;
        mode = undefined;
    }

    box.addEventListener("pointerup", finish);
    box.addEventListener("pointercancel", finish);
}

function resetBoxToSource(box, markDirty = true) {
    const x1 = Number(box.dataset.sourceX1);
    const y1 = Number(box.dataset.sourceY1);
    const x2 = Number(box.dataset.sourceX2);
    const y2 = Number(box.dataset.sourceY2);
    if ([x1, y1, x2, y2].some((value) => Number.isNaN(value))) {
        return;
    }
    setBoxRect(box, { x: x1, y: y1, width: x2 - x1, height: y2 - y1 }, markDirty);
}

async function resetCurrentBoxOnServer() {
    if (!selectedBox) {
        return;
    }
    if (!window.confirm("将当前译文框重置回原文位置，是否继续？")) {
        return;
    }
    resetCurrentButton.disabled = true;
    setLayoutMessage("正在重置当前译文框…");
    try {
        await postJson(`/segments/${selectedBox.dataset.segmentId}/layout/reset`, {});
        resetBoxToSource(selectedBox, false);
        dirtyBoxes.delete(selectedBox.dataset.segmentId);
        selectedBox.classList.remove("dirty");
        saveLayoutButton.disabled = dirtyBoxes.size === 0;
        setLayoutMessage("当前译文框已重置到原文位置。");
    } catch (error) {
        setLayoutMessage(error.message || "重置当前译文框失败。", true);
    } finally {
        resetCurrentButton.disabled = false;
    }
}

async function resetPageBoxesOnServer() {
    const pageId = layoutRoot?.dataset.pageId;
    if (!pageId) {
        return;
    }
    if (!window.confirm("将本页全部译文框重置回原文位置，是否继续？")) {
        return;
    }
    resetPageButton.disabled = true;
    setLayoutMessage("正在重置本页排版…");
    try {
        await postJson(`/pages/${pageId}/segments/layout/reset`, {});
        layoutBoxes.forEach((box) => {
            resetBoxToSource(box, false);
            box.classList.remove("dirty");
        });
        dirtyBoxes.clear();
        saveLayoutButton.disabled = true;
        setLayoutMessage("本页译文框已全部重置到原文位置。");
    } catch (error) {
        setLayoutMessage(error.message || "重置本页排版失败。", true);
    } finally {
        resetPageButton.disabled = false;
    }
}

function updateSelectedFromInputs() {
    if (!selectedBox) {
        return;
    }
    setBoxRect(selectedBox, {
        x: Number(inputX.value) || 0,
        y: Number(inputY.value) || 0,
        width: Number(inputWidth.value) || MIN_BOX_SIZE,
        height: Number(inputHeight.value) || MIN_BOX_SIZE,
    });
}

layoutBoxes.forEach((box) => {
    applyLayoutTextFit(box);
    box.addEventListener("click", () => selectBox(box));
    setupPointerEditing(box);
});

document.fonts?.ready.then(() => layoutBoxes.forEach(applyLayoutTextFit));

[inputX, inputY, inputWidth, inputHeight].forEach((input) => {
    input?.addEventListener("change", updateSelectedFromInputs);
});

resetCurrentButton?.addEventListener("click", resetCurrentBoxOnServer);
resetPageButton?.addEventListener("click", resetPageBoxesOnServer);

layoutExportForm?.addEventListener("submit", (event) => {
    if (!dirtyBoxes.size) {
        return;
    }
    event.preventDefault();
    setLayoutMessage("有未保存排版，请先保存后再导出。", true);
    saveLayoutButton?.focus();
});

window.addEventListener("beforeunload", (event) => {
    if (!dirtyBoxes.size) {
        return;
    }
    event.preventDefault();
    event.returnValue = "";
});

saveLayoutButton?.addEventListener("click", async () => {
    const pageId = layoutRoot?.dataset.pageId;
    if (!pageId || !dirtyBoxes.size) {
        return;
    }
    const segments = Array.from(dirtyBoxes.values()).map((box) => ({
        segment_id: Number(box.dataset.segmentId),
        x1: Number(box.dataset.x1),
        y1: Number(box.dataset.y1),
        x2: Number(box.dataset.x2),
        y2: Number(box.dataset.y2),
    }));
    saveLayoutButton.disabled = true;
    setLayoutMessage("正在保存排版…");
    try {
        const result = await postJson(`/pages/${pageId}/segments/layout/positions`, { segments });
        dirtyBoxes.forEach((box) => box.classList.remove("dirty"));
        dirtyBoxes.clear();
        saveLayoutButton.disabled = true;
        setLayoutMessage(`已保存 ${result.updated || 0} 个译文框，可导出排版 PDF。`);
    } catch (error) {
        saveLayoutButton.disabled = false;
        setLayoutMessage(error.message || "保存排版失败。", true);
    }
});

zoomFitWidthButton?.addEventListener("click", () => setZoomMode("fit-width"));
zoomActualButton?.addEventListener("click", () => setZoomMode("actual"));
zoomOutButton?.addEventListener("click", () => setCustomZoom(currentZoomScale - ZOOM_STEP));
zoomInButton?.addEventListener("click", () => setCustomZoom(currentZoomScale + ZOOM_STEP));
window.addEventListener("resize", () => {
    if (zoomMode === "fit-width") {
        applyZoom(fitWidthScale());
    }
});

setInputsEnabled(false);
setZoomMode("fit-width");
if (layoutBoxes[0]) {
    selectBox(layoutBoxes[0]);
}
