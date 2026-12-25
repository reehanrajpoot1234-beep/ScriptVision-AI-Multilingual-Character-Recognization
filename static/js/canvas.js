
document.addEventListener("DOMContentLoaded", () => {

    const $ = id => document.getElementById(id);

    const canvas = $("drawing-canvas");

    if (!canvas) return;

    const ctx = canvas.getContext("2d", {
        willReadFrequently: true
    });

    const modeSelect = $("recognition-mode");
    const caseSelect = $("case-mode");
    const brushSize = $("brush-size");

    let language = "digit";
    let source = "canvas";
    let tool = "pen";
    let drawing = false;
    let activePointer = null;
    let busy = false;
    let selectedFile = null;
    let previewUrl = null;
    let history = [];
    let toastTimer = null;

    const modes = {
        digit: [
            ["multiple_digits", "Automatic Digit Recognition"],
            ["single_digit", "Single Digit Only"]
        ],
        english: [
            ["english_character", "Single Character"],
            ["english_word", "English Word"],
            ["english_sentence", "English Sentence"]
        ],
        arabic: [
            ["arabic_character", "Arabic Character"]
        ],
        urdu: [
            ["urdu_character", "Urdu Character"]
        ]
    };

    const tips = {
        single_digit:
            "Write one digit between 0 and 9.",
        multiple_digits:
            "Write a single digit or multiple separated digits on one line.",
        english_character:
            "Write one uppercase or lowercase English letter.",
        english_word:
            "Write a word with clearly separated letters.",
        english_sentence:
            "Write one line with separated letters and wider word spaces.",
        arabic_character:
            "Write one isolated Arabic character, including its dots.",
        urdu_character:
            "Write one isolated Urdu character, including its dots."
    };

    function showError(message) {

        $("error-message").textContent = message;
        $("error-message").hidden = false;

    }

    function hideError() {

        $("error-message").hidden = true;

    }

    function showToast(message) {

        const toast = $("toast-message");

        toast.textContent = message;
        toast.hidden = false;

        clearTimeout(toastTimer);

        toastTimer = setTimeout(() => {
            toast.hidden = true;
        }, 2500);

    }

    function updateTip() {

        $("recognition-tip").textContent =
            tips[modeSelect.value] || "";

    }

    function selectLanguage(value, preferredMode = null) {

        language = value;

        document.querySelectorAll(".language-option")
            .forEach(button => {

                button.classList.toggle(
                    "active",
                    button.dataset.language === value
                );

            });

        modeSelect.replaceChildren();

        modes[value].forEach(([mode, label]) => {

            const option = document.createElement("option");

            option.value = mode;
            option.textContent = label;

            modeSelect.appendChild(option);

        });

        if (
            preferredMode &&
            modes[value].some(item => item[0] === preferredMode)
        ) {
            modeSelect.value = preferredMode;
        }

        $("case-field").hidden = value !== "english";

        if (value !== "english") {
            caseSelect.value = "auto";
        }

        updateTip();
        hideError();
        resetResults();

    }

    document.querySelectorAll(".language-option")
        .forEach(button => {

            button.addEventListener("click", () => {

                if (busy) return;

                selectLanguage(button.dataset.language);

            });

        });

    modeSelect.addEventListener("change", () => {

        updateTip();
        resetResults();
        hideError();

    });

    caseSelect.addEventListener("change", resetResults);

    function selectSource(value) {

        source = value;

        document.querySelectorAll(".input-tab")
            .forEach(button => {

                button.classList.toggle(
                    "active",
                    button.dataset.source === value
                );

            });

        $("canvas-section").hidden = value !== "canvas";
        $("upload-section").hidden = value !== "upload";

        hideError();
        resetResults();

    }

    document.querySelectorAll(".input-tab")
        .forEach(button => {

            button.addEventListener("click", () => {

                if (busy) return;

                selectSource(button.dataset.source);

            });

        });

    function fillCanvas() {

        ctx.fillStyle = "#ffffff";

        ctx.fillRect(
            0,
            0,
            canvas.width,
            canvas.height
        );

    }

    function saveHistory() {

        history.push(
            ctx.getImageData(
                0,
                0,
                canvas.width,
                canvas.height
            )
        );

        if (history.length > 15) {
            history.shift();
        }

    }

    function hasInk() {

        const pixels = ctx.getImageData(
            0,
            0,
            canvas.width,
            canvas.height
        ).data;

        let darkPixels = 0;

        for (let i = 0; i < pixels.length; i += 4) {

            if (
                pixels[i] < 200 ||
                pixels[i + 1] < 200 ||
                pixels[i + 2] < 200
            ) {

                darkPixels++;

                if (darkPixels >= 5) {
                    return true;
                }

            }

        }

        return false;

    }

    function updateCanvasPlaceholder() {

        $("canvas-placeholder").hidden = hasInk();

    }

    function selectTool(value) {

        tool = value;

        $("pen-tool").classList.toggle(
            "active",
            value === "pen"
        );

        $("eraser-tool").classList.toggle(
            "active",
            value === "eraser"
        );

        canvas.style.cursor =
            value === "eraser" ? "cell" : "crosshair";

    }

    $("pen-tool").addEventListener("click", () => {
        selectTool("pen");
    });

    $("eraser-tool").addEventListener("click", () => {
        selectTool("eraser");
    });

    brushSize.addEventListener("input", () => {

        $("brush-value").textContent =
            `${brushSize.value} px`;

    });

    function getPosition(event) {

        const rect = canvas.getBoundingClientRect();

        return {
            x: (event.clientX - rect.left)
                * canvas.width / rect.width,
            y: (event.clientY - rect.top)
                * canvas.height / rect.height
        };

    }

    function applyBrush() {

        ctx.lineCap = "round";
        ctx.lineJoin = "round";

        ctx.lineWidth =
            Number(brushSize.value) *
            (tool === "eraser" ? 2 : 1);

        ctx.strokeStyle =
            tool === "eraser" ? "#ffffff" : "#000000";

        ctx.fillStyle = ctx.strokeStyle;

    }

    canvas.addEventListener("pointerdown", event => {

        if (
            busy ||
            drawing ||
            event.button !== 0
        ) return;

        event.preventDefault();

        saveHistory();

        drawing = true;
        activePointer = event.pointerId;

        canvas.setPointerCapture(event.pointerId);

        $("canvas-placeholder").hidden = true;

        hideError();
        resetResults();

        const point = getPosition(event);

        applyBrush();

        ctx.beginPath();

        ctx.arc(
            point.x,
            point.y,
            ctx.lineWidth / 2,
            0,
            Math.PI * 2
        );

        ctx.fill();

        ctx.beginPath();
        ctx.moveTo(point.x, point.y);

    });

    canvas.addEventListener("pointermove", event => {

        if (
            !drawing ||
            event.pointerId !== activePointer
        ) return;

        event.preventDefault();

        const point = getPosition(event);

        applyBrush();

        ctx.lineTo(point.x, point.y);
        ctx.stroke();

        ctx.beginPath();
        ctx.moveTo(point.x, point.y);

    });

    function stopDrawing(event) {

        if (
            !drawing ||
            event.pointerId !== activePointer
        ) return;

        drawing = false;
        activePointer = null;

        ctx.closePath();

        if (canvas.hasPointerCapture(event.pointerId)) {
            canvas.releasePointerCapture(event.pointerId);
        }

        updateCanvasPlaceholder();

    }

    canvas.addEventListener("pointerup", stopDrawing);
    canvas.addEventListener("pointercancel", stopDrawing);
    canvas.addEventListener("lostpointercapture", stopDrawing);

    $("undo-tool").addEventListener("click", () => {

        if (busy || drawing || !history.length) return;

        ctx.putImageData(history.pop(), 0, 0);

        updateCanvasPlaceholder();
        resetResults();

    });

    $("clear-tool").addEventListener("click", () => {

        if (busy || drawing) return;

        saveHistory();
        fillCanvas();

        updateCanvasPlaceholder();
        resetResults();
        hideError();

    });

    function removeImage() {

        selectedFile = null;

        if (previewUrl) {
            URL.revokeObjectURL(previewUrl);
            previewUrl = null;
        }

        $("image-input").value = "";
        $("preview-image").removeAttribute("src");
        $("upload-preview").hidden = true;
        $("upload-zone").hidden = false;

        resetResults();

    }

    function handleFile(file) {

        if (!file || busy) return;

        hideError();

        const extension =
            file.name.split(".").pop().toLowerCase();

        const allowed = [
            "png", "jpg", "jpeg", "bmp", "webp"
        ];

        if (!allowed.includes(extension)) {

            showError("Please select a supported image file.");
            return;

        }

        if (file.size > 10 * 1024 * 1024 - 4096) {

            showError("The image is too large. Select a smaller image.");
            return;

        }

        if (file.size === 0) {

            showError("The selected image is empty.");
            return;

        }

        if (previewUrl) {
            URL.revokeObjectURL(previewUrl);
        }

        selectedFile = file;
        previewUrl = URL.createObjectURL(file);

        $("preview-image").src = previewUrl;
        $("file-name").textContent = file.name;

        $("upload-preview").hidden = false;
        $("upload-zone").hidden = true;

        resetResults();

    }

    $("browse-button").addEventListener("click", () => {

        if (!busy) $("image-input").click();

    });

    $("image-input").addEventListener("change", event => {

        handleFile(event.target.files[0]);

    });

    $("remove-image").addEventListener("click", () => {

        if (!busy) removeImage();

    });

    const uploadZone = $("upload-zone");

    uploadZone.addEventListener("dragover", event => {

        event.preventDefault();

        if (!busy) {
            uploadZone.classList.add("dragover");
        }

    });

    uploadZone.addEventListener("dragleave", () => {

        uploadZone.classList.remove("dragover");

    });

    uploadZone.addEventListener("drop", event => {

        event.preventDefault();

        uploadZone.classList.remove("dragover");

        handleFile(event.dataTransfer.files[0]);

    });

    function resetResults() {

        $("result-empty").hidden = false;
        $("result-content").hidden = true;
        $("analysis-section").hidden = true;

        $("recognized-text").value = "";

        $("character-grid").replaceChildren();

    }

    function setLoading(value) {

        busy = value;

        $("recognize-button").disabled = value;
        $("loading-spinner").hidden = !value;

        $("recognize-label").textContent = value
            ? "Analyzing Handwriting..."
            : "Recognize Handwriting";

        modeSelect.disabled = value;
        caseSelect.disabled = value;

        document.querySelectorAll(
            ".language-option, .input-tab, .canvas-toolbar button, #browse-button, #remove-image"
        ).forEach(button => {
            button.disabled = value;
        });

    }

    function createElement(tag, className, text) {

        const element = document.createElement(tag);

        if (className) {
            element.className = className;
        }

        if (text !== undefined) {
            element.textContent = text;
        }

        return element;

    }

    function renderCharacter(prediction, index) {

        const card = createElement(
            "article",
            "character-card"
        );

        const header = createElement(
            "div",
            "character-card-header"
        );

        header.append(
            createElement(
                "span",
                "",
                `Character ${index + 1}`
            ),
            createElement(
                "span",
                "",
                `${Number(prediction.confidence).toFixed(2)}%`
            )
        );

        const image = document.createElement("img");

        image.src = prediction.processed_image;
        image.alt = "Processed CNN input";

        const value = createElement(
            "div",
            "character-value",
            prediction.character
        );

        value.dir = "auto";

        card.append(header, image, value);

        card.appendChild(
            createElement("div", "result-label", "TOP-3 PREDICTIONS")
        );

        prediction.top_predictions.forEach(candidate => {

            const row = createElement(
                "div",
                "candidate-row"
            );

            row.append(
                createElement(
                    "span",
                    "",
                    candidate.character
                ),
                createElement(
                    "span",
                    "",
                    `${Number(candidate.confidence).toFixed(2)}%`
                )
            );

            card.appendChild(row);

        });

        return card;

    }

    function renderResults(data) {

        $("result-empty").hidden = true;
        $("result-content").hidden = false;
        $("analysis-section").hidden = false;

        const resultText = $("recognized-text");

        resultText.value = data.recognized_text;
        resultText.dir = data.direction || "ltr";

        const confidence = Number(data.average_confidence);

        $("average-confidence").textContent =
            `${confidence.toFixed(2)}%`;

        $("confidence-fill").style.width =
            `${Math.min(100, Math.max(0, confidence))}%`;

        const color = confidence >= 90
            ? "var(--green)"
            : confidence >= 70
                ? "var(--orange)"
                : "var(--danger)";

        $("confidence-fill").style.background = color;
        $("average-confidence").style.color = color;

        $("confidence-level").textContent =
            `${data.confidence_level.toUpperCase()} MODEL CONFIDENCE`;

        $("character-count").textContent =
            data.character_count;

        $("word-count").textContent =
            data.language === "english"
                ? data.word_count
                : "—";

        $("processing-time").textContent =
            `${Number(data.processing_time_ms).toFixed(0)} ms`;

        $("inference-time").textContent =
            `${Number(data.inference_time_ms).toFixed(0)} ms`;

        $("original-result-image").src =
            data.original_image;

        $("annotated-result-image").src =
            data.annotated_image;

        const warnings = $("result-warnings");

        warnings.replaceChildren();

        (data.warnings || []).forEach(message => {

            warnings.appendChild(
                createElement("p", "", message)
            );

        });

        const grid = $("character-grid");

        grid.replaceChildren();

        data.predictions.forEach((prediction, index) => {

            grid.appendChild(
                renderCharacter(prediction, index)
            );

        });

    }

    async function recognize() {

        if (busy || drawing) return;

        hideError();

        if (source === "canvas" && !hasInk()) {

            showError("Please write something on the canvas.");
            return;

        }

        if (source === "upload" && !selectedFile) {

            showError("Please select an image first.");
            return;

        }

        resetResults();
        setLoading(true);

        try {

            let response;

            const mode = modeSelect.value;

            const caseMode = language === "english"
                ? caseSelect.value
                : "auto";

            if (source === "canvas") {

                response = await fetch(
                    "/api/recognize/canvas",
                    {
                        method: "POST",
                        headers: {
                            "Content-Type": "application/json"
                        },
                        body: JSON.stringify({
                            image: canvas.toDataURL("image/png"),
                            mode: mode,
                            case_mode: caseMode
                        })
                    }
                );

            } else {

                const formData = new FormData();

                formData.append("image", selectedFile);
                formData.append("mode", mode);
                formData.append("case_mode", caseMode);

                response = await fetch(
                    "/api/recognize/upload",
                    {
                        method: "POST",
                        body: formData
                    }
                );

            }

            const data = await response.json();

            if (!response.ok || !data.success) {

                throw new Error(
                    data.error || "Recognition failed."
                );

            }

                        if (
                mode === "single_digit" ||
                mode === "english_character"
            ) {

                const validationMode =
                    mode === "single_digit"
                        ? "multiple_digits"
                        : "english_word";

                let validationResponse;

                if (source === "canvas") {

                    validationResponse = await fetch(
                        "/api/recognize/canvas",
                        {
                            method: "POST",
                            headers: {
                                "Content-Type": "application/json"
                            },
                            body: JSON.stringify({
                                image: canvas.toDataURL("image/png"),
                                mode: validationMode,
                                case_mode: caseMode
                            })
                        }
                    );

                } else {

                    const validationForm = new FormData();

                    validationForm.append("image", selectedFile);
                    validationForm.append("mode", validationMode);
                    validationForm.append("case_mode", caseMode);

                    validationResponse = await fetch(
                        "/api/recognize/upload",
                        {
                            method: "POST",
                            body: validationForm
                        }
                    );

                }

                const validationData =
                    await validationResponse.json();

                if (
                    !validationResponse.ok ||
                    !validationData.success
                ) {

                    throw new Error(
                        validationData.error ||
                        "Unable to validate the handwritten input."
                    );

                }

                if (validationData.character_count > 1) {

                    const message =
                        mode === "single_digit"
                            ? "Multiple digits detected. Please select Automatic Digit Recognition."
                            : "Multiple characters detected. Please select English Word or English Sentence.";

                    showError(message);

                    return;

                }

            }

            renderResults(data);

            showToast("Recognition completed");

        } catch (error) {

            showError(
                error.message ||
                "Unable to connect to the AI engine."
            );

        } finally {

            setLoading(false);

        }

    }

    $("recognize-button").addEventListener(
        "click",
        recognize
    );

    $("copy-result").addEventListener("click", async () => {

        const text = $("recognized-text").value;

        try {

            await navigator.clipboard.writeText(text);

            showToast("Text copied successfully");

        } catch {

            $("recognized-text").select();

            showToast("Select Ctrl+C to copy the text.");

        }

    });

    $("download-result").addEventListener("click", () => {

        const text = $("recognized-text").value;

        const blob = new Blob(
            [text],
            { type: "text/plain;charset=utf-8" }
        );

        const url = URL.createObjectURL(blob);

        const link = document.createElement("a");

        link.href = url;
        link.download = "scriptvision-recognition.txt";

        document.body.appendChild(link);

        link.click();
        link.remove();

        setTimeout(() => URL.revokeObjectURL(url), 1000);

        showToast("Text download started");

    });

    $("reset-result").addEventListener(
        "click",
        resetResults
    );

    fillCanvas();
    updateCanvasPlaceholder();

    const requestedMode = new URLSearchParams(
        window.location.search
    ).get("mode");

    const initialLanguage = Object.keys(modes).find(
        key => modes[key].some(
            item => item[0] === requestedMode
        )
    );

    selectLanguage(
        initialLanguage || "digit",
        requestedMode
    );

});
