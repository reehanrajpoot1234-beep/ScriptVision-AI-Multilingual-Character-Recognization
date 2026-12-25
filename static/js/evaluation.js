
document.addEventListener("DOMContentLoaded", () => {

    const $ = id => document.getElementById(id);

    if (!$("evaluation-content")) return;

    let models = {};

    const languages = [
        "digit",
        "english",
        "arabic",
        "urdu"
    ];

    const appearance = {
        digit: {
            name: "Digit CNN",
            symbol: "123",
            color: "#60a5fa",
            className: "blue-icon"
        },
        english: {
            name: "English CNN",
            symbol: "Aa",
            color: "#a78bfa",
            className: "purple-icon"
        },
        arabic: {
            name: "Arabic CNN",
            symbol: "ع",
            color: "#34d399",
            className: "green-icon"
        },
        urdu: {
            name: "Urdu CNN",
            symbol: "پ",
            color: "#fbbf24",
            className: "orange-icon"
        }
    };

    function element(tag, className, text) {

        const node = document.createElement(tag);

        if (className) {
            node.className = className;
        }

        if (text !== undefined) {
            node.textContent = text;
        }

        return node;

    }

    function percentage(value) {

        if (
            value === null ||
            value === undefined ||
            !Number.isFinite(Number(value))
        ) {
            return "N/A";
        }

        return `${Number(value).toFixed(2)}%`;

    }

    function number(value, decimals = 0) {

        if (
            value === null ||
            value === undefined ||
            !Number.isFinite(Number(value))
        ) {
            return "N/A";
        }

        return Number(value).toLocaleString(
            "en-US",
            {
                maximumFractionDigits: decimals
            }
        );

    }

    function renderOverview() {

        const container = $("evaluation-overview");

        container.replaceChildren();

        languages.forEach(language => {

            const model = models[language];

            if (!model) return;

            const style = appearance[language];

            const card = element(
                "article",
                "evaluation-summary-card"
            );

            const icon = element(
                "div",
                `language-icon ${style.className}`,
                style.symbol
            );

            const accuracy = element(
                "div",
                "evaluation-accuracy",
                percentage(model.metrics.test_accuracy)
            );

            accuracy.style.color = style.color;

            card.append(
                icon,
                element("h3", "", style.name),
                element("p", "", model.dataset.name),
                accuracy,
                element(
                    "div",
                    "evaluation-caption",
                    "Reported Test Accuracy"
                )
            );

            container.appendChild(card);

        });

    }

    function renderComparison() {

        const chart = $("comparison-chart");

        chart.replaceChildren();

        languages.forEach(language => {

            const model = models[language];

            if (!model) return;

            const style = appearance[language];

            const value = model.metrics.test_accuracy;

            const row = element(
                "div",
                "comparison-row"
            );

            const track = element(
                "div",
                "comparison-track"
            );

            const fill = element(
                "div",
                "comparison-fill"
            );

            fill.style.width = value === null
                ? "0%"
                : `${Math.max(0, Math.min(100, value))}%`;

            fill.style.background = style.color;

            track.appendChild(fill);

            const label = element(
                "div",
                "comparison-value",
                percentage(value)
            );

            label.style.color = style.color;

            row.append(
                element(
                    "div",
                    "comparison-label",
                    style.name
                ),
                track,
                label
            );

            chart.appendChild(row);

        });

    }

    function metricCard(label, value, color = null) {

        const card = element(
            "article",
            "evaluation-metric"
        );

        const result = element(
            "strong",
            "",
            value
        );

        if (color && value !== "N/A") {
            result.style.color = color;
        }

        card.append(
            element("span", "", label),
            result
        );

        return card;

    }

    function renderMetrics(model) {

        const container = $("evaluation-metrics");

        container.replaceChildren();

        const metrics = model.metrics;

        const entries = [
            ["Test Accuracy", percentage(metrics.test_accuracy)],
            ["Best Validation Accuracy", percentage(metrics.validation_accuracy)],
            ["Best Training Accuracy", percentage(metrics.training_accuracy)],
            ["Weighted Precision", percentage(metrics.precision)],
            ["Weighted Recall", percentage(metrics.recall)],
            ["Weighted F1-Score", percentage(metrics.f1_score)],
            ["Macro F1-Score", percentage(metrics.macro_f1)],
            ["Top-3 Accuracy", percentage(metrics.top3_accuracy)],
            ["Test Loss", number(metrics.test_loss, 4)],
            ["Completed Epochs", number(metrics.epochs)],
            ["Best Epoch", number(metrics.best_epoch)]
        ];

        entries.forEach(([label, value], index) => {

            container.appendChild(
                metricCard(
                    label,
                    value,
                    index === 0 ? "var(--green)" : null
                )
            );

        });

    }

    function renderDataset(model) {

        const container = $("evaluation-dataset");

        container.replaceChildren();

        const dataset = model.dataset;

        const entries = [
            ["Dataset", dataset.name],
            ["Character Classes", number(dataset.classes)],
            ["Input Dimensions", `${dataset.input_size} × ${dataset.input_size}`],
            ["Training Images", number(dataset.training_images)],
            ["Validation Images", number(dataset.validation_images)],
            ["Test Images", number(dataset.test_images)],
            ["Original Dataset Images", number(dataset.total_images)]
        ];

        entries.forEach(([label, value]) => {

            container.appendChild(
                metricCard(label, value)
            );

        });

    }

    function openGraph(graph) {

        $("graph-dialog-title").textContent =
            graph.title;

        $("graph-dialog-image").src =
            graph.url;

        $("graph-dialog").showModal();

    }

    $("close-graph-dialog").addEventListener(
        "click",
        () => $("graph-dialog").close()
    );

    function renderGraphs(model) {

        const container = $("evaluation-graphs");

        container.replaceChildren();

        if (!model.graphs.length) {

            container.appendChild(
                element(
                    "p",
                    "evaluation-note",
                    "No exported graph images were found."
                )
            );

            return;

        }

        model.graphs.forEach(graph => {

            const card = element(
                "article",
                "evaluation-graph-card"
            );

            const image = document.createElement("img");

            image.src = graph.url;
            image.alt = graph.title;
            image.loading = "lazy";

            image.addEventListener(
                "click",
                () => openGraph(graph)
            );

            const actions = element(
                "div",
                "evaluation-graph-actions"
            );

            const expand = element(
                "button",
                "tool-button",
                "Expand Graph"
            );

            expand.addEventListener(
                "click",
                () => openGraph(graph)
            );

            const download = element(
                "a",
                "tool-button",
                "Download"
            );

            download.href = graph.url;
            download.download = graph.filename;

            actions.append(expand, download);

            card.append(
                element("h3", "", graph.title),
                image,
                actions
            );

            container.appendChild(card);

        });

    }

    function renderReports(model) {

        const container = $("evaluation-reports");

        container.replaceChildren();

        if (!model.reports.length) {

            container.appendChild(
                element(
                    "p",
                    "evaluation-note",
                    "No evaluation reports were found."
                )
            );

            return;

        }

        model.reports.forEach(report => {

            const row = element(
                "div",
                "evaluation-report-row"
            );

            const information = element("div");

            information.append(
                element("strong", "", report.title),
                element("small", "", report.filename)
            );

            const download = element(
                "a",
                "tool-button",
                "Download"
            );

            download.href = report.url;
            download.download = report.filename;

            row.append(information, download);

            container.appendChild(row);

        });

    }

    function renderNotes(model) {

        const container = $("evaluation-notes");

        container.replaceChildren();

        model.notes.forEach(note => {

            container.appendChild(
                element("p", "", note)
            );

        });

        $("evaluation-sources").textContent =
            "Metric source files: " +
            (
                model.metric_source_files.join(", ") ||
                "No metric reports found"
            );

    }

    function selectModel(language) {

        const model = models[language];

        if (!model) return;

        document.querySelectorAll("[data-eval-model]")
            .forEach(button => {

                button.classList.toggle(
                    "active",
                    button.dataset.evalModel === language
                );

            });

        $("evaluation-model-name").textContent =
            model.name;

        $("evaluation-dataset-name").textContent =
            `Dataset: ${model.dataset.name}`;

        renderMetrics(model);
        renderDataset(model);
        renderGraphs(model);
        renderReports(model);
        renderNotes(model);

    }

    document.querySelectorAll("[data-eval-model]")
        .forEach(button => {

            button.addEventListener("click", () => {

                selectModel(button.dataset.evalModel);

            });

        });

    async function loadEvaluation() {

        try {

            const response = await fetch(
                "/api/evaluation",
                { cache: "no-store" }
            );

            const data = await response.json();

            if (!response.ok || !data.success) {

                throw new Error(
                    "Unable to load evaluation reports."
                );

            }

            models = data.models;

            const errors = Object.entries(
                data.errors || {}
            );

            if (errors.length) {

                $("evaluation-error").textContent =
                    errors.map(
                        ([key, value]) => `${key}: ${value}`
                    ).join(" | ");

                $("evaluation-error").hidden = false;

            }

            document.querySelectorAll("[data-eval-model]")
                .forEach(button => {

                    button.disabled =
                        !models[button.dataset.evalModel];

                });

            renderOverview();
            renderComparison();

            const first = languages.find(
                language => models[language]
            );

            if (first) {
                selectModel(first);
            }

            $("evaluation-content").hidden = false;

        } catch (error) {

            $("evaluation-error").textContent =
                error.message;

            $("evaluation-error").hidden = false;

        } finally {

            $("evaluation-loading").hidden = true;

        }

    }

    loadEvaluation();

});
