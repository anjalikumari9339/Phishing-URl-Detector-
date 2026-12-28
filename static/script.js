const HISTORY_KEY = "phishing_detector_history_v1";
const MAX_HISTORY = 5;

function clearNode(el) {
    while (el.firstChild) {
        el.removeChild(el.firstChild);
    }
}

function populateList(el, items, emptyText) {
    clearNode(el);
    if (!items || items.length === 0) {
        const li = document.createElement("li");
        li.className = "muted";
        li.textContent = emptyText;
        el.appendChild(li);
        return;
    }
    items.forEach((item) => {
        const li = document.createElement("li");
        li.textContent = item;
        el.appendChild(li);
    });
}

function setStatus(message, kind = "") {
    const status = document.getElementById("status");
    status.textContent = message;
    status.className = "status" + (kind ? ` status-${kind}` : "");
}

async function parseJsonSafely(response) {
    const text = await response.text();
    try {
        return JSON.parse(text);
    } catch {
        throw new Error(`Unexpected server response (HTTP ${response.status}).`);
    }
}

function loadHistory() {
    try {
        const raw = localStorage.getItem(HISTORY_KEY);
        const parsed = raw ? JSON.parse(raw) : [];
        return Array.isArray(parsed) ? parsed.slice(0, MAX_HISTORY) : [];
    } catch {
        return [];
    }
}

function saveHistory(items) {
    try {
        localStorage.setItem(HISTORY_KEY, JSON.stringify(items.slice(0, MAX_HISTORY)));
    } catch {
        // Ignore storage quota or privacy mode errors.
    }
}

function recordHistory(entry) {
    const current = loadHistory().filter((item) => item.url !== entry.url);
    current.unshift(entry);
    saveHistory(current.slice(0, MAX_HISTORY));
    renderHistory();
}

function renderHistory() {
    const section = document.getElementById("history-section");
    const list = document.getElementById("history-list");
    const items = loadHistory();

    if (items.length === 0) {
        section.classList.add("hidden");
        clearNode(list);
        return;
    }

    clearNode(list);
    items.forEach((item) => {
        const li = document.createElement("li");
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "history-item";
        btn.addEventListener("click", () => {
            document.getElementById("url").value = item.url;
            checkURL();
        });

        const urlSpan = document.createElement("span");
        urlSpan.className = "history-url";
        urlSpan.textContent = item.url;

        const tag = document.createElement("span");
        const isDanger = item.prediction === "Phishing" || item.verdict === "High phishing risk";
        const isWarn = !isDanger && (item.verdict === "Suspicious" || item.riskLevel === "Medium");
        tag.className = "mini-badge " + (isDanger ? "badge-danger" : isWarn ? "badge-warn" : "badge-safe");
        tag.textContent = `${item.probPct.toFixed(0)}% · ${item.prediction}`;

        btn.appendChild(urlSpan);
        btn.appendChild(tag);
        li.appendChild(btn);
        list.appendChild(li);
    });

    section.classList.remove("hidden");
}

function badgeClassFor(prediction, riskLevel) {
    if (prediction === "Invalid URL") {
        return "badge-neutral";
    }
    if (prediction === "Phishing") {
        return "badge-danger";
    }
    if (riskLevel === "Medium") {
        return "badge-warn";
    }
    return "badge-safe";
}

async function checkURL(event) {
    if (event) {
        event.preventDefault();
    }

    const input = document.getElementById("url");
    const card = document.getElementById("result-card");
    const btn = document.getElementById("check-btn");

    const url = input.value.trim();
    if (!url) {
        setStatus("Please enter a URL.", "error");
        card.classList.add("hidden");
        return;
    }

    btn.disabled = true;
    setStatus("Analyzing URL...", "loading");
    card.classList.add("hidden");

    try {
        const response = await fetch("/check", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ url })
        });

        const data = await parseJsonSafely(response);
        if (!response.ok) {
            throw new Error(data.error || `Request failed (HTTP ${response.status})`);
        }

        const probPct = Math.round((data.ml_probability ?? 0) * 1000) / 10;
        const confPct = Math.round((data.ml_confidence ?? 0) * 1000) / 10;

        const badge = document.getElementById("ml-badge");
        badge.textContent = data.ml_prediction === "Invalid URL"
            ? "Invalid URL"
            : `${data.ml_prediction} (${data.ml_risk_level} risk)`;
        badge.className = "badge " + badgeClassFor(data.ml_prediction, data.ml_risk_level);

        const combinedNote = document.getElementById("combined-note");
        if (data.combined_verdict && data.ml_prediction !== "Phishing" && data.combined_verdict !== "Safe") {
            combinedNote.textContent = `Combined: ${data.combined_verdict}`;
            combinedNote.classList.remove("hidden");
        } else {
            combinedNote.classList.add("hidden");
        }

        document.getElementById("ml-model").textContent = data.ml_model ? `Model: ${data.ml_model}` : "";
        document.getElementById("ml-prob-text").textContent = `${probPct.toFixed(1)}%`;

        const bar = document.getElementById("ml-prob-bar");
        bar.style.width = `${Math.max(2, Math.min(100, probPct))}%`;
        bar.className = "meter-bar " + (probPct >= 75 ? "bar-danger" : probPct >= 40 ? "bar-warn" : "bar-safe");

        document.getElementById("ml-meta").textContent = `Model confidence: ${confPct.toFixed(1)}%`;
        document.getElementById("rule-summary").textContent = `${data.rule_based_result} (risk score: ${data.risk_score})`;

        populateList(
            document.getElementById("rule-reasons"),
            data.reasons,
            "No rule-based flags triggered."
        );
        populateList(
            document.getElementById("ml-signals"),
            data.ml_signals,
            "No high-risk lexical signals detected."
        );

        recordHistory({
            url: data.url || url,
            prediction: data.ml_prediction,
            verdict: data.combined_verdict || data.rule_based_result,
            riskLevel: data.ml_risk_level,
            probPct
        });

        setStatus("");
        card.classList.remove("hidden");
    } catch (error) {
        setStatus(error.message || "Backend connection failed.", "error");
    } finally {
        btn.disabled = false;
    }
}

async function fetchHealth() {
    const pill = document.getElementById("health-pill");
    try {
        const response = await fetch("/health");
        const data = await parseJsonSafely(response);
        if (response.ok && data.model_loaded) {
            pill.textContent = "Model ready";
            pill.className = "health-pill health-ok";
            pill.title = `Active model: ${data.model_name} (${data.dataset_size || "?"} URLs)`;
        } else {
            pill.textContent = "Model missing";
            pill.className = "health-pill health-bad";
            pill.title = data.error || "Run python train.py";
        }
    } catch {
        pill.textContent = "Offline";
        pill.className = "health-pill health-bad";
        pill.title = "Could not reach /health endpoint";
    }
}

function buildMetricTable(title, tableData, selectedModel) {
    const wrap = document.createElement("div");
    wrap.className = "metrics-block";

    const heading = document.createElement("h4");
    heading.textContent = title;
    wrap.appendChild(heading);

    const scroll = document.createElement("div");
    scroll.className = "table-scroll";

    const table = document.createElement("table");
    const thead = document.createElement("thead");
    const headRow = document.createElement("tr");
    ["Model", "Acc", "Prec", "Recall", "F1", "AUC"].forEach((col) => {
        const th = document.createElement("th");
        th.textContent = col;
        headRow.appendChild(th);
    });
    thead.appendChild(headRow);
    table.appendChild(thead);

    const tbody = document.createElement("tbody");
    Object.entries(tableData).forEach(([name, stats]) => {
        const tr = document.createElement("tr");
        if (name === selectedModel) {
            tr.className = "selected-row";
        }
        const cells = [
            name === selectedModel ? `${name} *` : name,
            stats.accuracy_mean.toFixed(4),
            stats.precision_mean.toFixed(4),
            stats.recall_mean.toFixed(4),
            stats.f1_mean.toFixed(4),
            stats.roc_auc_mean.toFixed(4)
        ];
        cells.forEach((value) => {
            const td = document.createElement("td");
            td.textContent = value;
            tr.appendChild(td);
        });
        tbody.appendChild(tr);
    });
    table.appendChild(tbody);
    scroll.appendChild(table);
    wrap.appendChild(scroll);
    return wrap;
}

let metricsLoaded = false;

async function loadMetricsPanel() {
    if (metricsLoaded) {
        return;
    }
    const body = document.getElementById("metrics-body");
    clearNode(body);
    const loading = document.createElement("p");
    loading.className = "muted-text";
    loading.textContent = "Loading metrics...";
    body.appendChild(loading);

    try {
        const response = await fetch("/metrics");
        const data = await parseJsonSafely(response);
        if (!response.ok) {
            throw new Error(data.error || `Failed to load metrics (HTTP ${response.status})`);
        }

        clearNode(body);
        const ds = data.dataset || {};
        const tm = data.test_metrics || {};
        const cm = tm.confusion_matrix || {};

        const statsGrid = document.createElement("div");
        statsGrid.className = "stats-grid";
        [
            ["Dataset", `${ds.total_urls ?? "?"} URLs`],
            ["Balance", `${ds.safe_urls ?? "?"} safe / ${ds.phishing_urls ?? "?"} phishing`],
            ["Unique Domains", `${ds.unique_domains ?? "N/A"}`],
            ["Lexical Features", `${data.feature_count ?? "?"}`],
            ["Holdout F1", tm.f1 != null ? tm.f1.toFixed(4) : "N/A"],
            ["Confusion Matrix", `TN ${cm.true_negative ?? 0} · FP ${cm.false_positive ?? 0} · FN ${cm.false_negative ?? 0} · TP ${cm.true_positive ?? 0}`]
        ].forEach(([label, value]) => {
            const tile = document.createElement("div");
            tile.className = "stat-tile";
            const k = document.createElement("span");
            k.className = "stat-label";
            k.textContent = label;
            const v = document.createElement("strong");
            v.className = "stat-value";
            v.textContent = value;
            tile.appendChild(k);
            tile.appendChild(v);
            statsGrid.appendChild(tile);
        });
        body.appendChild(statsGrid);

        if (data.model_comparison_cv) {
            body.appendChild(buildMetricTable(
                `${data.cv_folds}-Fold Stratified CV (URL split)`,
                data.model_comparison_cv,
                data.selected_model
            ));
        }

        if (data.model_comparison_group_cv) {
            body.appendChild(buildMetricTable(
                `${data.cv_folds}-Fold Domain-Grouped CV (leakage-resistant)`,
                data.model_comparison_group_cv,
                data.selected_model
            ));
        }

        metricsLoaded = true;
    } catch (error) {
        clearNode(body);
        const err = document.createElement("p");
        err.className = "status-error";
        err.textContent = error.message || "Could not load metrics.";
        body.appendChild(err);
    }
}

document.getElementById("check-form").addEventListener("submit", checkURL);

document.querySelectorAll("[data-sample]").forEach((chip) => {
    chip.addEventListener("click", () => {
        document.getElementById("url").value = chip.dataset.sample || "";
        checkURL();
    });
});

document.getElementById("clear-history").addEventListener("click", () => {
    saveHistory([]);
    renderHistory();
});

document.getElementById("metrics-panel").addEventListener("toggle", (event) => {
    if (event.target.open) {
        loadMetricsPanel();
    }
});

renderHistory();
fetchHealth();
