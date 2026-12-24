function clearList(el) {
    while (el.firstChild) {
        el.removeChild(el.firstChild);
    }
}

function populateList(el, items, emptyText) {
    clearList(el);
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

async function checkURL(event) {
    if (event) {
        event.preventDefault();
    }

    const input = document.getElementById("url");
    const status = document.getElementById("status");
    const card = document.getElementById("result-card");
    const btn = document.getElementById("check-btn");

    const url = input.value.trim();
    if (!url) {
        status.textContent = "Please enter a URL.";
        card.classList.add("hidden");
        return;
    }

    btn.disabled = true;
    status.textContent = "Analyzing URL...";
    card.classList.add("hidden");

    try {
        const response = await fetch("/check", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ url })
        });

        const data = await response.json();
        if (!response.ok) {
            throw new Error(data.error || "Request failed");
        }

        const probPct = Math.round((data.ml_probability ?? 0) * 1000) / 10;
        const confPct = Math.round((data.ml_confidence ?? 0) * 1000) / 10;
        const isPhishing = data.ml_prediction === "Phishing";

        const badge = document.getElementById("ml-badge");
        badge.textContent = `${data.ml_prediction} (${data.ml_risk_level} risk)`;
        badge.className = "badge " + (isPhishing ? "badge-danger" : data.ml_risk_level === "Medium" ? "badge-warn" : "badge-safe");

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

        status.textContent = "";
        card.classList.remove("hidden");
    } catch (error) {
        status.textContent = error.message || "Backend connection failed.";
    } finally {
        btn.disabled = false;
    }
}

document.getElementById("check-form").addEventListener("submit", checkURL);
