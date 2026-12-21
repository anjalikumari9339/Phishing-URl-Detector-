
async function checkURL() {

    const url = document.getElementById("url").value.trim();
    const result = document.getElementById("result");

    if (!url) {
        result.innerText = "Please enter a URL!";
        return;
    }

    result.innerText = "Checking URL...";

    try {
        const response = await fetch("/check", {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify({ url: url })
        });

        const data = await response.json();

        if (!response.ok) {
            throw new Error(data.error || "Request failed");
        }

        result.innerText =
            "Rule-based Result: " + data.rule_based_result +
            "\nRisk Score: " + data.risk_score +
            "\nML Prediction: " + data.ml_prediction;

    } catch (error) {
        result.innerText =
            "Backend connection failed. Please try again.";
    }
}
