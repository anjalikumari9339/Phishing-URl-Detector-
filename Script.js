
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
            "Rule-based Result: " + data.rule_based.result +
            "\nRisk Score: " + data.rule_based.score +
            "\nML Prediction: " + data.ml_result;

    } catch (error) {
        result.innerText = error.message ||
            "Backend connection failed. Please try again.";
    }
}
