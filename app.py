from flask import Flask, jsonify, render_template, request
from src.detector import (
    calculate_burstiness,
    calculate_perplexity,
    estimate_ai_probability,
)

app = Flask(__name__)


@app.route("/", methods=["GET"])
def index():
    return render_template("index.html")


@app.route("/api/analyze", methods=["POST"])
def analyze():
    data = request.get_json(silent=True) or {}
    text = str(data.get("text", "")).strip()

    if not text:
        return jsonify({"error": "Wklej lub wpisz tekst przed rozpoczęciem analizy."}), 400

    burst = calculate_burstiness(text)
    ppl = calculate_perplexity(text)
    ai_estimate = estimate_ai_probability(burst, ppl)

    return jsonify(
        {
            "word_count": burst["word_count"],
            "sentence_count": burst["sentence_count"],
            "lengths": burst["lengths"],
            "mean": burst["mean"],
            "std_dev": burst["std_dev"],
            "burstiness": burst["burstiness"],
            "perplexity": ppl,
            "ai_percent": ai_estimate["ai_percent"],
            "confidence": ai_estimate["confidence"],
            "note": ai_estimate["note"],
        }
    )


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
