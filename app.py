from flask import Flask, jsonify, render_template, request
from src.classifier import predict_ai_score
from src.detector import (
    calculate_burstiness,
    calculate_perplexity,
    calculate_sentence_perplexity_spread,
    calculate_stylometry,
)

app = Flask(__name__)
MAX_TEXT_CHARS = 25000


@app.route("/", methods=["GET"])
def index():
    return render_template("index.html")


@app.route("/api/analyze", methods=["POST"])
def analyze():
    data = request.get_json(silent=True) or {}
    text = str(data.get("text", "")).strip()

    if not text:
        return jsonify({"error": "Wklej lub wpisz tekst przed rozpoczęciem analizy."}), 400

    if len(text) > MAX_TEXT_CHARS:
        return jsonify(
            {
                "error": f"Tekst jest za długi ({len(text)} znaków). Maksymalny limit to {MAX_TEXT_CHARS} znaków."
            }
        ), 400

    burst = calculate_burstiness(text)
    ppl = calculate_perplexity(text)
    stylo = calculate_stylometry(text)
    ppl_spread = calculate_sentence_perplexity_spread(text)
    ai_estimate = predict_ai_score(burst, ppl, stylo, ppl_spread)

    return jsonify(
        {
            "word_count": burst["word_count"],
            "sentence_count": burst["sentence_count"],
            "lengths": burst["lengths"],
            "mean": burst["mean"],
            "std_dev": burst["std_dev"],
            "burstiness": burst["burstiness"],
            "short_sent_ratio": burst["short_sent_ratio"],
            "len_iqr": burst["len_iqr"],
            "perplexity": ppl,
            "ttr": stylo["ttr"],
            "avg_word_len": stylo["avg_word_len"],
            "punct_per_100_words": stylo["punct_per_100_words"],
            "dash_colon_100": stylo["dash_colon_100"],
            "excl_quest_100": stylo["excl_quest_100"],
            "ppl_min": ppl_spread["ppl_min"],
            "ppl_max": ppl_spread["ppl_max"],
            "ppl_std": ppl_spread["ppl_std"],
            "log_ppl_std": ppl_spread["log_ppl_std"],
            "sampled_sentences": ppl_spread["sampled_sentences"],
            "ai_percent": ai_estimate["ai_percent"],
            "confidence": ai_estimate["confidence"],
            "model_type": ai_estimate["model_type"],
            "note": ai_estimate["note"],
        }
    )


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
