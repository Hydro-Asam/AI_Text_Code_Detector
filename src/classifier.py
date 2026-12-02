import math
from pathlib import Path
import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

MODEL_PATH = Path("models/ai_classifier.joblib")

_BOOTSTRAP_DATA: list[tuple[list[float], int]] = [
    ([0.74, 20.5, 0.72, 4.8, 5.2, 18.0], 0),
    ([0.62, 48.0, 0.68, 4.5, 6.5, 29.0], 0),
    ([0.55, 85.0, 0.75, 4.9, 4.8, 42.0], 0),
    ([0.48, 120.0, 0.70, 4.6, 7.1, 35.0], 0),
    ([0.59, 34.0, 0.66, 4.7, 3.9, 22.0], 0),
    ([0.26, 32.6, 0.58, 5.6, 1.8, 9.5], 1),
    ([0.22, 28.0, 0.55, 5.8, 1.2, 8.0], 1),
    ([0.31, 42.0, 0.60, 5.5, 2.1, 11.0], 1),
    ([0.19, 36.0, 0.54, 5.9, 0.9, 7.5], 1),
    ([0.29, 52.0, 0.59, 5.4, 2.4, 13.5], 1),
]

_pipeline: Pipeline | None = None
_model_source: str = "bootstrap"


def build_feature_vector(
    burst_data: dict,
    perplexity: float,
    stylo_data: dict,
    ppl_spread: dict,
) -> list[float]:
    return [
        float(burst_data.get("burstiness", 0.0)),
        float(perplexity or 0.0),
        float(stylo_data.get("ttr", 0.0)),
        float(stylo_data.get("avg_word_len", 0.0)),
        float(stylo_data.get("punct_per_100_words", 0.0)),
        float(ppl_spread.get("ppl_std", 0.0)),
    ]


def _get_model() -> tuple[Pipeline, str]:
    global _pipeline, _model_source
    if _pipeline is None:
        if MODEL_PATH.exists():
            _pipeline = joblib.load(MODEL_PATH)
            _model_source = "samples_metrics.csv (LOO/LogisticRegression)"
        else:
            x_train = np.array([row[0] for row in _BOOTSTRAP_DATA], dtype=float)
            y_train = np.array([row[1] for row in _BOOTSTRAP_DATA], dtype=int)
            pipe = Pipeline(
                [
                    ("scaler", StandardScaler()),
                    ("clf", LogisticRegression(C=0.5, max_iter=1000, random_state=42)),
                ]
            )
            pipe.fit(x_train, y_train)
            _pipeline = pipe
            _model_source = "bootstrap"
    return _pipeline, _model_source


def predict_ai_score(
    burst_data: dict,
    perplexity: float,
    stylo_data: dict,
    ppl_spread: dict,
) -> dict[str, float | str]:
    sentence_count = int(burst_data.get("sentence_count", 0))
    if sentence_count == 0 or perplexity <= 0 or math.isnan(perplexity):
        return {
            "ai_percent": 0.0,
            "confidence": "brak danych",
            "model_type": "brak",
            "note": "Za mało danych do wyznaczenia wyniku.",
        }

    model, source = _get_model()
    vec = np.array([build_feature_vector(burst_data, perplexity, stylo_data, ppl_spread)], dtype=float)
    prob_ai = float(model.predict_proba(vec)[0][1]) * 100.0

    if sentence_count < 4:
        prob_ai = 50.0 + (prob_ai - 50.0) * 0.5
        confidence = "niska (krótki tekst)"
    elif sentence_count < 8:
        confidence = "umiarkowana (n=10, traktuj ostrożnie)"
    else:
        confidence = "eksperymentalna (mały zbiór treningowy)"

    ai_percent = round(max(0.0, min(100.0, prob_ai)), 1)

    return {
        "ai_percent": ai_percent,
        "confidence": confidence,
        "model_type": source,
        "note": "Szacunek statystyczny z małego zbioru (n=10) + polski GPT-2 (2020) — może się mylić.",
    }
