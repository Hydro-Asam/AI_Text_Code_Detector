import math
from pathlib import Path
import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

MODEL_PATH = Path("models/ai_classifier.joblib")

FEATURE_COLUMNS: list[str] = [
    "burstiness",
    "perplexity",
    "short_sent_ratio",
    "dash_colon_100",
    "log_ppl_std",
]

# Dane startowe dopasowane orientacyjnie do skali Bielik-4.5B-v3
# (używane tylko wtedy, gdy brakuje wytrenowanego pliku models/ai_classifier.joblib)
_BOOTSTRAP_DATA: list[tuple[list[float], int]] = [
    ([0.65, 11.9, 0.35, 2.4, 1.85], 0),
    ([0.59, 7.4, 0.30, 2.1, 1.15], 0),
    ([0.51, 7.6, 0.28, 1.9, 2.05], 0),
    ([0.48, 30.1, 0.25, 2.6, 2.90], 0),
    ([0.49, 6.5, 0.22, 1.8, 1.40], 0),
    ([0.24, 4.4, 0.08, 0.7, 1.25], 1),
    ([0.25, 6.4, 0.10, 0.9, 1.45], 1),
    ([0.14, 10.7, 0.05, 0.5, 0.95], 1),
    ([0.24, 8.6, 0.12, 0.8, 0.85], 1),
    ([0.28, 8.9, 0.11, 1.1, 1.75], 1),
]

_pipeline: Pipeline | None = None
_model_source: str = "bootstrap"
_model_mtime: float | None = None


def build_feature_vector(
    burst_data: dict,
    perplexity: float,
    stylo_data: dict,
    ppl_spread: dict,
) -> list[float]:
    ppl_std = float(ppl_spread.get("ppl_std", 0.0))
    raw_log_std = ppl_spread.get("log_ppl_std")
    log_ppl_std = (
        float(raw_log_std)
        if raw_log_std is not None
        else (math.log1p(ppl_std) if ppl_std > 0 else 0.0)
    )

    feature_map = {
        "burstiness": float(burst_data.get("burstiness", 0.0)),
        "perplexity": float(perplexity or 0.0),
        "short_sent_ratio": float(burst_data.get("short_sent_ratio", 0.0)),
        "dash_colon_100": float(stylo_data.get("dash_colon_100", 0.0)),
        "log_ppl_std": log_ppl_std,
    }
    return [feature_map[col] for col in FEATURE_COLUMNS]


def _get_model() -> tuple[Pipeline, str]:
    global _pipeline, _model_source, _model_mtime

    if MODEL_PATH.exists():
        current_mtime = MODEL_PATH.stat().st_mtime
        if _pipeline is None or _model_mtime != current_mtime:
            _pipeline = joblib.load(MODEL_PATH)
            _model_source = "kalibracja własna (models/ai_classifier.joblib)"
            _model_mtime = current_mtime
        return _pipeline, _model_source

    if _pipeline is None:
        x_train = np.array([row[0] for row in _BOOTSTRAP_DATA], dtype=float)
        y_train = np.array([row[1] for row in _BOOTSTRAP_DATA], dtype=int)
        pipe = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(C=0.35, max_iter=1000, random_state=42)),
            ]
        )
        pipe.fit(x_train, y_train)
        _pipeline = pipe
        _model_source = "bootstrap (Bielik-4.5B-v3)"
        _model_mtime = None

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
    vec = np.array(
        [build_feature_vector(burst_data, perplexity, stylo_data, ppl_spread)],
        dtype=float,
    )
    prob_ai = float(model.predict_proba(vec)[0][1]) * 100.0

    if sentence_count < 4:
        prob_ai = 50.0 + (prob_ai - 50.0) * 0.5
        confidence = "niska (krótki tekst)"
    elif sentence_count < 8:
        confidence = "umiarkowana"
    else:
        confidence = "kalibrowana (Bielik-4.5B-v3)"

    ai_percent = round(max(0.0, min(100.0, prob_ai)), 1)

    return {
        "ai_percent": ai_percent,
        "confidence": confidence,
        "model_type": source,
        "note": f"Wynik na bazie cech rytmu, interpunkcji i Bielik-4.5B-v3 ({source}).",
    }
