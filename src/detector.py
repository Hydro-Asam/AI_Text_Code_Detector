import math
import os
import re
import sys
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

DEFAULT_MODEL_NAME = "speakleash/Bielik-4.5B-v3"
MODEL_NAME = os.getenv("AI_DETECTOR_MODEL", DEFAULT_MODEL_NAME)

_tokenizer = None
_model = None
_loaded_model_name = None
_device = None


def get_device() -> torch.device:
    """Zwraca dostępne urządzenie obliczeniowe (CUDA jeśli dostępne, w przeciwnym razie CPU)."""
    global _device
    if _device is None:
        _device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return _device


def clean_text(text: str) -> str:
    """Czyści tekst z podstawowych śmieci formatowania i nadmiarowych spacji."""
    cleaned = re.sub(r"[*_`#]+", "", text)
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned.strip()


def split_sentences(text: str) -> list[str]:
    """
    Dzieli tekst na zdania po znakach (. ! ? …), chroniąc wielokropki,
    liczby oraz najczęstsze polskie skróty i oznaczenia.
    """
    cleaned = clean_text(text)
    if not cleaned:
        return []

    protected = re.sub(r"\.{2,}|…+", "<ELLIPSIS>", cleaned)
    protected = re.sub(r"(?<=\d)\.(?=\d)", "<DOT>", protected)
    protected = re.sub(
        r"(?:^|(?<=\s))(\d{1,3}|[a-zA-ZąćęłńóśźżĄĆĘŁŃÓŚŹŻ])\.(?=\s)",
        r"\1<DOT>",
        protected,
    )

    abbreviations = [
        r"np\.", r"tzn\.", r"itd\.", r"itp\.", r"ok\.", r"tj\.",
        r"godz\.", r"zł\.", r"dr\.", r"mgr\.", r"inż\.", r"prof\.",
        r"ul\.", r"r\.", r"w\.", r"s\.", r"S\.A\.", r"Sp\.",
    ]
    for abbr in abbreviations:
        protected = re.sub(
            rf"(?<!\w)({abbr})",
            lambda m: m.group(1).replace(".", "<DOT>"),
            protected,
            flags=re.IGNORECASE,
        )

    parts = re.split(r"(?<=[.!?])\s+", protected)

    result = []
    for part in parts:
        restored = part.replace("<DOT>", ".").replace("<ELLIPSIS>", "...").strip()
        if restored:
            result.append(restored)
    return result


def count_words(sentence: str) -> int:
    """Liczy słowa w pojedynczym zdaniu (ignoruje same znaki interpunkcyjne)."""
    return len(re.findall(r"\b\w+\b", sentence))


def _percentile(sorted_vals: list[float], q: float) -> float:
    """Prosty percentyl liniowy bez zewnętrznych zależności."""
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    pos = q * (len(sorted_vals) - 1)
    low = math.floor(pos)
    high = math.ceil(pos)
    if low == high:
        return float(sorted_vals[low])
    return float(sorted_vals[low] + (sorted_vals[high] - sorted_vals[low]) * (pos - low))


def calculate_burstiness(text: str) -> dict[str, float | int | list[int]]:
    """Liczy metryki burstiness oraz rytmu długości zdań (w słowach)."""
    sentences = split_sentences(text)
    lengths = [count_words(s) for s in sentences if count_words(s) > 0]

    if not lengths:
        return {
            "word_count": 0,
            "sentence_count": 0,
            "lengths": [],
            "mean": 0.0,
            "std_dev": 0.0,
            "burstiness": 0.0,
            "short_sent_ratio": 0.0,
            "len_iqr": 0.0,
        }

    word_count = sum(lengths)
    sentence_count = len(lengths)
    mean = sum(lengths) / sentence_count

    variance = sum((x - mean) ** 2 for x in lengths) / sentence_count
    std_dev = math.sqrt(variance)
    burstiness = (std_dev / mean) if mean > 0 else 0.0

    short_count = sum(1 for x in lengths if x <= 8)
    short_sent_ratio = short_count / sentence_count

    sorted_lens = sorted(float(x) for x in lengths)
    len_iqr = _percentile(sorted_lens, 0.75) - _percentile(sorted_lens, 0.25)

    return {
        "sentence_count": sentence_count,
        "lengths": lengths,
        "mean": round(mean, 2),
        "std_dev": round(std_dev, 2),
        "burstiness": round(burstiness, 4),
        "short_sent_ratio": round(short_sent_ratio, 4),
        "len_iqr": round(len_iqr, 2),
        "word_count": word_count,
    }


def _load_model(model_name: str | None = None):
    """Ładuje tokenizer i model przy pierwszym wywołaniu lub po zmianie nazwy modelu."""
    global _tokenizer, _model, _loaded_model_name

    target_model = model_name or MODEL_NAME
    device = get_device()

    if _tokenizer is None or _model is None or _loaded_model_name != target_model:
        dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
        print(f"[INFO] Ładuję model {target_model} na {device} ({dtype})...")
        _tokenizer = AutoTokenizer.from_pretrained(target_model)
        _model = AutoModelForCausalLM.from_pretrained(target_model, dtype=dtype)
        _model.to(device)
        _model.eval()
        _loaded_model_name = target_model

    return _tokenizer, _model


def _get_max_context_length(model) -> int:
    """Zwraca maksymalną długość okna kontekstowego dla modelu."""
    for attr in ("max_position_embeddings", "n_positions", "seq_length"):
        val = getattr(model.config, attr, None)
        if isinstance(val, int) and val > 0:
            return min(val, 2048)
    return 1024


def calculate_perplexity(text: str, model_name: str | None = None) -> float:
    """Liczy perplexity oczyszczonego tekstu w oknach mieszczących się w limicie modelu."""
    cleaned = clean_text(text)
    if not cleaned:
        return 0.0

    tokenizer, model = _load_model(model_name)
    device = get_device()
    encodings = tokenizer(cleaned, return_tensors="pt")
    input_ids = encodings["input_ids"].to(device)

    total_tokens = input_ids.shape[1]
    if total_tokens < 2:
        return 0.0

    max_len = _get_max_context_length(model)
    stride = max_len

    nll_sum = 0.0
    token_count = 0

    with torch.no_grad():
        for start in range(0, total_tokens, stride):
            chunk = input_ids[:, start : start + max_len]
            if chunk.shape[1] < 2:
                continue
            outputs = model(chunk, labels=chunk)
            num_valid = chunk.shape[1] - 1
            nll_sum += outputs.loss.item() * num_valid
            token_count += num_valid

    if token_count == 0:
        return 0.0

    avg_nll = nll_sum / token_count
    ppl = math.exp(avg_nll)
    if math.isnan(ppl) or math.isinf(ppl):
        return 0.0
    return round(ppl, 2)


def read_input_text() -> str:
    """Wczytuje tekst z pliku (jeśli podano jako argument) lub ze stdin."""
    if len(sys.argv) > 1:
        file_path = sys.argv[1]
        if not os.path.isfile(file_path):
            print(f"[BŁĄD] Nie znaleziono pliku: {file_path}")
            sys.exit(1)
        with open(file_path, "r", encoding="utf-8") as f:
            return f.read()

    print("Wpisz lub wklej tekst po polsku (zakończ Ctrl+D):")
    return sys.stdin.read()


def calculate_stylometry(text: str) -> dict[str, float | int]:
    """Liczy cechy stylometryczne na CPU (TTR, długość słów, rozbita interpunkcja)."""
    cleaned = clean_text(text)
    words = [w.lower() for w in re.findall(r"\b\w+\b", cleaned)]

    if not words:
        return {
            "ttr": 0.0,
            "avg_word_len": 0.0,
            "punct_per_100_words": 0.0,
            "dash_colon_100": 0.0,
            "excl_quest_100": 0.0,
        }

    unique_words = set(words)
    ttr = len(unique_words) / len(words)
    avg_word_len = sum(len(w) for w in words) / len(words)

    expressive_punct = re.findall(r"[-–—:;()!?]", cleaned)
    dash_colon = re.findall(r"[-–—:;]", cleaned)
    excl_quest = re.findall(r"[!?]", cleaned)

    punct_per_100 = (len(expressive_punct) / len(words)) * 100.0
    dash_colon_100 = (len(dash_colon) / len(words)) * 100.0
    excl_quest_100 = (len(excl_quest) / len(words)) * 100.0

    return {
        "ttr": round(ttr, 4),
        "avg_word_len": round(avg_word_len, 2),
        "punct_per_100_words": round(punct_per_100, 2),
        "dash_colon_100": round(dash_colon_100, 2),
        "excl_quest_100": round(excl_quest_100, 2),
    }


def calculate_sentence_perplexity_spread(
    text: str,
    model_name: str | None = None,
    max_sentences: int = 8,
) -> dict[str, float | int]:
    """
    Liczy rozrzut perplexity po próbkach zdań rozłożonych równomiernie
    po całym tekście (limit max_sentences chroni CPU na dłuższym wejściu).
    """
    sentences = [s for s in split_sentences(text) if len(re.findall(r"\b\w+\b", s)) >= 4]
    total = len(sentences)

    if total < 2:
        return {
            "sampled_sentences": total,
            "ppl_min": 0.0,
            "ppl_max": 0.0,
            "ppl_std": 0.0,
            "log_ppl_std": 0.0,
        }

    k = min(max_sentences, total)
    if k == total:
        sample = sentences
    else:
        indices = sorted({round(i * (total - 1) / (k - 1)) for i in range(k)})
        sample = [sentences[idx] for idx in indices]

    values = [calculate_perplexity(s, model_name=model_name) for s in sample]
    values = [v for v in values if v > 0]

    if len(values) < 2:
        return {
            "sampled_sentences": len(values),
            "ppl_min": values[0] if values else 0.0,
            "ppl_max": values[0] if values else 0.0,
            "ppl_std": 0.0,
            "log_ppl_std": 0.0,
        }

    mean_v = sum(values) / len(values)
    std_v = math.sqrt(sum((x - mean_v) ** 2 for x in values) / len(values))

    log_vals = [math.log1p(v) for v in values]
    mean_log = sum(log_vals) / len(log_vals)
    log_std = math.sqrt(sum((x - mean_log) ** 2 for x in log_vals) / len(log_vals))

    return {
        "sampled_sentences": len(values),
        "ppl_min": round(min(values), 2),
        "ppl_max": round(max(values), 2),
        "ppl_std": round(std_v, 2),
        "log_ppl_std": round(log_std, 4),
    }


def estimate_ai_probability(
    burst_data: dict[str, float | int | list[int]],
    perplexity: float,
    stylo_data: dict[str, float | int] | None = None,
    ppl_spread: dict[str, float | int] | None = None,
) -> dict[str, float | str]:
    """Awaryjna heurystyka (0-100%) dopasowana orientacyjnie do skali Bielik-4.5B-v3."""
    sentence_count = int(burst_data.get("sentence_count", 0))
    burstiness = float(burst_data.get("burstiness", 0.0))
    stylo_data = stylo_data or {}
    ppl_spread = ppl_spread or {}

    if sentence_count == 0 or perplexity <= 0:
        return {
            "ai_percent": 0.0,
            "confidence": "brak danych",
            "note": "Za mało danych, aby oszacować styl tekstu.",
        }

    if burstiness <= 0.24:
        burst_score = 78.0
    elif burstiness >= 0.60:
        burst_score = 18.0
    else:
        burst_score = 78.0 - ((burstiness - 0.24) / (0.60 - 0.24)) * 60.0

    if perplexity <= 5.5:
        ppl_score = 62.0
    elif perplexity <= 11.0:
        ppl_score = 48.0
    elif perplexity <= 20.0:
        ppl_score = 32.0
    else:
        ppl_score = 18.0

    dash_colon_100 = float(stylo_data.get("dash_colon_100", 0.0))
    if dash_colon_100 >= 3.0:
        punct_score = 25.0
    elif dash_colon_100 >= 1.2:
        punct_score = 45.0
    else:
        punct_score = 62.0

    log_ppl_std = float(ppl_spread.get("log_ppl_std", 0.0))
    if log_ppl_std > 0:
        if log_ppl_std < 0.7:
            spread_score = 62.0
        elif log_ppl_std < 1.6:
            spread_score = 45.0
        else:
            spread_score = 25.0
    else:
        spread_score = 50.0

    raw_percent = (
        0.45 * burst_score
        + 0.25 * ppl_score
        + 0.15 * punct_score
        + 0.15 * spread_score
    )

    if sentence_count < 4:
        raw_percent = 50.0 + (raw_percent - 50.0) * 0.5
        confidence = "niska (krótki tekst)"
    elif sentence_count < 8:
        confidence = "umiarkowana"
    else:
        confidence = "wyższa"

    ai_percent = round(max(0.0, min(100.0, raw_percent)), 1)

    return {
        "ai_percent": ai_percent,
        "confidence": confidence,
        "note": "Heurystyka zapasowa (uruchom train.py, aby użyć skalibrowanego klasyfikatora).",
    }
