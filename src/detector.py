import math
import os
import re
import sys
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_NAME = "sdadas/polish-gpt2-small"

_tokenizer = None
_model = None


def clean_text(text: str) -> str:
    """Czyści tekst z podstawowych śmieci formatowania i nadmiarowych spacji."""
    # Usuwamy znaczniki Markdown (*, _, `, #)
    cleaned = re.sub(r"[*_`#]+", "", text)
    # Zamieniamy wielokrotne białe znaki (nowe linie, tabulatory, spacje) na pojedynczą spację
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned.strip()


def split_sentences(text: str) -> list[str]:
    """
    Dzieli tekst na zdania po znakach (. ! ?), ignorując kropki w liczbach
    dziesiętnych oraz najczęstszych polskich skrótach.
    """
    cleaned = clean_text(text)
    if not cleaned:
        return []

    # Tymczasowo zamieniamy kropki w liczbach (np. 23.86 -> 23<DOT>86)
    protected = re.sub(r"(?<=\d)\.(?=\d)", "<DOT>", cleaned)

    # Tymczasowo zamieniamy kropki w typowych skrótach
    abbreviations = [
        r"np\.", r"tzn\.", r"itd\.", r"itp\.", r"ok\.",
        r"dr\.", r"mgr\.", r"inż\.", r"prof\.", r"ul\.",
        r"r\.", r"w\.", r"s\.", r"S\.A\.", r"Sp\."
    ]
    for abbr in abbreviations:
        protected = re.sub(
            rf"\b({abbr})",
            lambda m: m.group(1).replace(".", "<DOT>"),
            protected,
            flags=re.IGNORECASE,
        )

    # Dzielimy po . ! ? po których występuje spacja (i najlepiej wielka litera lub cyfra)
    parts = re.split(r"(?<=[.!?])\s+", protected)

    # Przywracamy kropki i czyścimy puste elementy
    return [part.replace("<DOT>", ".").strip() for part in parts if part.strip()]


def count_words(sentence: str) -> int:
    """Liczy słowa w pojedynczym zdaniu (ignoruje same znaki interpunkcyjne)."""
    return len(re.findall(r"\b\w+\b", sentence))


def calculate_burstiness(text: str) -> dict[str, float | int | list[int]]:
    """Liczy podstawowe metryki burstiness na bazie długości zdań (w słowach)."""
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
        }

    word_count = sum(lengths)
    sentence_count = len(lengths)
    mean = sum(lengths) / sentence_count

    variance = sum((x - mean) ** 2 for x in lengths) / sentence_count
    std_dev = math.sqrt(variance)
    burstiness = (std_dev / mean) if mean > 0 else 0.0

    return {
        "sentence_count": sentence_count,
        "lengths": lengths,
        "mean": round(mean, 2),
        "std_dev": round(std_dev, 2),
        "burstiness": round(burstiness, 4),
        "word_count": word_count,
    }


def _load_model(model_name: str = MODEL_NAME):
    """Ładuje tokenizer i model leniwie przy pierwszym wywołaniu."""
    global _tokenizer, _model
    if _tokenizer is None or _model is None:
        print(f"[INFO] Ładuję model {model_name}...")
        _tokenizer = AutoTokenizer.from_pretrained(model_name)
        _model = AutoModelForCausalLM.from_pretrained(model_name)
        _model.eval()
    return _tokenizer, _model


def calculate_perplexity(text: str, model_name: str = MODEL_NAME) -> float:
    """Liczy perplexity oczyszczonego tekstu w oknach mieszczących się w limicie modelu."""
    cleaned = clean_text(text)
    if not cleaned:
        return 0.0

    tokenizer, model = _load_model(model_name)
    encodings = tokenizer(cleaned, return_tensors="pt")
    input_ids = encodings["input_ids"]

    total_tokens = input_ids.shape[1]
    if total_tokens < 2:
        return 0.0

    max_len = getattr(model.config, "n_positions", 1024) or 1024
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
    return round(math.exp(avg_nll), 2)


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

def estimate_ai_probability(
    burst_data: dict[str, float | int | list[int]],
    perplexity: float,
) -> dict[str, float | str]:
    """
    Zwraca orientacyjny, heurystyczny szacunek (w procentach) podobieństwa
    tekstu do stylu AI na podstawie burstiness i perplexity.
    To uproszczona reguła pokazowa, nie model klasyfikujący.
    """
    sentence_count = int(burst_data.get("sentence_count", 0))
    burstiness = float(burst_data.get("burstiness", 0.0))

    if sentence_count == 0 or perplexity <= 0:
        return {
            "ai_percent": 0.0,
            "confidence": "brak danych",
            "note": "Za mało danych, aby oszacować styl tekstu.",
        }

    # 1. Punktacja z burstiness: im niższe burstiness, tym bardziej równy rytm (bliżej AI)
    # burstiness <= 0.25 -> ~85 pkt | burstiness >= 0.75 -> ~10 pkt
    if burstiness <= 0.25:
        burst_score = 85.0
    elif burstiness >= 0.75:
        burst_score = 10.0
    else:
        burst_score = 85.0 - ((burstiness - 0.25) / (0.75 - 0.25)) * 75.0

    # 2. Punktacja z perplexity: bardzo niska perpleksja bywa bardziej "modelowa",
    # bardzo wysoka częściej oznacza szum, nietypowy język lub człowieka
    if perplexity <= 30.0:
        ppl_score = 70.0
    elif perplexity <= 60.0:
        ppl_score = 55.0
    elif perplexity <= 110.0:
        ppl_score = 35.0
    else:
        ppl_score = 15.0

    # Łączymy sygnały (burstiness ma tu większą wagę niż pojedyncze PPL z małego GPT-2)
    raw_percent = (0.65 * burst_score) + (0.35 * ppl_score)

    # Tłumienie skrajności przy bardzo krótkim tekście
    if sentence_count < 4:
        raw_percent = 50.0 + (raw_percent - 50.0) * 0.5
        confidence = "niska (krótki tekst)"
    elif sentence_count < 8:
        confidence = "umiarkowana"
    else:
        confidence = "wyższa (ale nadal szacunek)"

    ai_percent = round(max(0.0, min(100.0, raw_percent)), 1)

    return {
        "ai_percent": ai_percent,
        "confidence": confidence,
        "note": "Szacunek heurystyczny — traktuj jako wskazówkę, nie dowód.",
    }

def calculate_stylometry(text: str) -> dict[str, float | int]:
    """Liczy dodatkowe cechy stylometryczne na CPU (TTR, długość słów, interpunkcję)."""
    cleaned = clean_text(text)
    words = [w.lower() for w in re.findall(r"\b\w+\b", cleaned)]

    if not words:
        return {
            "ttr": 0.0,
            "avg_word_len": 0.0,
            "punct_per_100_words": 0.0,
        }

    unique_words = set(words)
    ttr = len(unique_words) / len(words)
    avg_word_len = sum(len(w) for w in words) / len(words)

    # Wtrącenia i żywsza interpunkcja (myślniki, dwukropki, średniki, nawiasy, !, ?)
    expressive_punct = re.findall(r"[-–—:;()!?]", cleaned)
    punct_per_100 = (len(expressive_punct) / len(words)) * 100.0

    return {
        "ttr": round(ttr, 4),
        "avg_word_len": round(avg_word_len, 2),
        "punct_per_100_words": round(punct_per_100, 2),
    }


def calculate_sentence_perplexity_spread(
    text: str,
    model_name: str = MODEL_NAME,
    max_sentences: int = 12,
) -> dict[str, float | int]:
    """
    Liczy rozrzut perplexity po pojedynczych zdaniach (ograniczony do max_sentences),
    aby nie zamulać CPU przy bardzo długich tekstach.
    """
    sentences = [s for s in split_sentences(text) if len(re.findall(r"\b\w+\b", s)) >= 3]
    sample = sentences[:max_sentences]

    if len(sample) < 2:
        return {
            "sampled_sentences": len(sample),
            "ppl_min": 0.0,
            "ppl_max": 0.0,
            "ppl_std": 0.0,
        }

    values = [calculate_perplexity(s, model_name=model_name) for s in sample]
    values = [v for v in values if v > 0]

    if len(values) < 2:
        return {
            "sampled_sentences": len(values),
            "ppl_min": values[0] if values else 0.0,
            "ppl_max": values[0] if values else 0.0,
            "ppl_std": 0.0,
        }

    mean_v = sum(values) / len(values)
    std_v = math.sqrt(sum((x - mean_v) ** 2 for x in values) / len(values))

    return {
        "sampled_sentences": len(values),
        "ppl_min": round(min(values), 2),
        "ppl_max": round(max(values), 2),
        "ppl_std": round(std_v, 2),
    }


if __name__ == "__main__":
    user_text = read_input_text()

    if not user_text.strip():
        print("Nie podano żadnego tekstu — nic nie policzono.")
    else:
        burst = calculate_burstiness(user_text)
        ppl = calculate_perplexity(user_text)
        ai_estimate = estimate_ai_probability(burst, ppl)

        print("\n--- WYNIK ---")
        print("Liczba zdań:", burst["sentence_count"])
        print("Długości zdań (słowa):", burst["lengths"])
        print("Średnia długość:", burst["mean"])
        print("Odchylenie std:", burst["std_dev"])
        print("Burstiness:", burst["burstiness"])
        print("Perplexity:", ppl)
        print(f"Szacunek AI: {ai_estimate['ai_percent']}% ({ai_estimate['confidence']})")
        print("Uwaga:", ai_estimate["note"])
