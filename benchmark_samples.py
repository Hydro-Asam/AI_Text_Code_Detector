import csv
import re
import time
from pathlib import Path
from src.classifier import predict_ai_score
from src.detector import (
    calculate_burstiness,
    calculate_perplexity,
    calculate_sentence_perplexity_spread,
    calculate_stylometry,
)

FIELDNAMES = [
    "file",
    "label",
    "words",
    "sentences",
    "mean_len",
    "std_len",
    "burstiness",
    "short_sent_ratio",
    "len_iqr",
    "perplexity",
    "ttr",
    "avg_word_len",
    "punct_100",
    "dash_colon_100",
    "excl_quest_100",
    "ppl_std",
    "log_ppl_std",
    "ai_percent",
]


def infer_label(filename: str) -> str:
    lower = filename.lower()
    if lower.startswith("human_"):
        return "human"
    if lower.startswith("ai_"):
        return "ai"
    return "unknown"


def natural_sort_key(path: Path) -> tuple[str, int, str]:
    match = re.match(r"^([a-zA-Z]+)_(\d+)", path.stem)
    if match:
        return (match.group(1).lower(), int(match.group(2)), path.name.lower())
    return (path.stem.lower(), 0, path.name.lower())


def mean_of(rows: list[dict], key: str) -> float:
    vals = [float(r[key]) for r in rows if r.get(key) not in (None, "")]
    return round(sum(vals) / len(vals), 4) if vals else 0.0


def load_existing_csv(csv_path: Path) -> dict[str, dict]:
    if not csv_path.exists():
        return {}
    cached: dict[str, dict] = {}
    with csv_path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames or not all(col in reader.fieldnames for col in FIELDNAMES):
            return {}
        for row in reader:
            fname = row.get("file", "").strip()
            if fname:
                cached[fname] = row
    return cached


def save_csv(csv_path: Path, rows: list[dict]) -> None:
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    samples_dir = Path("samples")
    files = sorted(samples_dir.glob("*.txt"), key=natural_sort_key)

    if not files:
        print("[INFO] Brak plików .txt w katalogu samples/. Wrzuć kilka próbek i spróbuj ponownie.")
        return

    csv_path = Path("samples_metrics.csv")
    cached = load_existing_csv(csv_path)
    rows: list[dict] = []

    to_compute = [p for p in files if p.name not in cached]
    print(f"[INFO] Znaleziono {len(files)} plików | W cache CSV: {len(cached)} | Do policzenia: {len(to_compute)}")

    done_new = 0
    for path in files:
        if path.name in cached:
            rows.append(cached[path.name])
            continue

        text = path.read_text(encoding="utf-8").strip()
        if not text:
            print(f"[POMINIĘTO] {path.name} — pusty plik.")
            continue

        t0 = time.perf_counter()
        burst = calculate_burstiness(text)
        ppl = calculate_perplexity(text)
        stylo = calculate_stylometry(text)
        spread = calculate_sentence_perplexity_spread(text, max_sentences=4)
        est = predict_ai_score(burst, ppl, stylo, spread)
        dt = time.perf_counter() - t0

        row = {
            "file": path.name,
            "label": infer_label(path.name),
            "words": burst["word_count"],
            "sentences": burst["sentence_count"],
            "mean_len": burst["mean"],
            "std_len": burst["std_dev"],
            "burstiness": burst["burstiness"],
            "short_sent_ratio": burst["short_sent_ratio"],
            "len_iqr": burst["len_iqr"],
            "perplexity": ppl,
            "ttr": stylo["ttr"],
            "avg_word_len": stylo["avg_word_len"],
            "punct_100": stylo["punct_per_100_words"],
            "dash_colon_100": stylo["dash_colon_100"],
            "excl_quest_100": stylo["excl_quest_100"],
            "ppl_std": spread["ppl_std"],
            "log_ppl_std": spread["log_ppl_std"],
            "ai_percent": est["ai_percent"],
        }
        rows.append(row)
        save_csv(csv_path, rows)
        done_new += 1
        print(f"[{done_new}/{len(to_compute)}] {path.name:<18} | AI%={est['ai_percent']:>5.1f}% | PPL={ppl:>6.2f} | czas={dt:.1f}s")

    if not rows:
        print("[INFO] Żadna próbka nie miała treści do analizy.")
        return

    for grp in ("human", "ai"):
        grp_rows = [r for r in rows if r["label"] == grp]
        if grp_rows:
            print(
                f"\nŚREDNIA [{grp.upper()}] (n={len(grp_rows)}): "
                f"AI%={mean_of(grp_rows, 'ai_percent'):.1f}% | "
                f"Burstiness={mean_of(grp_rows, 'burstiness'):.4f} | "
                f"PPL={mean_of(grp_rows, 'perplexity'):.2f} | "
                f"ShortRatio={mean_of(grp_rows, 'short_sent_ratio'):.3f} | "
                f"DashColon100={mean_of(grp_rows, 'dash_colon_100'):.2f} | "
                f"LogPPL_std={mean_of(grp_rows, 'log_ppl_std'):.4f}"
            )

    save_csv(csv_path, rows)
    print(f"\n[OK] Zapisano kompletny raport ({len(rows)} próbek) do: {csv_path}")


if __name__ == "__main__":
    main()
