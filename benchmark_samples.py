import csv
import re
from pathlib import Path
from src.classifier import predict_ai_score
from src.detector import (
    calculate_burstiness,
    calculate_perplexity,
    calculate_sentence_perplexity_spread,
    calculate_stylometry,
)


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
    vals = [float(r[key]) for r in rows if r.get(key) is not None]
    return round(sum(vals) / len(vals), 4) if vals else 0.0


def main() -> None:
    samples_dir = Path("samples")
    files = sorted(samples_dir.glob("*.txt"), key=natural_sort_key)

    if not files:
        print("[INFO] Brak plików .txt w katalogu samples/. Wrzuć kilka próbek i spróbuj ponownie.")
        return

    rows: list[dict] = []

    for path in files:
        text = path.read_text(encoding="utf-8").strip()
        if not text:
            print(f"[POMINIĘTO] {path.name} — pusty plik.")
            continue

        burst = calculate_burstiness(text)
        ppl = calculate_perplexity(text)
        stylo = calculate_stylometry(text)
        spread = calculate_sentence_perplexity_spread(text)
        est = predict_ai_score(burst, ppl, stylo, spread)

        rows.append(
            {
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
        )

    if not rows:
        print("[INFO] Żadna próbka nie miała treści do analizy.")
        return

    print(
        f"\n{'PLIK':<18} | {'ETYKIETA':<7} | {'SŁÓW':>5} | {'AI%':>5} | "
        f"{'BURST':>6} | {'PPL':>6} | {'SHORT':>6} | {'LOG_STD':>7}"
    )
    print("-" * 86)

    for r in rows:
        print(
            f"{r['file']:<18} | {r['label']:<7} | {r['words']:>5} | {r['ai_percent']:>4.1f}% | "
            f"{float(r['burstiness']):>6.4f} | {float(r['perplexity']):>6.2f} | "
            f"{float(r['short_sent_ratio']):>6.3f} | {float(r['log_ppl_std']):>7.4f}"
        )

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

    csv_path = Path("samples_metrics.csv")
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(f"\n[OK] Zapisano raport do: {csv_path}")


if __name__ == "__main__":
    main()
