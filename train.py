import csv
from pathlib import Path
import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import LeaveOneOut
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

FEATURE_COLUMNS = [
    "burstiness",
    "perplexity",
    "ttr",
    "avg_word_len",
    "punct_100",
    "ppl_std",
]


def build_pipeline() -> Pipeline:
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(C=0.5, max_iter=1000, random_state=42)),
        ]
    )


def main() -> None:
    csv_path = Path("samples_metrics.csv")
    if not csv_path.exists():
        print("[BŁĄD] Nie znaleziono samples_metrics.csv. Najpierw uruchom benchmark_samples.py.")
        return

    rows = []
    with csv_path.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            label_str = row.get("label", "").strip().lower()
            if label_str in ("human", "ai"):
                rows.append((row, 0 if label_str == "human" else 1))

    if len(rows) < 6:
        print("[BŁĄD] Za mało oznaczonych próbek (human/ai) do treningu.")
        return

    x = np.array([[float(r[0][col]) for col in FEATURE_COLUMNS] for r in rows], dtype=float)
    y = np.array([r[1] for r in rows], dtype=int)
    names = [r[0]["file"] for r in rows]

    loo = LeaveOneOut()
    correct = 0
    fp = 0
    fn = 0

    print("\n--- WALIDACJA LEAVE-ONE-OUT (uczciwy test na każdej próbce) ---")
    for train_idx, test_idx in loo.split(x):
        pipe = build_pipeline()
        pipe.fit(x[train_idx], y[train_idx])
        prob_ai = float(pipe.predict_proba(x[test_idx])[0][1])
        pred = 1 if prob_ai >= 0.5 else 0
        true_label = int(y[test_idx][0])
        is_ok = pred == true_label
        if is_ok:
            correct += 1
        elif pred == 1 and true_label == 0:
            fp += 1
        else:
            fn += 1

        idx = int(test_idx[0])
        pred_name = "AI" if pred == 1 else "HUMAN"
        true_name = "AI" if true_label == 1 else "HUMAN"
        print(
            f"{names[idx]:<18} | prawda: {true_name:<5} | typ: {pred_name:<5} "
            f"({prob_ai * 100:5.1f}% AI) | {'OK' if is_ok else 'PUDŁO'}"
        )

    acc = (correct / len(y)) * 100.0
    print(f"\nWynik LOO: {correct}/{len(y)} ({acc:.1f}%) | Fałszywe alarmy (HUMAN->AI): {fp} | Przepuszczone AI (AI->HUMAN): {fn}")

    final_model = build_pipeline()
    final_model.fit(x, y)

    out_dir = Path("models")
    out_dir.mkdir(exist_ok=True)
    out_file = out_dir / "ai_classifier.joblib"
    joblib.dump(final_model, out_file)
    print(f"[OK] Zapisano skalibrowany model do: {out_file}")


if __name__ == "__main__":
    main()
