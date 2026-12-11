import csv
from pathlib import Path
import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import LeaveOneOut
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from src.classifier import FEATURE_COLUMNS


def build_pipeline(c_value: float = 0.35) -> Pipeline:
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(C=c_value, max_iter=1000, random_state=42)),
        ]
    )


def evaluate_loo(x: np.ndarray, y: np.ndarray, names: list[str], c_value: float) -> tuple[int, int, int, list[str]]:
    loo = LeaveOneOut()
    correct = 0
    fp = 0
    fn = 0
    lines: list[str] = []

    for train_idx, test_idx in loo.split(x):
        pipe = build_pipeline(c_value=c_value)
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
        lines.append(
            f"{names[idx]:<18} | prawda: {true_name:<5} | typ: {pred_name:<5} "
            f"({prob_ai * 100:5.1f}% AI) | {'OK' if is_ok else 'PUDŁO'}"
        )

    return correct, fp, fn, lines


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
                if any(row.get(col) in (None, "") for col in FEATURE_COLUMNS):
                    print(
                        "[BŁĄD] W samples_metrics.csv brakuje nowych kolumn. "
                        "Odpal najpierw python3 benchmark_samples.py."
                    )
                    return
                rows.append((row, 0 if label_str == "human" else 1))

    if len(rows) < 6:
        print("[BŁĄD] Za mało oznaczonych próbek (human/ai) do treningu.")
        return

    x = np.array([[float(r[0][col]) for col in FEATURE_COLUMNS] for r in rows], dtype=float)
    y = np.array([r[1] for r in rows], dtype=int)
    names = [r[0]["file"] for r in rows]

    candidates = [0.15, 0.35, 0.7]
    best_c = 0.35
    best_score = (-1, -999999)
    best_report = None

    print("\n--- DOBÓR REGULARYZACJI (LOO) ---")
    for c_val in candidates:
        correct, fp, fn, lines = evaluate_loo(x, y, names, c_val)
        acc = (correct / len(y)) * 100.0
        # Lekka kara za fałszywe alarmy (HUMAN->AI), żeby nie męczyć ludzi
        weighted_margin = correct - (fp * 0.25)
        print(
            f"C={c_val:<4} -> LOO: {correct}/{len(y)} ({acc:.1f}%) | "
            f"FP: {fp} | FN: {fn}"
        )
        score_key = (weighted_margin, correct)
        if score_key > best_score:
            best_score = score_key
            best_c = c_val
            best_report = (correct, fp, fn, lines)

    assert best_report is not None
    correct, fp, fn, lines = best_report
    acc = (correct / len(y)) * 100.0

    print(f"\n--- WALIDACJA LEAVE-ONE-OUT (najlepsze C={best_c}) ---")
    for line in lines:
        print(line)

    print(
        f"\nWynik LOO: {correct}/{len(y)} ({acc:.1f}%) | "
        f"Fałszywe alarmy (HUMAN->AI): {fp} | Przepuszczone AI (AI->HUMAN): {fn}"
    )

    final_model = build_pipeline(c_value=best_c)
    final_model.fit(x, y)

    out_dir = Path("models")
    out_dir.mkdir(exist_ok=True)
    out_file = out_dir / "ai_classifier.joblib"
    joblib.dump(final_model, out_file)
    print(f"[OK] Zapisano skalibrowany model (C={best_c}) do: {out_file}")


if __name__ == "__main__":
    main()
