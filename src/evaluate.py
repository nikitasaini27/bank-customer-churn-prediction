"""Compare models on the test set."""
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import (ConfusionMatrixDisplay, RocCurveDisplay,
                             accuracy_score, f1_score, precision_score,
                             recall_score, roc_auc_score)

from src.config import FIGURES_DIR, MODELS_DIR, ROOT
from src.preprocessing import load_split


def main():
    _, X_test, _, y_test = load_split()
    models = joblib.load(MODELS_DIR / "all_models.pkl")
    best = joblib.load(MODELS_DIR / "best_model.pkl")
    cv = pd.read_csv(ROOT / "reports" / "cv_results.csv").set_index("Model")
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    rows = []
    fig, ax = plt.subplots(figsize=(8, 6))
    for name, model in models.items():
        proba = model.predict_proba(X_test)[:, 1]
        pred = (proba >= cv.loc[name, "Threshold"]).astype(int)
        rows.append({
            "Model": name,
            "ROC-AUC": roc_auc_score(y_test, proba),
            "Accuracy": accuracy_score(y_test, pred),
            "Precision": precision_score(y_test, pred),
            "Recall": recall_score(y_test, pred),
            "F1": f1_score(y_test, pred),
        })
        RocCurveDisplay.from_predictions(y_test, proba, name=name, ax=ax)

    ax.set_title("ROC curves (test set)")
    fig.savefig(FIGURES_DIR / "roc_curves.png", bbox_inches="tight")

    results = pd.DataFrame(rows).sort_values("ROC-AUC", ascending=False)
    results.to_csv(ROOT / "reports" / "test_results.csv", index=False)
    print(results.round(3).to_string(index=False))

    proba = best["model"].predict_proba(X_test)[:, 1]
    pred = (proba >= best["threshold"]).astype(int)
    disp = ConfusionMatrixDisplay.from_predictions(
        y_test, pred, display_labels=["Retained", "Churned"], cmap="Blues")
    disp.ax_.set_title(f"{best['name']} (threshold {best['threshold']:.3f})")
    disp.figure_.savefig(FIGURES_DIR / "confusion_matrix.png",
                         bbox_inches="tight")
    print("\nFigures saved in reports/figures")


if __name__ == "__main__":
    main()