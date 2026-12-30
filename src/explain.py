"""Feature importance, SHAP and partial dependence."""
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.metrics import roc_auc_score

from src.config import FIGURES_DIR, MODELS_DIR, ROOT
from src.features import add_features
from src.preprocessing import load_split

RAW_COLS = ["CreditScore", "Geography", "Gender", "Age", "Tenure", "Balance",
            "NumOfProducts", "HasCrCard", "IsActiveMember", "EstimatedSalary"]


def importance(model, X, y, repeats=5):
    rng = np.random.default_rng(42)
    base = roc_auc_score(y, model.predict_proba(X)[:, 1])
    scores = {}
    for col in RAW_COLS:
        drops = []
        for _ in range(repeats):
            X2 = X.copy()
            X2[col] = rng.permutation(X2[col].to_numpy())
            X2 = add_features(X2)
            drops.append(base - roc_auc_score(y, model.predict_proba(X2)[:, 1]))
        scores[col] = np.mean(drops)
    return pd.Series(scores).sort_values(ascending=False)


def partial_dependence(model, X, col, values):
    means = []
    for v in values:
        X2 = X.copy()
        X2[col] = v
        means.append(model.predict_proba(add_features(X2))[:, 1].mean())
    return means


def main():
    _, X_test, _, y_test = load_split()
    model = joblib.load(MODELS_DIR / "best_model.pkl")["model"]
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    imp = importance(model, X_test, y_test)
    imp.to_csv(ROOT / "reports" / "feature_importance.csv",
               header=["auc_drop"], index_label="feature")
    print(imp.round(4))

    imp[::-1].plot(kind="barh", figsize=(8, 5))
    plt.xlabel("Drop in ROC-AUC when shuffled")
    plt.savefig(FIGURES_DIR / "feature_importance.png", bbox_inches="tight")
    plt.close()

    pre, clf = model.named_steps["pre"], model.named_steps["model"]
    names = [n.split("__")[1] for n in pre.get_feature_names_out()]
    X_enc = pd.DataFrame(pre.transform(X_test), columns=names)
    shap_values = shap.TreeExplainer(clf).shap_values(X_enc)
    shap.summary_plot(shap_values, X_enc, show=False)
    plt.savefig(FIGURES_DIR / "shap_summary.png", bbox_inches="tight")
    plt.close()

    grids = {
        "Age": np.arange(18, 81, 2),
        "NumOfProducts": [1, 2, 3, 4],
        "Balance": np.linspace(0, 200000, 21),
        "IsActiveMember": [0, 1],
    }
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for ax, (col, values) in zip(axes.flat, grids.items()):
        ax.plot(values, partial_dependence(model, X_test, col, values), marker="o")
        ax.set_title(col)
        ax.set_ylabel("Average churn probability")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "partial_dependence.png", bbox_inches="tight")
    print("\nFigures saved in reports/figures")


if __name__ == "__main__":
    main()