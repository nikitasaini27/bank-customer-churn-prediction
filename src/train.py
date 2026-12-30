"""Train the models, compare them with cross-validation and save them."""
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from src.config import MODELS_DIR, RANDOM_STATE, ROOT
from src.preprocessing import build_preprocessor, load_split

MODELS = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Decision Tree": DecisionTreeClassifier(
        max_depth=6, min_samples_leaf=30, random_state=RANDOM_STATE),
    "Random Forest": RandomForestClassifier(
        n_estimators=300, min_samples_leaf=5, random_state=RANDOM_STATE),
    "Gradient Boosting": GradientBoostingClassifier(
        n_estimators=200, learning_rate=0.05, max_depth=3,
        random_state=RANDOM_STATE),
    "XGBoost": XGBClassifier(
        n_estimators=300, learning_rate=0.03, max_depth=4, subsample=0.8,
        colsample_bytree=0.8, eval_metric="logloss",
        random_state=RANDOM_STATE),
}


def best_threshold(y_true, proba):
    precision, recall, thresholds = precision_recall_curve(y_true, proba)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-9)
    return float(thresholds[np.argmax(f1[:-1])])


def main():
    X_train, _, y_train, _ = load_split()
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    rows, fitted, cuts = [], {}, {}
    for name, model in MODELS.items():
        pipe = Pipeline([("pre", build_preprocessor(X_train)), ("model", model)])
        proba = cross_val_predict(pipe, X_train, y_train, cv=cv,
                                  method="predict_proba")[:, 1]
        cut = best_threshold(y_train, proba)
        pred = (proba >= cut).astype(int)
        rows.append({
            "Model": name,
            "ROC-AUC": roc_auc_score(y_train, proba),
            "Threshold": cut,
            "Accuracy": accuracy_score(y_train, pred),
            "Precision": precision_score(y_train, pred),
            "Recall": recall_score(y_train, pred),
            "F1": f1_score(y_train, pred),
        })
        fitted[name] = pipe.fit(X_train, y_train)
        cuts[name] = cut

    results = pd.DataFrame(rows).sort_values("ROC-AUC", ascending=False)
    print(results.round(3).to_string(index=False))

    best = results.iloc[0]["Model"]
    MODELS_DIR.mkdir(exist_ok=True)
    joblib.dump(fitted, MODELS_DIR / "all_models.pkl")
    joblib.dump({"name": best, "model": fitted[best], "threshold": cuts[best]},
                MODELS_DIR / "best_model.pkl")
    results.to_csv(ROOT / "reports" / "cv_results.csv", index=False)
    print("\nBest model:", best)


if __name__ == "__main__":
    main()