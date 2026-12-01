import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def build_candidate_models(random_state: int = 42) -> dict:
    """Creates baseline and ensemble classification pipelines."""
    return {
        "LogisticRegression": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=1000, random_state=random_state)),
            ]
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=200, max_depth=8, random_state=random_state
        ),
    }


def run_stratified_cv(models: dict, X: pd.DataFrame, y: pd.Series, n_splits: int = 5) -> pd.DataFrame:
    """Evaluates candidate models with Stratified K-Fold CV to detect overfitting."""
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    scoring = {
        "accuracy": "accuracy",
        "precision": "precision",
        "recall": "recall",
        "f1": "f1",
        "roc_auc": "roc_auc",
    }
    rows = []
    for name, model in models.items():
        scores = cross_validate(
            model, X, y, cv=cv, scoring=scoring, return_train_score=True, n_jobs=-1
        )
        rows.append(
            {
                "model": name,
                "train_f1_mean": round(float(np.mean(scores["train_f1"])), 4),
                "val_f1_mean": round(float(np.mean(scores["test_f1"])), 4),
                "val_f1_std": round(float(np.std(scores["test_f1"])), 4),
                "val_roc_auc": round(float(np.mean(scores["test_roc_auc"])), 4),
                "overfit_gap": round(
                    float(np.mean(scores["train_f1"]) - np.mean(scores["test_f1"])), 4
                ),
            }
        )
    return pd.DataFrame(rows)


def evaluate_holdout_and_errors(model, X_train, y_train, X_test, y_test, threshold: float = 0.50) -> dict:
    """Fits the selected model on training data and performs detailed holdout error analysis."""
    model.fit(X_train, y_train)
    y_prob = model.predict_proba(X_test)[:, 1]
    y_pred = (y_prob >= threshold).astype(int)

    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm.ravel()

    error_df = X_test.copy()
    error_df["actual"] = y_test.values
    error_df["predicted"] = y_pred
    error_df["pred_prob"] = np.round(y_prob, 4)
    error_df["error_type"] = np.select(
        [
            (error_df["actual"] == 0) & (error_df["predicted"] == 1),
            (error_df["actual"] == 1) & (error_df["predicted"] == 0),
        ],
        ["False Positive (Type I)", "False Negative (Type II)"],
        default="Correct",
    )

    misclassified = error_df[error_df["error_type"] != "Correct"]

    return {
        "threshold": threshold,
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "precision": round(float(precision_score(y_test, y_pred)), 4),
        "recall": round(float(recall_score(y_test, y_pred)), 4),
        "f1": round(float(f1_score(y_test, y_pred)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, y_prob)), 4),
        "confusion_matrix": {"TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp)},
        "classification_report": classification_report(y_test, y_pred, digits=4),
        "misclassified_samples": misclassified,
    }


def find_optimal_f1_threshold(y_true, y_prob) -> float:
    """Finds the probability threshold maximizing F1-score from the Precision-Recall curve."""
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_prob)
    f1_scores = (2 * precisions[:-1] * recalls[:-1]) / np.maximum(
        precisions[:-1] + recalls[:-1], 1e-12
    )
    best_idx = int(np.argmax(f1_scores))
    return round(float(thresholds[best_idx]), 4)


def main():
    data = load_breast_cancer(as_frame=True)
    X, y = data.data, data.target

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=42
    )

    models = build_candidate_models()
    print("=== 1. Stratified 5-Fold Cross-Validation Summary ===")
    cv_summary = run_stratified_cv(models, X_train, y_train, n_splits=5)
    print(cv_summary.to_string(index=False))

    best_model = models["LogisticRegression"]
    results = evaluate_holdout_and_errors(best_model, X_train, y_train, X_test, y_test, threshold=0.50)

    print("
=== 2. Holdout Test Set Metrics (Threshold = 0.50) ===")
    print(
        f"Accuracy: {results['accuracy']} | Precision: {results['precision']} | "
        f"Recall: {results['recall']} | F1: {results['f1']} | ROC-AUC: {results['roc_auc']}"
    )
    print("Confusion Matrix:", results["confusion_matrix"])
    print("
=== 3. Error Analysis (Misclassified Records) ===")
    print(f"Total Misclassified: {len(results['misclassified_samples'])} / {len(y_test)}")
    if not results["misclassified_samples"].empty:
        print(
            results["misclassified_samples"][["actual", "predicted", "pred_prob", "error_type"]].to_string()
        )


if __name__ == "__main__":
    main()
