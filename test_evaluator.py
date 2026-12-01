import numpy as np
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from src.evaluator import (
    build_candidate_models,
    evaluate_holdout_and_errors,
    find_optimal_f1_threshold,
    run_stratified_cv,
)


def test_stratified_cv_and_holdout_evaluation():
    X_arr, y_arr = make_classification(
        n_samples=200, n_features=10, n_informative=6, weights=[0.7, 0.3], random_state=42
    )
    import pandas as pd

    X = pd.DataFrame(X_arr, columns=[f"feat_{i}" for i in range(10)])
    y = pd.Series(y_arr)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=42
    )

    models = build_candidate_models()
    cv_df = run_stratified_cv(models, X_train, y_train, n_splits=4)
    assert len(cv_df) == 2
    assert "overfit_gap" in cv_df.columns

    eval_out = evaluate_holdout_and_errors(models["LogisticRegression"], X_train, y_train, X_test, y_test)
    cm = eval_out["confusion_matrix"]
    assert cm["TN"] + cm["FP"] + cm["FN"] + cm["TP"] == len(y_test)
    assert 0.0 <= eval_out["roc_auc"] <= 1.0


def test_optimal_threshold_bounds():
    y_true = np.array([0, 0, 1, 1])
    y_prob = np.array([0.1, 0.35, 0.65, 0.9])
    thresh = find_optimal_f1_threshold(y_true, y_prob)
    assert 0.0 <= thresh <= 1.0
