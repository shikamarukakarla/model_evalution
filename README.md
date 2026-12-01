# Model Evaluation and Validation Framework

A structured Python framework for rigorous machine learning model evaluation, stratified cross-validation, overfitting diagnostics, threshold tuning, and slice-based error analysis using `scikit-learn`, `pandas`, and `NumPy`.

## Project Structure
```text
model-evaluation-validation-framework/
├── src/
│   ├── __init__.py
│   └── evaluator.py          # Stratified K-Fold CV, holdout metrics, threshold tuning & error analysis
├── tests/
│   └── test_evaluator.py     # Automated unit tests for CV summaries, confusion matrices & thresholds
├── requirements.txt          # Project dependencies
├── .gitignore
└── README.md
```

## Core Capabilities
- **Overfitting & Underfitting Diagnostics:** Compares training vs. validation F1-scores across Stratified K-Fold splits to quantify generalization gaps.
- **Comprehensive Classification Metrics:** Evaluates Accuracy, Precision, Recall, F1-Score, ROC-AUC, and full confusion matrix breakdowns (`TN`, `FP`, `FN`, `TP`).
- **Decision Threshold Optimization:** Computes the optimal F1 classification threshold from the Precision-Recall curve.
- **Automated Error Analysis:** Isolates False Positives (Type I) and False Negatives (Type II) with predicted probabilities for systematic failure-mode inspection.

## Quickstart
```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run the evaluation and error analysis workflow
python -m src.evaluator

# 3. Execute automated unit tests
pytest
```
