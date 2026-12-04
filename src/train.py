"""Train the fraud classifier and save its model and SHAP explainer."""

from pathlib import Path

import joblib
import pandas as pd
import shap
from sklearn.metrics import (
    auc,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "transactions.csv"
MODELS_DIR = PROJECT_ROOT / "models"
RANDOM_SEED = 42
TEST_SIZE = 0.20
DECISION_THRESHOLD = 0.50
FEATURE_COLUMNS = [
    "monto_clp",
    "hora_transaccion",
    "es_internacional",
    "intentos_fallidos_previos",
    "antiguedad_cuenta_dias",
    "ratio_monto_vs_promedio_cliente",
]
TARGET_COLUMN = "es_fraude"


def main() -> None:
    transactions = pd.read_csv(DATA_PATH)
    features = transactions[FEATURE_COLUMNS]
    target = transactions[TARGET_COLUMN]
    x_train, x_test, y_train, y_test = train_test_split(
        features, target, test_size=TEST_SIZE, stratify=target, random_state=RANDOM_SEED
    )

    positive_count = (y_train == 1).sum()
    negative_count = (y_train == 0).sum()
    scale_pos_weight = float(negative_count / positive_count)
    model = XGBClassifier(
        objective="binary:logistic",
        n_estimators=150,
        max_depth=3,
        learning_rate=0.05,
        min_child_weight=10,
        subsample=0.8,
        colsample_bytree=0.9,
        scale_pos_weight=scale_pos_weight,
        tree_method="hist",
        random_state=RANDOM_SEED,
        n_jobs=4,
    )
    model.fit(x_train, y_train)

    fraud_scores = model.predict_proba(x_test)[:, 1]
    predictions = fraud_scores >= DECISION_THRESHOLD
    curve_precision, curve_recall, _ = precision_recall_curve(y_test, fraud_scores)
    pr_auc = auc(curve_recall, curve_precision)

    print(f"Train: {len(y_train)} transactions ({y_train.mean():.2%} fraud)")
    print(f"Test:  {len(y_test)} transactions ({y_test.mean():.2%} fraud)")
    print(f"scale_pos_weight: {scale_pos_weight:.2f}")
    print(f"Test metrics at decision threshold {DECISION_THRESHOLD:.2f}")
    print(f"Precision: {precision_score(y_test, predictions, zero_division=0):.4f}")
    print(f"Recall:    {recall_score(y_test, predictions, zero_division=0):.4f}")
    print(f"F1-Score:  {f1_score(y_test, predictions, zero_division=0):.4f}")
    print(f"PR-AUC:    {pr_auc:.4f} (all thresholds, trapezoidal integration)")
    print(
        f"Accuracy is omitted: an all-legitimate classifier would reach {1 - y_test.mean():.2%} "
        "accuracy while detecting zero fraud cases."
    )

    # SHAP values add up to the raw model margin (log-odds).
    explainer = shap.TreeExplainer(
        model, feature_perturbation="tree_path_dependent", model_output="raw"
    )
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    for filename, artifact in (
        ("fraud_model.joblib", model),
        ("shap_explainer.joblib", explainer),
    ):
        path = MODELS_DIR / filename
        joblib.dump(artifact, path, compress=3)
        print(f"Saved {path}")


if __name__ == "__main__":
    main()
