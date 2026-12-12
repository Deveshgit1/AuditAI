"""Step 8: Unsupervised Isolation Forest for unlabeled ledgers (trained on BankSim without labels).

Uses only past-only features that a general business ledger can provide (no age/gender),
fits on training rows without fraud labels, selects settings & threshold on validation,
calibrates anomaly scores with IsotonicRegression, and evaluates test once.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import joblib
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import average_precision_score, confusion_matrix
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.train_banksim import (
    MODELS_DIR,
    RANDOM_SEED,
    RESULTS_DIR,
    TARGET_COL,
    TRAIN_MAX_STEP,
    VAL_MAX_STEP,
    build_banksim_features,
    compute_metrics,
    load_banksim_raw,
    log_experiment,
    select_best_f1_threshold,
    time_split_banksim,
)

# Ledger-compatible past-only features (excludes customer demographics age/gender)
IFOREST_NUMERIC_FEATURES = [
    "amount",
    "log_amount",
    "step_hour",
    "cust_past_tx_count",
    "cust_past_mean_amount",
    "cust_amount_to_past_mean",
    "cust_steps_since_last",
    "merch_past_tx_count",
    "merch_past_mean_amount",
    "merch_amount_to_past_mean",
    "cust_merch_past_tx_count",
    "is_new_merchant_for_cust",
    "cust_cat_past_tx_count",
    "is_new_cat_for_cust",
    "cat_past_mean_amount",
    "amount_to_cat_past_mean",
]
IFOREST_CATEGORICAL_FEATURES = ["category"]
IFOREST_FEATURES = IFOREST_NUMERIC_FEATURES + IFOREST_CATEGORICAL_FEATURES


def build_iforest_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]),
                IFOREST_NUMERIC_FEATURES,
            ),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                IFOREST_CATEGORICAL_FEATURES,
            ),
        ]
    )


def run_iforest() -> None:
    raw_df = load_banksim_raw()
    featured_df = build_banksim_features(raw_df, include_extended=True)
    train_df, val_df, test_df = time_split_banksim(featured_df)

    assert TARGET_COL not in IFOREST_FEATURES
    X_train_raw = train_df[IFOREST_FEATURES]
    X_val_raw, y_val = val_df[IFOREST_FEATURES], val_df[TARGET_COL].to_numpy()
    X_test_raw, y_test = test_df[IFOREST_FEATURES], test_df[TARGET_COL].to_numpy()

    preprocessor = build_iforest_preprocessor()
    X_train = preprocessor.fit_transform(X_train_raw).astype(np.float32)
    X_val = preprocessor.transform(X_val_raw).astype(np.float32)

    candidate_configs = [
        {"n_estimators": 150, "max_samples": 1024, "contamination": 0.015, "max_features": 0.8},
        {"n_estimators": 200, "max_samples": 2048, "contamination": 0.015, "max_features": 1.0},
        {"n_estimators": 250, "max_samples": 4096, "contamination": 0.020, "max_features": 0.8},
        {"n_estimators": 250, "max_samples": 8192, "contamination": 0.012, "max_features": 1.0},
    ]

    best_cfg = None
    best_model = None
    best_val_pr = -1.0
    best_val_scores = None

    print("Step 8: Comparing Isolation Forest settings (fit on UNLABELED train rows, evaluated on val labels):")
    for cfg in candidate_configs:
        iforest = IsolationForest(
            n_estimators=cfg["n_estimators"],
            max_samples=cfg["max_samples"],
            contamination=cfg["contamination"],
            max_features=cfg["max_features"],
            random_state=RANDOM_SEED,
            n_jobs=-1,
        )
        # Fit strictly without labels (y=None)
        iforest.fit(X_train)
        val_scores = -iforest.decision_function(X_val)
        val_pr = float(average_precision_score(y_val, val_scores))
        print(f"  cfg={cfg} -> Val PR-AUC={val_pr:.6f}")
        if val_pr > best_val_pr:
            best_val_pr = val_pr
            best_cfg = cfg
            best_model = iforest
            best_val_scores = val_scores

    model_pipeline = Pipeline([("preprocess", preprocessor), ("iforest", best_model)])

    # Calibrate anomaly scores (-decision_function) on validation labels
    calibrator = IsotonicRegression(out_of_bounds="clip")
    calibrator.fit(best_val_scores, y_val)
    val_cal_prob = calibrator.predict(best_val_scores)
    threshold = select_best_f1_threshold(y_val, val_cal_prob)
    val_metrics = compute_metrics(y_val, val_cal_prob, threshold=threshold)

    # Evaluate test ONCE
    test_scores = -model_pipeline.decision_function(X_test_raw)
    test_cal_prob = calibrator.predict(test_scores)
    test_metrics = compute_metrics(y_test, test_cal_prob, threshold=threshold)
    test_cm = confusion_matrix(y_test, (test_cal_prob >= threshold).astype(int))

    log_experiment(
        "iforest",
        "step8_iforest_val",
        "IsolationForest+Isotonic",
        "validation",
        val_metrics,
        threshold,
        f"unlabeled fit on BankSim train; cfg={best_cfg}",
    )
    log_experiment(
        "iforest",
        "step8_iforest_test",
        "IsolationForest+Isotonic",
        "test",
        test_metrics,
        threshold,
        f"unlabeled fit on BankSim train; evaluated test once; cfg={best_cfg}",
    )

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    bundle_path = MODELS_DIR / "iforest.joblib"
    joblib.dump(
        {
            "model": model_pipeline,
            "calibrator": calibrator,
            "threshold": float(threshold),
            "features": list(IFOREST_FEATURES),
        },
        bundle_path,
    )

    card_path = RESULTS_DIR / "model_card_iforest.md"
    card_text = "\n".join(
        [
            "# Model Card: Isolation Forest Anomaly Detector (Unlabeled Ledgers)",
            "",
            "## Overview",
            "- **Dataset:** BankSim (`data/Bank Simulator/bs140513_032310.csv`), fit **without fraud labels** on training rows.",
            f"- **Model:** `IsolationForest` (`{best_cfg}`) + `IsotonicRegression` on `-decision_function` anomaly score.",
            f"- **Random Seed:** `{RANDOM_SEED}`",
            "- **Bundle Path:** `models/iforest.joblib` (keys: `model`, `calibrator`, `threshold`, `features`)",
            f"- **Selected Threshold (Validation F1-optimal):** `{threshold:.6f}`",
            "",
            "## Split & Feature Design",
            f"- **Time Split on `step`:** Train `<= {TRAIN_MAX_STEP}` ({len(train_df):,} rows, unlabeled fit), Validation `{TRAIN_MAX_STEP + 1}..{VAL_MAX_STEP}` ({len(val_df):,} rows), Test `> {VAL_MAX_STEP}` ({len(test_df):,} rows).",
            f"- **Ledger-Compatible Past-Only Features ({len(IFOREST_FEATURES)}):** Excludes customer demographics (`age`, `gender`) and target labels (`fraud`).",
            "",
            f"Features: {', '.join(f'`{f}`' for f in IFOREST_FEATURES)}",
            "",
            "## Evaluation Metrics",
            "",
            "| Split | PR-AUC | Precision | Recall | F1 | Threshold |",
            "|---|---|---|---|---|---|",
            f"| Validation (calibrated) | {val_metrics['pr_auc']:.6f} | {val_metrics['precision']:.6f} | {val_metrics['recall']:.6f} | {val_metrics['f1']:.6f} | {threshold:.4f} |",
            f"| Test (evaluated once) | {test_metrics['pr_auc']:.6f} | {test_metrics['precision']:.6f} | {test_metrics['recall']:.6f} | {test_metrics['f1']:.6f} | {threshold:.4f} |",
            "",
            "### Test Confusion Matrix",
            f"- TN: {int(test_cm[0, 0]):,} | FP: {int(test_cm[0, 1]):,}",
            f"- FN: {int(test_cm[1, 0]):,} | TP: {int(test_cm[1, 1]):,}",
            "",
            "## Limitations",
            "- Unsupervised anomaly detection scores statistical outliers rather than supervised fraud labels, so PR-AUC is expected to be lower than supervised BankSim models.",
            "- Trained on BankSim payment distributions; real SMB general ledgers may require re-fitting on normal historical ledger entries.",
        ]
    )
    card_path.write_text(card_text, encoding="utf-8")

    print(f"\n=== Step 8 Isolation Forest Final Results (best cfg={best_cfg}) ===")
    print(f"Selected Threshold (Validation): {threshold:.6f}")
    print(
        f"Validation -> PR-AUC: {val_metrics['pr_auc']:.6f} | Precision: {val_metrics['precision']:.6f} | "
        f"Recall: {val_metrics['recall']:.6f} | F1: {val_metrics['f1']:.6f}"
    )
    print(
        f"Test (ONCE) -> PR-AUC: {test_metrics['pr_auc']:.6f} | Precision: {test_metrics['precision']:.6f} | "
        f"Recall: {test_metrics['recall']:.6f} | F1: {test_metrics['f1']:.6f}"
    )
    print(f"Test Confusion Matrix: TN={test_cm[0, 0]:,} FP={test_cm[0, 1]:,} FN={test_cm[1, 0]:,} TP={test_cm[1, 1]:,}")
    print(f"Saved {bundle_path.relative_to(ROOT)} and {card_path.relative_to(ROOT)}")


if __name__ == "__main__":
    run_iforest()
