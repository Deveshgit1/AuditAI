# Model Card: Isolation Forest Anomaly Detector (Unlabeled Ledgers)

## Overview
- **Dataset:** BankSim (`data/Bank Simulator/bs140513_032310.csv`), fit **without fraud labels** on training rows.
- **Model:** `IsolationForest` (`{'n_estimators': 150, 'max_samples': 1024, 'contamination': 0.015, 'max_features': 0.8}`) + `IsotonicRegression` on `-decision_function` anomaly score.
- **Random Seed:** `42`
- **Bundle Path:** `models/iforest.joblib` (keys: `model`, `calibrator`, `threshold`, `features`)
- **Selected Threshold (Validation F1-optimal):** `0.355932`

## Split & Feature Design
- **Time Split on `step`:** Train `<= 107` (332,592 rows, unlabeled fit), Validation `108..143` (128,820 rows), Test `> 143` (133,231 rows).
- **Ledger-Compatible Past-Only Features (17):** Excludes customer demographics (`age`, `gender`) and target labels (`fraud`).

Features: `amount`, `log_amount`, `step_hour`, `cust_past_tx_count`, `cust_past_mean_amount`, `cust_amount_to_past_mean`, `cust_steps_since_last`, `merch_past_tx_count`, `merch_past_mean_amount`, `merch_amount_to_past_mean`, `cust_merch_past_tx_count`, `is_new_merchant_for_cust`, `cust_cat_past_tx_count`, `is_new_cat_for_cust`, `cat_past_mean_amount`, `amount_to_cat_past_mean`, `category`

## Evaluation Metrics

| Split | PR-AUC | Precision | Recall | F1 | Threshold |
|---|---|---|---|---|---|
| Validation (calibrated) | 0.695110 | 0.742906 | 0.600000 | 0.663849 | 0.3559 |
| Test (evaluated once) | 0.680990 | 0.730735 | 0.572917 | 0.642273 | 0.3559 |

### Test Confusion Matrix
- TN: 131,487 | FP: 304
- FN: 615 | TP: 825

## Limitations
- Unsupervised anomaly detection scores statistical outliers rather than supervised fraud labels, so PR-AUC is expected to be lower than supervised BankSim models.
- Trained on BankSim payment distributions; real SMB general ledgers may require re-fitting on normal historical ledger entries.