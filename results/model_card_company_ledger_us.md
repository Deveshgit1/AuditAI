# Model Card: US SME Double-Entry General Ledger Anomaly Detector

## Overview
- **Dataset:** `external_data/company_ledger_us/` (17,027 chronological double-entry journal lines)
- **Model:** `IsolationForest` (`{'n_estimators': 250, 'max_samples': 2048, 'contamination': 0.015, 'max_features': 1.0}`) + `IsotonicRegression` calibrator
- **Random Seed:** `42`
- **Bundle Path:** `models/company_ledger_us.joblib` (keys: `model`, `calibrator`, `threshold`, `features`)
- **Selected Threshold (Validation F1-optimal):** `0.483871`

## Split & Leakage Controls
- **Chronological Time Split on `entry_date`:** Train `<= 2025-06-13` (10,241 clean unlabeled lines), Validation (3,506 rows), Test `> 2025-10-10` (3,483 rows).
- **Leakage Exclusions:** Dropped all internal UUIDs (`id`, `company_id`, `journal_entry_id`, `account_id`).
- **Past-Only Behavioral Features:** Strictly `entry_date < current_date` per-account and per-module volume/spend averages.

## Features (20)
`amount`, `log_amount`, `is_debit`, `is_credit`, `tax_ratio`, `is_adjusting`, `is_reversal`, `is_weekend`, `day_of_week`, `is_round_thousand`, `is_near_approval_threshold`, `acct_past_tx_count`, `acct_past_mean_amount`, `acct_amount_to_past_mean`, `acct_amount_zscore`, `module_past_tx_count`, `module_past_mean_amount`, `module_amount_to_past_mean`, `account_type`, `source_module`

## Evaluation Metrics (Injected Accounting Anomalies)

| Split | PR-AUC | Precision | Recall | F1 | Threshold |
|---|---|---|---|---|---|
| Validation (calibrated) | 0.898986 | 0.744526 | 1.000000 | 0.853556 | 0.4839 |
| Test (evaluated once) | 0.907230 | 0.748148 | 1.000000 | 0.855932 | 0.4839 |

### Test Confusion Matrix
- TN: 3,348 | FP: 34
- FN: 0 | TP: 101

## Limitations
- Double-entry baseline originates from a simulated single SME general ledger; deployment on different businesses requires re-fitting or calibration on that firm's historical entries.
- Evaluated against synthetic accounting anomalies injected into future time windows because clean SME ledgers do not contain real fraud labels.