# Model Card: UK SME Double-Entry General Ledger Anomaly Detector

## Overview
- **Dataset:** `external_data/company_ledger_uk/` (12,887 chronological double-entry journal lines)
- **Model:** `IsolationForest` (`{'n_estimators': 250, 'max_samples': 2048, 'contamination': 0.015, 'max_features': 1.0}`) + `IsotonicRegression` calibrator
- **Random Seed:** `42`
- **Bundle Path:** `models/company_ledger_uk.joblib` (keys: `model`, `calibrator`, `threshold`, `features`)
- **Selected Threshold (Validation F1-optimal):** `0.400000`

## Split & Leakage Controls
- **Chronological Time Split on `entry_date`:** Train `<= 2025-08-26` (7,753 clean unlabeled lines), Validation (2,655 rows), Test `> 2025-12-15` (2,632 rows).
- **Leakage Exclusions:** Dropped all internal UUIDs (`id`, `company_id`, `journal_entry_id`, `account_id`).
- **Past-Only Behavioral Features:** Strictly `entry_date < current_date` per-account and per-module volume/spend averages.

## Features (20)
`amount`, `log_amount`, `is_debit`, `is_credit`, `tax_ratio`, `is_adjusting`, `is_reversal`, `is_weekend`, `day_of_week`, `is_round_thousand`, `is_near_approval_threshold`, `acct_past_tx_count`, `acct_past_mean_amount`, `acct_amount_to_past_mean`, `acct_amount_zscore`, `module_past_tx_count`, `module_past_mean_amount`, `module_amount_to_past_mean`, `account_type`, `source_module`

## Evaluation Metrics (Injected Accounting Anomalies)

| Split | PR-AUC | Precision | Recall | F1 | Threshold |
|---|---|---|---|---|---|
| Validation (calibrated) | 0.757768 | 0.690000 | 0.907895 | 0.784091 | 0.4000 |
| Test (evaluated once) | 0.772416 | 0.724490 | 0.922078 | 0.811429 | 0.4000 |

### Test Confusion Matrix
- TN: 2,528 | FP: 27
- FN: 6 | TP: 71

## Limitations
- Double-entry baseline originates from a simulated single SME general ledger; deployment on different businesses requires re-fitting or calibration on that firm's historical entries.
- Evaluated against synthetic accounting anomalies injected into future time windows because clean SME ledgers do not contain real fraud labels.