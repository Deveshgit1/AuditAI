# Model Card: BankSim Fraud Risk Model

## Overview
- **Dataset:** `data/Bank Simulator/bs140513_032310.csv` (594,643 rows, 1.2108% fraud)
- **Winning Model:** `CatBoost` + `IsotonicRegression` calibrator
- **Random Seed:** `42`
- **Bundle Path:** `models/banksim.joblib` (keys: `model`, `calibrator`, `threshold`, `features`)
- **Selected Threshold (Validation F1-optimal):** `0.473684`

## Split & Leakage Controls
- **Time Split on `step` (0–179):** Train `step <= 107` (332,592 rows), Validation `108..143` (128,820 rows), Test `> 143` (133,231 rows).
- **Dropped Columns:** Constant `zipcodeOri`, `zipMerchant`; target `fraud` excluded from features; `bsNET140513_032310.csv` not merged.
- **Past-Only Features:** All customer, merchant, pair, and category aggregates use strictly `step < current_step`.

## Features (17)
`amount`, `log_amount`, `age_num`, `step_hour`, `cust_past_tx_count`, `cust_past_mean_amount`, `cust_amount_to_past_mean`, `cust_steps_since_last`, `merch_past_tx_count`, `merch_past_mean_amount`, `merch_amount_to_past_mean`, `cust_merch_past_tx_count`, `is_new_merchant_for_cust`, `gender`, `category`, `merch_past_std_amount`, `merch_amount_zscore`

## Evaluation Metrics

| Split | PR-AUC | Precision | Recall | F1 | Threshold |
|---|---|---|---|---|---|
| Validation (calibrated) | 0.938723 | 0.932700 | 0.818056 | 0.871624 | 0.4737 |
| Test (evaluated once) | 0.932433 | 0.931285 | 0.800000 | 0.860665 | 0.4737 |

### Test Confusion Matrix
- TN: 131,706 | FP: 85
- FN: 288 | TP: 1,152

## Limitations
- Synthetic payment simulator data; does not represent small-business general ledgers or accounting ERP entries.
- Threshold and calibrator were fit on validation steps `108..143`; concept drift on real-world merchants requires re-calibration.