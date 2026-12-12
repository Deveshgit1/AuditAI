# Model Card: PaySim Fraud Detection Model

## Overview
- **Dataset:** `data/Paysim Simulator/PS_20174392719_1491204439457_log.csv` (6,362,620 rows, 0.1291% fraud)
- **Winning Model:** `LightGBM` + `IsotonicRegression` calibrator
- **Random Seed:** `42`
- **Bundle Path:** `models/paysim.joblib` (keys: `model`, `calibrator`, `threshold`, `features`)
- **Selected Threshold (Validation F1-optimal):** `0.333333`

## Split & Leakage Controls
- **Time Split on `step` (1–743):** Train `<= 281` (3,820,599 rows), Validation `282..355` (1,293,285 rows), Test `> 355` (1,248,736 rows).
- **Dropped Leakage Columns (AGENTS.md):** `isFlaggedFraud`, `oldbalanceOrg`, `newbalanceOrig`, `oldbalanceDest`, `newbalanceDest`.
- **Past-Only Features:** Strictly `step < current_step` origin/destination/type behavioral stats.

## Features (19)
`amount`, `log_amount`, `step_hour`, `step_day`, `is_transfer_or_cashout`, `dest_is_merchant`, `orig_past_tx_count`, `orig_past_mean_amount`, `orig_amount_to_past_mean`, `orig_steps_since_last`, `dest_past_tx_count`, `dest_past_mean_amount`, `dest_amount_to_past_mean`, `dest_steps_since_last`, `type`, `orig_past_max_amount`, `dest_past_max_amount`, `dest_amount_to_past_max`, `orig_dest_past_tx_count`

## Evaluation Metrics

| Split | PR-AUC | Precision | Recall | F1 | Threshold |
|---|---|---|---|---|---|
| Validation (calibrated) | 0.419397 | 0.742857 | 0.405195 | 0.524370 | 0.3333 |
| Test (evaluated once) | 0.460413 | 0.570929 | 0.422353 | 0.485529 | 0.3333 |

### Test Confusion Matrix
- TN: 1,243,137 | FP: 1,349
- FN: 2,455 | TP: 1,795

## Limitations
- Synthetic mobile money simulator; fraud prevalence shifts across later steps (`0.06%` val vs `0.34%` test), lowering precision when applying a static validation threshold.
- Without the balance columns, PaySim exposes limited transaction attributes (`step`, `type`, `amount`, `nameOrig`, `nameDest`).