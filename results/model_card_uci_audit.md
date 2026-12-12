# Model Card: UCI Audit Risk Model

## Overview
- **Dataset:** `data/UCI Audit Data Database/audit_data/audit_risk.csv` (776 rows, 39.3041% positive `Risk`)
- **Winning Model:** `CatBoost` + `IsotonicRegression` calibrator
- **Random Seed:** `42`
- **Bundle Path:** `models/uci_audit.joblib` (keys: `model`, `calibrator`, `threshold`, `features`)
- **Selected Threshold (OOF Validation F1-optimal):** `0.954545`

## Split & Leakage Controls
- **Stratified Split (80/20):** 620 train rows (evaluated via 5-fold StratifiedKFold CV) / 156 held-out test rows.
- **Dropped Leakage Columns:** `Audit_Risk` (required by `AGENTS.md`), constant `Detection_Risk`, and composite formula outputs (`Inherent_Risk`, `CONTROL_RISK`, `Score*`, `Risk_*`, `TOTAL`) because `Audit_Risk = Inherent_Risk * CONTROL_RISK * Detection_Risk` deterministically reproduces `Risk` on 776/776 rows.
- **Leakage Check Proof:** Including composite formula columns inflated 5-fold CV PR-AUC to `0.999884`; restricting to raw audit discrepancy inputs yields honest generalization.

## Features (11)
`Sector_score`, `LOCATION_ID_num`, `PARA_A`, `PARA_B`, `numbers`, `Money_Value`, `District_Loss`, `PROB`, `History`, `LOCATION_ID_str`, `para_sum`

## Evaluation Metrics

| Split | PR-AUC | Precision | Recall | F1 | Threshold |
|---|---|---|---|---|---|
| 5-Fold OOF Validation (calibrated) | 0.998411 | 0.995868 | 0.987705 | 0.991770 | 0.9545 |
| Stratified Test (evaluated once) | 0.997457 | 0.983607 | 0.983607 | 0.983607 | 0.9545 |

### Test Confusion Matrix
- TN: 94 | FP: 1
- FN: 1 | TP: 60

## Limitations
- Small sample size (776 total firms, 156 held-out test rows) from Indian audit engagements (`LOCATION_ID`, `Sector_score`); does not represent US SMB general ledgers.