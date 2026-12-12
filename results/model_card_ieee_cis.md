# Model Card: IEEE-CIS Fraud Detection (Imbalance Benchmark)

## Overview
- **Dataset:** `data/IEEE-CIS FRAUD DETECTION/train_transaction.csv` + `train_identity.csv` (590,540 rows, 3.4990% fraud)
- **Winning Model:** `XGBoost` + `IsotonicRegression` calibrator
- **Random Seed:** `42`
- **Bundle Path:** `models/ieee_cis.joblib` (keys: `model`, `calibrator`, `threshold`, `features`)
- **Selected Threshold (Validation F1-optimal):** `0.299287`

## Split, Memory & Leakage Controls
- **Time Split on `TransactionDT`:** Train `<= 8,745,782` (354,324 rows), Validation `8,745,783..12,192,853` (118,108 rows), Test `> 12,192,853` (118,108 rows).
- **Memory Reduction:** Downcasted floats to `float32`, integers to `int32`, excluded >65%-missing `V`-columns (retained top 80 `V`-columns), and used `OrdinalEncoder` for categoricals.
- **Leakage Controls:** Dropped `TransactionID`; `test_transaction.csv` (unlabeled Kaggle test set) is not used; past-only card/email features strictly use `TransactionDT < current`.

## Features (181)
`TransactionAmt`, `ProductCD`, `card1`, `card2`, `card3`, `card4`, `card5`, `card6`, `addr1`, `addr2`, `dist1`, `dist2`, `P_emaildomain`, `R_emaildomain`, `C1`, `C2`, `C3`, `C4`, `C5`, `C6`, `C7`, `C8`, `C9`, `C10`, `C11`, `C12`, `C13`, `C14`, `D1`, `D2`, `D3`, `D4`, `D5`, `D6`, `D7`, ... (+146 more)

## Evaluation Metrics

| Split | PR-AUC | Precision | Recall | F1 | Threshold |
|---|---|---|---|---|---|
| Validation (calibrated) | 0.595541 | 0.664454 | 0.520928 | 0.584002 | 0.2993 |
| Test (evaluated once) | 0.474382 | 0.594288 | 0.424951 | 0.495552 | 0.2993 |

### Test Confusion Matrix
- TN: 112,865 | FP: 1,179
- FN: 2,337 | TP: 1,727

## Limitations
- E-commerce card-not-present benchmark dataset; not small-business bookkeeping or ERP invoices.
- Many `V`-columns have high missingness and anonymized meanings.