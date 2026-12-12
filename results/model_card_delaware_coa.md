# Model Card: Delaware Checkbook Real-Vendor CoA Classifier

## Overview
- **Dataset:** `external_data/delaware_checkbook/delaware_fy25_60k.csv` (39,630 real vendor disbursement rows mapped into 6 Chart of Accounts categories)
- **Winning Model:** `LogisticRegression` (`TF-IDF` + numeric features) + `IsotonicRegression` confidence calibrator
- **Random Seed:** `42`
- **Bundle Path:** `models/delaware_coa.joblib` (keys: `model`, `calibrator`, `threshold`, `features`)
- **Confidence Threshold (Validation F1-optimal):** `0.495192`

## Split & Leakage Controls
- **Chronological Time Split on `check_date`:** Train `<= 2024-07-12` (25,249), Val `.. 2024-07-18` (7,222), Test `> 2024-07-18` (7,159).
- **Excluded Leakage Columns:** `check_number`, `fiscal_year`, `fiscal_period`, raw `category`.

## Categories (6)
`Payroll & Benefits`, `Professional Services`, `Rent & Facilities`, `Travel`, `Utilities`, `Vendor Supplies`

## Evaluation Metrics (Macro Average)

| Split | PR-AUC | Precision | Recall | F1 | Threshold |
|---|---|---|---|---|---|
| Validation | 0.799385 | 0.727580 | 0.684572 | 0.697009 | 0.4952 |
| Test (evaluated once) | 0.746673 | 0.706449 | 0.665759 | 0.668574 | 0.4952 |

## Limitations
- Real public sector disbursement checkbook (State of Delaware FY25); includes public-sector vendor patterns (utilities, supplies, payroll benefits, facilities, travel, professional services) rather than private B2B SaaS revenue.