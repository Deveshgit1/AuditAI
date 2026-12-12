# Model Card: Chart of Accounts Transaction Categorizer

## Overview
- **Dataset:** Synthetic SMB General Ledger (`results/synthetic_coa_ledger.csv`, 3,800 rows across 10 Chart of Accounts classes)
- **Winning Model:** `SGDLogLoss` (`TF-IDF` + numeric polarity/amount) + `IsotonicRegression` confidence calibrator
- **Random Seed:** `42`
- **Bundle Path:** `models/coa_categorizer.joblib` (keys: `model`, `calibrator`, `threshold`, `features`)
- **Confidence Review Threshold (Validation F1-optimal):** `0.571429`

## Categories (10)
`Bank Fees`, `Payroll`, `Professional Services`, `Rent & Facilities`, `Revenue / Sales`, `Software & Cloud`, `Tax`, `Travel`, `Utilities`, `Vendor Supplies`

## Features (5)
`text_blob`, `is_credit`, `is_debit`, `log_amount`, `is_round_hundred`

## Evaluation Metrics (Macro Average)

| Split | PR-AUC | Precision | Recall | F1 | Threshold |
|---|---|---|---|---|---|
| Validation | 0.989653 | 0.957321 | 0.953750 | 0.954098 | 0.5714 |
| Test (evaluated once) | 0.985931 | 0.945588 | 0.943750 | 0.943428 | 0.5714 |

## Limitations
- Trained on synthetic SMB bookkeeping descriptions because none of the public fraud/audit datasets (`BankSim`, `PaySim`, `UCI Audit`, `IEEE-CIS`) includes Chart of Accounts category labels.
- Real customer ERP/bank descriptions with custom vendor names may require fine-tuning or human review on low-confidence predictions.