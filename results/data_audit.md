# Financial Fraud & Audit Risk Dataset Audit

Read-only audit following `AGENTS.md` and the PRD. No files in `data/` were modified and no models were trained in this step.

## Quick Comparison

| Dataset | Shape | Target | Positive Rate | Time Column | Primary Split Strategy | Key Leakage / Columns to Exclude |
|---|---|---|---|---|---|---|
| **BankSim** | 594,643 x 10 | `fraud` | 1.2108% (7,200) | `step` (0–179) | Time split on `step` | Constant `zipcodeOri`/`zipMerchant`; derived `bsNET`; future entity stats |
| **PaySim** | 6,362,620 x 11 | `isFraud` | 0.1291% (8,213) | `step` (1–743) | Time split on `step` | `isFlaggedFraud`, `oldbalanceOrg`, `newbalanceOrig`, `oldbalanceDest`, `newbalanceDest` |
| **UCI Audit Data** | 776 x 27 | `Risk` | 39.3041% (305) | None | Stratified split + CV | `Audit_Risk` (100% label rule), `Detection_Risk` (constant), composite `Score`/`Inherent_Risk`/`Control_Risk`/`TOTAL` |
| **IEEE-CIS** | 590,540 x 394 (+144,233 x 41 id) | `isFraud` | 3.4990% (20,663) | `TransactionDT` | Time split on `TransactionDT` | `TransactionID`, future-looking group stats |

## BankSim

- **Files:**
  - `data/Bank Simulator/bs140513_032310.csv` (48,986,035 bytes)
  - `data/Bank Simulator/bsNET140513_032310.csv` (32,665,953 bytes, 594,643 rows x 5 cols)
- **Shape:** 594,643 rows x 10 columns
- **Columns:** `['step', 'customer', 'age', 'gender', 'zipcodeOri', 'merchant', 'zipMerchant', 'category', 'amount', 'fraud']`
- **Target:** `fraud (binary: 0 = legitimate, 1 = fraud)`
- **Class Balance:** 0: 587,443 (98.7892%), 1: 7,200 (1.2108%)
- **Missing Values:** 0 missing cells
- **Time Column:** `step` (integer hours/steps from 0 to 179, 180 unique steps)
- **Leakage Risks & Data Notes:**
  - `bsNET140513_032310.csv` has the exact same row count (True: 594,643) with columns `['Source', 'Target', 'Weight', 'typeTrans', 'fraud']` — it is a graph-edge projection of `bs140513_032310.csv`, so never merge or cross-contaminate splits between them.
  - Constant / zero-variance columns: `['zipcodeOri', 'zipMerchant']` (`zipcodeOri` and `zipMerchant` only ever take `'28007'`). Drop them.
  - Exact duplicate rows in `bs140513_032310.csv`: 0.
  - Entity IDs (`customer`, `merchant`) can leak future fraud rates if target-encoded globally across train+val+test; any historical aggregates (`customer` or `merchant` fraud rate, tx count, mean amount) must be computed strictly from past rows (`step < current_step` or expanding shifted window).
  - Top fraud categories: es_leisure (474/499 = 94.99%), es_travel (578/728 = 79.40%), es_sportsandtoys (1982/4002 = 49.53%), es_hotelservices (548/1744 = 31.42%), es_otherservices (228/912 = 25.00%).

## PaySim

- **Files:**
  - `data/Paysim Simulator/PS_20174392719_1491204439457_log.csv` (493,534,783 bytes)
- **Shape:** 6,362,620 rows x 11 columns
- **Columns:** `['step', 'type', 'amount', 'nameOrig', 'oldbalanceOrg', 'newbalanceOrig', 'nameDest', 'oldbalanceDest', 'newbalanceDest', 'isFraud', 'isFlaggedFraud']`
- **Target:** `isFraud (binary: 0 = legitimate, 1 = fraud)`
- **Class Balance:** 0: 6,354,407 (99.8709%), 1: 8,213 (0.1291%)
- **Missing Values:** 0 missing cells
- **Time Column:** `step` (hourly simulation steps from 1 to 743)
- **Leakage Risks & Data Notes:**
  - **Required drops (AGENTS.md):** `isFlaggedFraud` (rule-based post-hoc flag; counts: {0: 6362604, 1: 16}) and the four balance columns (`oldbalanceOrg`, `newbalanceOrig`, `oldbalanceDest`, `newbalanceDest`).
  - **Why balances leak:** In PaySim, fraudulent accounts are drained or left untouched (`oldbalanceDest==0 & newbalanceDest==0` on 4,076/8,213 fraud rows), and `newbalance*` are post-transaction states.
  - **Transaction `type` concentration:** CASH_IN: 0/1,399,284 fraud (0.0000%), CASH_OUT: 4,116/2,237,500 fraud (0.1840%), DEBIT: 0/41,432 fraud (0.0000%), PAYMENT: 0/2,151,495 fraud (0.0000%), TRANSFER: 4,097/532,909 fraud (0.7688%). Fraud occurs **exclusively** in `TRANSFER` and `CASH_OUT`.
  - **Account ID leakage risk:** `nameOrig` and `nameDest` (prefix `C` customer vs `M` merchant) must never be target-encoded across future steps; `nameDest` merchant (`M*`) only appears in `PAYMENT` (zero fraud).

## UCI Audit Data

- **Files:**
  - `data/UCI Audit Data Database/audit_data/audit_risk.csv` (81,197 bytes)
  - `data/UCI Audit Data Database/audit_data/trial.csv` (39,965 bytes, 776 rows x 18 cols)
- **Shape:** 776 rows x 27 columns
- **Columns:** `['Sector_score', 'LOCATION_ID', 'PARA_A', 'Score_A', 'Risk_A', 'PARA_B', 'Score_B', 'Risk_B', 'TOTAL', 'numbers', 'Score_B.1', 'Risk_C', 'Money_Value', 'Score_MV', 'Risk_D', 'District_Loss', 'PROB', 'RiSk_E', 'History', 'Prob', 'Risk_F', 'Score', 'Inherent_Risk', 'CONTROL_RISK', 'Detection_Risk', 'Audit_Risk', 'Risk']`
- **Target:** `Risk (binary: 0 = non-fraudulent/low risk, 1 = audit risk)`
- **Class Balance:** 0: 471 (60.6959%), 1: 305 (39.3041%)
- **Missing Values:** 1 missing cells ({'Money_Value': 1}); non-numeric strings in {'LOCATION_ID': ['LOHARU', 'NUH', 'SAFIDON']}
- **Time Column:** None (no timestamp/step column -> use stratified split per AGENTS.md)
- **Leakage Risks & Data Notes:**
  - **Required drop (AGENTS.md):** `Audit_Risk` (`Audit_Risk >= 1.0` matches `Risk` on **776/776** rows — 100% deterministic label leakage!).
  - **Other severe leakage / composite score columns to inspect carefully:**
  -   - `Detection_Risk` is constant (`[0.5]`).
  -   - `Audit_Risk == Inherent_Risk * CONTROL_RISK * Detection_Risk` holds exactly on **776/776** rows. Keeping `Inherent_Risk` and `CONTROL_RISK` together reconstructs `Audit_Risk` and deterministically recovers `Risk` (`100%` leakage).
  -   - `Score_A`, `Score_B`, `Score_B.1`, `Score_MV`, `Score`, `Risk_A`..`Risk_F`, `RiSk_E`, `TOTAL`, `Inherent_Risk`, and `CONTROL_RISK` are intermediate/composite risk-formula outputs derived from raw audit inputs (`Sector_score`, `LOCATION_ID`, `PARA_A`, `PARA_B`, `numbers`, `Money_Value`, `District_Loss`, `PROB`, `History`, `Prob`).
  -   - Top correlations with `Risk`: `Score` (0.7860), `Score_MV` (0.6884), `Score_B` (0.6358), `Score_A` (0.6197), `CONTROL_RISK` (0.4165), `RiSk_E` (0.4118), `District_Loss` (0.4038), `Risk_A` (0.3851).
  - **Duplicates & secondary file:** `audit_risk.csv` has 13 exact duplicate rows; `trial.csv` (776 rows x 18 cols, target `Risk`) is a related earlier/variant file and must not be merged into `audit_risk.csv`.

## IEEE-CIS Fraud Detection

- **Files:**
  - `data/IEEE-CIS FRAUD DETECTION/train_transaction.csv` (683,351,067 bytes)
  - `data/IEEE-CIS FRAUD DETECTION/train_identity.csv` (26,529,680 bytes)
  - `data/IEEE-CIS FRAUD DETECTION/test_transaction.csv` (613,194,934 bytes, 506,691 unlabeled rows, `TransactionDT` 18,403,224..34,214,345)
  - `data/IEEE-CIS FRAUD DETECTION/test_identity.csv` (25,797,161 bytes, 141,907 rows x 41 cols)
- **Shape:** `train_transaction`: 590,540 rows x 394 cols; `train_identity`: 144,233 rows x 41 cols (144,233 matched `TransactionID`s)
- **Columns:** `['TransactionID', 'isFraud', 'TransactionDT', 'TransactionAmt', 'ProductCD', 'card1', 'card2', 'card3', 'card4', 'card5', 'card6', 'addr1', 'addr2', 'dist1', 'dist2', 'P_emaildomain', 'R_emaildomain', 'C1', 'C2', 'C3', 'C4', 'C5', 'C6', 'C7', 'C8', '... (+369 more columns, mostly V1-V339)']`
- **Target:** `isFraud (binary in `train_transaction.csv`: 0 = legitimate, 1 = fraud; `test_transaction.csv` is unlabeled)`
- **Class Balance:** 0: 569,877 (96.5010%), 1: 20,663 (3.4990%)
- **Missing Values:** `train_transaction`: 95,566,686 missing cells across 374/394 cols (174 cols >50% null); `train_identity`: 2,104,107 missing cells (12 cols >50% null)
- **Time Column:** `TransactionDT` (timedelta seconds from reference epoch: 86,400 to 15,811,131 in train; 18,403,224 to 34,214,345 in unlabeled test)
- **Leakage Risks & Data Notes:**
  - `test_transaction.csv` has **no `isFraud` column** (Kaggle competition test set), so training, validation, and internal test splits must come strictly from `train_transaction.csv` (+ optional left-join on `TransactionID` with `train_identity.csv`) ordered by `TransactionDT`.
  - **`TransactionID` leakage:** `TransactionID` is monotonically ordered with `TransactionDT` and encodes dataset split boundaries; never use `TransactionID` as a model feature.
  - **`D1`–`D15` / future-window leakage:** `D` columns are timedeltas relative to prior events/dates; `D1`–`D15` combined with `card1`–`card6` / `addr1` can form backward UIDs, but computing group aggregations without strict past-only ordering (`TransactionDT` ascending) leaks future labels.
  - **Identity schema mismatch note:** `train_identity` uses `id_01`..`id_38` (underscore) whereas `test_identity` uses `id-01`..`id-38` (hyphen), though `test_*.csv` is unlabeled and not evaluated for supervised metrics.
