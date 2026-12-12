# Model Training Flow (Antigravity)

Follow the steps in order. Paste one prompt at a time, review the result, and only then continue.

## Step 0: Setup

1. Install the libraries:

```powershell
pip install pandas numpy scikit-learn xgboost lightgbm catboost optuna joblib
```

2. Keep `data/` out of Git.

## Step 1: Create `AGENTS.md` in the project root

If Antigravity does not pick it up, add the same text as a workspace rule.

```text
Goal: fraud and audit risk models for the platform in the PRD.
- Train a separate model per dataset. Never merge datasets.
- Never use leakage columns: UCI Audit_Risk; PaySim isFlaggedFraud and the four balance columns.
- Check every dataset for other leakage and report it.
- Features may use past rows only.
- Split by time where a time column exists, otherwise stratified.
- Select and tune on validation only. Evaluate test once, at the end.
- Metrics: PR-AUC, precision, recall, F1. Not accuracy.
- Fixed random seed. Log every experiment to results/experiments.csv.
- Save each model as models/<dataset>.joblib: a dict with keys model, calibrator, threshold, features. The calibrator is an IsotonicRegression applied to predicted probabilities.
- Write results/model_card_<dataset>.md for each model.
- Never modify files in data/. Never invent results.
- Stop after each stage and wait for my approval.
```

## Step 2: Audit the data

```text
Read AGENTS.md and the PRD. Find the four datasets in this folder. For each, report shape, target, class balance, missing values, time column and leakage risks. Write results/data_audit.md. Do not train yet.
```

**Check:** you can name the target and the leakage risks of each dataset.

## Step 3: Baseline on BankSim

```text
For BankSim, write src/train_banksim.py with past-only features, a time split, and a Logistic Regression baseline. Log validation metrics.
```

**Check:** the target column is not among the features. Write down the baseline PR-AUC.

## Step 4: Compare models

```text
On the same split and features, compare XGBoost, LightGBM, CatBoost and Random Forest. Use early stopping where supported. Show one validation table.
```

**Check:** the numbers in the table appear in the script output.

## Step 5: Improve

```text
Tune the best two with Optuna, 50 trials, maximizing validation PR-AUC. Propose new features and keep only those that improve it.
```

**Check:** you can explain each new feature in your own words.

## Step 6: Challenge the result

```text
Act as a skeptical reviewer. Look for leakage, split errors and overfitting. Remove each top feature in turn and report the change. Do not use the test set.
```

**Check:** a PR-AUC near 1.0 is treated as suspected leakage and investigated.

## Step 7: Finalize

```text
Calibrate the winner, choose the threshold on validation, evaluate test once, and save the model bundle and model card as described in AGENTS.md.
```

**Check:** you can explain precision and recall for the fraud class. Do not tune after seeing test results.

## Step 8: Isolation Forest for unlabeled ledgers

```text
Add Isolation Forest for unlabeled ledgers in src/train_iforest.py. Use BankSim, past-only features that a ledger can also provide, and the same time split. Fit on training rows without using labels. Use validation labels only to compare settings and pick a threshold. Evaluate test once. Report PR-AUC, precision and recall. Save to models/iforest.joblib and write results/model_card_iforest.md.
```

**Check:** expect a lower score than the supervised model, because it learns without fraud labels.

## Step 9: Repeat for the other datasets

Run steps 3 to 7 again for each dataset, in this order. Replace "BankSim" in the prompts with the dataset name.

| Order | Dataset | Add to the prompt |
|---|---|---|
| 1 | PaySim | `Drop isFlaggedFraud and the four balance columns.` |
| 2 | UCI Audit | `Drop Audit_Risk. The dataset is small, so use stratified cross-validation inside the training data and keep tuning light.` |
| 3 | IEEE-CIS | `The data is large. Reduce memory use. Treat this as an imbalance benchmark.` |

If time is short, finish BankSim and Isolation Forest properly before starting these.

## Step 10: Test the saved models

```text
Write src/test_model.py. Load each saved .joblib in a fresh process and reuse the training feature code.
1. Score the test split and confirm the metrics match the model card.
2. Print a confusion matrix, precision, recall and PR-AUC.
3. For BankSim, score a small CSV of hand-made transactions with history: normal, very large amount, new merchant, unusual category. Show risk score 0-100 and the top reasons where the model supports them.
4. Build a synthetic ledger with injected anomalies and report how many Isolation Forest catches and how many false alarms it raises.
Do not retrain or change thresholds.
```

```powershell
python src/test_model.py
```

## What you should have at the end

- `results/data_audit.md`
- `results/experiments.csv`
- `results/model_card_<dataset>.md` for each model
- `models/<dataset>.joblib` for each model, including `models/iforest.joblib`
- `src/train_*.py` and `src/test_model.py`

## Limits to state honestly

- None of these datasets is a small-business general ledger. A good test score does not show the model works on real company books.
- Transaction categorization, audit rules (duplicates, split payments, Benford, timing), the web app and the RAG assistant are not part of this training flow.
