"""Training pipeline for US & UK SME Double-Entry Company General Ledgers (`AGENTS.md` compliant).

Trains a separate unlabeled IsolationForest + IsotonicRegression anomaly detection
model for each company ledger dataset (`company_ledger_us` and `company_ledger_uk`):
- Never merges datasets across companies/regions.
- Strictly chronological split by `entry_date` (60% train / 20% val / 20% test).
- Strictly past-only (`entry_date < current_date`) account and module behavioral stats.
- Drops UUIDs and non-behavioral identifiers to avoid memorization/leakage.
- Tunes on validation only, calibrates anomaly score with IsotonicRegression on validation,
  selects threshold on validation, and evaluates held-out test ONCE.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import average_precision_score, confusion_matrix
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.train_banksim import (
    MODELS_DIR,
    RANDOM_SEED,
    RESULTS_DIR,
    compute_metrics,
    log_experiment,
    select_best_f1_threshold,
)

EXTERNAL_DIR = ROOT / "external_data"

NUMERIC_FEATURES = [
    "amount",
    "log_amount",
    "is_debit",
    "is_credit",
    "tax_ratio",
    "is_adjusting",
    "is_reversal",
    "is_weekend",
    "day_of_week",
    "is_round_thousand",
    "is_near_approval_threshold",
    "acct_past_tx_count",
    "acct_past_mean_amount",
    "acct_amount_to_past_mean",
    "acct_amount_zscore",
    "module_past_tx_count",
    "module_past_mean_amount",
    "module_amount_to_past_mean",
]
CATEGORICAL_FEATURES = ["account_type", "source_module"]
ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def load_company_ledger(ledger_dir: Path) -> pd.DataFrame:
    """Load double-entry journal lines joined to Chart of Accounts and Journal Entry headers."""
    coa = pd.read_csv(ledger_dir / "chart_of_accounts.csv")
    je = pd.read_csv(ledger_dir / "journal_entries.csv")
    jel = pd.read_csv(ledger_dir / "journal_entry_lines.csv")

    merged = (
        jel.merge(
            coa[["id", "code", "name", "account_type", "sub_type"]].rename(
                columns={"id": "_coa_id", "name": "account_name"}
            ),
            left_on="account_id",
            right_on="_coa_id",
            how="left",
        )
        .merge(
            je[["id", "entry_date", "source_module", "is_adjusting", "is_reversal", "posted"]].rename(
                columns={"id": "_je_id"}
            ),
            left_on="journal_entry_id",
            right_on="_je_id",
            how="left",
        )
        .drop(columns=["_coa_id", "_je_id", "id", "journal_entry_id", "account_id"], errors="ignore")
    )
    merged["entry_date"] = pd.to_datetime(merged["entry_date"], errors="coerce")
    merged = merged.dropna(subset=["entry_date"]).sort_values("entry_date", kind="mergesort").reset_index(drop=True)
    return merged


def _past_date_stats(df: pd.DataFrame, group_col: str, prefix: str) -> pd.DataFrame:
    """Strictly causal (entry_date < current_date) entity count, mean, and std of amount."""
    agg = (
        df.assign(_amt_sq=df["amount"] ** 2)
        .groupby([group_col, "entry_date"], sort=True, as_index=False)
        .agg(_cnt=("amount", "count"), _sum=("amount", "sum"), _sq=("_amt_sq", "sum"))
        .sort_values([group_col, "entry_date"], kind="mergesort")
        .reset_index(drop=True)
    )
    grp = agg.groupby(group_col, sort=False)
    past_cnt = (grp["_cnt"].cumsum() - agg["_cnt"]).astype(np.int32)
    past_sum = (grp["_sum"].cumsum() - agg["_sum"]).astype(np.float64)
    past_sq = (grp["_sq"].cumsum() - agg["_sq"]).astype(np.float64)

    past_mean = np.where(past_cnt > 0, past_sum / np.maximum(past_cnt, 1), 0.0)
    past_var = np.where(
        past_cnt > 1,
        np.maximum(0.0, (past_sq / np.maximum(past_cnt, 1)) - (past_mean ** 2)),
        0.0,
    )
    agg[f"{prefix}_past_tx_count"] = past_cnt
    agg[f"{prefix}_past_mean_amount"] = past_mean.astype(np.float32)
    agg[f"{prefix}_past_std_amount"] = np.sqrt(past_var).astype(np.float32)
    return agg[[group_col, "entry_date", f"{prefix}_past_tx_count", f"{prefix}_past_mean_amount", f"{prefix}_past_std_amount"]]


def build_company_ledger_features(df: pd.DataFrame) -> pd.DataFrame:
    """Build strictly past-only double-entry behavioral features for any company general ledger."""
    work = df.copy()
    work["entry_date"] = pd.to_datetime(work["entry_date"], errors="coerce").fillna(pd.Timestamp("2024-01-01"))
    work = work.sort_values("entry_date", kind="mergesort").reset_index(drop=True)

    debit = pd.to_numeric(work.get("debit", 0.0), errors="coerce").fillna(0.0).abs()
    credit = pd.to_numeric(work.get("credit", 0.0), errors="coerce").fillna(0.0).abs()
    if "amount" in work.columns and (debit.eq(0).all() and credit.eq(0).all()):
        amount = pd.to_numeric(work["amount"], errors="coerce").fillna(0.0).abs()
        work["is_debit"] = 1
        work["is_credit"] = 0
    else:
        amount = np.maximum(debit, credit)
        work["is_debit"] = (debit > 0).astype(int)
        work["is_credit"] = ((credit > 0) & (debit == 0)).astype(int)

    work["amount"] = amount.astype(float)
    work["log_amount"] = np.log1p(np.clip(work["amount"], 0.0, None))
    tax_amt = pd.to_numeric(work.get("tax_amount", 0.0), errors="coerce").fillna(0.0).abs()
    work["tax_ratio"] = np.where(work["amount"] > 0, tax_amt / work["amount"], 0.0)
    work["is_adjusting"] = work.get("is_adjusting", False).fillna(False).astype(int)
    work["is_reversal"] = work.get("is_reversal", False).fillna(False).astype(int)
    dow = work["entry_date"].dt.day_of_week
    work["day_of_week"] = dow.astype(int)
    work["is_weekend"] = (dow >= 5).astype(int)
    work["is_round_thousand"] = ((work["amount"] >= 1000.0) & ((work["amount"].round(2) % 1000.0) == 0.0)).astype(int)
    work["is_near_approval_threshold"] = (
        ((work["amount"] >= 4500.0) & (work["amount"] < 5000.0))
        | ((work["amount"] >= 9000.0) & (work["amount"] < 10000.0))
    ).astype(int)

    work["account_name"] = work.get("account_name", "General Account").astype("string").fillna("General Account").astype(str)
    work["account_type"] = work.get("account_type", "expense").astype("string").fillna("expense").astype(str)
    work["source_module"] = work.get("source_module", "manual").astype("string").fillna("manual").astype(str)

    acct_stats = _past_date_stats(work, "account_name", "acct")
    mod_stats = _past_date_stats(work, "source_module", "module")
    work = work.merge(acct_stats, on=["account_name", "entry_date"], how="left")
    work = work.merge(mod_stats, on=["source_module", "entry_date"], how="left")

    work["acct_amount_to_past_mean"] = np.where(
        work["acct_past_mean_amount"] > 0,
        work["amount"] / work["acct_past_mean_amount"],
        1.0,
    )
    work["acct_amount_zscore"] = np.where(
        work["acct_past_tx_count"] > 0,
        (work["amount"] - work["acct_past_mean_amount"]) / (work["acct_past_std_amount"] + 1.0),
        0.0,
    )
    work["module_amount_to_past_mean"] = np.where(
        work["module_past_mean_amount"] > 0,
        work["amount"] / work["module_past_mean_amount"],
        1.0,
    )
    return work


def _inject_accounting_anomalies(df_raw: pd.DataFrame, seed: int, rate: float = 0.025) -> pd.DataFrame:
    """Inject realistic accounting anomalies into val/test windows ONLY (never training)."""
    rng = np.random.default_rng(seed)
    clean = df_raw.copy()
    clean["is_anomaly"] = 0

    n_inject = max(25, int(len(clean) * rate))
    chosen_idx = rng.choice(clean.index.to_numpy(), size=min(n_inject, len(clean)), replace=False)
    anomalies = []
    accts = clean["account_name"].dropna().unique().tolist() or ["Miscellaneous Expense"]

    for i, idx in enumerate(chosen_idx):
        row = clean.loc[idx].copy()
        mode = i % 4
        if mode == 0:
            # Extreme vendor/account spend spike (8x - 16x)
            mult = float(rng.uniform(8.0, 16.0))
            row["debit"] = round(max(float(row.get("debit", 0.0)), 2500.0) * mult, 2)
            row["credit"] = 0.0
        elif mode == 1:
            # Split payment just below $10k approval threshold on weekend manual entry
            row["debit"] = round(float(rng.uniform(9650.0, 9980.0)), 2)
            row["credit"] = 0.0
            row["is_adjusting"] = True
            # Move date to nearest Saturday
            dt = pd.Timestamp(row["entry_date"])
            row["entry_date"] = dt + pd.Timedelta(days=(5 - dt.day_of_week) % 7)
        elif mode == 2:
            # Exact round-dollar suspicious manual adjustment + reversal flag
            row["debit"] = float(rng.choice([15000.0, 25000.0, 45000.0, 75000.0]))
            row["credit"] = 0.0
            row["is_adjusting"] = True
            row["is_reversal"] = True
            row["source_module"] = "manual"
        else:
            # Unusual high-value entry into rare/miscellaneous account
            row["account_name"] = "Miscellaneous Expense" if "Miscellaneous Expense" in accts else accts[-1]
            row["account_type"] = "expense"
            row["debit"] = round(float(rng.uniform(12000.0, 55000.0)), 2)
            row["credit"] = 0.0
            row["tax_amount"] = 0.0
        row["is_anomaly"] = 1
        anomalies.append(row)

    combined = pd.concat([clean, pd.DataFrame(anomalies)], ignore_index=True)
    return combined.sort_values("entry_date", kind="mergesort").reset_index(drop=True)


def build_preprocessor(scale_numeric: bool = True) -> ColumnTransformer:
    num_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))
    return ColumnTransformer(
        transformers=[
            ("num", Pipeline(num_steps), NUMERIC_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL_FEATURES),
        ]
    )


def train_single_company_ledger(dataset_name: str, folder_name: str, label_title: str) -> None:
    raw_df = load_company_ledger(EXTERNAL_DIR / folder_name)
    q60 = raw_df["entry_date"].quantile(0.60)
    q80 = raw_df["entry_date"].quantile(0.80)

    train_raw = raw_df[raw_df["entry_date"] <= q60].copy()
    val_raw = raw_df[(raw_df["entry_date"] > q60) & (raw_df["entry_date"] <= q80)].copy()
    test_raw = raw_df[raw_df["entry_date"] > q80].copy()

    # Unlabeled fit on clean train rows; inject accounting anomalies into val & test windows independently
    train_raw["is_anomaly"] = 0
    val_eval_raw = _inject_accounting_anomalies(val_raw, seed=RANDOM_SEED + 10, rate=0.03)
    test_eval_raw = _inject_accounting_anomalies(test_raw, seed=RANDOM_SEED + 20, rate=0.03)

    # Concatenate ONLY after splitting conceptually so past-only stats use strict historical context per split
    full_eval = pd.concat([train_raw, val_eval_raw, test_eval_raw], ignore_index=True)
    featured = build_company_ledger_features(full_eval)

    n_tr = len(train_raw)
    n_va = len(val_eval_raw)
    train_df = featured.iloc[:n_tr]
    val_df = featured.iloc[n_tr : n_tr + n_va]
    test_df = featured.iloc[n_tr + n_va :]

    y_val = val_df["is_anomaly"].to_numpy()
    y_test = test_df["is_anomaly"].to_numpy()

    print(f"\n=== [{dataset_name}] {label_title} ({len(raw_df):,} clean journal lines) ===")
    print(f"Time Split -> Train (unlabeled): {len(train_df):,} | Val: {len(val_df):,} ({int(y_val.sum())} anomalies) | Test: {len(test_df):,} ({int(y_test.sum())} anomalies)")

    # Step 4/5: Compare IsolationForest configurations on validation PR-AUC
    grid = [
        {"n_estimators": 150, "max_samples": 512, "contamination": 0.02, "max_features": 0.8},
        {"n_estimators": 200, "max_samples": 1024, "contamination": 0.02, "max_features": 0.8},
        {"n_estimators": 250, "max_samples": 1024, "contamination": 0.03, "max_features": 0.7},
        {"n_estimators": 250, "max_samples": 2048, "contamination": 0.015, "max_features": 1.0},
    ]

    best_cfg = None
    best_pipe = None
    best_val_pr = -1.0
    for cfg in grid:
        pipe = Pipeline(
            [
                ("preprocess", build_preprocessor(scale_numeric=True)),
                ("iforest", IsolationForest(**cfg, random_state=RANDOM_SEED, n_jobs=-1)),
            ]
        )
        pipe.fit(train_df[ALL_FEATURES])
        val_raw_scores = -pipe.decision_function(val_df[ALL_FEATURES])
        val_pr = float(average_precision_score(y_val, val_raw_scores))
        print(f"  IForest cfg={cfg} -> Val raw PR-AUC={val_pr:.6f}")
        if val_pr > best_val_pr:
            best_val_pr = val_pr
            best_cfg = cfg
            best_pipe = pipe

    assert best_pipe is not None and best_cfg is not None

    # Step 7: Calibrate anomaly scores with IsotonicRegression on validation, select F1 threshold, test ONCE
    val_scores = -best_pipe.decision_function(val_df[ALL_FEATURES])
    calibrator = IsotonicRegression(out_of_bounds="clip")
    calibrator.fit(val_scores, y_val)
    val_probs = calibrator.predict(val_scores)
    threshold = select_best_f1_threshold(y_val, val_probs)
    val_metrics = compute_metrics(y_val, val_probs, threshold)

    test_scores = -best_pipe.decision_function(test_df[ALL_FEATURES])
    test_probs = calibrator.predict(test_scores)
    test_metrics = compute_metrics(y_test, test_probs, threshold)
    test_cm = confusion_matrix(y_test, (test_probs >= threshold).astype(int))

    log_experiment(dataset_name, "step8_iforest_val", "IsolationForest+Isotonic", "validation", val_metrics, threshold, f"unlabeled fit on {label_title}; cfg={best_cfg}")
    log_experiment(dataset_name, "step8_iforest_test", "IsolationForest+Isotonic", "test", test_metrics, threshold, f"evaluated test once; cfg={best_cfg}")

    bundle_path = MODELS_DIR / f"{dataset_name}.joblib"
    joblib.dump(
        {
            "model": best_pipe,
            "calibrator": calibrator,
            "threshold": float(threshold),
            "features": list(ALL_FEATURES),
        },
        bundle_path,
    )

    card_path = RESULTS_DIR / f"model_card_{dataset_name}.md"
    card_path.write_text(
        "\n".join(
            [
                f"# Model Card: {label_title} Anomaly Detector",
                "",
                "## Overview",
                f"- **Dataset:** `external_data/{folder_name}/` ({len(raw_df):,} chronological double-entry journal lines)",
                f"- **Model:** `IsolationForest` (`{best_cfg}`) + `IsotonicRegression` calibrator",
                f"- **Random Seed:** `{RANDOM_SEED}`",
                f"- **Bundle Path:** `models/{dataset_name}.joblib` (keys: `model`, `calibrator`, `threshold`, `features`)",
                f"- **Selected Threshold (Validation F1-optimal):** `{threshold:.6f}`",
                "",
                "## Split & Leakage Controls",
                f"- **Chronological Time Split on `entry_date`:** Train `<= {q60.date()}` ({len(train_df):,} clean unlabeled lines), Validation ({len(val_df):,} rows), Test `> {q80.date()}` ({len(test_df):,} rows).",
                "- **Leakage Exclusions:** Dropped all internal UUIDs (`id`, `company_id`, `journal_entry_id`, `account_id`).",
                "- **Past-Only Behavioral Features:** Strictly `entry_date < current_date` per-account and per-module volume/spend averages.",
                "",
                f"## Features ({len(ALL_FEATURES)})",
                ", ".join(f"`{f}`" for f in ALL_FEATURES),
                "",
                "## Evaluation Metrics (Injected Accounting Anomalies)",
                "",
                "| Split | PR-AUC | Precision | Recall | F1 | Threshold |",
                "|---|---|---|---|---|---|",
                f"| Validation (calibrated) | {val_metrics['pr_auc']:.6f} | {val_metrics['precision']:.6f} | {val_metrics['recall']:.6f} | {val_metrics['f1']:.6f} | {threshold:.4f} |",
                f"| Test (evaluated once) | {test_metrics['pr_auc']:.6f} | {test_metrics['precision']:.6f} | {test_metrics['recall']:.6f} | {test_metrics['f1']:.6f} | {threshold:.4f} |",
                "",
                "### Test Confusion Matrix",
                f"- TN: {int(test_cm[0, 0]):,} | FP: {int(test_cm[0, 1]):,}",
                f"- FN: {int(test_cm[1, 0]):,} | TP: {int(test_cm[1, 1]):,}",
                "",
                "## Limitations",
                "- Double-entry baseline originates from a simulated single SME general ledger; deployment on different businesses requires re-fitting or calibration on that firm's historical entries.",
                "- Evaluated against synthetic accounting anomalies injected into future time windows because clean SME ledgers do not contain real fraud labels.",
            ]
        ),
        encoding="utf-8",
    )

    print(f"  [Final {dataset_name}] threshold={threshold:.6f}")
    print(f"    Val  -> PR-AUC={val_metrics['pr_auc']:.6f}, P={val_metrics['precision']:.6f}, R={val_metrics['recall']:.6f}, F1={val_metrics['f1']:.6f}")
    print(f"    Test -> PR-AUC={test_metrics['pr_auc']:.6f}, P={test_metrics['precision']:.6f}, R={test_metrics['recall']:.6f}, F1={test_metrics['f1']:.6f}")
    print(f"    Test CM: TN={test_cm[0,0]:,} FP={test_cm[0,1]:,} FN={test_cm[1,0]:,} TP={test_cm[1,1]:,}")
    print(f"  Saved {bundle_path.relative_to(ROOT)} and {card_path.relative_to(ROOT)}")


if __name__ == "__main__":
    train_single_company_ledger("company_ledger_us", "company_ledger_us", "US SME Double-Entry General Ledger")
    train_single_company_ledger("company_ledger_uk", "company_ledger_uk", "UK SME Double-Entry General Ledger")
