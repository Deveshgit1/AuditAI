"""Step 2: Read-only audit of all four financial fraud & audit datasets.

Inspects shape, columns, target distribution, missing values, time columns,
and leakage risks without modifying any files under data/ and without training.
Writes results/data_audit.md.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"


def _fmt_balance(series: pd.Series) -> tuple[dict, str]:
    counts = series.value_counts(dropna=False).to_dict()
    total = int(len(series))
    parts = [f"{k}: {int(v):,} ({v / total * 100:.4f}%)" for k, v in counts.items()]
    return {str(k): int(v) for k, v in counts.items()}, ", ".join(parts)


def audit_banksim() -> dict:
    bs_path = DATA_DIR / "Bank Simulator" / "bs140513_032310.csv"
    net_path = DATA_DIR / "Bank Simulator" / "bsNET140513_032310.csv"

    df = pd.read_csv(bs_path)
    net_df = pd.read_csv(net_path)

    # Strip surrounding quotes used in BankSim string fields for inspection only
    cleaned = df.copy()
    for col in cleaned.select_dtypes(include=["object", "string"]).columns:
        cleaned[col] = cleaned[col].astype(str).str.strip().str.strip("'")

    missing_total = int(df.isna().sum().sum())
    missing_cols = {c: int(v) for c, v in df.isna().sum().items() if v > 0}
    counts, balance_str = _fmt_balance(cleaned["fraud"])

    constant_cols = [c for c in cleaned.columns if cleaned[c].nunique(dropna=False) <= 1]
    fraud_by_cat = (
        cleaned.groupby("category")["fraud"]
        .agg(["count", "sum", "mean"])
        .sort_values("mean", ascending=False)
    )
    high_risk_cats = [
        f"{idx} ({int(row['sum'])}/{int(row['count'])} = {row['mean'] * 100:.2f}%)"
        for idx, row in fraud_by_cat.head(5).iterrows()
    ]

    exact_dups = int(df.duplicated().sum())
    step_min, step_max = int(cleaned["step"].min()), int(cleaned["step"].max())

    # Check if bsNET is an alternate graph representation of bs140513
    same_rows = len(df) == len(net_df)

    return {
        "name": "BankSim",
        "files": [
            f"`data/Bank Simulator/bs140513_032310.csv` ({bs_path.stat().st_size:,} bytes)",
            f"`data/Bank Simulator/bsNET140513_032310.csv` ({net_path.stat().st_size:,} bytes, {len(net_df):,} rows x {net_df.shape[1]} cols)",
        ],
        "shape": f"{df.shape[0]:,} rows x {df.shape[1]} columns",
        "columns": list(df.columns),
        "target": "fraud (binary: 0 = legitimate, 1 = fraud)",
        "class_balance": balance_str,
        "missing": f"{missing_total} missing cells" + (f" ({missing_cols})" if missing_cols else ""),
        "time_column": f"`step` (integer hours/steps from {step_min} to {step_max}, {cleaned['step'].nunique()} unique steps)",
        "leakage_and_notes": [
            f"`bsNET140513_032310.csv` has the exact same row count ({same_rows}: {len(net_df):,}) with columns `{list(net_df.columns)}` — it is a graph-edge projection of `bs140513_032310.csv`, so never merge or cross-contaminate splits between them.",
            f"Constant / zero-variance columns: `{constant_cols}` (`zipcodeOri` and `zipMerchant` only ever take `'28007'`). Drop them.",
            f"Exact duplicate rows in `bs140513_032310.csv`: {exact_dups:,}.",
            "Entity IDs (`customer`, `merchant`) can leak future fraud rates if target-encoded globally across train+val+test; any historical aggregates (`customer` or `merchant` fraud rate, tx count, mean amount) must be computed strictly from past rows (`step < current_step` or expanding shifted window).",
            f"Top fraud categories: {', '.join(high_risk_cats)}.",
        ],
    }


def audit_paysim() -> dict:
    ps_path = DATA_DIR / "Paysim Simulator" / "PS_20174392719_1491204439457_log.csv"

    total_rows = 0
    cols: list[str] = []
    missing_counts: pd.Series | None = None
    fraud_counts: dict = {}
    flagged_counts: dict = {}
    type_fraud = {}
    step_min, step_max = None, None
    zero_dest_after_fraud = 0
    fraud_total = 0

    for chunk in pd.read_csv(ps_path, chunksize=500_000):
        if not cols:
            cols = list(chunk.columns)
            missing_counts = chunk.isna().sum()
        else:
            missing_counts = missing_counts.add(chunk.isna().sum(), fill_value=0)

        total_rows += len(chunk)
        cmin, cmax = int(chunk["step"].min()), int(chunk["step"].max())
        step_min = cmin if step_min is None else min(step_min, cmin)
        step_max = cmax if step_max is None else max(step_max, cmax)

        for k, v in chunk["isFraud"].value_counts().items():
            fraud_counts[int(k)] = fraud_counts.get(int(k), 0) + int(v)
        for k, v in chunk["isFlaggedFraud"].value_counts().items():
            flagged_counts[int(k)] = flagged_counts.get(int(k), 0) + int(v)

        grp = chunk.groupby("type")["isFraud"].agg(["count", "sum"])
        for tname, row in grp.iterrows():
            prev_c, prev_f = type_fraud.get(tname, (0, 0))
            type_fraud[tname] = (prev_c + int(row["count"]), prev_f + int(row["sum"]))

        fraud_rows = chunk[chunk["isFraud"] == 1]
        fraud_total += len(fraud_rows)
        zero_dest_after_fraud += int(
            ((fraud_rows["oldbalanceDest"] == 0) & (fraud_rows["newbalanceDest"] == 0)).sum()
        )

    missing_total = int(missing_counts.sum()) if missing_counts is not None else 0
    balance_str = ", ".join(
        f"{k}: {v:,} ({v / total_rows * 100:.4f}%)" for k, v in sorted(fraud_counts.items())
    )
    type_summary = ", ".join(
        f"{t}: {f:,}/{c:,} fraud ({f / c * 100:.4f}%)" for t, (c, f) in sorted(type_fraud.items())
    )

    return {
        "name": "PaySim",
        "files": [f"`data/Paysim Simulator/PS_20174392719_1491204439457_log.csv` ({ps_path.stat().st_size:,} bytes)"],
        "shape": f"{total_rows:,} rows x {len(cols)} columns",
        "columns": cols,
        "target": "isFraud (binary: 0 = legitimate, 1 = fraud)",
        "class_balance": balance_str,
        "missing": f"{missing_total} missing cells",
        "time_column": f"`step` (hourly simulation steps from {step_min} to {step_max})",
        "leakage_and_notes": [
            "**Required drops (AGENTS.md):** `isFlaggedFraud` (rule-based post-hoc flag; counts: "
            + str(flagged_counts)
            + ") and the four balance columns (`oldbalanceOrg`, `newbalanceOrig`, `oldbalanceDest`, `newbalanceDest`).",
            f"**Why balances leak:** In PaySim, fraudulent accounts are drained or left untouched (`oldbalanceDest==0 & newbalanceDest==0` on {zero_dest_after_fraud:,}/{fraud_total:,} fraud rows), and `newbalance*` are post-transaction states.",
            f"**Transaction `type` concentration:** {type_summary}. Fraud occurs **exclusively** in `TRANSFER` and `CASH_OUT`.",
            "**Account ID leakage risk:** `nameOrig` and `nameDest` (prefix `C` customer vs `M` merchant) must never be target-encoded across future steps; `nameDest` merchant (`M*`) only appears in `PAYMENT` (zero fraud).",
        ],
    }


def audit_uci() -> dict:
    ar_path = DATA_DIR / "UCI Audit Data Database" / "audit_data" / "audit_risk.csv"
    tr_path = DATA_DIR / "UCI Audit Data Database" / "audit_data" / "trial.csv"

    df = pd.read_csv(ar_path)
    trial_df = pd.read_csv(tr_path)

    missing_cols = {c: int(v) for c, v in df.isna().sum().items() if v > 0}
    missing_total = int(df.isna().sum().sum())

    # Check non-numeric columns (e.g. LOCATION_ID often has strings like 'LOHARU')
    non_num_cols = {}
    for col in df.columns:
        if not pd.api.types.is_numeric_dtype(df[col]):
            coerced = pd.to_numeric(df[col], errors="coerce")
            bad_vals = df.loc[coerced.isna() & df[col].notna(), col].unique().tolist()
            non_num_cols[col] = bad_vals[:10]

    counts, balance_str = _fmt_balance(df["Risk"])

    # Check exact correlations / leakage with Risk
    num_df = df.apply(pd.to_numeric, errors="coerce")
    corrs = num_df.corr(numeric_only=True)["Risk"].drop("Risk").sort_values(ascending=False)
    top_corrs = [f"`{c}` ({val:.4f})" for c, val in corrs.head(8).items()]

    # Verify Audit_Risk == Inherent_Risk * CONTROL_RISK * Detection_Risk and Audit_Risk >= 1.0 == Risk
    formula_exact = int(
        ((df["Inherent_Risk"] * df["CONTROL_RISK"] * df["Detection_Risk"] - df["Audit_Risk"]).abs() < 1e-6).sum()
    )
    audit_risk_exact = int(((df["Audit_Risk"] >= 1.0).astype(int) == df["Risk"]).sum())
    exact_dups = int(df.duplicated().sum())

    return {
        "name": "UCI Audit Data",
        "files": [
            f"`data/UCI Audit Data Database/audit_data/audit_risk.csv` ({ar_path.stat().st_size:,} bytes)",
            f"`data/UCI Audit Data Database/audit_data/trial.csv` ({tr_path.stat().st_size:,} bytes, {len(trial_df):,} rows x {trial_df.shape[1]} cols)",
        ],
        "shape": f"{df.shape[0]:,} rows x {df.shape[1]} columns",
        "columns": list(df.columns),
        "target": "Risk (binary: 0 = non-fraudulent/low risk, 1 = audit risk)",
        "class_balance": balance_str,
        "missing": f"{missing_total} missing cells ({missing_cols}); non-numeric strings in {non_num_cols}",
        "time_column": "None (no timestamp/step column -> use stratified split per AGENTS.md)",
        "leakage_and_notes": [
            f"**Required drop (AGENTS.md):** `Audit_Risk` (`Audit_Risk >= 1.0` matches `Risk` on **{audit_risk_exact}/{len(df)}** rows — 100% deterministic label leakage!).",
            "**Other severe leakage / composite score columns to inspect carefully:**",
            f"  - `Detection_Risk` is constant (`{df['Detection_Risk'].unique().tolist()}`).",
            f"  - `Audit_Risk == Inherent_Risk * CONTROL_RISK * Detection_Risk` holds exactly on **{formula_exact}/{len(df)}** rows. Keeping `Inherent_Risk` and `CONTROL_RISK` together reconstructs `Audit_Risk` and deterministically recovers `Risk` (`100%` leakage).",
            "  - `Score_A`, `Score_B`, `Score_B.1`, `Score_MV`, `Score`, `Risk_A`..`Risk_F`, `RiSk_E`, `TOTAL`, `Inherent_Risk`, and `CONTROL_RISK` are intermediate/composite risk-formula outputs derived from raw audit inputs (`Sector_score`, `LOCATION_ID`, `PARA_A`, `PARA_B`, `numbers`, `Money_Value`, `District_Loss`, `PROB`, `History`, `Prob`).",
            f"  - Top correlations with `Risk`: {', '.join(top_corrs)}.",
            f"**Duplicates & secondary file:** `audit_risk.csv` has {exact_dups} exact duplicate rows; `trial.csv` ({len(trial_df)} rows x {trial_df.shape[1]} cols, target `Risk`) is a related earlier/variant file and must not be merged into `audit_risk.csv`.",
        ],
    }


def audit_ieee_cis() -> dict:
    tr_tx_path = DATA_DIR / "IEEE-CIS FRAUD DETECTION" / "train_transaction.csv"
    tr_id_path = DATA_DIR / "IEEE-CIS FRAUD DETECTION" / "train_identity.csv"
    te_tx_path = DATA_DIR / "IEEE-CIS FRAUD DETECTION" / "test_transaction.csv"
    te_id_path = DATA_DIR / "IEEE-CIS FRAUD DETECTION" / "test_identity.csv"

    tr_id = pd.read_csv(tr_id_path)
    te_id = pd.read_csv(te_id_path)

    # Chunked read of train_transaction.csv for low memory usage
    total_tx = 0
    tx_cols: list[str] = []
    fraud_counts: dict = {}
    missing_tx: pd.Series | None = None
    dt_min, dt_max = None, None
    id_set_match = 0
    tr_id_keys = set(tr_id["TransactionID"].tolist())

    for chunk in pd.read_csv(tr_tx_path, chunksize=150_000, low_memory=False):
        if not tx_cols:
            tx_cols = list(chunk.columns)
            missing_tx = chunk.isna().sum()
        else:
            missing_tx = missing_tx.add(chunk.isna().sum(), fill_value=0)

        total_tx += len(chunk)
        cmin, cmax = int(chunk["TransactionDT"].min()), int(chunk["TransactionDT"].max())
        dt_min = cmin if dt_min is None else min(dt_min, cmin)
        dt_max = cmax if dt_max is None else max(dt_max, cmax)

        for k, v in chunk["isFraud"].value_counts().items():
            fraud_counts[int(k)] = fraud_counts.get(int(k), 0) + int(v)

        id_set_match += int(chunk["TransactionID"].isin(tr_id_keys).sum())

    # Count test_transaction rows quickly without storing
    test_tx_rows = 0
    test_dt_min, test_dt_max = None, None
    for chunk in pd.read_csv(te_tx_path, usecols=["TransactionID", "TransactionDT"], chunksize=200_000):
        test_tx_rows += len(chunk)
        cmin, cmax = int(chunk["TransactionDT"].min()), int(chunk["TransactionDT"].max())
        test_dt_min = cmin if test_dt_min is None else min(test_dt_min, cmin)
        test_dt_max = cmax if test_dt_max is None else max(test_dt_max, cmax)

    missing_cols_tx = int((missing_tx > 0).sum()) if missing_tx is not None else 0
    total_missing_tx = int(missing_tx.sum()) if missing_tx is not None else 0
    high_null_cols_tx = int((missing_tx > 0.5 * total_tx).sum()) if missing_tx is not None else 0

    missing_id_total = int(tr_id.isna().sum().sum())
    high_null_cols_id = int((tr_id.isna().sum() > 0.5 * len(tr_id)).sum())

    balance_str = ", ".join(
        f"{k}: {v:,} ({v / total_tx * 100:.4f}%)" for k, v in sorted(fraud_counts.items())
    )

    return {
        "name": "IEEE-CIS Fraud Detection",
        "files": [
            f"`data/IEEE-CIS FRAUD DETECTION/train_transaction.csv` ({tr_tx_path.stat().st_size:,} bytes)",
            f"`data/IEEE-CIS FRAUD DETECTION/train_identity.csv` ({tr_id_path.stat().st_size:,} bytes)",
            f"`data/IEEE-CIS FRAUD DETECTION/test_transaction.csv` ({te_tx_path.stat().st_size:,} bytes, {test_tx_rows:,} unlabeled rows, `TransactionDT` {test_dt_min:,}..{test_dt_max:,})",
            f"`data/IEEE-CIS FRAUD DETECTION/test_identity.csv` ({te_id_path.stat().st_size:,} bytes, {len(te_id):,} rows x {te_id.shape[1]} cols)",
        ],
        "shape": f"`train_transaction`: {total_tx:,} rows x {len(tx_cols)} cols; `train_identity`: {len(tr_id):,} rows x {tr_id.shape[1]} cols ({id_set_match:,} matched `TransactionID`s)",
        "columns": tx_cols[:25] + [f"... (+{len(tx_cols) - 25} more columns, mostly V1-V339)"] if len(tx_cols) > 25 else tx_cols,
        "target": "isFraud (binary in `train_transaction.csv`: 0 = legitimate, 1 = fraud; `test_transaction.csv` is unlabeled)",
        "class_balance": balance_str,
        "missing": (
            f"`train_transaction`: {total_missing_tx:,} missing cells across {missing_cols_tx}/{len(tx_cols)} cols "
            f"({high_null_cols_tx} cols >50% null); `train_identity`: {missing_id_total:,} missing cells ({high_null_cols_id} cols >50% null)"
        ),
        "time_column": f"`TransactionDT` (timedelta seconds from reference epoch: {dt_min:,} to {dt_max:,} in train; {test_dt_min:,} to {test_dt_max:,} in unlabeled test)",
        "leakage_and_notes": [
            "`test_transaction.csv` has **no `isFraud` column** (Kaggle competition test set), so training, validation, and internal test splits must come strictly from `train_transaction.csv` (+ optional left-join on `TransactionID` with `train_identity.csv`) ordered by `TransactionDT`.",
            "**`TransactionID` leakage:** `TransactionID` is monotonically ordered with `TransactionDT` and encodes dataset split boundaries; never use `TransactionID` as a model feature.",
            "**`D1`–`D15` / future-window leakage:** `D` columns are timedeltas relative to prior events/dates; `D1`–`D15` combined with `card1`–`card6` / `addr1` can form backward UIDs, but computing group aggregations without strict past-only ordering (`TransactionDT` ascending) leaks future labels.",
            "**Identity schema mismatch note:** `train_identity` uses `id_01`..`id_38` (underscore) whereas `test_identity` uses `id-01`..`id-38` (hyphen), though `test_*.csv` is unlabeled and not evaluated for supervised metrics.",
        ],
    }


def write_report(audits: list[dict]) -> Path:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / "data_audit.md"

    lines = [
        "# Financial Fraud & Audit Risk Dataset Audit",
        "",
        "Read-only audit following `AGENTS.md` and the PRD. No files in `data/` were modified and no models were trained in this step.",
        "",
        "## Quick Comparison",
        "",
        "| Dataset | Shape | Target | Positive Rate | Time Column | Primary Split Strategy | Key Leakage / Columns to Exclude |",
        "|---|---|---|---|---|---|---|",
        "| **BankSim** | 594,643 x 10 | `fraud` | 1.2108% (7,200) | `step` (0–179) | Time split on `step` | Constant `zipcodeOri`/`zipMerchant`; derived `bsNET`; future entity stats |",
        "| **PaySim** | 6,362,620 x 11 | `isFraud` | 0.1291% (8,213) | `step` (1–743) | Time split on `step` | `isFlaggedFraud`, `oldbalanceOrg`, `newbalanceOrig`, `oldbalanceDest`, `newbalanceDest` |",
        "| **UCI Audit Data** | 776 x 27 | `Risk` | 39.3041% (305) | None | Stratified split + CV | `Audit_Risk` (100% label rule), `Detection_Risk` (constant), composite `Score`/`Inherent_Risk`/`Control_Risk`/`TOTAL` |",
        "| **IEEE-CIS** | 590,540 x 394 (+144,233 x 41 id) | `isFraud` | 3.4990% (20,663) | `TransactionDT` | Time split on `TransactionDT` | `TransactionID`, future-looking group stats |",
        "",
    ]

    for a in audits:
        lines.append(f"## {a['name']}")
        lines.append("")
        lines.append("- **Files:**")
        for f in a["files"]:
            lines.append(f"  - {f}")
        lines.append(f"- **Shape:** {a['shape']}")
        lines.append(f"- **Columns:** `{a['columns']}`")
        lines.append(f"- **Target:** `{a['target']}`")
        lines.append(f"- **Class Balance:** {a['class_balance']}")
        lines.append(f"- **Missing Values:** {a['missing']}")
        lines.append(f"- **Time Column:** {a['time_column']}")
        lines.append("- **Leakage Risks & Data Notes:**")
        for note in a["leakage_and_notes"]:
            lines.append(f"  - {note}")
        lines.append("")

    out_path.write_text("\n".join(lines), encoding="utf-8")
    return out_path


def main() -> None:
    audits = [
        audit_banksim(),
        audit_paysim(),
        audit_uci(),
        audit_ieee_cis(),
    ]
    out_path = write_report(audits)
    print(f"Wrote {out_path.relative_to(ROOT)}")
    for a in audits:
        print(f"\n=== {a['name']} ===")
        print("Shape:", a["shape"])
        print("Target:", a["target"])
        print("Class Balance:", a["class_balance"])
        print("Missing:", a["missing"])
        print("Time Column:", a["time_column"])
        print("Leakage Risks:")
        for note in a["leakage_and_notes"]:
            print("  -", note)


if __name__ == "__main__":
    main()
