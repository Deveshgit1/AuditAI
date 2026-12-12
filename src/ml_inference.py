"""Shared ML inference, Benford's Law conformity, and bank-to-ledger reconciliation engine.

Connects the five trained, isotonic-calibrated bundles in `models/*.joblib`
(`banksim`, `iforest`, `paysim`, `uci_audit`, `ieee_cis`) directly to the Flask
platform without retraining or modifying saved model artifacts.
"""

from __future__ import annotations

import math
import os
import re
import threading
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"

_BUNDLE_LOCK = threading.Lock()
_BUNDLE_CACHE: dict[str, dict] = {}

MONEY_COLUMN_HINTS = (
    "amount",
    "debit",
    "credit",
    "total",
    "balance",
    "price",
    "cost",
    "fee",
    "value",
    "payment",
    "revenue",
    "expense",
    "tax",
    "subtotal",
    "net",
    "gross",
    "weight",
)
SKIP_MONEY_HINTS = ("method", "type", "status", "date", "terms", "id", "code", "zip")

HIGH_RISK_CATEGORIES = {"es_leisure", "es_travel", "es_sportsandtoys", "es_hotelservices"}


def get_model_bundle(name: str) -> dict | None:
    """Thread-safe lazy loader for a saved `.joblib` model bundle in `models/`."""
    with _BUNDLE_LOCK:
        if name in _BUNDLE_CACHE:
            return _BUNDLE_CACHE[name]
    bundle_path = MODELS_DIR / f"{name}.joblib"
    if not bundle_path.exists():
        return None
    bundle = joblib.load(bundle_path)
    with _BUNDLE_LOCK:
        _BUNDLE_CACHE[name] = bundle
    return bundle


def available_models() -> list[str]:
    """Return sorted stems of all available `.joblib` bundles in `models/`."""
    if not MODELS_DIR.exists():
        return []
    return sorted(p.stem for p in MODELS_DIR.glob("*.joblib"))


def _score_bundle_probs(bundle: dict, feature_df: pd.DataFrame, is_iforest: bool = False) -> np.ndarray:
    """Compute calibrated probabilities [0, 1] using a saved `{model, calibrator, threshold, features}` bundle."""
    features = bundle["features"]
    X = feature_df[features]
    if is_iforest:
        raw_scores = -bundle["model"].decision_function(X)
    else:
        raw_scores = bundle["model"].predict_proba(X)[:, 1]
    return np.clip(bundle["calibrator"].predict(raw_scores), 0.0, 1.0)


def _find_first_column(df: pd.DataFrame, candidates: tuple[str, ...]) -> str | None:
    """Return the first column whose lowercase name matches or contains a candidate token."""
    lower_map = {str(c).strip().lower(): str(c) for c in df.columns}
    for cand in candidates:
        if cand in lower_map:
            return lower_map[cand]
    for cand in candidates:
        for low_name, orig_name in lower_map.items():
            if cand in low_name:
                return orig_name
    return None


def extract_transaction_amounts(df: pd.DataFrame) -> pd.Series:
    """Extract a clean positive transaction amount per row from debit/credit or money columns."""
    if df.empty:
        return pd.Series(dtype="float64")

    lower_map = {str(c).strip().lower(): str(c) for c in df.columns}
    debit_col = lower_map.get("debit")
    credit_col = lower_map.get("credit")
    if debit_col and credit_col:
        deb = pd.to_numeric(df[debit_col], errors="coerce").fillna(0.0).abs()
        cred = pd.to_numeric(df[credit_col], errors="coerce").fillna(0.0).abs()
        combined = np.maximum(deb, cred)
        return pd.Series(combined, index=df.index, dtype="float64").fillna(0.0)

    for col in df.columns:
        low = str(col).strip().lower()
        if any(k in low for k in MONEY_COLUMN_HINTS) and not any(s in low for s in SKIP_MONEY_HINTS):
            vals = pd.to_numeric(df[col], errors="coerce").abs().fillna(0.0)
            if (vals > 0).any():
                return vals.astype("float64")

    for col in df.columns:
        if pd.api.types.is_numeric_dtype(df[col]):
            vals = pd.to_numeric(df[col], errors="coerce").abs().fillna(0.0)
            if (vals > 0).any():
                return vals.astype("float64")
    return pd.Series(0.0, index=df.index, dtype="float64")


def _build_steps_series(df: pd.DataFrame) -> pd.Series:
    """Derive a chronological integer step series from `step`, date columns, or row order."""
    if "step" in df.columns:
        step_num = pd.to_numeric(df["step"], errors="coerce")
        if step_num.notna().any():
            return step_num.ffill().bfill().fillna(0).astype(int)

    date_col = _find_first_column(df, ("date", "posted", "posting", "timestamp", "txn_date", "created"))
    if date_col:
        parsed = pd.to_datetime(df[date_col], format="mixed", errors="coerce")
        if parsed.notna().any():
            base = parsed.min()
            hours = ((parsed - base).dt.total_seconds() // 3600.0).fillna(0.0).astype(int)
            return hours
    return pd.Series(np.arange(len(df), dtype=int) // 5, index=df.index)


def _adapt_generic_ledger_for_iforest(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, str]]:
    """Map an arbitrary ledger/CSV/XLSX DataFrame onto the BankSim-compatible schema for IForest."""
    amounts = extract_transaction_amounts(df)
    steps = _build_steps_series(df)

    cust_col = _find_first_column(
        df, ("customer", "account_code", "account_name", "department", "account", "source", "employee", "sheet")
    )
    merch_col = _find_first_column(
        df, ("merchant", "vendor", "counterparty", "payee", "target", "description", "account_name", "reference")
    )
    cat_col = _find_first_column(df, ("category", "typetrans", "type", "department", "account_name"))
    date_col = _find_first_column(df, ("date", "posted", "timestamp", "due", "period"))
    ref_col = _find_first_column(df, ("reference", "transaction_id", "invoice", "ref", "txn", "account_code"))

    adapted = pd.DataFrame(
        {
            "_orig_row": np.arange(1, len(df) + 1, dtype=int),
            "step": steps.to_numpy(dtype=int),
            "customer": (df[cust_col].astype("string").fillna("UNKNOWN_ENTITY") if cust_col else "LEDGER_ORG"),
            "merchant": (df[merch_col].astype("string").fillna("UNKNOWN_PARTY") if merch_col else "UNKNOWN_PARTY"),
            "category": (df[cat_col].astype("string").fillna("general") if cat_col else "general"),
            "amount": amounts.to_numpy(dtype=float),
            "age": "3",
            "gender": "U",
            "_display_date": df[date_col].astype("string").fillna("") if date_col else "",
            "_display_ref": df[ref_col].astype("string").fillna("") if ref_col else "",
        }
    )
    col_map = {
        "entity": cust_col or "LEDGER_ORG",
        "party": merch_col or "UNKNOWN_PARTY",
        "category": cat_col or "general",
    }
    return adapted, col_map


FORBIDDEN_FORENSIC_COLS = {
    "isflaggedfraud",
    "oldbalanceorg",
    "newbalanceorig",
    "oldbalancedest",
    "newbalancedest",
    "audit_risk",
}
SPLIT_PAYMENT_THRESHOLDS = (5000, 10000, 25000)


def _explain_row_risk(row: pd.Series, prob: float, threshold: float, model_name: str, extra_notes: list[str] | None = None) -> list[str]:
    """Produce concise human-readable drivers for a scored transaction row."""
    reasons: list[str] = list(extra_notes or [])
    amt = float(row.get("amount", row.get("TransactionAmt", row.get("Money_Value", 0.0))) or 0.0)
    if amt >= 10000:
        reasons.append(f"High-value transaction (${amt:,.2f})")
    elif (4500 <= amt < 5000) or (9000 <= amt < 10000):
        reasons.append(f"Near approval threshold (${amt:,.2f})")
    elif amt >= 1000 and amt % 1000 == 0:
        reasons.append(f"Exact round-dollar entry (${amt:,.0f})")

    cust_ratio = float(row.get("cust_amount_to_past_mean", row.get("orig_amount_to_past_mean", row.get("acct_amount_to_past_mean", 1.0))) or 1.0)
    if cust_ratio >= 3.0:
        reasons.append(f"Amount is {cust_ratio:.1f}x entity/account past mean")
    if int(row.get("is_weekend", 0) or 0) == 1:
        reasons.append("Weekend posting")
    if int(row.get("is_adjusting", 0) or 0) == 1:
        reasons.append("Manual adjusting entry")
    if int(row.get("is_new_merchant_for_cust", 0) or 0) == 1:
        reasons.append("New counterparty for entity")
    if int(row.get("is_new_cat_for_cust", 0) or 0) == 1:
        reasons.append(f"New category ({row.get('category', 'N/A')})")
    if str(row.get("category", "")) in HIGH_RISK_CATEGORIES:
        reasons.append(f"High-risk category ({row['category']})")

    if prob >= threshold and not reasons:
        reasons.append(f"{model_name} statistical/pattern anomaly ({prob * 100:.1f}%)")
    return list(dict.fromkeys(reasons))[:4]


def _run_multi_layer_forensics(
    raw_df: pd.DataFrame,
    featured: pd.DataFrame,
    probs: np.ndarray,
    threshold: float,
    party_col: str,
    amt_col: str,
) -> dict:
    """Execute PRD 4.2 multi-layer forensic accounting heuristics across every scored row."""
    n = len(featured)
    orig_rows = (
        featured["_orig_row"].to_numpy(dtype=int)
        if "_orig_row" in featured.columns
        else np.arange(1, n + 1, dtype=int)
    )
    orig_pos = np.clip(orig_rows - 1, 0, max(len(raw_df) - 1, 0))

    amounts = pd.to_numeric(featured[amt_col], errors="coerce").fillna(0.0).abs().to_numpy(dtype=float)
    parties = (
        featured[party_col].astype("string").fillna("UNKNOWN").str.strip().to_numpy(dtype=object)
        if party_col in featured.columns
        else np.array(["UNKNOWN"] * n, dtype=object)
    )

    safe_cols = [c for c in raw_df.columns if str(c).strip().lower() not in FORBIDDEN_FORENSIC_COLS]
    safe_raw = raw_df[safe_cols] if safe_cols else raw_df

    # Parse dates/timestamps for windowing, weekend, and late-night checks
    date_col = _find_first_column(safe_raw, ("entry_date", "check_date", "date", "posted", "timestamp", "created"))
    parsed_dt = pd.Series(pd.NaT, index=np.arange(n), dtype="datetime64[ns]")
    has_explicit_time = np.zeros(n, dtype=bool)
    if date_col and len(safe_raw) > 0:
        raw_date_vals = safe_raw[date_col].iloc[orig_pos].reset_index(drop=True)
        parsed_dt = pd.to_datetime(raw_date_vals, format="mixed", errors="coerce")
        raw_str = raw_date_vals.astype("string").fillna("")
        has_explicit_time = raw_str.str.contains(r"T\d{1,2}:|\s\d{1,2}:\d{2}", regex=True).to_numpy(dtype=bool)

    step_arr = (
        pd.to_numeric(featured["step"], errors="coerce").fillna(0).to_numpy(dtype=float)
        if "step" in featured.columns
        else np.arange(n, dtype=float)
    )

    # Identify invoice/reference IDs cleanly (skip low-cardinality category columns)
    ref_col = _find_first_column(
        safe_raw, ("invoice_id", "invoice_no", "invoice", "transaction_id", "ref_no", "reference", "doc_no")
    )
    refs_arr = np.array([""] * n, dtype=object)
    if ref_col and len(safe_raw) > 0:
        ref_vals = safe_raw[ref_col].iloc[orig_pos].astype("string").fillna("").str.strip()
        non_empty_refs = ref_vals[
            (ref_vals != "") & (~ref_vals.str.lower().isin({"nan", "none", "null", "n/a", "unknown", "-"}))
        ]
        if len(non_empty_refs) >= 2 and non_empty_refs.nunique() >= max(2, int(len(non_empty_refs) * 0.25)):
            refs_arr = ref_vals.to_numpy(dtype=object)

    # Description / manual journal indicator
    desc_col = _find_first_column(safe_raw, ("description", "memo", "notes", "entry_type", "narration", "source_module"))
    manual_mask = np.zeros(n, dtype=bool)
    if "is_adjusting" in featured.columns:
        manual_mask |= featured["is_adjusting"].astype(str).str.lower().isin({"1", "true", "yes"}).to_numpy(dtype=bool)
    if "is_reversal" in featured.columns:
        manual_mask |= featured["is_reversal"].astype(str).str.lower().isin({"1", "true", "yes"}).to_numpy(dtype=bool)
    if desc_col and len(safe_raw) > 0:
        desc_vals = safe_raw[desc_col].iloc[orig_pos].astype("string").fillna("")
        manual_mask |= desc_vals.str.contains(
            r"\b(?:manual|adjust|adjusting|journal|accrual|override|misc|petty|reclass)\b",
            case=False,
            regex=True,
        ).to_numpy(dtype=bool)

    # Per-row forensic findings accumulator
    row_notes: list[list[str]] = [[] for _ in range(n)]
    row_boost = np.zeros(n, dtype=float)
    dup_flags = np.zeros(n, dtype=bool)
    split_flags = np.zeros(n, dtype=bool)
    outlier_flags = np.zeros(n, dtype=bool)
    timing_flags = np.zeros(n, dtype=bool)
    round_manual_flags = np.zeros(n, dtype=bool)

    # Layer 1A: Duplicate Invoice / Reference IDs
    non_empty_mask = np.array([bool(r) and str(r).lower() not in {"nan", "none", "null", "n/a", "unknown"} for r in refs_arr], dtype=bool)
    if non_empty_mask.any():
        ref_series = pd.Series(refs_arr[non_empty_mask])
        ref_counts = ref_series.value_counts()
        dup_refs = {str(k): int(v) for k, v in ref_counts[ref_counts >= 2].items()}
        for idx in np.where(non_empty_mask)[0]:
            r_str = str(refs_arr[idx])
            if r_str in dup_refs:
                dup_flags[idx] = True
                row_boost[idx] += 24.0
                row_notes[idx].append(f"Duplicate invoice/ref #{r_str} ({dup_refs[r_str]}x)")

    # Layer 1B: Short-Window Same-Vendor Duplicate Payments
    valid_party_amt = np.array(
        [
            (str(p).upper() not in {"", "UNKNOWN", "UNKNOWN_PARTY", "NAN", "NONE"}) and (a >= 50.0)
            for p, a in zip(parties, amounts)
        ],
        dtype=bool,
    )
    if valid_party_amt.any():
        pair_df = pd.DataFrame(
            {
                "idx": np.where(valid_party_amt)[0],
                "party": parties[valid_party_amt],
                "amt_r": np.round(amounts[valid_party_amt], 2),
                "dt": parsed_dt.iloc[valid_party_amt].to_numpy(),
                "step": step_arr[valid_party_amt],
            }
        )
        pair_sizes = pair_df.groupby(["party", "amt_r"])["idx"].transform("count")
        dup_pairs = pair_df[pair_sizes >= 2]
        if not dup_pairs.empty:
            for (party_val, amt_val), grp in dup_pairs.groupby(["party", "amt_r"]):
                idxs = grp["idx"].to_numpy(dtype=int)
                dts = pd.to_datetime(grp["dt"], errors="coerce")
                span_label = None
                if dts.notna().all() and len(idxs) >= 2:
                    dt_sorted = dts.sort_values()
                    min_gap_days = int((dt_sorted.diff().dropna().dt.total_seconds() / 86400.0).min())
                    if min_gap_days <= 7:
                        span_label = f"within {min_gap_days}d"
                for idx in idxs:
                    dup_flags[idx] = True
                    row_boost[idx] += 22.0
                    gap_msg = f", {span_label}" if span_label else ""
                    row_notes[idx].append(
                        f"Duplicate payment to {party_val} (${amt_val:,.2f} x{len(idxs)}{gap_msg})"
                    )

    # Layer 1C: Split-Payment Structuring Below Approval Thresholds (3-day or 3-step windows)
    if n <= 60000 and valid_party_amt.any():
        cand_mask = valid_party_amt & (amounts >= 1500.0) & (amounts < 25000.0)
        if cand_mask.any():
            sp_df = pd.DataFrame(
                {
                    "idx": np.where(cand_mask)[0],
                    "party": parties[cand_mask],
                    "amt": amounts[cand_mask],
                    "dt": parsed_dt.iloc[cand_mask].to_numpy(),
                    "step": step_arr[cand_mask],
                }
            )
            party_cnt = sp_df.groupby("party")["idx"].transform("count")
            sp_multi = sp_df[(party_cnt >= 2) & (party_cnt <= 200)]
            for party_val, grp in sp_multi.groupby("party"):
                dts = pd.to_datetime(grp["dt"], errors="coerce")
                use_dates = dts.notna().all()
                order_vals = dts.to_numpy() if use_dates else grp["step"].to_numpy()
                order = np.argsort(order_vals, kind="mergesort")
                idxs = grp["idx"].to_numpy(dtype=int)[order]
                amts_s = grp["amt"].to_numpy(dtype=float)[order]
                times_s = (
                    (dts.to_numpy()[order].astype("datetime64[s]").astype(np.int64) / 86400.0)
                    if use_dates
                    else grp["step"].to_numpy(dtype=float)[order]
                )
                unit = "d" if use_dates else " steps"
                flagged_split_idxs: dict[int, str] = {}
                for i in range(len(idxs)):
                    win_idxs = [idxs[i]]
                    win_sum = amts_s[i]
                    for j in range(i + 1, len(idxs)):
                        gap = times_s[j] - times_s[i]
                        max_gap = 3.0 if use_dates else 72.0
                        if gap > max_gap:
                            break
                        win_idxs.append(idxs[j])
                        win_sum += amts_s[j]
                    if len(win_idxs) >= 2:
                        span = max(0, int(round(times_s[i + len(win_idxs) - 1] - times_s[i])))
                        for thresh in SPLIT_PAYMENT_THRESHOLDS:
                            win_amts = [amts_s[k] for k in range(i, i + len(win_idxs))]
                            if all(0.35 * thresh <= a < thresh for a in win_amts) and win_sum >= thresh:
                                msg = (
                                    f"Possible split payment to {party_val} (${win_sum:,.2f} across "
                                    f"{len(win_idxs)} txns in {span}{unit} below ${thresh:,} limit)"
                                )
                                for wi in win_idxs:
                                    flagged_split_idxs.setdefault(int(wi), msg)
                                break
                for wi, msg in flagged_split_idxs.items():
                    split_flags[wi] = True
                    row_boost[wi] += 26.0
                    row_notes[wi].append(msg)

    # Layer 2: Vendor Spend Spikes & Statistical Outliers
    if n >= 5 and (amounts > 0).any():
        pos_amts = amounts[amounts > 0]
        global_mean = float(np.mean(pos_amts))
        global_std = float(np.std(pos_amts)) if len(pos_amts) > 1 else 0.0
        party_df = pd.DataFrame({"party": parties, "amt": amounts})
        party_sums = party_df.groupby("party")["amt"].transform("sum").to_numpy(dtype=float)
        party_cnts = party_df.groupby("party")["amt"].transform("count").to_numpy(dtype=int)

        for idx in range(n):
            amt = amounts[idx]
            if amt <= 0:
                continue
            p_str = str(parties[idx])
            triggered_stat = False
            if party_cnts[idx] >= 3 and p_str.upper() not in {"", "UNKNOWN", "UNKNOWN_PARTY"}:
                loo_mean = (party_sums[idx] - amt) / max(party_cnts[idx] - 1, 1)
                if loo_mean > 0 and amt >= max(250.0, 3.0 * loo_mean):
                    ratio = amt / loo_mean
                    outlier_flags[idx] = True
                    row_boost[idx] += 20.0
                    row_notes[idx].append(f"Amount is {ratio:.1f}x vendor baseline (${loo_mean:,.2f})")
                    triggered_stat = True
            if not triggered_stat and global_std > 0 and amt >= 500.0:
                z = (amt - global_mean) / global_std
                if z >= 2.8:
                    outlier_flags[idx] = True
                    row_boost[idx] += 16.0
                    row_notes[idx].append(f"Statistical outlier ({z:.1f}σ above ledger mean)")

    # Layer 3: Timing (Weekend / Late-Night) & Round-Dollar Manual Entry Anomalies
    weekend_mask = np.zeros(n, dtype=bool)
    if "is_weekend" in featured.columns:
        weekend_mask |= pd.to_numeric(featured["is_weekend"], errors="coerce").fillna(0).to_numpy(dtype=float) == 1
    if parsed_dt.notna().any():
        weekend_mask |= (parsed_dt.dt.day_of_week >= 5).fillna(False).to_numpy(dtype=bool)
        hours = parsed_dt.dt.hour.fillna(12).to_numpy(dtype=int)
        late_mask = has_explicit_time & ((hours >= 21) | (hours < 6))
    else:
        hours = np.full(n, 12, dtype=int)
        late_mask = np.zeros(n, dtype=bool)

    for idx in np.where(weekend_mask | late_mask)[0]:
        timing_flags[idx] = True
        if late_mask[idx]:
            row_boost[idx] += 15.0
            row_notes[idx].append(f"Off-hours/late-night posting ({hours[idx]:02d}:00)")
        if weekend_mask[idx]:
            row_boost[idx] += 12.0
            row_notes[idx].append("Weekend posting")

    for idx in range(n):
        amt = amounts[idx]
        is_round_k = amt >= 1000.0 and (amt % 1000.0 == 0.0)
        is_round_500_manual = bool(manual_mask[idx]) and amt >= 500.0 and (amt % 500.0 == 0.0)
        if is_round_k or is_round_500_manual:
            round_manual_flags[idx] = True
            row_boost[idx] += 15.0 if manual_mask[idx] else 8.0
            prefix = "Round-dollar manual/adjusting entry" if manual_mask[idx] else "Exact round-dollar entry"
            row_notes[idx].append(f"{prefix} (${amt:,.0f})")
        elif manual_mask[idx] and amt > 0:
            round_manual_flags[idx] = True
            row_boost[idx] += 10.0
            row_notes[idx].append("Manual/adjusting journal entry")

    # Compute 0-100 Risk Score and Low / Medium / High Tier per transaction
    thresh = max(float(threshold), 0.05)
    scores_100 = np.zeros(n, dtype=int)
    tiers = np.array(["Low"] * n, dtype=object)
    for idx in range(n):
        p = float(probs[idx])
        if p <= thresh:
            ml_scaled = (p / thresh) * 50.0
        else:
            ml_scaled = 50.0 + ((p - thresh) / max(1.0 - thresh, 0.05)) * 45.0
        total_100 = int(round(min(100.0, ml_scaled + min(50.0, float(row_boost[idx])))))
        scores_100[idx] = total_100
        if total_100 >= 65 or (p >= thresh and row_boost[idx] >= 15.0):
            tiers[idx] = "High"
        elif total_100 >= 30 or p >= thresh or row_boost[idx] >= 20.0:
            tiers[idx] = "Medium"
        else:
            tiers[idx] = "Low"

    return {
        "orig_pos": orig_pos,
        "scores_100": scores_100,
        "tiers": tiers,
        "row_notes": row_notes,
        "forensic_checks": {
            "duplicate_invoices_or_payments": int(dup_flags.sum()),
            "split_payments": int(split_flags.sum()),
            "statistical_outliers": int(outlier_flags.sum()),
            "timing_anomalies": int(timing_flags.sum()),
            "round_manual_entries": int(round_manual_flags.sum()),
        },
        "risk_tier_counts": {
            "High": int((tiers == "High").sum()),
            "Medium": int((tiers == "Medium").sum()),
            "Low": int((tiers == "Low").sum()),
        },
    }


def score_tabular_with_ml(df: pd.DataFrame) -> dict:
    """Detect schema and score an uploaded tabular DataFrame using the appropriate saved `.joblib` model."""
    _, summary = score_and_annotate_tabular(df)
    return summary


def score_and_annotate_tabular(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Score every row (0-100 + Low/Medium/High tier + forensic layers) and attach AI columns to a DataFrame copy."""
    if df.empty:
        return df.copy(), {
            "status": "skipped",
            "model_used": "none",
            "schema_matched": "empty",
            "available_models": available_models(),
            "total_scored_rows": 0,
            "flagged_rows_count": 0,
            "flagged_rate_pct": 0.0,
            "max_risk_score": 0.0,
            "mean_risk_score": 0.0,
            "mean_risk_score_100": 0.0,
            "threshold": 0.5,
            "risk_tier_counts": {"High": 0, "Medium": 0, "Low": 0},
            "forensic_checks": {
                "duplicate_invoices_or_payments": 0,
                "split_payments": 0,
                "statistical_outliers": 0,
                "timing_anomalies": 0,
                "round_manual_entries": 0,
            },
            "top_flagged_rows": [],
            "notes": "Dataset has zero rows to score.",
        }

    cols_set = set(df.columns)
    lower_cols = {str(c).lower(): str(c) for c in df.columns}

    # 1. Exact BankSim schema
    if {"customer", "merchant", "category", "amount"}.issubset(lower_cols):
        bundle = get_model_bundle("banksim")
        if bundle is not None:
            from src.train_banksim import build_banksim_features

            work = df.copy()
            work = work.rename(
                columns={
                    lower_cols["customer"]: "customer",
                    lower_cols["merchant"]: "merchant",
                    lower_cols["category"]: "category",
                    lower_cols["amount"]: "amount",
                }
            )
            work["_orig_row"] = np.arange(1, len(work) + 1, dtype=int)
            if "step" not in work.columns:
                work["step"] = np.arange(len(work), dtype=int)
            if "age" not in work.columns:
                work["age"] = "3"
            if "gender" not in work.columns:
                work["gender"] = "U"

            featured = build_banksim_features(work, include_extended=True)
            probs = _score_bundle_probs(bundle, featured, is_iforest=False)
            return _summarize_row_scores(
                raw_df=df,
                featured=featured,
                probs=probs,
                threshold=bundle["threshold"],
                model_used="banksim (CatBoost + Isotonic)",
                schema_matched="banksim",
                party_col="merchant",
                entity_col="customer",
                cat_col="category",
                amt_col="amount",
                notes="Scored strictly with past-step (step < current_step) behavioral features via models/banksim.joblib.",
            )

    # 2. Exact PaySim schema
    if {"step", "type", "amount", "nameOrig", "nameDest"}.issubset(cols_set):
        bundle = get_model_bundle("paysim")
        if bundle is not None:
            from src.train_paysim import FORBIDDEN_COLS, build_paysim_features

            work = df.drop(columns=list(FORBIDDEN_COLS), errors="ignore").copy()
            work["_orig_row"] = np.arange(1, len(work) + 1, dtype=int)
            featured = build_paysim_features(work, include_extended=True)
            probs = _score_bundle_probs(bundle, featured, is_iforest=False)
            orig_pos = featured["_orig_row"].to_numpy(dtype=int) - 1
            featured["merchant"] = work["nameDest"].to_numpy()[orig_pos]
            featured["customer"] = work["nameOrig"].to_numpy()[orig_pos]
            featured["category"] = featured["type"]
            return _summarize_row_scores(
                raw_df=df,
                featured=featured,
                probs=probs,
                threshold=bundle["threshold"],
                model_used="paysim (LightGBM + Isotonic)",
                schema_matched="paysim",
                party_col="merchant",
                entity_col="customer",
                cat_col="category",
                amt_col="amount",
                notes="Dropped isFlaggedFraud & 4 balance columns to avoid leakage; scored past-step features via models/paysim.joblib.",
            )

    # 3. UCI Audit schema
    if {"PARA_A", "PARA_B", "Money_Value", "District_Loss", "History"}.issubset(cols_set) and (
        "LOCATION_ID" in cols_set or "LOCATION_ID_str" in cols_set
    ):
        bundle = get_model_bundle("uci_audit")
        if bundle is not None:
            work = df.copy()
            work["_orig_row"] = np.arange(1, len(work) + 1, dtype=int)
            if "LOCATION_ID_str" not in work.columns:
                work["LOCATION_ID_str"] = work["LOCATION_ID"].astype(str).str.strip()
            work["LOCATION_ID_num"] = pd.to_numeric(work["LOCATION_ID_str"], errors="coerce")
            work["para_sum"] = (
                pd.to_numeric(work["PARA_A"], errors="coerce").fillna(0.0)
                + pd.to_numeric(work["PARA_B"], errors="coerce").fillna(0.0)
            )
            probs = _score_bundle_probs(bundle, work, is_iforest=False)
            return _summarize_row_scores(
                raw_df=df,
                featured=work,
                probs=probs,
                threshold=bundle["threshold"],
                model_used="uci_audit (CatBoost + Isotonic)",
                schema_matched="uci_audit",
                party_col="LOCATION_ID_str",
                entity_col="Sector_score" if "Sector_score" in work.columns else "LOCATION_ID_str",
                cat_col="District_Loss",
                amt_col="Money_Value",
                notes="Excluded Audit_Risk and composite formula columns; scored raw discrepancy inputs via models/uci_audit.joblib.",
            )

    # 4. IEEE-CIS schema
    if {"TransactionDT", "TransactionAmt", "card1"}.issubset(cols_set):
        bundle = get_model_bundle("ieee_cis")
        if bundle is not None:
            from src.train_ieee_cis import build_ieee_features

            work = df.drop(columns=["TransactionID"], errors="ignore").copy()
            prep = bundle["model"].named_steps["preprocess"]
            cat_expected = set(prep.transformers_[1][2]) if len(prep.transformers_) > 1 else set()
            engineered_names = {
                "log_TransactionAmt", "amt_decimal", "dt_hour", "dt_day",
                "card1_past_tx_count", "card1_past_mean_amt", "card1_dt_since_last",
                "card1_amt_to_past_mean", "card1_addr1_past_tx_count",
            }
            missing_cols = {}
            for col in bundle["features"]:
                if col not in work.columns and col not in engineered_names:
                    missing_cols[col] = "__MISSING__" if col in cat_expected else np.float32(np.nan)
            if "addr1" not in work.columns:
                missing_cols["addr1"] = np.float32(np.nan)
            if "P_emaildomain" not in work.columns:
                missing_cols["P_emaildomain"] = "__MISSING__"
            missing_cols["_orig_row"] = np.arange(1, len(work) + 1, dtype=int)
            work = pd.concat([work, pd.DataFrame(missing_cols, index=work.index)], axis=1)

            featured, _, _ = build_ieee_features(work, include_extended=True)
            for col in cat_expected:
                if col in featured.columns:
                    featured[col] = featured[col].astype("string").fillna("__MISSING__").astype(object)
            missing_post = {
                col: ("__MISSING__" if col in cat_expected else np.float32(0.0))
                for col in bundle["features"]
                if col not in featured.columns
            }
            if missing_post:
                featured = pd.concat([featured, pd.DataFrame(missing_post, index=featured.index)], axis=1)
            probs = _score_bundle_probs(bundle, featured, is_iforest=False)
            return _summarize_row_scores(
                raw_df=df,
                featured=featured,
                probs=probs,
                threshold=bundle["threshold"],
                model_used="ieee_cis (XGBoost + Isotonic)",
                schema_matched="ieee_cis",
                party_col="ProductCD" if "ProductCD" in featured.columns else "card1",
                entity_col="card1",
                cat_col="P_emaildomain" if "P_emaildomain" in featured.columns else "ProductCD",
                amt_col="TransactionAmt",
                notes="Excluded TransactionID; scored past-DT card features via models/ieee_cis.joblib.",
            )

    # 5. Double-Entry / Accounting Company Ledger schema -> US SME Company Ledger IsolationForest
    is_accounting_ledger = bool(
        ({"debit", "credit"} & set(lower_cols))
        or ({"entry_date", "account_name", "account_type", "vendor"} & set(lower_cols) and extract_transaction_amounts(df).gt(0).any())
    )
    if is_accounting_ledger:
        cl_bundle = get_model_bundle("company_ledger_us")
        if cl_bundle is not None:
            from src.train_company_ledgers import build_company_ledger_features

            date_col = _find_first_column(df, ("entry_date", "check_date", "date", "posted", "timestamp"))
            acct_col = _find_first_column(df, ("account_name", "ai_category", "category", "account"))
            acct_type_col = _find_first_column(df, ("account_type", "sheet", "department"))
            mod_col = _find_first_column(df, ("source_module", "payment_method", "department", "sheet"))
            party_col = _find_first_column(df, ("vendor", "counterparty", "merchant", "description", "account_name"))
            debit_col = lower_cols.get("debit")
            credit_col = lower_cols.get("credit")
            amounts = extract_transaction_amounts(df)

            cl_input = pd.DataFrame(
                {
                    "_orig_row": np.arange(1, len(df) + 1, dtype=int),
                    "entry_date": df[date_col] if date_col else "2025-01-01",
                    "debit": pd.to_numeric(df[debit_col], errors="coerce").fillna(0.0).abs() if debit_col else amounts,
                    "credit": pd.to_numeric(df[credit_col], errors="coerce").fillna(0.0).abs() if credit_col else 0.0,
                    "amount": amounts,
                    "tax_amount": pd.to_numeric(df[lower_cols["tax_amount"]], errors="coerce").fillna(0.0) if "tax_amount" in lower_cols else 0.0,
                    "is_adjusting": df[lower_cols["is_adjusting"]] if "is_adjusting" in lower_cols else False,
                    "is_reversal": df[lower_cols["is_reversal"]] if "is_reversal" in lower_cols else False,
                    "account_name": df[acct_col].astype("string").fillna("General Account") if acct_col else "General Account",
                    "account_type": df[acct_type_col].astype("string").fillna("expense") if acct_type_col else "expense",
                    "source_module": df[mod_col].astype("string").fillna("general_ledger") if mod_col else "general_ledger",
                    "counterparty": df[party_col].astype("string").fillna("UNKNOWN") if party_col else "UNKNOWN",
                }
            )
            featured = build_company_ledger_features(cl_input)
            probs = _score_bundle_probs(cl_bundle, featured, is_iforest=True)

            dup_pair_counts = cl_input.assign(_amt_r=cl_input["amount"].round(2)).groupby(["counterparty", "_amt_r"]).size()
            featured["_dup_pair_cnt"] = [
                int(dup_pair_counts.get((m, round(float(a), 2)), 1))
                for m, a in zip(featured["counterparty"], featured["amount"])
            ]
            return _summarize_row_scores(
                raw_df=df,
                featured=featured,
                probs=probs,
                threshold=cl_bundle["threshold"],
                model_used="company_ledger_us (Double-Entry IsolationForest + Isotonic)",
                schema_matched="company_ledger_us",
                party_col="counterparty",
                entity_col="account_type",
                cat_col="account_name",
                amt_col="amount",
                notes="Scored chronological double-entry & past-only account/module behavior via models/company_ledger_us.joblib.",
            )

    # 6. Generic Tabular / Graph CSV fallback -> Isolation Forest (Unlabeled Anomaly Detector)
    bundle = get_model_bundle("iforest")
    if bundle is None:
        return df.copy(), {
            "status": "unavailable",
            "model_used": "none",
            "schema_matched": "generic_ledger",
            "available_models": available_models(),
            "total_scored_rows": len(df),
            "flagged_rows_count": 0,
            "flagged_rate_pct": 0.0,
            "max_risk_score": 0.0,
            "mean_risk_score": 0.0,
            "mean_risk_score_100": 0.0,
            "threshold": 0.5,
            "risk_tier_counts": {"High": 0, "Medium": 0, "Low": len(df)},
            "forensic_checks": {
                "duplicate_invoices_or_payments": 0,
                "split_payments": 0,
                "statistical_outliers": 0,
                "timing_anomalies": 0,
                "round_manual_entries": 0,
            },
            "top_flagged_rows": [],
            "notes": "No saved .joblib bundle found in models/.",
        }

    from src.train_banksim import build_banksim_features

    adapted, col_map = _adapt_generic_ledger_for_iforest(df)
    featured = build_banksim_features(adapted, include_extended=True)
    probs = _score_bundle_probs(bundle, featured, is_iforest=True)

    # Track duplicate exact party+amount rows as an extra accounting audit annotation on top rows
    dup_pair_counts = adapted.assign(_amt_r=adapted["amount"].round(2)).groupby(["merchant", "_amt_r"]).size()
    row_dup_counts = [
        int(dup_pair_counts.get((m, round(float(a), 2)), 1))
        for m, a in zip(featured["merchant"], featured["amount"])
    ]
    featured["_dup_pair_cnt"] = row_dup_counts

    return _summarize_row_scores(
        raw_df=df,
        featured=featured,
        probs=probs,
        threshold=bundle["threshold"],
        model_used="iforest (Unlabeled IsolationForest + Isotonic)",
        schema_matched="generic_ledger",
        party_col="merchant",
        entity_col="customer",
        cat_col="category",
        amt_col="amount",
        notes=(
            f"Mapped entity='{col_map['entity']}', counterparty='{col_map['party']}', "
            f"category='{col_map['category']}' into 17 ledger-compatible features and scored with models/iforest.joblib."
        ),
    )


def _summarize_row_scores(
    raw_df: pd.DataFrame,
    featured: pd.DataFrame,
    probs: np.ndarray,
    threshold: float,
    model_used: str,
    schema_matched: str,
    party_col: str,
    entity_col: str,
    cat_col: str,
    amt_col: str,
    notes: str,
) -> tuple[pd.DataFrame, dict]:
    """Run multi-layer forensic heuristics, attach per-row 0-100 risk scores & tiers, and aggregate summary."""
    forensics = _run_multi_layer_forensics(
        raw_df=raw_df,
        featured=featured,
        probs=probs,
        threshold=threshold,
        party_col=party_col,
        amt_col=amt_col,
    )
    scores_100 = forensics["scores_100"]
    tiers = forensics["tiers"]
    row_notes = forensics["row_notes"]
    orig_pos = forensics["orig_pos"]

    total_rows = int(len(probs))
    flagged_mask = (probs >= threshold) | (tiers == "High")
    flagged_count = int(flagged_mask.sum())
    flagged_rate = round(flagged_count / max(total_rows, 1) * 100.0, 2)

    amounts_arr = pd.to_numeric(featured[amt_col], errors="coerce").fillna(0.0).to_numpy()
    model_tag = model_used.split(" ")[0]

    # Build human-readable explanation for every row and map cleanly onto annotated_df
    n_raw = len(raw_df)
    out_scores = np.zeros(n_raw, dtype=int)
    out_tiers = np.array(["Low"] * n_raw, dtype=object)
    out_reasons = np.array(["Normal baseline"] * n_raw, dtype=object)

    all_row_reasons: list[list[str]] = [[] for _ in range(total_rows)]
    for idx in range(total_rows):
        p = float(probs[idx])
        notes_i = row_notes[idx]
        if notes_i or p >= threshold or tiers[idx] != "Low":
            reasons_i = _explain_row_risk(featured.iloc[idx], p, threshold, model_tag, extra_notes=notes_i)
            if not reasons_i:
                reasons_i = ["Baseline pattern within normal range"]
        else:
            reasons_i = ["Normal baseline"]
        all_row_reasons[idx] = reasons_i
        pos = int(orig_pos[idx])
        if 0 <= pos < n_raw:
            out_scores[pos] = int(scores_100[idx])
            out_tiers[pos] = str(tiers[idx])
            out_reasons[pos] = "; ".join(reasons_i)

    annotated_df = raw_df.copy()
    annotated_df["AI_Risk_Score"] = out_scores
    annotated_df["AI_Risk_Tier"] = out_tiers
    annotated_df["AI_Flag_Reasons"] = out_reasons

    top_n = min(15, total_rows)
    order = np.lexsort((-amounts_arr, -probs, -scores_100))[:top_n]
    top_rows = []
    for idx in order:
        row = featured.iloc[idx]
        p = float(probs[idx])
        risk_pct = round(p * 100.0, 2)
        top_rows.append(
            {
                "row_number": int(row.get("_orig_row", idx + 1)),
                "entity": str(row.get(entity_col, ""))[:48],
                "counterparty": str(row.get(party_col, ""))[:48],
                "category": str(row.get(cat_col, ""))[:32],
                "amount": round(float(amounts_arr[idx]), 2),
                "risk_score_pct": risk_pct,
                "risk_score_100": int(scores_100[idx]),
                "risk_tier": str(tiers[idx]),
                "flagged": bool(p >= threshold or tiers[idx] == "High"),
                "reasons": all_row_reasons[idx],
            }
        )

    return annotated_df, {
        "status": "completed",
        "model_used": model_used,
        "schema_matched": schema_matched,
        "available_models": available_models(),
        "total_scored_rows": total_rows,
        "flagged_rows_count": flagged_count,
        "flagged_rate_pct": flagged_rate,
        "max_risk_score": round(float(np.max(probs)) * 100.0, 2),
        "mean_risk_score": round(float(np.mean(probs)) * 100.0, 2),
        "max_risk_score_100": int(np.max(scores_100)) if total_rows else 0,
        "mean_risk_score_100": round(float(np.mean(scores_100)), 1) if total_rows else 0.0,
        "threshold": round(float(threshold), 4),
        "risk_tier_counts": forensics["risk_tier_counts"],
        "forensic_checks": forensics["forensic_checks"],
        "top_flagged_rows": top_rows,
        "notes": notes,
    }


def analyze_benfords_law(amounts) -> dict:
    """Compute Benford's Law first-digit distribution, Chi-Square, and Nigrini MAD conformity."""
    series = pd.to_numeric(pd.Series(amounts), errors="coerce").dropna().abs()
    valid = series[series >= 1.0]
    n = int(len(valid))

    expected_probs = {d: math.log10(1.0 + 1.0 / d) for d in range(1, 10)}
    if n < 15:
        digits_payload = [
            {
                "digit": d,
                "observed_count": 0,
                "observed_pct": 0.0,
                "expected_pct": round(expected_probs[d] * 100.0, 2),
                "diff_pct": 0.0,
            }
            for d in range(1, 10)
        ]
        return {
            "status": "insufficient_sample",
            "sample_size": n,
            "conformity": "Insufficient Data (< 15 values >= $1.00)",
            "mad": None,
            "chi_square": None,
            "digits": digits_payload,
        }

    # Leading digit extracted arithmetically without slow string formatting on 600k+ rows
    arr = valid.to_numpy(dtype=np.float64)
    exponents = np.floor(np.log10(arr))
    first_digits = np.floor(arr / (10.0 ** exponents)).astype(int)
    first_digits = first_digits[(first_digits >= 1) & (first_digits <= 9)]
    n = int(len(first_digits))

    counts = np.bincount(first_digits, minlength=10)[1:10]
    obs_probs = counts / max(n, 1)
    exp_arr = np.array([expected_probs[d] for d in range(1, 10)], dtype=np.float64)

    mad = float(np.mean(np.abs(obs_probs - exp_arr)))
    chi_square = float(np.sum((counts - n * exp_arr) ** 2 / (n * exp_arr)))

    if mad <= 0.006:
        conformity = "Close Conformity"
    elif mad <= 0.012:
        conformity = "Acceptable Conformity"
    elif mad <= 0.015:
        conformity = "Marginally Acceptable"
    else:
        conformity = "Nonconforming (Deviation Flagged)"

    digits_payload = [
        {
            "digit": d,
            "observed_count": int(counts[d - 1]),
            "observed_pct": round(float(obs_probs[d - 1] * 100.0), 2),
            "expected_pct": round(float(exp_arr[d - 1] * 100.0), 2),
            "diff_pct": round(float((obs_probs[d - 1] - exp_arr[d - 1]) * 100.0), 2),
        }
        for d in range(1, 10)
    ]
    return {
        "status": "completed",
        "sample_size": n,
        "conformity": conformity,
        "mad": round(mad, 5),
        "chi_square": round(chi_square, 2),
        "digits": digits_payload,
    }


def _extract_recon_records(df: pd.DataFrame, max_rows: int = 20000) -> list[dict]:
    """Normalize a tabular DataFrame into comparable reconciliation records."""
    if df.empty:
        return []
    work = df.head(max_rows).copy()
    amounts = extract_transaction_amounts(work)
    date_col = _find_first_column(work, ("date", "posted", "timestamp", "due", "period"))
    party_col = _find_first_column(
        work, ("counterparty", "vendor", "merchant", "payee", "target", "description", "account_name", "customer", "source")
    )
    ref_col = _find_first_column(work, ("reference", "transaction_id", "invoice", "ref", "txn", "account_code"))

    parsed_dates = (
        pd.to_datetime(work[date_col], format="mixed", errors="coerce")
        if date_col
        else pd.Series(pd.NaT, index=work.index)
    )

    records = []
    for idx in range(len(work)):
        amt = round(float(amounts.iloc[idx]), 2)
        if amt <= 0:
            continue
        dt_val = parsed_dates.iloc[idx]
        dt_str = dt_val.strftime("%Y-%m-%d") if pd.notna(dt_val) else ""
        party_val = str(work[party_col].iloc[idx]) if party_col and pd.notna(work[party_col].iloc[idx]) else ""
        ref_val = str(work[ref_col].iloc[idx]) if ref_col and pd.notna(work[ref_col].iloc[idx]) else ""
        records.append(
            {
                "row_number": int(work.index[idx]) + 1,
                "date": dt_str,
                "_dt_obj": dt_val if pd.notna(dt_val) else None,
                "amount": amt,
                "party": party_val.strip(),
                "reference": ref_val.strip(),
            }
        )
    return records


def reconcile_tabular_datasets(
    bank_df: pd.DataFrame,
    bank_name: str,
    ledger_df: pd.DataFrame,
    ledger_name: str,
    amount_tolerance: float = 0.01,
    date_window_days: int = 7,
) -> dict:
    """Reconcile bank statement transactions against general ledger entries by amount, date, and party."""
    bank_recs = _extract_recon_records(bank_df)
    ledger_recs = _extract_recon_records(ledger_df)

    used_ledger: set[int] = set()
    matched_pairs: list[dict] = []
    unmatched_bank: list[dict] = []

    for b_rec in bank_recs:
        best_idx = None
        best_score = -1.0
        b_tokens = set(re.findall(r"[a-z0-9]{3,}", f"{b_rec['party']} {b_rec['reference']}".lower()))

        for l_idx, l_rec in enumerate(ledger_recs):
            if l_idx in used_ledger:
                continue
            amt_diff = abs(b_rec["amount"] - l_rec["amount"])
            if amt_diff > amount_tolerance:
                continue

            date_diff = 0
            if b_rec["_dt_obj"] is not None and l_rec["_dt_obj"] is not None:
                date_diff = abs((b_rec["_dt_obj"] - l_rec["_dt_obj"]).days)
                if date_diff > date_window_days:
                    continue

            l_tokens = set(re.findall(r"[a-z0-9]{3,}", f"{l_rec['party']} {l_rec['reference']}".lower()))
            overlap = len(b_tokens & l_tokens)
            # Higher score prefers exact amount, token overlap, and closer dates
            score = 100.0 - amt_diff * 10.0 + overlap * 15.0 - date_diff * 1.5
            if score > best_score:
                best_score = score
                best_idx = l_idx

        clean_bank = {k: v for k, v in b_rec.items() if k != "_dt_obj"}
        if best_idx is not None:
            used_ledger.add(best_idx)
            l_rec = ledger_recs[best_idx]
            matched_pairs.append(
                {
                    "bank_row": clean_bank["row_number"],
                    "ledger_row": l_rec["row_number"],
                    "date_bank": clean_bank["date"],
                    "date_ledger": l_rec["date"],
                    "bank_party": clean_bank["party"] or clean_bank["reference"],
                    "ledger_party": l_rec["party"] or l_rec["reference"],
                    "amount": clean_bank["amount"],
                    "variance": round(clean_bank["amount"] - l_rec["amount"], 2),
                }
            )
        else:
            unmatched_bank.append(clean_bank)

    unmatched_ledger = [
        {k: v for k, v in rec.items() if k != "_dt_obj"}
        for idx, rec in enumerate(ledger_recs)
        if idx not in used_ledger
    ]

    empty_ref_tokens = {"", "nan", "none", "null", "n/a", "na", "-", "--", "unknown"}
    missing_receipts: list[dict] = []
    for rec in ledger_recs:
        ref_clean = (rec.get("reference") or "").strip().lower()
        if ref_clean in empty_ref_tokens:
            missing_receipts.append({
                "row_number": rec["row_number"],
                "date": rec["date"],
                "party": rec["party"] or "—",
                "reference": rec["reference"] or "Missing",
                "amount": rec["amount"],
                "source": ledger_name,
                "reason": "Ledger entry lacks invoice or receipt reference ID",
            })
    for ub in unmatched_bank:
        ref_clean = (ub.get("reference") or "").strip().lower()
        if ref_clean in empty_ref_tokens or not any(rec.get("amount") == ub["amount"] for rec in ledger_recs):
            missing_receipts.append({
                "row_number": ub["row_number"],
                "date": ub["date"],
                "party": ub["party"] or "—",
                "reference": ub["reference"] or "Missing",
                "amount": ub["amount"],
                "source": bank_name,
                "reason": "Bank withdrawal unmatched and missing supporting receipt",
            })

    bank_total = round(sum(r["amount"] for r in bank_recs), 2)
    ledger_total = round(sum(r["amount"] for r in ledger_recs), 2)
    total_items = max(len(bank_recs), len(ledger_recs), 1)
    match_rate = round(len(matched_pairs) / total_items * 100.0, 1)

    return {
        "bank_source": bank_name,
        "ledger_source": ledger_name,
        "bank_entries": len(bank_recs),
        "ledger_entries": len(ledger_recs),
        "matched_count": len(matched_pairs),
        "unmatched_bank_count": len(unmatched_bank),
        "unmatched_ledger_count": len(unmatched_ledger),
        "missing_receipts_count": len(missing_receipts),
        "match_rate_pct": match_rate,
        "bank_total": bank_total,
        "ledger_total": ledger_total,
        "net_variance": round(bank_total - ledger_total, 2),
        "matched_pairs": matched_pairs[:50],
        "unmatched_bank": unmatched_bank[:50],
        "unmatched_ledger": unmatched_ledger[:50],
        "missing_receipts": missing_receipts[:50],
    }


def categorize_tabular_transactions(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Classify uncategorized expenses and revenue entries into Chart of Accounts categories."""
    if df.empty:
        return df, {
            "status": "skipped",
            "model_used": "coa_categorizer",
            "total_rows": 0,
            "auto_categorized_rows": 0,
            "preserved_existing_rows": 0,
            "low_confidence_rows": 0,
            "confidence_threshold_pct": 57.1,
            "category_breakdown": [],
            "low_confidence_samples": [],
            "notes": "Dataset has zero rows.",
        }

    lower_map = {str(c).strip().lower(): str(c) for c in df.columns}
    is_disbursement_checkbook = bool(
        {"vendor", "department", "division"}.issubset(lower_map)
        or {"vendor", "fund_type", "category"}.issubset(lower_map)
    )
    chosen_model_name = "delaware_coa" if (is_disbursement_checkbook and get_model_bundle("delaware_coa") is not None) else "coa_categorizer"
    bundle = get_model_bundle(chosen_model_name)
    if bundle is None:
        return df, {
            "status": "unavailable",
            "model_used": "none",
            "total_rows": len(df),
            "auto_categorized_rows": 0,
            "preserved_existing_rows": 0,
            "low_confidence_rows": 0,
            "confidence_threshold_pct": 57.1,
            "category_breakdown": [],
            "low_confidence_samples": [],
            "notes": f"models/{chosen_model_name}.joblib is not available.",
        }

    work = df.copy()

    existing_cat_col = None
    for cand in ("category", "coa_category", "account_category"):
        if cand in lower_map:
            existing_cat_col = lower_map[cand]
            break

    blank_tokens = {"", "none", "nan", "na", "n/a", "null", "uncategorized", "unknown", "general", "other", "-", "--"}
    if existing_cat_col:
        raw_cat = work[existing_cat_col].astype("string").fillna("").str.strip()
        needs_ai = raw_cat.str.lower().isin(blank_tokens)
    else:
        raw_cat = pd.Series("", index=work.index, dtype="string")
        needs_ai = pd.Series(True, index=work.index, dtype=bool)

    amounts = extract_transaction_amounts(work)
    credit_col = lower_map.get("credit")
    debit_col = lower_map.get("debit")
    amt_col = lower_map.get("amount")

    if credit_col and debit_col:
        cred_vals = pd.to_numeric(work[credit_col], errors="coerce").fillna(0.0).abs()
        deb_vals = pd.to_numeric(work[debit_col], errors="coerce").fillna(0.0).abs()
        is_credit = ((cred_vals > 0) & (deb_vals == 0)).astype(int)
    elif amt_col:
        raw_amt = pd.to_numeric(work[amt_col], errors="coerce").fillna(0.0)
        is_credit = (raw_amt < 0).astype(int)
    else:
        is_credit = pd.Series(0, index=work.index, dtype=int)
    is_debit = 1 - is_credit

    # Combine descriptive columns cleanly for TF-IDF text representation
    text_candidates = [
        lower_map[c]
        for c in (
            "vendor", "counterparty", "merchant", "payee", "description", "notes",
            "department", "division", "fund_type", "account_name", "sheet", "payment_method",
            "reference", "transaction_id", "target", "typetrans", "type",
        )
        if c in lower_map
    ]
    if text_candidates:
        text_parts = [work[col].astype("string").fillna("").str.strip() for col in text_candidates]
        text_blob = text_parts[0]
        for part in text_parts[1:]:
            text_blob = text_blob + " | " + part
        text_blob = text_blob.str.replace(r"(?:\s*\|\s*)+", " | ", regex=True).str.strip(" |")
    else:
        text_blob = pd.Series("", index=work.index, dtype="string")

    auto_count = int(needs_ai.sum())
    preserved_count = int((~needs_ai).sum())
    conf_thresh = float(bundle.get("threshold", 0.5714))

    date_col = _find_first_column(work, ("check_date", "entry_date", "date", "posted", "timestamp"))
    if date_col:
        dow_series = pd.to_datetime(work[date_col], format="mixed", errors="coerce").dt.day_of_week.fillna(0).astype(int)
    else:
        dow_series = pd.Series(0, index=work.index, dtype=int)

    if auto_count > 0:
        sub_idx = work.index[needs_ai]
        feat_df = pd.DataFrame(
            {
                "text_blob": text_blob.loc[sub_idx].astype(str),
                "is_credit": is_credit.loc[sub_idx].to_numpy(dtype=int),
                "is_debit": is_debit.loc[sub_idx].to_numpy(dtype=int),
                "log_amount": np.log1p(np.clip(amounts.loc[sub_idx].to_numpy(dtype=float), 0.0, None)),
                "is_round_hundred": [
                    int(a >= 100 and round(float(a), 2) % 100 == 0)
                    for a in amounts.loc[sub_idx]
                ],
                "day_of_week": dow_series.loc[sub_idx].to_numpy(dtype=int),
            },
            index=sub_idx,
        )
        probs = bundle["model"].predict_proba(feat_df[bundle["features"]])
        top_idx = np.argmax(probs, axis=1)
        pred_cats = bundle["model"].classes_[top_idx]
        cal_conf = np.clip(bundle["calibrator"].predict(probs[np.arange(len(sub_idx)), top_idx]), 0.0, 1.0)
    else:
        sub_idx = work.index[:0]
        pred_cats = np.array([], dtype=object)
        cal_conf = np.array([], dtype=float)

    ai_categories = raw_cat.astype(object).copy()
    ai_conf_pct = pd.Series(100.0, index=work.index, dtype="float64")
    if auto_count > 0:
        ai_categories.loc[sub_idx] = pred_cats
        ai_conf_pct.loc[sub_idx] = np.round(cal_conf * 100.0, 1)

    # Append AI categorization columns only if missing from work (avoid duplicates on re-runs)
    work["AI_Category"] = ai_categories
    work["AI_Category_Confidence"] = ai_conf_pct

    low_mask = pd.Series(False, index=work.index)
    if auto_count > 0:
        low_mask.loc[sub_idx] = cal_conf < conf_thresh
    low_count = int(low_mask.sum())

    summary_df = pd.DataFrame({"cat": work["AI_Category"].astype(str), "amt": amounts.to_numpy(dtype=float)})
    grouped = (
        summary_df.groupby("cat", dropna=False)
        .agg(count=("cat", "count"), total_amount=("amt", "sum"))
        .sort_values(["total_amount", "count"], ascending=[False, False])
    )
    breakdown = [
        {
            "category": str(cat_name),
            "count": int(row["count"]),
            "total_amount": round(float(row["total_amount"]), 2),
        }
        for cat_name, row in grouped.head(15).iterrows()
    ]

    low_samples = []
    if low_count > 0:
        party_col = text_candidates[0] if text_candidates else None
        for r_idx in work.index[low_mask][:5]:
            low_samples.append(
                {
                    "row_number": int(r_idx) + 1,
                    "party": str(work.loc[r_idx, party_col])[:48] if party_col else "",
                    "amount": round(float(amounts.loc[r_idx]), 2),
                    "predicted_category": str(work.loc[r_idx, "AI_Category"]),
                    "confidence_pct": float(work.loc[r_idx, "AI_Category_Confidence"]),
                }
            )

    notes = (
        f"Auto-classified {auto_count:,} uncategorized row(s) into Chart of Accounts via models/{chosen_model_name}.joblib; preserved {preserved_count:,} pre-labeled row(s)."
        if auto_count > 0
        else f"All {preserved_count:,} row(s) already carried valid category labels in '{existing_cat_col}'."
    )

    return work, {
        "status": "completed",
        "model_used": f"{chosen_model_name} (TF-IDF + Isotonic)",
        "total_rows": int(len(work)),
        "auto_categorized_rows": auto_count,
        "preserved_existing_rows": preserved_count,
        "low_confidence_rows": low_count,
        "confidence_threshold_pct": round(conf_thresh * 100.0, 1),
        "category_breakdown": breakdown,
        "low_confidence_samples": low_samples,
        "notes": notes,
    }
