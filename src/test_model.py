"""Step 10: Independent verification of all saved .joblib model bundles in models/.

Automatically tests whichever models currently exist in models/ (`banksim`,
`iforest`, `paysim`, `uci_audit`, `ieee_cis`) without retraining or modifying
thresholds. Reuses the exact feature builders from src/train_*.py.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import joblib
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import average_precision_score, confusion_matrix, f1_score, precision_score, recall_score

MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"


def _verify_bundle_schema(bundle: dict, name: str) -> None:
    expected_keys = {"model", "calibrator", "threshold", "features"}
    assert set(bundle.keys()) == expected_keys, f"{name}: expected keys {expected_keys}, got {set(bundle.keys())}"
    assert isinstance(bundle["calibrator"], IsotonicRegression), f"{name}: calibrator is not IsotonicRegression"
    assert isinstance(bundle["threshold"], float), f"{name}: threshold is not float"
    assert isinstance(bundle["features"], list) and len(bundle["features"]) > 0


def _score_bundle(bundle: dict, X_df: pd.DataFrame, is_iforest: bool = False) -> np.ndarray:
    X = X_df[bundle["features"]]
    if is_iforest:
        raw_score = -bundle["model"].decision_function(X)
    else:
        raw_score = bundle["model"].predict_proba(X)[:, 1]
    return bundle["calibrator"].predict(raw_score)


def _check_model_card_match(card_path: Path, metrics: dict[str, float]) -> str:
    if not card_path.exists():
        return "Model card not found"
    text = card_path.read_text(encoding="utf-8")
    # Match the Test row in the markdown table
    m = re.search(
        r"\|\s*[^|]*Test[^|]*\|\s*([0-9.]+)\s*\|\s*([0-9.]+)\s*\|\s*([0-9.]+)\s*\|\s*([0-9.]+)\s*\|",
        text,
        flags=re.IGNORECASE,
    )
    if not m:
        return "Could not parse Test row from model card"
    card_vals = [float(x) for x in m.groups()]
    actual_vals = [metrics["pr_auc"], metrics["precision"], metrics["recall"], metrics["f1"]]
    diffs = [abs(a - b) for a, b in zip(card_vals, actual_vals)]
    matched = max(diffs) <= 1e-4
    return f"MATCH (max_diff={max(diffs):.2e})" if matched else f"MISMATCH (card={card_vals}, actual={actual_vals})"


def _print_eval(name: str, y_true: np.ndarray, probs: np.ndarray, threshold: float, card_path: Path) -> None:
    y_pred = (probs >= threshold).astype(int)
    metrics = {
        "pr_auc": float(average_precision_score(y_true, probs)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
    }
    cm = confusion_matrix(y_true, y_pred)
    card_status = _check_model_card_match(card_path, metrics)

    print(f"\n=== [{name}] Test Split Evaluation (threshold={threshold:.4f}) ===")
    print(f"  PR-AUC:    {metrics['pr_auc']:.6f}")
    print(f"  Precision: {metrics['precision']:.6f}")
    print(f"  Recall:    {metrics['recall']:.6f}")
    print(f"  F1:        {metrics['f1']:.6f}")
    print(f"  Confusion Matrix: [[TN={cm[0,0]:,}, FP={cm[0,1]:,}], [FN={cm[1,0]:,}, TP={cm[1,1]:,}]]")
    print(f"  Model Card Check ({card_path.name}): {card_status}")


def _top_reasons_for_banksim_row(bundle: dict, row_df: pd.DataFrame) -> list[str]:
    """Explain top risk signals for a scored BankSim row using feature deviations & model importances."""
    row = row_df.iloc[0]
    reasons = []
    if float(row.get("amount", 0)) >= 500:
        reasons.append(f"high amount (${row['amount']:,.2f})")
    if float(row.get("cust_amount_to_past_mean", 1.0)) >= 3.0:
        reasons.append(f"{row['cust_amount_to_past_mean']:.1f}x customer past mean")
    if int(row.get("is_new_merchant_for_cust", 0)) == 1:
        reasons.append("new merchant for customer")
    if int(row.get("is_new_cat_for_cust", 0)) == 1:
        reasons.append(f"unusual/new category ({row['category']})")
    if str(row.get("category", "")) in {"es_leisure", "es_travel", "es_sportsandtoys", "es_hotelservices"}:
        reasons.append(f"high-risk category ({row['category']})")

    # Also surface top global model importances present on this row
    pipe = bundle["model"]
    prep = pipe.named_steps["preprocess"]
    clf = pipe.named_steps["clf"]
    if hasattr(clf, "get_feature_importance"):
        imps = clf.get_feature_importance()
    elif hasattr(clf, "feature_importances_"):
        imps = clf.feature_importances_
    else:
        imps = None

    if imps is not None:
        tnames = list(prep.get_feature_names_out())
        top_idx = np.argsort(imps)[::-1][:3]
        top_feats = [tnames[i].split("__", 1)[-1] for i in top_idx]
        if not reasons:
            reasons.append("baseline pattern across " + ", ".join(top_feats))
        else:
            reasons.append("model top drivers: " + ", ".join(top_feats))
    return reasons[:4]


def test_banksim_handmade(bundle: dict) -> None:
    from src.train_banksim import build_banksim_features

    rows = [
        # Customer C_TEST_01 normal history (steps 0..4)
        {"step": 0, "customer": "C_TEST_01", "age": "3", "gender": "F", "zipcodeOri": "28007", "merchant": "M1823072687", "zipMerchant": "28007", "category": "es_transportation", "amount": 25.00, "scenario": "history"},
        {"step": 1, "customer": "C_TEST_01", "age": "3", "gender": "F", "zipcodeOri": "28007", "merchant": "M1823072687", "zipMerchant": "28007", "category": "es_food", "amount": 32.50, "scenario": "history"},
        {"step": 2, "customer": "C_TEST_01", "age": "3", "gender": "F", "zipcodeOri": "28007", "merchant": "M1823072687", "zipMerchant": "28007", "category": "es_transportation", "amount": 22.00, "scenario": "history"},
        {"step": 3, "customer": "C_TEST_01", "age": "3", "gender": "F", "zipcodeOri": "28007", "merchant": "M1823072687", "zipMerchant": "28007", "category": "es_food", "amount": 30.00, "scenario": "history"},
        {"step": 4, "customer": "C_TEST_01", "age": "3", "gender": "F", "zipcodeOri": "28007", "merchant": "M1823072687", "zipMerchant": "28007", "category": "es_transportation", "amount": 27.50, "scenario": "history"},
        # 4 probe transactions at step 5..8
        {"step": 5, "customer": "C_TEST_01", "age": "3", "gender": "F", "zipcodeOri": "28007", "merchant": "M1823072687", "zipMerchant": "28007", "category": "es_food", "amount": 28.50, "scenario": "1_normal"},
        {"step": 6, "customer": "C_TEST_01", "age": "3", "gender": "F", "zipcodeOri": "28007", "merchant": "M1823072687", "zipMerchant": "28007", "category": "es_food", "amount": 2450.00, "scenario": "2_very_large_amount"},
        {"step": 7, "customer": "C_TEST_01", "age": "3", "gender": "F", "zipcodeOri": "28007", "merchant": "M9999999999", "zipMerchant": "28007", "category": "es_fashion", "amount": 185.00, "scenario": "3_new_merchant"},
        {"step": 8, "customer": "C_TEST_01", "age": "3", "gender": "F", "zipcodeOri": "28007", "merchant": "M8888888888", "zipMerchant": "28007", "category": "es_leisure", "amount": 420.00, "scenario": "4_unusual_category"},
    ]
    sample_csv_path = RESULTS_DIR / "sample_banksim_handmade.csv"
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(sample_csv_path, index=False)

    loaded_sample = pd.read_csv(sample_csv_path)
    featured = build_banksim_features(loaded_sample, include_extended=True)
    probes = featured[featured["scenario"] != "history"].reset_index(drop=True)
    probs = _score_bundle(bundle, probes, is_iforest=False)

    print(f"\n=== BankSim Hand-Made Transactions ({sample_csv_path.relative_to(ROOT)}) ===")
    print(f"{'Scenario':<22} | {'Amount':>9} | {'Category':<18} | {'Risk(0-100)':>11} | {'Flag':<5} | Top Reasons")
    print("-" * 110)
    for idx, prob in enumerate(probs):
        row_df = probes.iloc[[idx]]
        r = row_df.iloc[0]
        risk_0_100 = round(float(prob) * 100.0, 2)
        flagged = "HIGH" if prob >= bundle["threshold"] else "LOW"
        reasons = "; ".join(_top_reasons_for_banksim_row(bundle, row_df))
        print(f"{r['scenario']:<22} | ${r['amount']:>8,.2f} | {r['category']:<18} | {risk_0_100:>11.2f} | {flagged:<5} | {reasons}")


def test_iforest_synthetic_ledger(bundle: dict) -> None:
    from src.train_banksim import build_banksim_features

    rng = np.random.default_rng(42)
    records = []
    # 100 normal routine ledger entries across 5 accounts & recurring vendors over steps 0..19
    accounts = ["ACCT_OPS", "ACCT_ENG", "ACCT_SALES", "ACCT_FIN", "ACCT_HR"]
    normal_vendors = ["VEND_TRANSIT", "VEND_GROCERY", "VEND_OFFICE"]
    normal_cats = ["es_transportation", "es_food", "es_home"]
    for step in range(20):
        for i, acct in enumerate(accounts):
            records.append(
                {
                    "step": step,
                    "customer": acct,
                    "age": "3",
                    "gender": "U",
                    "zipcodeOri": "28007",
                    "merchant": normal_vendors[i % len(normal_vendors)],
                    "zipMerchant": "28007",
                    "category": normal_cats[i % len(normal_cats)],
                    "amount": round(float(rng.uniform(18.0, 95.0)), 2),
                    "is_injected_anomaly": 0,
                }
            )

    # 6 injected ledger anomalies at steps 20..25
    anomalies = [
        {"step": 20, "customer": "ACCT_OPS", "merchant": "VEND_UNKNOWN_1", "category": "es_leisure", "amount": 4850.00},
        {"step": 21, "customer": "ACCT_ENG", "merchant": "VEND_UNKNOWN_2", "category": "es_travel", "amount": 6200.00},
        {"step": 22, "customer": "ACCT_SALES", "merchant": "VEND_UNKNOWN_3", "category": "es_sportsandtoys", "amount": 3900.00},
        {"step": 23, "customer": "ACCT_FIN", "merchant": "VEND_UNKNOWN_4", "category": "es_hotelservices", "amount": 5400.00},
        {"step": 24, "customer": "ACCT_HR", "merchant": "VEND_UNKNOWN_5", "category": "es_leisure", "amount": 7900.00},
        {"step": 25, "customer": "ACCT_OPS", "merchant": "VEND_TRANSIT", "category": "es_transportation", "amount": 9500.00},
    ]
    for a in anomalies:
        records.append(
            {
                **a,
                "age": "3",
                "gender": "U",
                "zipcodeOri": "28007",
                "zipMerchant": "28007",
                "is_injected_anomaly": 1,
            }
        )

    ledger_df = pd.DataFrame(records)
    featured = build_banksim_features(ledger_df, include_extended=True)
    probs = _score_bundle(bundle, featured, is_iforest=True)
    preds = (probs >= bundle["threshold"]).astype(int)
    y_true = featured["is_injected_anomaly"].to_numpy()

    caught = int(((y_true == 1) & (preds == 1)).sum())
    false_alarms = int(((y_true == 0) & (preds == 1)).sum())
    print("\n=== Isolation Forest Synthetic Ledger (100 normal + 6 injected anomalies) ===")
    print(f"  Threshold used (unchanged): {bundle['threshold']:.6f}")
    print(f"  Injected anomalies caught:  {caught} / {int((y_true == 1).sum())}")
    print(f"  False alarms on normal:     {false_alarms} / {int((y_true == 0).sum())}")


def main() -> None:
    found = []

    banksim_path = MODELS_DIR / "banksim.joblib"
    if banksim_path.exists():
        found.append("banksim")
        from src.train_banksim import build_banksim_features, load_banksim_raw, time_split_banksim

        bundle = joblib.load(banksim_path)
        _verify_bundle_schema(bundle, "banksim")
        df = build_banksim_features(load_banksim_raw(), include_extended=True)
        _, _, test_df = time_split_banksim(df)
        probs = _score_bundle(bundle, test_df, is_iforest=False)
        _print_eval("banksim", test_df["fraud"].to_numpy(), probs, bundle["threshold"], RESULTS_DIR / "model_card_banksim.md")
        test_banksim_handmade(bundle)

    iforest_path = MODELS_DIR / "iforest.joblib"
    if iforest_path.exists():
        found.append("iforest")
        from src.train_banksim import build_banksim_features, load_banksim_raw, time_split_banksim

        bundle = joblib.load(iforest_path)
        _verify_bundle_schema(bundle, "iforest")
        df = build_banksim_features(load_banksim_raw(), include_extended=True)
        _, _, test_df = time_split_banksim(df)
        probs = _score_bundle(bundle, test_df, is_iforest=True)
        _print_eval("iforest", test_df["fraud"].to_numpy(), probs, bundle["threshold"], RESULTS_DIR / "model_card_iforest.md")
        test_iforest_synthetic_ledger(bundle)

    paysim_path = MODELS_DIR / "paysim.joblib"
    if paysim_path.exists():
        found.append("paysim")
        from src.train_paysim import build_paysim_features, load_paysim_raw, time_split_paysim

        bundle = joblib.load(paysim_path)
        _verify_bundle_schema(bundle, "paysim")
        df = build_paysim_features(load_paysim_raw(), include_extended=True)
        _, _, test_df = time_split_paysim(df)
        probs = _score_bundle(bundle, test_df, is_iforest=False)
        _print_eval("paysim", test_df["isFraud"].to_numpy(), probs, bundle["threshold"], RESULTS_DIR / "model_card_paysim.md")

    uci_path = MODELS_DIR / "uci_audit.joblib"
    if uci_path.exists():
        found.append("uci_audit")
        from src.train_uci import load_and_prepare_uci, split_uci_stratified

        bundle = joblib.load(uci_path)
        _verify_bundle_schema(bundle, "uci_audit")
        _, test_df = split_uci_stratified(load_and_prepare_uci())
        probs = _score_bundle(bundle, test_df, is_iforest=False)
        _print_eval("uci_audit", test_df["Risk"].to_numpy(), probs, bundle["threshold"], RESULTS_DIR / "model_card_uci_audit.md")

    ieee_path = MODELS_DIR / "ieee_cis.joblib"
    if ieee_path.exists():
        found.append("ieee_cis")
        from src.train_ieee_cis import build_ieee_features, load_ieee_raw, time_split_ieee

        bundle = joblib.load(ieee_path)
        _verify_bundle_schema(bundle, "ieee_cis")
        raw_df, _, _ = load_ieee_raw()
        featured_df, _, _ = build_ieee_features(raw_df, include_extended=True)
        _, _, test_df = time_split_ieee(featured_df)
        probs = _score_bundle(bundle, test_df, is_iforest=False)
        _print_eval("ieee_cis", test_df["isFraud"].to_numpy(), probs, bundle["threshold"], RESULTS_DIR / "model_card_ieee_cis.md")

    print(f"\nTested saved models: {found}")
    if not found:
        print("No saved models found in models/.")


if __name__ == "__main__":
    main()
